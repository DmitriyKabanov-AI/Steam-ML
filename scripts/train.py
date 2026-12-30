"""Run definitions from notebook 02 and manage model artifacts and reports."""

from __future__ import annotations

import ast
import hashlib
import json
from functools import lru_cache
from types import ModuleType

import joblib
import numpy as np
import pandas as pd

from scripts import telemetry
from scripts.analytics_metrics import CATEGORICAL, SPLIT_POLICY, holdout, matrix
from scripts.common import ART, CORE, REPORT, ROOT, config

MODEL_NOTEBOOK = ROOT / "models/notebooks/02_model_training.ipynb"


def notebook_models() -> ModuleType:
    """Load only saved model definitions, never notebook UI, run or publication cells."""
    stat = MODEL_NOTEBOOK.stat()
    return _definitions(MODEL_NOTEBOOK, stat.st_mtime_ns, stat.st_size)


@lru_cache(maxsize=1)
def _definitions(path, mtime_ns, size):
    # The file revision is part of the cache key for long-lived kernels.
    module = ModuleType("steam_notebook_models")
    module.__file__ = str(path)
    notebook = json.loads(path.read_text(encoding="utf-8"))
    definitions = set()
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code" or "steam-model" not in cell["metadata"].get("tags", []):
            continue
        location = f"{path}#{cell['id']}"
        tree = ast.parse("".join(cell["source"]), filename=location)
        for node in tree.body:
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                continue
            if not isinstance(node, ast.FunctionDef) or node.decorator_list:
                raise ValueError(f"{location}: expected only imports and function definitions")
            if node.name in definitions:
                raise ValueError(f"{location}: duplicate model function {node.name}")
            definitions.add(node.name)
        exec(compile(tree, location, "exec"), vars(module))
    required = {"train_genres", "train_hit", "train_rating", "train", "text_models",
                "backtest", "demo_train", "candidates_for", "rating_baseline"}
    if missing := required - definitions:
        raise ValueError(f"{path}: missing steam-model definitions {sorted(missing)}")
    return module


def run_task(task):
    """Run one saved notebook entry point for the CLI or a guarded workflow stage."""
    if task not in ("genres", "hit", "rating"):
        raise ValueError(f"Unknown notebook task {task}")
    print(f"Running {MODEL_NOTEBOOK.name} · train_{task}", flush=True)
    return getattr(notebook_models(), "train_" + task)()


# Intermediate task outputs stay outside the published bundle until all tasks succeed.
STAGING = ART / 'training'

def _generation():
    # Spark outputs are replaced on rebuild. Include file identity and metadata;
    # do not hash the entire multi-GB Parquet dataset on every stage.
    h = hashlib.sha256()
    for name in ("features", "catalog", "history_games"):
        base = CORE / name
        files = [base] if base.is_file() else sorted(x for x in base.rglob("*") if x.is_file() and not x.name.startswith("."))
        if not files:
            raise FileNotFoundError(f"Missing dataset: {base}")
        for path in files:
            stat = path.stat()
            h.update(f"{path.relative_to(CORE)}:{stat.st_size}:{stat.st_mtime_ns}\n".encode())
    return h.hexdigest()


def _save_task(task, payload, metrics, comparisons, validation=None):
    STAGING.mkdir(exist_ok=True, parents=True)
    tmp = STAGING/f'{task}.joblib.tmp'
    joblib.dump({'config': config(), 'generation': _generation(), 'models': payload, 'metrics': metrics,
                 'comparisons': comparisons, 'validation': validation, 'split_policy': SPLIT_POLICY}, tmp)
    tmp.replace(STAGING/f'{task}.joblib')
    (STAGING/f'{task}_metrics.json').write_text(json.dumps(metrics, indent=2, default=float))
    telemetry.rows(sum(isinstance(row, dict) and any(k in row for k in ('pr_auc', 'mae', 'micro_f1'))
                       for row in metrics.values()), 'отчётов моделей')


def _splits(c, task="hit"):
    df=pd.read_parquet(CORE/'features')
    df['release_date']=pd.to_datetime(df.release_date)
    df['label_available']=pd.to_datetime(df.label_available)
    if not df.hit.isin([0, 1]).all(): raise ValueError("Invalid hit target")
    if c.get("review_snapshot") and (df.release_date > pd.Timestamp(c["review_snapshot"]) - pd.DateOffset(months=12)).any():
        raise ValueError("Immature releases in training features")
    return holdout(df, task)


def _shap(name, model, frame):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import shap
    from catboost import Pool
    REPORT.mkdir(exist_ok=True, parents=True)
    x=matrix(frame.head(200))
    raw_values=model.get_feature_importance(Pool(x,cat_features=CATEGORICAL),type='ShapValues',thread_count=telemetry.ml_threads())
    values=shap.Explanation(values=raw_values[:,:-1],base_values=raw_values[:,-1],feature_names=list(x.columns))
    shap.plots.bar(values,show=False)
    plt.tight_layout(); plt.savefig(REPORT/f'shap_{name}.png'); plt.close()


@telemetry.measured('finalize','Сборка моделей и истории прогнозов','storage')
def finalize():
    c=config(); ART.mkdir(exist_ok=True,parents=True); REPORT.mkdir(exist_ok=True,parents=True)
    generation = _generation()
    bundle={'config':c, 'generation':generation, 'split_policy': SPLIT_POLICY}; metrics={}
    for task in ('genres','hit','rating'):
        result=joblib.load(STAGING/f'{task}.joblib')
        if result.get('split_policy') != SPLIT_POLICY:
            raise ValueError('Split policy changed. Rerun notebook 02 before publishing.')
        if result.get('generation') != generation:
            raise ValueError(f'Dataset generation changed since {task}; rerun training')
        if result['config']!=c:
            raise ValueError(f'Configuration changed since {task}; rerun training')
        bundle.update(result['models']); metrics.update(result['metrics'])
    # The API needs historical release and mature label events after raw data cleanup.
    columns=['release_date','label_available','developers','publishers','genres','rating','hit']
    history=pd.read_parquet(CORE/'history_games',columns=columns)
    if history.empty:
        raise ValueError('Cannot publish empty prediction history')
    telemetry.rows(len(history),'игр в истории')
    tmp_history=ART/'prediction_history.tmp.parquet'
    history.to_parquet(tmp_history,index=False)
    tmp_bundle=ART/'bundle.tmp.joblib'
    joblib.dump(bundle,tmp_bundle)
    tmp_history.replace(ART/'prediction_history.parquet')
    tmp_bundle.replace(ART/'bundle.joblib')
    from scripts.common import atomic_json
    atomic_json(REPORT/'metrics.json', metrics)


@telemetry.measured("evaluate", "Проверка и сохранение отчёта моделей", "storage")
def evaluate():
    """Reconstructed report stage: validates real saved metrics, writes metrics.md."""
    from scripts.common import atomic_json
    path = REPORT / "metrics.json"
    metrics = json.loads(path.read_text(encoding="utf-8"))
    required = {
        "genre_tfidf": ("micro_f1", "macro_f1", "hamming_loss"),
        "genre_embeddings": ("micro_f1", "macro_f1", "hamming_loss"),
        "hit_baseline": ("pr_auc", "roc_auc", "f1", "brier"),
        "hit_uncalibrated": ("pr_auc", "roc_auc", "f1", "brier"),
        "hit_calibrated": ("pr_auc", "roc_auc", "f1", "brier"),
        "rating_baseline": ("mae", "rmse", "r2"),
        "rating_model": ("mae", "rmse", "r2"),
    }
    for key, template in {"genre_svm": "genre_tfidf", "hit_logreg": "hit_baseline",
                          "hit_random_forest": "hit_baseline", "rating_ridge": "rating_model",
                          "rating_random_forest": "rating_model"}.items():
        if key in metrics:  # Older staged tasks may still be finalized.
            required[key] = required[template]
    lines = ["# Model evaluation", "", "Measured chronological holdout metrics (not revenue forecasts).", "",
             "| Model | Metric | Value |", "|---|---|---:|"]
    for task, fields in required.items():
        for key in fields:
            value = metrics[task][key]
            if value is not None and (not isinstance(value, (int, float)) or not np.isfinite(value)):
                raise ValueError(f"Invalid metric: {task}.{key}")
            shown = f"{value:.6f}" if value is not None else "N/A"
            lines.append(f"| {task} | {key} | {shown} |")
    for task in ("hit", "rating"):
        image = REPORT / f"shap_{task}.png"
        if not image.is_file() or image.stat().st_size == 0:
            raise FileNotFoundError(image)
        lines.extend(["", f"![SHAP {task}](shap_{task}.png)"])
    tmp = REPORT / "metrics.md.tmp"
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    tmp.replace(REPORT / "metrics.md")
    atomic_json(path, metrics)
    telemetry.rows(sum(len(fields) for fields in required.values()), "проверенных метрик")


def main():
    for task in ("genres", "hit", "rating"):
        run_task(task)
    finalize()
    evaluate()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=["all", "genres", "hit", "rating", "finalize", "evaluate"], default="all")
    task = parser.parse_args().task
    actions = {"all": main, "finalize": finalize, "evaluate": evaluate}
    if task in actions:
        actions[task]()
    else:
        run_task(task)
