"""Steam Launch Radar — train. Consolidated from: train(1)."""
from __future__ import annotations

import json
import hashlib
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.multiclass import OneVsRestClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.svm import LinearSVC
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits
from sklearn.preprocessing import MultiLabelBinarizer
from scripts.common import CORE, ART, REPORT, config
from scripts.analytics_metrics import CATEGORICAL, NUMERIC, matrix, split, binary, regression, multilabel
from scripts import telemetry

# --- train ---

def embedder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(config()['embedding_model'],device='cpu')
def genres(s): return [x.strip() for x in str(s).split(',') if x.strip()]
def fit_genre_model(features, targets, seed, *, svm=False):
    estimator = (LinearSVC(dual="auto", random_state=seed, max_iter=3000) if svm
                 else LogisticRegression(max_iter=500))
    # One independent fit per genre. Share the feature matrix instead of copying
    # a large sparse vocabulary into a separate process for each label.
    jobs = min(targets.shape[1], telemetry.ml_threads())
    with joblib.parallel_backend("threading"), threadpool_limits(limits=1, user_api="blas"):
        return OneVsRestClassifier(estimator, n_jobs=jobs).fit(features, targets)


def fit_comparisons(frame, task, seed):
    """Learn all preprocessing inside the current chronological train window."""
    classification = task == "hit"
    if not classification:
        frame = frame.dropna(subset=["rating"])
    x, y = matrix(frame), frame[task]
    transform = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                                  StandardScaler()), NUMERIC),
        ("metadata", OneHotEncoder(handle_unknown="ignore", min_frequency=5,
                                   max_categories=128), CATEGORICAL),
    ])
    forest = RandomForestClassifier if classification else RandomForestRegressor
    estimators = {
        ("hit_logreg" if classification else "rating_ridge"):
            LogisticRegression(max_iter=1000) if classification else Ridge(alpha=10, solver="lsqr"),
        task + "_random_forest": forest(n_estimators=128, max_depth=16, min_samples_leaf=4,
                                       max_features="sqrt", random_state=seed, n_jobs=telemetry.ml_threads()),
    }
    with threadpool_limits(limits=1, user_api="blas"):
        features = transform.fit_transform(x)
        for model in estimators.values():
            model.fit(features, y)
            if isinstance(model, (RandomForestClassifier, RandomForestRegressor)):
                # Fixed tree reduction order keeps repeated threshold and report
                # calculations reproducible. Tree fitting above is parallel.
                model.set_params(n_jobs=1)
        return {key: make_pipeline(transform, model) for key, model in estimators.items()}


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


def _save_task(task, payload, metrics, comparisons):
    STAGING.mkdir(exist_ok=True, parents=True)
    tmp = STAGING/f'{task}.joblib.tmp'
    joblib.dump({'config': config(), 'generation': _generation(), 'models': payload, 'metrics': metrics, 'comparisons': comparisons}, tmp)
    tmp.replace(STAGING/f'{task}.joblib')
    (STAGING/f'{task}_metrics.json').write_text(json.dumps(metrics, indent=2, default=float))


def _splits(c):
    df=pd.read_parquet(CORE/'features')
    df['release_date']=pd.to_datetime(df.release_date)
    df['label_available']=pd.to_datetime(df.label_available)
    if not df.hit.isin([0, 1]).all(): raise ValueError("Invalid hit target")
    if c.get("review_snapshot") and (df.release_date > pd.Timestamp(c["review_snapshot"]) - pd.DateOffset(months=12)).any():
        raise ValueError("Immature releases in training features")
    return split(df, c["train_end"], c["valid_end"])


def _kwargs(c):
    return dict(iterations=400,depth=6,verbose=50,random_seed=c['seed'],thread_count=telemetry.ml_threads(),cat_features=CATEGORICAL,allow_writing_files=False)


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


def train_genres():
    with telemetry.measure('genre_split','Жанры · выборки и метки','ml'):
        c=config()
        a,b=pd.Timestamp(c['train_end']),pd.Timestamp(c['valid_end'])
        cat=pd.read_parquet(CORE/'catalog'); cat.release_date=pd.to_datetime(cat.release_date)
        gt=cat[cat.release_date<a]; ge=cat[cat.release_date>=b]
        if gt.empty or ge.empty:
            raise ValueError('Empty genre train/test split')
        telemetry.rows(len(gt)+len(ge),'игр train + test')
        mlb=MultiLabelBinarizer(); yt=mlb.fit_transform(gt.genres.fillna('').map(genres)); ye=mlb.transform(ge.genres.fillna('').map(genres))
    with telemetry.measure('genre_tfidf_model','Жанры · TF-IDF / Logistic Regression','ml'):
        telemetry.rows(len(gt),'игр в train')
        tf=TfidfVectorizer(max_features=30000,ngram_range=(1,2),min_df=2); tx=tf.fit_transform(gt.description.fillna("")); ex=tf.transform(ge.description.fillna(""))
        base = fit_genre_model(tx, yt, c["seed"])
    with telemetry.measure("genre_svm", "Жанры · TF-IDF / Linear SVM", "ml"):
        telemetry.rows(len(gt), "игр в train")
        svm = fit_genre_model(tx, yt, c["seed"], svm=True)
    with telemetry.measure("genre_encode", "Описание игр · Sentence Transformers", "ml"):
        from scripts.common import guard, MIB
        from scripts.data_store import catalog_vectors
        telemetry.rows(len(cat), "описаний каталога")
        guard(256 * MIB)
        STAGING.mkdir(exist_ok=True, parents=True)
        enc = embedder()
        enc.save_pretrained(str(STAGING / "encoder"))
        del enc
        # The encoder is frozen. Only the classifier is fitted, on train rows.
        vectors = catalog_vectors(cat, STAGING / "encoder", STAGING / "vectors.npz", save=True)
        et = vectors[(cat.release_date < a).to_numpy()]
        ee = vectors[(cat.release_date >= b).to_numpy()]
    with telemetry.measure("genre_embedding_model", "Жанры · Logistic Regression / эмбеддинги", "ml"):
        telemetry.rows(len(gt), "игр в train")
        gm = fit_genre_model(et, yt, c["seed"])
    with telemetry.measure("genre_eval", "Жанры · оценка на test", "ml"):
        telemetry.rows(len(ge), "игр в test")
        metrics = {key: multilabel(ye, model.predict(x), mlb.classes_) for key, model, x in [
            ("genre_tfidf", base, ex), ("genre_svm", svm, ex), ("genre_embeddings", gm, ee)]}
    with telemetry.measure("genre_save", "Запись классификаторов жанров", "storage"):
        _save_task("genres", {"genre_model": gm, "genre_labels": mlb}, metrics,
                   {"tfidf": tf, "genre_tfidf": base, "genre_svm": svm})


def train_hit():
    from catboost import CatBoostClassifier
    with telemetry.measure('hit_split','Хит · временные выборки','ml'):
        c=config(); tr,va,te=_splits(c)
        if any(len(x)<2 or x.hit.nunique()<2 for x in (tr,va,te)):
            raise ValueError('Insufficient mature classes in chronological splits; inspect coverage or use full mode')
        telemetry.rows(len(tr)+len(va)+len(te),'игр train + calibration + test')
        metrics={'splits':{'train':len(tr),'calibration':len(va),'test':len(te),'calibration_start':str(va.release_date.min()),'calibration_end':str(va.release_date.max())},'hit_distribution':{'train_prevalence':float(tr.hit.mean()),'review_quantiles':{str(k):v for k,v in tr.n_reviews.quantile([.25,.5,.75,.9,.95,.99]).items()},'threshold_sensitivity':{str(n):float(((tr.n_reviews>=n)&(tr.n_positive/tr.n_reviews.clip(lower=1)>=c['hit_min_positive'])).mean()) for n in [100,500,1000]}}}
    with telemetry.measure('hit_fit','Хит · CatBoost Classifier','ml'):
        telemetry.rows(len(tr),'игр в train')
        clf=CatBoostClassifier(**_kwargs(c)).fit(matrix(tr),tr.hit)
    with telemetry.measure("hit_compare", "Хит · Logistic Regression и Random Forest", "ml"):
        telemetry.rows(len(tr), "игр в train")
        comparisons = fit_comparisons(tr, "hit", c["seed"])
    with telemetry.measure('hit_calibrate','Хит · логистическая калибровка','ml'):
        telemetry.rows(len(va),'игр в calibration')
        cal=LogisticRegression().fit(clf.predict(matrix(va),prediction_type='RawFormulaVal').reshape(-1,1),va.hit)
    with telemetry.measure('hit_eval','Хит · метрики и baseline','ml'):
        telemetry.rows(len(te),'игр в test')
        p=cal.predict_proba(clf.predict(matrix(te),prediction_type='RawFormulaVal').reshape(-1,1))[:,1]
        metrics['hit_calibrated']=binary(te.hit,p); metrics['hit_uncalibrated']=binary(te.hit,clf.predict_proba(matrix(te))[:,1]); metrics['hit_baseline']=binary(te.hit,np.full(len(te),tr.hit.mean()))
        for name, model in comparisons.items():
            metrics[name] = binary(te.hit, model.predict_proba(matrix(te))[:, 1])
    with telemetry.measure('hit_shap','Хит · SHAP','ml'):
        telemetry.rows(min(200,len(te)),'игр для SHAP')
        _shap('hit',clf,te)
    with telemetry.measure('hit_save','Запись модели хита','storage'):
        _save_task('hit', {'classifier':clf,'calibrator':cal}, metrics, comparisons)


def train_rating():
    from catboost import CatBoostRegressor
    with telemetry.measure('rating_split','Рейтинг · подготовка выборок','ml'):
        c=config(); tr,_,te=_splits(c)
        rt=tr.dropna(subset=['rating']); re=te.dropna(subset=['rating'])
        if len(rt)<2 or len(re)<2:
            raise ValueError('Insufficient rating labels in train/test')
        telemetry.rows(len(rt)+len(re),'игр train + test')
    with telemetry.measure('rating_fit','Рейтинг · CatBoost Regressor','ml'):
        telemetry.rows(len(rt),'игр в train')
        reg=CatBoostRegressor(**_kwargs(c)).fit(matrix(rt),rt.rating)
    with telemetry.measure("rating_compare", "Рейтинг · Ridge и Random Forest", "ml"):
        telemetry.rows(len(rt), "игр в train")
        comparisons = fit_comparisons(rt, "rating", c["seed"])
    with telemetry.measure('rating_eval','Рейтинг · baseline и метрики','ml'):
        telemetry.rows(len(re),'игр в test')
        exploded=rt.assign(genre=rt.genres.fillna('').map(genres)).explode('genre'); means=exploded.groupby('genre').rating.mean(); fallback=rt.rating.mean(); baseline=re.genres.fillna('').map(lambda text: float(np.mean([means.get(g,fallback) for g in genres(text)])) if genres(text) else fallback)
        metrics={'rating_baseline':regression(re.rating,baseline),'rating_model':regression(re.rating,np.clip(reg.predict(matrix(re)),0,1))}
        for name, model in comparisons.items():
            metrics[name] = regression(re.rating, np.clip(model.predict(matrix(re)), 0, 1))
    with telemetry.measure('rating_shap','Рейтинг · SHAP','ml'):
        telemetry.rows(min(200,len(re)),'игр для SHAP')
        _shap('rating',reg,re)
    with telemetry.measure('rating_save','Запись модели рейтинга','storage'):
        _save_task('rating', {'regressor':reg}, metrics, comparisons)


@telemetry.measured('finalize','Сборка моделей и истории прогнозов','storage')
def finalize():
    c=config(); ART.mkdir(exist_ok=True,parents=True); REPORT.mkdir(exist_ok=True,parents=True)
    generation = _generation()
    bundle={'config':c, 'generation':generation}; metrics={}
    for task in ('genres','hit','rating'):
        result=joblib.load(STAGING/f'{task}.joblib')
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


def main():
    train_genres(); train_hit(); train_rating(); finalize(); evaluate()


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--task', choices=['all','genres','hit','rating','finalize','evaluate'],default='all')
    task=parser.parse_args().task
    {'all':main,'genres':train_genres,'hit':train_hit,'rating':train_rating,'finalize':finalize,'evaluate':evaluate}[task]()
