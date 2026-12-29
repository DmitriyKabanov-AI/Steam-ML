"""Small, restartable Jupyter entry points for the existing workflow."""

from __future__ import annotations

import hashlib
import os

import numpy as np
import pandas as pd
from IPython.display import Image, display

from utils.common import REPORT

from .api import snapshot
from .charts import distribution, originals, render, training_metrics
from .core import Record, split
from .source import (
    generate,
    is_demo,
    load,
    output,
    prepare,
    processed,
    put,
    read,
    settings,
    verify_history,
    work,
)

EXTRA = {
    "01_data_quality": ("missing", "source_rows"),
    "02_features_drift": ("drift", "shap_hit", "shap_rating"),
    "03_models_compare": (
        "roc_curve",
        "pr_curve",
        "confusion",
        "prediction",
        "genres_f1",
        "rating_error",
        "ranking",
        "clusters",
        "market_trend",
    ),
    "04_backtest": ("fold_hit", "fold_rating", "fold_genre"),
    "05_calibration_threshold_cost": ("calibration_curve", "threshold_cost", "business"),
    "06_forecast_business_impact": ("time_hit", "time_rating", "business"),
}


def configure(step: str) -> Record:
    c = settings()
    np.random.seed(c["seed"])
    ctx = {"step": step, "mode": "synthetic" if is_demo() else "project", "seed": c["seed"]}
    print(ctx)
    return ctx


def inputs(ctx: Record) -> Record:
    step = ctx["step"]
    if step in EXTRA:
        r = snapshot()
        print("Снимок", r["run_id"], "версия данных", r["dataset_version"])
        return r
    if step == "00":
        if is_demo():
            generate(work() / "raw", settings())
        else:
            from utils import notebook_workflow as workflow
            from utils.streaming import STREAM, guard

            print(
                "Свободное место, байт",
                guard(),
                "частей",
                len(list(STREAM.glob("members/*/chunk-*/stats.json"))),
            )
            workflow.ensure_run(os.getenv("RADAR_MODE", "full"))
            workflow.run("ingest")
            display(pd.DataFrame(read(STREAM / "manifest.json")["members"]))
    if step == "01" and not is_demo():
        from utils import notebook_workflow as workflow

        workflow.run("profile")
    if step in ("00", "01", "02"):
        return read(work() / "profile.json")
    if step in ("03", "04", "05"):
        src = processed() / ("catalog" if step == "03" else "features")
        if not src.exists():
            raise FileNotFoundError("Сначала выполните 02")
        return dict(path=str(src))
    if step == "06" and is_demo():
        return {key: training_metrics(key) for key in ("genre", "hit", "rating")}
    if not is_demo():
        from utils import notebook_workflow as workflow

        display(workflow.status())
    return {}


def project_transform(profile: Record) -> None:
    from utils import notebook_workflow as workflow
    from utils.common import config

    c = config()
    cutoff = c["review_snapshot"]
    evidence = os.environ.get("RADAR_CUTOFF_EVIDENCE", "").strip()
    if not cutoff or not evidence:
        raise ValueError(
            "Specify verified REVIEW_SNAPSHOT and RADAR_CUTOFF_EVIDENCE in the kernel environment."
        )
    last = pd.Timestamp(cutoff)
    if pd.isna(last) or last > pd.Timestamp(profile["review_dates"]["max"]).normalize():
        raise ValueError("Cutoff exceeds observed reviews")
    if not pd.Timestamp(c["train_end"]) < pd.Timestamp(c["valid_end"]) <= last - pd.DateOffset(months=12):
        raise ValueError("No mature chronological split. Check RADAR_TRAIN_END and RADAR_VALID_END.")
    workflow.set_review_policy(cutoff, c["complete_review_coverage"], c["train_end"], c["valid_end"])
    workflow.run("transform")
    put(
        REPORT / "review_policy.json",
        dict(
            cutoff=cutoff,
            evidence=evidence,
            complete_coverage=c["complete_review_coverage"],
            train_end=c["train_end"],
            valid_end=c["valid_end"],
            maturity_months=12,
        ),
    )


def project_serving() -> None:
    from datetime import date

    import requests
    from urllib3.util.retry import Retry

    base = os.getenv("RADAR_API_URL", "http://api:8000").rstrip("/")
    with requests.Session() as session:
        retry = Retry(
            total=2, backoff_factor=0.5, status_forcelist=(502, 503, 504), allowed_methods={"GET"}
        )
        session.mount(base + "/", requests.adapters.HTTPAdapter(max_retries=retry))
        for route in (
            "/health",
            "/search?q=open+world+survival+game+with+crafting&k=5",
            "/trends",
            "/developers",
        ):
            r = session.get(base + route, timeout=(5, 180))
            r.raise_for_status()
            data = r.json()
            display(pd.DataFrame(data).head(10) if isinstance(data, list) else data)
            if route == "/health" and not all(
                data.get(k) for k in ("model_ready", "prediction_history_ready", "local_encoder_ready")
            ):
                raise RuntimeError("Serving artifacts missing")
            if route.startswith("/search") and not data:
                raise ValueError("Empty search results")
        r = session.post(
            base + "/predict",
            json=dict(
                description="An open world survival game with exploration and crafting.",
                genres="Adventure, Indie",
                price=19.99,
                developers="",
                release_date=date.today().isoformat(),
            ),
            timeout=(5, 180),
        )
        r.raise_for_status()
        display(r.json())


def summarize(row: Record) -> pd.DataFrame:
    return pd.DataFrame(
        {
            name: {k: v for k, v in values.items() if isinstance(v, (float, int))}
            for name, values in row.items()
            if name != "hit_distribution" and isinstance(values, dict)
        }
    ).T.dropna(how="all")


def compute(ctx: Record, src: Record) -> Record:
    step = ctx["step"]
    specs = []
    result = {}
    if step in EXTRA:
        fields = {
            "01_data_quality": "dq",
            "02_features_drift": "drift",
            "03_models_compare": "models",
            "04_backtest": "backtest",
            "05_calibration_threshold_cost": "config",
            "06_forecast_business_impact": "forecast",
        }
        field = fields[step]
        if field == "models":
            display(summarize(src[field]))
            display(src["research"])
        elif field == "drift":
            display(pd.DataFrame(src[field]))
        elif field == "forecast":
            for rows in src[field].values():
                display(pd.DataFrame(rows))
        elif field == "backtest":
            display(pd.json_normalize(src[field]["folds"]))
            display(
                pd.DataFrame(
                    [
                        {**v, "model": name, "metric": key}
                        for name, metrics in src[field]["summary"].items()
                        for key, v in metrics.items()
                    ]
                )
            )
        else:
            display(src[field])
        if "cost" in step or "impact" in step:
            display(summarize({k: v for k, v in src["models"].items() if k.startswith("hit_")}))
            if src["config"]["costs"] is None:
                print("Стоимость не определена. Задайте RADAR_COST_FP и RADAR_COST_FN перед расчётом.")
        specs = [
            s for s in src["charts"] if s["id"] in EXTRA[step] or (field == "drift" and "segment" in s)
        ]
        result = {"run_id": src["run_id"], "models": summarize(src["models"]).stack().to_dict()}
    elif step in ("00", "01"):
        print(src["scope"])
        display(src["games_dates"])
        display(src["review_dates"])
        g = src["games"]
        display(pd.DataFrame(g["schema"]["fields"]))
        for item in [g, *src["members"]]:
            frame = pd.Series(item["null_counts"], dtype=float).to_frame("missing")
            frame["missing_pct"] = 100 * frame.missing / max(1, item["rows"])
            if "total_chars" in item:
                frame["mean_chars_non_null"] = pd.Series(item["total_chars"]) / (
                    item["rows"] - frame.missing
                ).replace(0, np.nan)
            if "max_chars" in item:
                frame["max_chars"] = pd.Series(item["max_chars"])
            print(item.get("identity", {}).get("member", "Каталог"), item["rows"])
            display(frame.sort_values("missing_pct", ascending=False))
            if "review_stats" in item:
                display(
                    {
                        k: item.get(k)
                        for k in ("identity", "review_stats", "crc_verified", "chunks", "projected_rows")
                    }
                )
        specs = originals(step)
        result = {"catalog_rows": g["rows"], "members": len(src["members"])}
    elif step == "02":
        if is_demo():
            prepare()
        else:
            project_transform(src)
        df, cat = load()
        c = settings()
        tr, va, te = split(df, c["train_end"], c["valid_end"])
        if any(x.hit.nunique() < 2 for x in (tr, va, te)):
            raise ValueError("Only one class in a chronological cohort")
        display(
            pd.DataFrame(
                [
                    dict(split=k, rows=len(x), hits=int(x.hit.sum()), rating_rows=x.rating.notna().sum())
                    for k, x in [("train", tr), ("valid", va), ("test", te)]
                ]
            )
        )
        display(tr[["n_reviews", "rating"]].describe(percentiles=[0.5, 0.9, 0.95, 0.99]))
        display(distribution(df))
        display(read(work() / "review_dedup.json"))
        print("Горизонт и условия хита", c["horizon_days"], c["hit_min_reviews"], c["hit_min_positive"])
        result = dict(history_checks=verify_history(df), labeled=len(df), catalog=len(cat))
        if not is_demo():
            from utils import notebook_workflow as workflow
            from utils.common import client

            workflow.run("load")
            ch = client()
            try:
                display(
                    ch.query_df("SELECT * FROM marts.genre_year ORDER BY year DESC, releases DESC LIMIT 20")
                )
                if ch.query("SELECT count() FROM core.games").result_rows[0][0] != len(df):
                    raise ValueError("ClickHouse row mismatch")
            finally:
                ch.close()
        specs = originals(step)
    elif step in ("03", "04", "05"):
        from .models import demo_train

        task = {"03": "genre", "04": "hit", "05": "rating"}[step]
        if is_demo():
            demo_train(task)
        else:
            from utils import notebook_workflow as workflow

            workflow.run("genres" if task == "genre" else task)
        m = training_metrics(task)
        display(summarize(m))
        if task == "genre":
            display(pd.DataFrame({k: v["per_genre_f1"] for k, v in m.items() if "per_genre_f1" in v}))
        if task == "hit":
            if "splits" in m:
                display(m["splits"])
            display(m.get("hit_distribution") or distribution(load()[0]))
        if task != "genre" and not is_demo():
            display(Image(filename=str(REPORT / f"shap_{task}.png")))
        result = dict(task=task, models_measured=len(summarize(m)))
        specs = originals(step)
        if is_demo() and task != "genre":
            from .charts import chart

            imp = m["hit_calibrated" if task == "hit" else "rating_model"]["feature_importance"]
            specs.append(
                chart(
                    "shap_" + task,
                    task,
                    "features",
                    "Важность признаков · Все игры",
                    "Признак",
                    "Средний |SHAP|, " + ("логит" if task == "hit" else "рейтинг"),
                    "horizontal",
                    {"CatBoost": [[k, v] for k, v in sorted(imp.items(), key=lambda x: -x[1])[:15]]},
                    segment="Все игры",
                )
            )
    elif step == "06":
        from .pipeline import build

        if not is_demo():
            from IPython.display import Markdown

            from utils import notebook_workflow as workflow

            workflow.run("evaluate")
            display(Markdown((REPORT / "metrics.md").read_text()))
            for name in ("hit", "rating"):
                display(Image(filename=str(REPORT / f"shap_{name}.png")))
            workflow.run("publish")
            project_serving()
            with workflow._lock():
                build()
        else:
            build()
        run = snapshot()
        display(summarize(run["models"]))
        specs = [s for s in run["charts"] if s["id"] in ("shap_hit", "shap_rating", "market_trend")]
        result = {
            "run_id": run["run_id"],
            "dataset_version": run["dataset_version"],
            "source": run["source"],
        }
    elif step == "07":
        from .charts import chart

        if is_demo():
            sizes = {
                name: sum(p.stat().st_size for p in (work() / name).rglob("*") if p.is_file())
                for name in ("raw", "processed", "analytics")
            }
        else:
            from utils import notebook_workflow as workflow
            from utils.common import client

            preview = workflow.cleanup_preview()
            display(preview)
            sizes = {name: row["bytes"] for name, row in preview.items()}
            ch = client()
            try:
                display(
                    ch.query_df(
                        "SELECT database,table,sum(bytes_on_disk) AS bytes FROM system.parts WHERE active AND database IN ('raw','core','marts') GROUP BY database,table"
                    )
                )
            finally:
                ch.close()
            project_serving()
        specs = [
            chart(
                "storage",
                "market",
                "quality",
                "Объём файлов перед очисткой",
                "Каталог",
                "МиБ",
                "horizontal",
                {"На диске": [[name, n / 1024**2] for name, n in sizes.items()]},
            )
        ]
        result = {"bytes": sum(sizes.values()), "deleted": False}
    else:
        raise ValueError(step)
    return dict(result=result, specs=specs)


def plot(ctx: Record, computed: Record) -> None:
    base = output() / "notebooks" if is_demo() else REPORT / "analytics/notebooks"
    files = []
    for spec in computed["specs"]:
        dest = base / "after" / (spec["id"] + ".png")
        render(spec, dest)
        display(Image(filename=str(dest), width=860))
        files.append(
            {
                "id": spec["id"],
                "sha256": hashlib.sha256(dest.read_bytes()).hexdigest(),
                "series": spec["series"],
            }
        )
    put(
        base / "records" / (ctx["step"] + ".json"),
        {"step": ctx["step"], "source": ctx["mode"], "charts": files},
    )
    if not files:
        print("Нет доступных рядов для заданного среза. Проверьте конфигурацию и журнал расчёта.")


def conclude(ctx: Record, computed: Record) -> None:
    info = computed["result"]
    if "models" in info:
        values = {name + "." + k: float(v) for (name, k), v in info["models"].items()}
        base = output() / "notebooks" if is_demo() else REPORT / "analytics/notebooks"
        put(base / "records" / (ctx["step"] + ".numbers.json"), values)
        print("Проверено числовых значений", len(values), "· расчёт", info["run_id"])
    else:
        display(info)
    print("Режим", ctx["mode"], "· графиков", len(computed["specs"]))
