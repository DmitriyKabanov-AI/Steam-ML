"""Build an immutable report and switch the current pointer last."""

from __future__ import annotations

import json
import time
import uuid
from datetime import datetime, timezone
from hashlib import sha256
from typing import Any

import joblib
import pandas as pd

from utils.common import ART

from .charts import distribution, specifications
from .core import Record, split
from .models import backtest, costs, demo_train, quality, score, text_models
from .source import is_demo, load, put, read, settings, store, verify_history, work


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def version(frame: pd.DataFrame, cat: pd.DataFrame) -> str:
    digest = sha256()
    for part in (frame, cat):
        digest.update(json.dumps(sorted(part.columns)).encode())
        digest.update(
            pd.util.hash_pandas_object(
                part.sort_values("app_id")[sorted(part.columns)], index=False
            ).values.tobytes()
        )
    return digest.hexdigest()


def timeline(df: pd.DataFrame, col: str, p: Any) -> tuple[list, list]:
    z = df[["app_id", "name", "release_date", col]].rename(columns={col: "actual"}).copy()
    z["forecast"] = p
    z["month"] = z.release_date.dt.strftime("%Y-%m")
    z["error"] = (z.forecast - z.actual).abs()
    top = z.nlargest(20, "error")[["app_id", "name", "month", "actual", "forecast", "error"]]
    return z.groupby("month", as_index=False)[["actual", "forecast"]].mean().to_dict(
        "records"
    ), top.to_dict("records")


def build() -> Record:
    start = time.monotonic()
    run_id = uuid.uuid4().hex
    started = now()
    events = []

    def record(stage: str) -> None:
        event = dict(
            run_id=run_id, stage=stage, at=now(), elapsed_seconds=round(time.monotonic() - start, 4)
        )
        events.append(event)
        print(json.dumps(event), flush=True)

    df, cat = load()
    c = settings()
    tr, va, te = split(df, c["train_end"], c["valid_end"])
    hashes = version(df, cat)
    checks = verify_history(df)
    record("cohorts_validated")
    if is_demo():
        bundle = {**joblib.load(work() / "hit.joblib"), **joblib.load(work() / "rating.joblib")}
        m = read(work() / "genre_metrics.json")
        research = read(work() / "research.json")
    else:
        bundle = joblib.load(ART / "bundle.joblib")
        for k in (
            "train_end",
            "valid_end",
            "horizon_days",
            "hit_min_reviews",
            "hit_min_positive",
            "review_snapshot",
            "complete_review_coverage",
        ):
            if bundle["config"][k] != c[k]:
                raise ValueError(f"Incompatible published configuration: {k}")
        m, research = text_models(cat, c["train_end"], c["valid_end"], bundle=bundle)
    series = {}
    errors = {}
    for task in ("hit", "rating"):
        result, p = score(task, bundle, tr, va, te)
        m.update(result)
        series[task], errors[task] = timeline(te.dropna(subset=[task]), task, p)
    m["hit_distribution"] = distribution(df)
    record("holdout_scored")
    data_quality = (
        dict(
            catalog=len(cat),
            labeled=len(df),
            unknown_labels=len(cat) - len(df),
            duplicates=int(df.app_id.duplicated().sum()),
            unknown_rating=int(df.rating.isna().sum()),
            history_checks=checks,
            **read(work() / "review_dedup.json"),
        )
        if (work() / "review_dedup.json").exists()
        else dict(catalog=len(cat), labeled=len(df), history_checks=checks)
    )
    data_quality.pop("buckets", None)
    bt = backtest(df, cat, c)
    record("backtest_scored")
    market = (
        df.groupby(df.release_date.dt.year.rename("year"))
        .agg(releases=("app_id", "size"), hits=("hit", "sum"), rating=("rating", "mean"))
        .reset_index()
    )
    market = market.astype(object).where(market.notna(), None)
    keys = (
        "seed",
        "train_end",
        "valid_end",
        "review_snapshot",
        "hit_min_reviews",
        "hit_min_positive",
        "horizon_days",
        "complete_review_coverage",
    )
    run = dict(
        schema_version=1,
        run_id=run_id,
        started_at=started,
        dataset_version=hashes,
        source="synthetic" if is_demo() else "project",
        config={**{k: c[k] for k in keys}, "costs": costs()},
        splits=dict(train=len(tr), calibration=len(va), test=len(te)),
        models=m,
        research=research,
        timeline=series,
        forecast=errors,
        market=market.to_dict("records"),
        drift=quality(tr, te),
        dq=data_quality,
        backtest=bt,
        events=events,
    )
    run["charts"] = specifications(run)
    record("snapshot_ready")
    run["finished_at"] = now()
    dest = store() / "runs" / f"{run_id}.json"
    if not is_demo():
        run["report_version"] = sha256((work() / "metrics.json").read_bytes()).hexdigest()
    put(dest, run)
    put(store() / "latest.json", {"run_id": run_id})
    return run


def main() -> None:
    from .source import generate, prepare

    if is_demo():
        generate(work() / "raw", settings())
        prepare()
        for task in ("genre", "hit", "rating"):
            demo_train(task)
        build()
    else:
        from utils.notebook_workflow import _lock

        with _lock():
            build()


if __name__ == "__main__":
    main()
