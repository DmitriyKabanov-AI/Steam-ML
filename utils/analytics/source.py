"""Offline fixture, strict label windows and independent point-in-time checks."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from utils.common import CORE, REPORT, ROOT, config
from utils.matrix import FEATURES, GROUPS, HISTORY, matrix

from .core import Record, split


def is_demo() -> bool:
    mode = os.getenv("RADAR_ANALYTICS_MODE", "project")
    if mode not in ("project", "synthetic"):
        raise ValueError("Unknown RADAR_ANALYTICS_MODE")
    return mode == "synthetic"


def output() -> Path:
    return Path(os.environ.get("RADAR_CHECK_DIR", ROOT / "reports"))


def work() -> Path:
    return output() / "synthetic" if is_demo() else REPORT


def processed() -> Path:
    return work() / "processed" if is_demo() else CORE


def store() -> Path:
    return work() / "analytics"


def put(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        default=lambda x: x.item() if isinstance(x, np.generic) else x.isoformat(),
    )
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(raw, encoding="utf-8")
    tmp.replace(path)


def read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def settings() -> Record:
    c = config()
    if is_demo():
        c.update(
            train_end="2021-01-01",
            valid_end="2022-01-01",
            review_snapshot="2024-01-01",
            complete_review_coverage=True,
            seed=42,
            mode="synthetic",
        )
    elif (REPORT / "review_policy.json").exists():
        policy = read(REPORT / "review_policy.json")
        c.update(
            train_end=policy["train_end"],
            valid_end=policy["valid_end"],
            review_snapshot=policy["cutoff"],
            complete_review_coverage=policy["complete_coverage"],
        )
    return c


def generate(path: Path, c: Record, size: int = 1120) -> None:
    """A fixed-seed, fictional corpus with correlated (not deterministic) outcomes."""
    rng = np.random.default_rng(c["seed"])
    path.mkdir(parents=True, exist_ok=True)
    theme = {
        "Action": "weapon battle combat squad shooter",
        "Adventure": "explore journey treasure story island",
        "RPG": "quest dragon magic hero dungeon",
        "Strategy": "army empire tactical turn diplomacy",
        "Puzzle": "logic puzzle maze tile solve",
        "Simulation": "build farm manage city tools",
    }
    names = list(theme)
    genres = []
    descriptions = []
    studios = rng.integers(0, 55, size)
    skill = rng.normal(size=55)[studios]
    dates = pd.date_range("2016-01-01", "2022-12-30", periods=size).normalize()
    prices = rng.choice([0.0, 4.99, 9.99, 14.99, 24.99, 39.99], size).astype(float)
    prices[dates.year >= 2022] += 3
    for _ in range(size):
        primary, second, noise = rng.choice(names, 3, replace=False)
        tags = [primary, second] if rng.random() < 0.31 else [primary]
        genres.append(", ".join(tags))
        words = [rng.choice(theme[g].split(), size=rng.integers(2, 7)).tolist() for g in tags + [noise]]
        descriptions.append(
            " ".join(str(w) for group in words for w in group) + " play world " + str(rng.integers(1, 21))
        )
    quality = 0.78 * skill + 0.9 * rng.normal(size=size) + 0.032 * prices
    n = np.clip(np.exp(5.5 + 0.43 * quality + rng.normal(0, 0.63, size)), 8, 1400).astype(int)
    chance = 1 / (1 + np.exp(-(0.91 + 0.48 * skill + 0.31 * quality + rng.normal(0, 0.51, size))))
    prices[rng.random(size) < 0.045] = np.nan
    catalog = pd.DataFrame(
        dict(
            app_id=np.arange(1, size + 1),
            name=[f"Synthetic {i:04d}" for i in range(size)],
            release_date=dates,
            price=prices,
            genres=genres,
            developers=["Studio " + str(i) for i in studios],
            publishers=["Label " + str(i % 12) for i in studios],
            windows=True,
            linux=rng.random(size) < 0.24,
            mac=rng.random(size) < 0.3,
            required_age=rng.choice([0, 12, 16, 18], size),
            categories=rng.choice(["Single", "Multi"], size),
            languages="English",
            description=descriptions,
        )
    )
    catalog.to_parquet(path / "catalog.parquet", index=False)
    ids = np.repeat(np.arange(size), n)
    reviews = pd.DataFrame(
        dict(
            app_id=ids + 1,
            review_id=np.arange(len(ids)),
            created=dates[ids]
            + pd.to_timedelta(rng.integers(-2, c["horizon_days"] + 2, len(ids)), unit="D"),
            positive=(rng.random(len(ids)) < chance[ids]).astype("int8"),
        )
    )
    reviews = pd.concat([reviews, reviews.iloc[:23]], ignore_index=True)
    reviews.to_parquet(path / "reviews.parquet", index=False)
    years = reviews.created.dt.year.value_counts().sort_index()
    put(
        path.parent / "profile.json",
        dict(
            scope="Synthetic Steam fixture",
            games={
                "rows": size,
                "null_counts": catalog.isna().sum().to_dict(),
                "schema": {
                    "fields": [
                        {"name": k, "type": str(v), "nullable": bool(catalog[k].isna().any())}
                        for k, v in catalog.dtypes.items()
                    ]
                },
            },
            games_dates={"min": dates.min(), "max": dates.max()},
            review_dates={"min": reviews.created.min(), "max": reviews.created.max()},
            members=[
                {
                    "identity": {
                        "member": "reviews.parquet",
                        "dataset": "synthetic",
                        "columns": list(reviews),
                    },
                    "rows": len(reviews),
                    "years": {str(k): int(v) for k, v in years.items()},
                    "null_counts": reviews.isna().sum().to_dict(),
                }
            ],
        ),
    )


def labels(cat: pd.DataFrame, reviews: pd.DataFrame, c: Record) -> tuple[pd.DataFrame, Record]:
    cutoff = pd.Timestamp(c["review_snapshot"])
    valid = cat[
        (cat.release_date <= cutoff - pd.DateOffset(months=12))
        & (cat.app_id > 0)
        & cat.description.fillna("").str.strip().ne("")
        & cat.name.notna()
        & ~cat.name.str.contains(r"\b(?:demo|playtest)\b", case=False, na=False)
    ].drop_duplicates()
    frame = reviews.merge(valid[["app_id", "release_date"]], on="app_id", validate="many_to_one")
    horizon = pd.Timedelta(days=c["horizon_days"])
    frame = frame[
        (frame.created >= frame.release_date)
        & (frame.created < frame.release_date + horizon)
        & (frame.created < cutoff + pd.Timedelta(days=1))
    ]
    if frame.review_id.isna().any() or not frame.positive.isin([0, 1]).all():
        raise ValueError("Invalid review key or vote")
    keys = ["app_id", "review_id"]
    raw = len(frame)
    unique = frame.drop_duplicates(keys + ["positive", "created"])
    if unique.duplicated(keys).any():
        raise ValueError("Conflicting review IDs")
    totals = unique.groupby("app_id").positive.agg(n_reviews="count", n_positive="sum")
    out = valid.join(totals, on="app_id").sort_values(["release_date", "app_id"]).reset_index(drop=True)
    if c["complete_review_coverage"]:
        out[["n_reviews", "n_positive"]] = out[["n_reviews", "n_positive"]].fillna(0)
    n = out.n_reviews.clip(lower=1)
    p = out.n_positive / n
    z = 1.96
    out["hit"] = (
        ((out.n_reviews >= c["hit_min_reviews"]) & (p >= c["hit_min_positive"]))
        .astype(float)
        .where(out.n_reviews.notna())
    )
    out["rating"] = (
        (p + z * z / (2 * n) - z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / (1 + z * z / n)
    ).where(out.n_reviews >= c["min_rating_reviews"])
    out["label_available"] = out.release_date + horizon
    return out, dict(
        window_rows=raw,
        unique_reviews=len(unique),
        label_window_duplicate_rows=raw - len(unique),
        conflicting_ids=0,
    )


def tokens(value: Any) -> list[str]:
    return (
        sorted(set(v.strip().lower() for v in str(value).split(",") if v.strip()))
        if pd.notna(value)
        else []
    )


def history(df: pd.DataFrame) -> pd.DataFrame:
    """Prefix aggregates, with *strictly* earlier lookup for both kinds of events."""
    x = df.drop(columns=HISTORY, errors="ignore").reset_index(drop=True).copy()
    for key in GROUPS:
        z = (
            x[["release_date", "label_available", "rating", "hit"]]
            .assign(entity=x[key].map(tokens))
            .explode("entity")
            .dropna(subset=["entity"])
        )
        parts = []
        for _, g in z.groupby("entity"):
            g = g.sort_values("release_date")
            d = g.release_date.to_numpy(dtype="datetime64[D]")
            n = d.searchsorted(d, side="left")
            events = g.sort_values("label_available")
            k = events.label_available.to_numpy(dtype="datetime64[D]").searchsorted(d, side="left")
            values = {
                "past": n,
                "recent": n - d.searchsorted(d - np.timedelta64(365, "D")),
                "days_since": np.where(n, (d - d[n - 1]).astype(int), np.nan),
            }
            for target, out in [("rating", "mean_rating"), ("hit", "hit_rate")]:
                v = events[target].astype(float).to_numpy()
                sums = np.r_[0, np.nancumsum(v)][k]
                counts = np.r_[0, np.isfinite(v).cumsum()][k]
                values[out] = np.divide(sums, counts, out=np.full(len(g), np.nan), where=counts > 0)
            parts.append(pd.DataFrame(values, index=g.index))
        keys = ["past", "recent", "days_since", "mean_rating", "hit_rate"]
        data = pd.concat(parts).groupby(level=0).mean() if parts else pd.DataFrame(columns=keys)
        x = x.join(data.add_prefix(key + "_"))
    return x


def prepare() -> None:
    if not is_demo():
        raise ValueError("Synthetic data are isolated")
    raw = work() / "raw"
    target = processed()
    target.mkdir(parents=True, exist_ok=True)
    c = settings()
    catalog = pd.read_parquet(raw / "catalog.parquet")
    z, stats = labels(catalog, pd.read_parquet(raw / "reviews.parquet"), c)
    put(work() / "review_dedup.json", stats)
    cohort = history(z)
    for name, data in [
        ("catalog", catalog),
        ("history_games", z),
        ("features", cohort.dropna(subset=["hit"])),
    ]:
        data.to_parquet(target / name, index=False)


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    df, cat = [pd.read_parquet(processed() / name) for name in ("features", "catalog")]
    for x in (df, cat):
        x["release_date"] = pd.to_datetime(x.release_date)
        if x.app_id.duplicated().any() or x.app_id.isna().any() or x.release_date.isna().any():
            raise ValueError("Catalog ID or date invalid")
    df["label_available"] = pd.to_datetime(df.label_available)
    c = settings()
    if not (df.label_available == df.release_date + pd.Timedelta(days=c["horizon_days"])).all():
        raise ValueError("Unexpected label horizon")
    if not df.hit.isin([0, 1]).all() or not df.rating.dropna().between(-1e-10, 1).all():
        raise ValueError("Invalid target")
    if not c.get("review_snapshot"):
        raise ValueError("Missing verified review cutoff. Check review_policy.json or REVIEW_SNAPSHOT.")
    if (
        not df.app_id.isin(cat.app_id).all()
        or not (df.release_date == df.app_id.map(cat.set_index("app_id").release_date)).all()
    ):
        raise ValueError("Feature/catalog mismatch")
    if cat.release_date.max() > pd.Timestamp(c["review_snapshot"]) - pd.DateOffset(months=12):
        raise ValueError("Immature releases")
    if list(matrix(df.head()).columns) != FEATURES:
        raise ValueError("Feature contract")
    split(df, c["train_end"], c["valid_end"])
    return df, cat


def verify_history(df: pd.DataFrame) -> int:
    hist = pd.read_parquet(
        processed() / "history_games",
        columns=[
            "app_id",
            "release_date",
            "label_available",
            "developers",
            "publishers",
            "genres",
            "rating",
            "hit",
        ],
    )
    for k in ("release_date", "label_available"):
        hist[k] = pd.to_datetime(hist[k])
    sample = df.sample(n=min(24, len(df)), random_state=settings()["seed"])
    checks = 0
    for key in GROUPS:
        sets = hist[key].map(tokens)
        for row in sample.itertuples(index=False):
            d = row.release_date
            vals = []
            for e in tokens(getattr(row, key)):
                prior = hist[(hist.release_date < d) & sets.map(lambda a: e in a)]
                mature = prior[prior.label_available < d]
                vals.append(
                    [
                        len(prior),
                        mature.rating.mean(),
                        mature.hit.mean(),
                        (d - prior.release_date.max()).days if len(prior) else np.nan,
                        (prior.release_date >= d - pd.Timedelta(days=365)).sum(),
                    ]
                )
            for i, suffix in enumerate(("past", "mean_rating", "hit_rate", "days_since", "recent")):
                expected = pd.Series([v[i] for v in vals], dtype=float).mean()
                value = getattr(row, key + "_" + suffix)
                if not np.isclose(
                    float(value) if pd.notna(value) else np.nan, expected, equal_nan=True, atol=1e-8, rtol=0
                ):
                    raise ValueError(f"History mismatch {key}_{suffix}: {row.app_id}")
                checks += 1
    return checks
