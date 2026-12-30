"""Steam Launch Radar — analytics. Consolidated from: source, models, charts, notebook, pipeline(4)."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
from scripts.common import CORE, REPORT, config, ART, ROOT
from scripts.analytics_metrics import FEATURES, GROUPS, HISTORY, Record, matrix, split, CATEGORICAL, aggregate, binary, multilabel, policy, psi, ranking, regression
import joblib
from sklearn import metrics as sk
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.mixture import GaussianMixture
from threadpoolctl import threadpool_limits
from scripts.train import fit_comparisons, fit_genre_model
from scripts.telemetry import ml_threads
from scripts.data_store import catalog_vectors
from sklearn.preprocessing import MultiLabelBinarizer, normalize
import hashlib
from IPython.display import Image, display
import time
import uuid
from functools import lru_cache
from datetime import datetime, timezone
from hashlib import sha256

# --- source ---

def is_demo() -> bool:
    mode = os.getenv("RADAR_ANALYTICS_MODE", "project")
    if mode not in ("project", "synthetic"):
        raise ValueError("Unknown RADAR_ANALYTICS_MODE")
    return mode == "synthetic"


def output() -> Path:
    return Path(os.environ.get("RADAR_CHECK_DIR", str(REPORT)))


def work() -> Path:
    return output() / "synthetic" if is_demo() else REPORT


def _historical_notebook() -> bool:
    return os.getenv("RADAR_NOTEBOOK_HISTORICAL", "0") == "1"


def processed() -> Path:
    if is_demo():
        return work() / "processed"
    if _historical_notebook():
        return CORE
    policy = REPORT / "steam_update.json"
    if policy.is_file():
        from datetime import date
        cutoff = date.fromisoformat(read(policy)["asof"]).isoformat()
        candidate = ROOT / "data/steam_update" / cutoff / "processed"
        if not candidate.is_dir():
            raise FileNotFoundError("Published candidate research data were cleaned; restore the matching processed dataset")
        return candidate
    return CORE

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


@lru_cache(maxsize=1)
def _published_settings(path: Path, mtime: int):
    return joblib.load(path)["config"]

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
    elif _historical_notebook():
        from scripts import notebook_workflow as workflow
        if workflow.STATE.is_file():
            state = workflow.status()
            c["mode"] = state["mode"]
            if state.get("snapshot"):
                c.update(review_snapshot=state["snapshot"],
                         complete_review_coverage=state["coverage"])
                for key in ("train_end", "valid_end"):
                    if state.get(key):
                        c[key] = state[key]
    elif (REPORT / "steam_update.json").exists():
        candidate = read(REPORT / "steam_update.json")
        c.update(train_end=candidate["train_end"], valid_end=candidate["valid_end"],
                 review_snapshot=candidate["asof"], complete_review_coverage=False, horizon_days=90, mode="full")
        if (ART / "bundle.joblib").is_file():
            published = _published_settings(ART / "bundle.joblib", (ART / "bundle.joblib").stat().st_mtime_ns)
            if published.get("review_snapshot") == candidate["asof"]:
                c = published.copy()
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
    if frame.review_id.isna().any() or frame.review_id.astype(str).str.strip().eq("").any() or not frame.positive.isin([0, 1]).all():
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

# --- models ---

def costs() -> tuple[float, float] | None:
    defaults = ("1", "4") if is_demo() else (None, None)
    a, b = (os.getenv(k) or v for k, v in zip(("RADAR_COST_FP", "RADAR_COST_FN"), defaults))
    if a is None and b is None:
        return None
    if a is None or b is None:
        raise ValueError("Specify both FP and FN costs")
    pair = (float(a), float(b))
    if min(pair) < 0 or not np.isfinite(pair).all() or sum(pair) == 0:
        raise ValueError("Invalid error costs")
    return pair


def train(tr: pd.DataFrame, va: pd.DataFrame, task: str) -> Record:
    from catboost import CatBoostClassifier, CatBoostRegressor
    c = settings()
    kw = dict(
        iterations=45 if is_demo() else 400,
        depth=6,
        random_seed=c["seed"],
        verbose=False,
        thread_count=ml_threads(),
        cat_features=CATEGORICAL,
        allow_writing_files=False,
    )
    if task == "hit":
        if tr.hit.nunique() < 2 or va.hit.nunique() < 2:
            raise ValueError("Both hit classes required in training and validation")
        clf = CatBoostClassifier(**kw).fit(matrix(tr), tr.hit.astype(int))
        raw = clf.predict(matrix(va), prediction_type="RawFormulaVal").reshape(-1, 1)
        return {"classifier": clf, "calibrator": LogisticRegression().fit(raw, va.hit),
                "hit_candidates": fit_comparisons(tr, task, c["seed"])}
    rt = tr.dropna(subset=["rating"])
    return {"regressor": CatBoostRegressor(**kw).fit(matrix(rt), rt.rating),
            "rating_candidates": fit_comparisons(rt, task, c["seed"])}


def importance(model: Any, df: pd.DataFrame) -> Record:
    from catboost import Pool
    sample = df.sample(n=min(1000, len(df)), random_state=settings()["seed"]).sort_values("app_id")
    values = np.abs(
        model.get_feature_importance(
            Pool(matrix(sample), cat_features=CATEGORICAL),
            type="ShapValues",
            thread_count=ml_threads(),
        )[:, :-1]
    )

    def mean(a: np.ndarray) -> Record:
        return dict(zip(FEATURES, a.mean(axis=0).tolist()))

    groups = sample.genres.fillna("").str.split(",").str[0].str.strip()
    segment = {
        label: dict(n=int((groups == label).sum()), values=mean(values[(groups == label).to_numpy()]))
        for label, n in groups.value_counts().head(8).items()
        if label and n >= 5
    }
    return dict(feature_importance=mean(values), segments=segment, shap_n=len(sample))


def tags(text: Any) -> list:
    return [s.strip() for s in str(text).split(",") if s.strip()] if pd.notna(text) else []


def rating_baseline(tr: pd.DataFrame, te: pd.DataFrame) -> np.ndarray:
    rt = tr.dropna(subset=["rating"])
    avg = rt.rating.mean()
    means = rt.assign(genre=rt.genres.map(tags)).explode("genre").groupby("genre").rating.mean()
    return np.array([np.mean([means.get(g, avg) for g in tags(s)] or [avg]) for s in te.genres])


def score(
    task: str, items: Record, tr: pd.DataFrame, va: pd.DataFrame, te: pd.DataFrame, detail: bool = True
) -> tuple[Record, np.ndarray]:
    out: Record = {}
    candidates = items.get(task + "_candidates") or fit_comparisons(tr, task, settings()["seed"])
    if task == "hit":
        clf, cal = items["classifier"], items["calibrator"]

        def predict(frame: pd.DataFrame) -> Record:
            x = matrix(frame)
            raw = clf.predict(x, prediction_type="RawFormulaVal").reshape(-1, 1)
            return {
                "hit_baseline": np.full(len(x), tr.hit.mean()),
                "hit_uncalibrated": clf.predict_proba(x)[:, 1],
                "hit_calibrated": cal.predict_proba(raw)[:, 1],
                **{name: model.predict_proba(x)[:, 1] for name, model in candidates.items()},
            }

        val, pred = predict(va), predict(te)
        pair = costs()
        for key, p in pred.items():
            choice = policy(va.hit, val[key], pair)
            m = binary(te.hit, p, choice["threshold"])
            m.update(choice)
            if pair:
                fp, fn = pair
                m["cost"] = m["confusion_matrix"][0][1] * fp + m["confusion_matrix"][1][0] * fn
                m["savings"] = out.get("hit_baseline", m)["cost"] - m["cost"]
            out[key] = m
        if detail:
            imp = importance(clf, te)
            for k in ("hit_calibrated", "hit_uncalibrated"):
                out[k].update(imp)
        return out, pred["hit_calibrated"]
    rt = te.dropna(subset=["rating"])
    p = np.clip(items["regressor"].predict(matrix(rt)), 0, 1)
    out = {
        "rating_baseline": regression(rt.rating, rating_baseline(tr, rt)),
        "rating_model": regression(rt.rating, p),
    }
    for name, model in candidates.items():
        out[name] = regression(rt.rating, np.clip(model.predict(matrix(rt)), 0, 1))
    if detail:
        out["rating_model"].update(importance(items["regressor"], rt))
        out["rating_model"]["residual_histogram"] = histogram(p - rt.rating.to_numpy(), 25)
    return out, p


def text_models(
    cat: pd.DataFrame, a: Any, b: Any, stop: Any = None, bundle: Record | None = None, detail: bool = True
) -> tuple[Record, Record]:
    tr = cat[cat.release_date < pd.Timestamp(a)]
    te = cat[cat.release_date >= pd.Timestamp(b)]
    if stop is not None:
        te = te[te.release_date < pd.Timestamp(stop)]
    if tr.empty or te.empty:
        raise ValueError("No genre data")
    mlb = MultiLabelBinarizer()
    y = mlb.fit_transform(tr.genres.map(tags))
    known = set(mlb.classes_)
    true = mlb.transform([[g for g in tags(t) if g in known] for t in te.genres])
    seed = settings()["seed"]
    staged = (bundle or {}).get("genres_candidates", {})
    tf = staged.get("tfidf") or TfidfVectorizer(max_features=30000, ngram_range=(1, 2), min_df=2)
    tx = tf.transform(tr.description.fillna("")) if staged else tf.fit_transform(tr.description.fillna(""))
    ex = tf.transform(te.description.fillna(""))
    base = staged.get("genre_tfidf") or fit_genre_model(tx, y, seed)
    svm = staged.get("genre_svm") or fit_genre_model(tx, y, seed, svm=True)
    result = {"genre_tfidf": multilabel(true, base.predict(ex), mlb.classes_),
              "genre_svm": multilabel(true, svm.predict(ex), mlb.classes_)}
    fitted = {"tfidf": tf, "genre_tfidf": base, "genre_svm": svm, "genre_labels": mlb}
    if is_demo():
        svd = TruncatedSVD(n_components=min(20, tx.shape[1] - 1), random_state=settings()["seed"])
        train_dense = normalize(svd.fit_transform(tx))
        test_dense = normalize(svd.transform(ex))
        dense = fit_genre_model(train_dense, y, seed)
        fitted.update(svd=svd, genre_lsa=dense)
        name = "genre_lsa"
    elif bundle is not None:
        if not np.array_equal(mlb.classes_, bundle["genre_labels"].classes_):
            raise ValueError("Incompatible genre labels")
        dense = bundle["genre_model"]
        subset = pd.concat([tr.iloc[:10000], te], ignore_index=True)
        vectors = catalog_vectors(subset, ART / "encoder", _training_dir() / "vectors.npz")
        train_dense, test_dense = vectors[:-len(te)], vectors[-len(te):]
        name = "genre_embeddings"
    else:
        return result, {}
    result[name] = multilabel(true, dense.predict(test_dense), mlb.classes_)
    if not detail:
        return result, {}
    if is_demo():
        joblib.dump(fitted, work() / "genre.joblib")
    # Both methods see the same candidate set. Never infer real relevance from genre tags.
    cap = min(len(train_dense), 10000)
    ids = tr.app_id.iloc[:cap].astype(int).to_numpy()
    labels = tr.genres.iloc[:cap].map(lambda v: set(tags(v))).tolist()
    k = min(10, cap)
    queries = []
    truth = []
    if is_demo():
        for i, s in enumerate(te.genres.iloc[:200]):
            relevant = {int(j) for j, t in zip(ids, labels) if set(tags(s)) & t}
            if relevant:
                queries.append(i)
                truth.append(relevant)
    else:
        qrels = os.getenv("RADAR_QRELS")
        if qrels:
            mapping = {int(value): idx for idx, value in enumerate(te.app_id)}
            candidates = set(ids.tolist())
            for q in read_qrels(qrels):
                rel = set(map(int, q["relevant_app_ids"]))
                if int(q["query_app_id"]) not in mapping or not rel or not rel.issubset(candidates):
                    raise ValueError("Qrels outside test query or train candidate set")
                queries.append(mapping[int(q["query_app_id"])])
                truth.append(rel)
    research: Record = {
        "query_count": len(queries),
        "candidates": cap,
        "k": k,
        "relevance": "synthetic genre overlap" if is_demo() else "provided qrels" if queries else "missing",
    }
    research["genre_support"] = dict(zip(mlb.classes_, true.sum(axis=0).tolist()))
    research["genre_test"] = len(te)
    # A query sample can measure coverage without relevance labels. Never use
    # its results as a proxy for relevance on actual Steam data.
    probes = queries or np.linspace(0, len(te) - 1, min(128, len(te)), dtype=int).tolist()
    research["probe_count"] = len(probes)
    sparse = (ex[probes] @ tx[:cap].T).toarray()
    with threadpool_limits(limits=1, user_api="blas"):
        semantic = test_dense[probes] @ train_dense[:cap].T
        methods = {
            "retrieval_tfidf": sparse,
            "retrieval_lsa" if is_demo() else "retrieval_embeddings": semantic,
            "retrieval_hybrid": 0.5 * sparse + 0.5 * semantic,
        }
        if not is_demo() and min(tx.shape[1], cap) > 2:
            lsa = TruncatedSVD(n_components=min(64, tx.shape[1] - 1, cap - 1), random_state=seed)
            corpus = normalize(lsa.fit_transform(tx[:cap]))
            methods["retrieval_lsa"] = normalize(lsa.transform(ex[probes])) @ corpus.T
    research["retrieved_unique"] = {}
    for label, scores in methods.items():
        order = np.argsort(-scores, axis=1, kind="stable")[:, :k]
        research["retrieved_unique"][label] = int(np.unique(order).size)
        if queries:
            result[label] = ranking(ids[order].tolist(), truth, k)
    if len(test_dense) >= 5 and cap >= 4:
        sample = test_dense[:2000]
        research["cluster_profiles"] = {}
        # Cluster numbers are local to each algorithm, not matched across methods.
        with threadpool_limits(limits=ml_threads(), user_api="openmp"), threadpool_limits(limits=1, user_api="blas"):
            for name, estimator in [
                ("clustering_kmeans", KMeans(n_clusters=4, n_init=10, random_state=seed)),
                ("clustering_gmm", GaussianMixture(n_components=4, covariance_type="diag",
                                                   n_init=2, reg_covar=1e-5, random_state=seed)),
            ]:
                clusters = estimator.fit(train_dense[:cap]).predict(sample)
                if not 1 < len(np.unique(clusters)) < len(sample):
                    continue
                result[name] = dict(
                    silhouette=sk.silhouette_score(sample, clusters),
                    davies_bouldin=sk.davies_bouldin_score(sample, clusters),
                    calinski_harabasz=sk.calinski_harabasz_score(sample, clusters),
                )
                sizes = np.bincount(clusters, minlength=4).tolist()
                if name == "clustering_kmeans":
                    research["segments"] = sizes
                profiles = []
                for number, size in enumerate(sizes):
                    members = te.iloc[np.flatnonzero(clusters == number)]
                    genres = members.genres.map(tags).explode().value_counts().head(3).index.tolist()
                    profiles.append(dict(segment=number + 1, games=size, genres=genres,
                                         examples=members.name.dropna().head(3).tolist()))
                research["cluster_profiles"][name] = profiles
    research["unknown_genre_assignments"] = sum(len(set(tags(g)) - known) for g in te.genres)
    return result, research


def read_qrels(path: str) -> list:
    from pathlib import Path

    values = read(Path(path))
    if not isinstance(values, list) or not 1 <= len(values) <= 500:
        raise ValueError("Expected 1..500 labelled queries")
    return values


def demo_train(task: str) -> None:
    if not is_demo():
        raise ValueError("Demo only")
    df, cat = load()
    c = settings()
    tr, va, te = split(df, c["train_end"], c["valid_end"])
    if task == "genre":
        m, r = text_models(cat, c["train_end"], c["valid_end"])
        put(work() / "research.json", r)
    else:
        bundle = train(tr, va, task)
        joblib.dump(bundle, work() / f"{task}.joblib")
        m, _ = score(task, bundle, tr, va, te)
    put(work() / f"{task}_metrics.json", m)


def backtest(df: pd.DataFrame, cat: pd.DataFrame, c: Record) -> Record:
    """Expanding training windows with mature validation and non-overlapping test periods."""
    folds: list[Record] = []
    models: Record = {}
    # Three completed 12-month forecasts ending at or before the final test start.
    for offset in (3, 2, 1):
        stop = pd.Timestamp(c["valid_end"]) - pd.DateOffset(years=offset - 1)
        b = stop - pd.DateOffset(years=1)
        a = b - pd.DateOffset(years=1)
        info = dict(train_end=str(a.date()), test_start=str(b.date()), test_end_exclusive=str(stop.date()))
        try:
            tr, va, te = split(df, a, b, stop)
            # Outcomes used for scoring a historical fold must be known before final test.
            te = te[te.label_available < pd.Timestamp(c["valid_end"])]
            if (
                te.empty
                or te.rating.notna().sum() < 2
                or tr.rating.notna().sum() < 2
                or min(tr.hit.nunique(), va.hit.nunique()) < 2
            ):
                raise ValueError("Insufficient mature examples or classes")
        except ValueError as exc:
            folds.append(dict(**info, error=str(exc)))
            continue
        row = {}
        for task in ("hit", "rating"):
            scores, _ = score(task, train(tr, va, task), tr, va, te, False)
            row.update(scores)
        text, _ = text_models(cat, a, b, stop, detail=False)
        row.update(text)
        scalars = {
            k: {field: val for field, val in data.items() if isinstance(val, (float, int, np.number))}
            for k, data in row.items()
        }
        for name, values in scalars.items():
            models.setdefault(name, []).append(values)
        folds.append(
            dict(
                **info,
                train=len(tr),
                validation=len(va),
                test=len(te),
                metrics=scalars,
                train_label_max=str(tr.label_available.max().date()),
                validation_label_max=str(va.label_available.max().date()),
            )
        )
    return {"folds": folds, "summary": {key: aggregate(rows) for key, rows in models.items()}}


def quality(tr: pd.DataFrame, te: pd.DataFrame) -> list[Record]:
    x, y = matrix(tr), matrix(te)

    def missing(s: pd.Series) -> float:
        return float((s.isna() | s.eq("")).mean())

    return sorted(
        [
            dict(feature=k, psi=psi(x[k], y[k]), train_missing=missing(x[k]), test_missing=missing(y[k]))
            for k in FEATURES
        ],
        key=lambda r: -r["psi"],
    )

# --- charts ---

def chart(
    key: str, task: str, view: str, title: str, x: str, y: str, kind: str, series: Record, **extra: Any
) -> Record:
    return dict(
        id=key,
        task=task,
        view=view,
        title=title,
        x=x,
        y=y,
        kind=kind,
        series=[dict(name=k, points=v) for k, v in series.items() if v],
        **extra,
    )


def histogram(data: Any, bins: int) -> list:
    counts, edges = np.histogram(data, bins=bins)
    return [[float(x), int(n)] for x, n in zip((edges[1:] + edges[:-1]) / 2, counts)]


def training_metrics(task: str) -> Record:
    path = (
        work() / f"{task}_metrics.json"
        if is_demo()
        else ART / "training" / f"{'genres' if task=='genre' else task}_metrics.json"
    )
    return read(path)


def originals(step: str, models: Record | None = None) -> list[Record]:
    if step in ("00", "01"):
        p = read(work() / "profile.json")
        if step == "00":
            return [
                chart(
                    "source_rows",
                    "market",
                    "quality",
                    "Строки по источникам",
                    "Источник",
                    "Строк",
                    "bar",
                    {
                        "Объём": [["Каталог", p["games"]["rows"]]]
                        + [[v["identity"]["member"], v["rows"]] for v in p["members"]]
                    },
                )
            ]
        return [
            chart(
                "years_" + str(i),
                "market",
                "quality",
                "Parsed creation year: " + m["identity"]["member"],
                "Год",
                "Отзывов",
                "bar",
                {"Отзывы": [[k, v] for k, v in sorted(m["years"].items())]},
            )
            for i, m in enumerate(p["members"])
            if m.get("years")
        ]
    if step == "02":
        df, _ = load()
        c = settings()
        tr, _, _ = split(df, c["train_end"], c["valid_end"])
        return [
            chart(
                "review_hist",
                "hit",
                "quality",
                "Train log10(review count + 1)",
                "log10(отзывы + 1)",
                "Игр",
                "hist",
                {"Train": histogram(np.log10(1 + tr.n_reviews), 35)},
            ),
            chart(
                "wilson_hist",
                "rating",
                "quality",
                "Train Wilson rating",
                "Рейтинг Вилсона",
                "Игр",
                "hist",
                {"Train": histogram(tr.rating.dropna(), 25)},
            ),
        ]
    if step == "03":
        m = models or training_metrics("genre")
        return [
            chart(
                "genres_f1",
                "genre",
                "models",
                "Test F1 by genre",
                "Жанр",
                "F1",
                "horizontal",
                {
                    k: [[g, v] for g, v in sorted(x["per_genre_f1"].items())]
                    for k, x in m.items()
                    if "per_genre_f1" in x
                },
            )
        ]
    if step == "04":
        if models is not None:
            dist = models["hit_distribution"]
        elif not is_demo():
            dist = training_metrics("hit")["hit_distribution"]
        else:
            dist = distribution(load()[0])
        return [
            chart(
                "hit_prevalence",
                "hit",
                "quality",
                "Training hit prevalence by minimum reviews",
                "Минимум отзывов",
                "Доля хитов",
                "bar",
                {"Train": [[k, v] for k, v in dist["threshold_sensitivity"].items()]},
            )
        ]
    if step == "05":
        m = models or training_metrics("rating")
        return [
            chart(
                "rating_error",
                "rating",
                "models",
                "Test error (lower is better)",
                "Модель",
                "Ошибка рейтинга",
                "bar",
                {
                    key.upper(): [[k, v[key]] for k, v in m.items() if k.startswith("rating_") and key in v]
                    for key in ("mae", "rmse")
                },
            )
        ]
    return []


def distribution(df: pd.DataFrame) -> Record:
    c = settings()
    tr, _, _ = split(df, c["train_end"], c["valid_end"])
    return dict(
        train_prevalence=float(tr.hit.mean()),
        threshold_sensitivity={
            str(k): float(
                (
                    (tr.n_reviews >= k)
                    & (tr.n_positive / tr.n_reviews.clip(lower=1) >= c["hit_min_positive"])
                ).mean()
            )
            for k in sorted({100, c["hit_min_reviews"], 500, 1000})
        },
    )


def specifications(run: Record) -> list[Record]:
    m = run["models"]
    result = []
    for step in ("00", "01", "02", "03", "04", "05"):
        result.extend(originals(step, m))

    def add(*args: Any, **kw: Any) -> None:
        item = chart(*args, **kw)
        if item["series"]:
            result.append(item)

    hit = m["hit_calibrated"]
    for key, title, x, y in [
        ("roc_curve", "ROC-кривая", "Доля ложных срабатываний", "Полнота"),
        ("pr_curve", "Precision и Recall", "Полнота", "Точность"),
        ("calibration_curve", "Калибровка вероятностей", "Прогноз", "Доля хитов"),
    ]:
        lines = {k: v[key] for k, v in m.items() if k.startswith("hit_") and key in v}
        if key != "pr_curve" and lines:
            lines["Случайная модель" if key == "roc_curve" else "Идеал"] = [[0, 0], [1, 1]]
        add(key, "hit", "models", title, x, y, "line", lines)
    add(
        "confusion",
        "hit",
        "models",
        "Матрица ошибок · CatBoost после калибровки",
        "Прогноз",
        "Факт",
        "heatmap",
        {"Игр": [[j, i, n] for i, row in enumerate(hit["confusion_matrix"]) for j, n in enumerate(row)]},
    )
    if "cost_curve" in hit:
        add(
            "threshold_cost",
            "hit",
            "cost",
            "Стоимость ошибок на валидации",
            "Порог вероятности",
            "Условные единицы",
            "line",
            {"CatBoost · calibrated": hit["cost_curve"]},
            optimum=[hit["threshold"], hit["validation_cost"]],
        )
        add(
            "business",
            "hit",
            "cost",
            "Стоимость ошибок на test",
            "Модель",
            "Условные единицы",
            "bar",
            {"Затраты": [[k, v["cost"]] for k, v in m.items() if "cost" in v]},
        )
    add(
        "prediction",
        "rating",
        "models",
        "Факт и прогноз рейтинга",
        "Факт",
        "Прогноз",
        "scatter",
        {"CatBoost": m["rating_model"]["actual_vs_predicted"]},
    )
    add("rating_residuals", "rating", "models", "Ошибки рейтинга на тесте · CatBoost",
        "Прогноз минус факт", "Игр", "hist",
        {"CatBoost": m["rating_model"].get("residual_histogram", [])})
    for task, key, field in [
        ("hit", "hit_calibrated", "pr_auc"),
        ("rating", "rating_model", "mae"),
        ("genre", "genre_tfidf", "micro_f1"),
    ]:
        by_name = {
            name: [
                [f["test_start"][:4], f["metrics"][name][field]]
                for f in run["backtest"]["folds"]
                if f.get("metrics", {}).get(name, {}).get(field) is not None
            ]
            for name in run["backtest"]["summary"]
            if name.startswith(task + "_")
        }
        add(
            "fold_" + task,
            task,
            "folds",
            "Проверка по годам · " + field,
            "Год выпуска",
            field,
            "time",
            by_name,
        )
        if task == "genre":
            continue
        model = m[key]
        for group, values in [("Все игры", model["feature_importance"])] + [
            (g, r["values"]) for g, r in model["segments"].items()
        ]:
            ordered = sorted(values.items(), key=lambda pair: -pair[1])[:15]
            suffix = "" if group == "Все игры" else "_" + str(len(result))
            add(
                "shap_" + task + suffix,
                task,
                "features",
                "Важность признаков · " + group,
                "Признак",
                "Средний |SHAP|, " + ("логит" if task == "hit" else "рейтинг"),
                "horizontal",
                {"CatBoost": [[k, v] for k, v in ordered]},
                segment=group,
            )
        add(
            "time_" + task,
            task,
            "forecast",
            "Прогноз и факт по месяцам выпуска",
            "Месяц",
            "Доля хитов" if task == "hit" else "Рейтинг Вилсона",
            "time",
            {
                label: [[row["month"], row[col]] for row in run["timeline"][task]]
                for label, col in [("Прогноз", "forecast"), ("Факт", "actual")]
            },
        )
    add(
        "drift",
        "shared",
        "features",
        "Сдвиг распределений · PSI",
        "Признак",
        "PSI",
        "horizontal",
        {"PSI": [[r["feature"], r["psi"]] for r in run["drift"]]},
    )
    add(
        "missing",
        "shared",
        "quality",
        "Доля пропусков в признаках",
        "Признак",
        "Пропуски, %",
        "horizontal",
        {
            part: [[r["feature"], 100 * r[part + "_missing"]] for r in run["drift"]]
            for part in ("train", "test")
        },
    )
    research = run["research"]
    add("retrieval_coverage", "retrieval", "models", "Охват каталога в первых позициях",
        "Метод", "Уникальных игр", "horizontal",
        {"Игр": [[name, n] for name, n in research.get("retrieved_unique", {}).items()]})
    add("genre_support", "genre", "quality", "Сколько игр каждого жанра в тесте",
        "Жанр", "Игр", "horizontal",
        {"Игр": [[g, count] for g, count in sorted(research.get("genre_support", {}).items(),
                                                   key=lambda pair: -pair[1]) if count]})
    add(
        "ranking",
        "retrieval",
        "models",
        "Качество поиска при K = " + str(run["research"]["k"]),
        "Метрика",
        "Доля",
        "bar",
        {
            name: [[k, v] for k, v in row.items()]
            for name, row in m.items()
            if name.startswith("retrieval_")
        },
    )
    add(
        "clusters",
        "clustering",
        "models",
        "Размеры сегментов на test",
        "Сегмент",
        "Игр",
        "bar",
        {"K-Means": [[str(i + 1), v] for i, v in enumerate(run["research"].get("segments", []))]},
    )
    for name, profiles in research.get("cluster_profiles", {}).items():
        if name != "clustering_kmeans":
            add("clusters_" + name, "clustering", "models", "Размеры сегментов · Gaussian Mixture",
                "Сегмент", "Игр", "bar",
                {name: [[str(row["segment"]), row["games"]] for row in profiles]})
    add("market_share", "market", "models", "Доля хитов среди релизов",
        "Год выпуска", "Доля хитов, %", "time",
        {"Хиты": [[str(row["year"]), 100 * row["hits"] / row["releases"]]
                  for row in run["market"] if row["releases"]]})
    add(
        "market_trend",
        "market",
        "models",
        "Релизы и хиты в выборке",
        "Год выпуска",
        "Игр",
        "time",
        {
            label: [[str(v["year"]), v[col]] for v in run["market"]]
            for label, col in [("Релизы", "releases"), ("Хиты", "hits")]
        },
    )
    return result


def render(spec: Record, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import textwrap

    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.ticker import MaxNLocator

    theme = read(ROOT / "frontend/src/pages/ml/analysis/theme.json")["light"]
    palette = [theme["series-" + str(n)] for n in range(1, 5)]
    kind = spec["kind"]
    series = spec["series"]
    first = series[0]["points"]
    n = len(first)
    horizontal = kind == "horizontal"
    fig, ax = plt.subplots(
        figsize=(10, max(4.6, 0.33 * n + 1.9) if horizontal else 5.2), layout="constrained"
    )
    fig.set_facecolor(theme["surface"])
    ax.set_facecolor(theme["surface"])
    ax.set_axisbelow(True)
    ax.grid(axis="x" if horizontal else "y", color=theme["line"], lw=0.7)
    ax.spines[["right", "top", "left", "bottom"]].set_visible(False)
    ax.tick_params(colors=theme["muted"], length=0, pad=6)
    if kind == "heatmap":
        a = np.zeros((2, 2))
        for x, y, value in first:
            a[y, x] = value
        ax.imshow(
            a, cmap=LinearSegmentedColormap.from_list("radar", [theme["surface-2"], palette[0]]), vmin=0
        )
        ax.set_xticks([0, 1], ["Не хит", "Хит"])
        ax.set_yticks([0, 1], ["Не хит", "Хит"])
        ax.grid(False)
        for x, y, value in first:
            ax.text(x, y, str(value), ha="center", va="center", fontsize=15, color=theme["ink"])
    else:
        for i, s in enumerate(series):
            x, y = zip(*s["points"])
            opts: dict[str, Any] = dict(color=palette[i % 4], label=s["name"])
            if kind in ("bar", "horizontal", "hist"):
                width = 0.8 / len(series)
                pos = np.arange(len(x)) + width * (i - (len(series) - 1) / 2)
                labels = [textwrap.fill(str(v).replace("_", " "), 22) for v in x]
                if horizontal:
                    ax.barh(pos, y, height=width, **opts)
                    ax.set_yticks(range(len(x)), labels, fontsize=9)
                elif kind == "hist":
                    ax.bar(x, y, width=(x[1] - x[0]) * 0.94, **opts)
                else:
                    ax.bar(pos, y, width=width, **opts)
                    every = max(1, len(x) // 10)
                    ax.set_xticks(
                        np.arange(len(x))[::every],
                        labels[::every],
                        rotation=20 if len(x) > 5 else 0,
                        fontsize=9,
                    )
            elif kind == "scatter":
                ax.scatter(x, y, alpha=0.55, s=13, color=opts["color"], label=opts["label"])
            else:
                ax.plot(x, y, marker="o" if len(x) < 18 else None, markersize=3, lw=2, **opts)
                if kind == "time":
                    ax.xaxis.set_major_locator(MaxNLocator(nbins=7, integer=True))
        if horizontal:
            ax.invert_yaxis()
        if "optimum" in spec:
            x_best, y_best = spec["optimum"]
            ax.scatter(x_best, y_best, s=75, color=palette[1], label="Оптимум", zorder=4)
        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.19 if not horizontal else -0.065),
            frameon=False,
            ncol=3,
            fontsize=9,
        )
    ax.set_title(
        textwrap.fill(spec["title"], 64),
        loc="left",
        pad=17,
        color=theme["ink"],
        fontsize=14,
        fontweight="bold",
    )
    ax.set_xlabel(spec["y"] if horizontal else spec["x"], labelpad=9)
    ax.set_ylabel(spec["x"] if horizontal else spec["y"], labelpad=9)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        path,
        dpi=120,
        metadata={"Title": spec["title"], "Description": "synthetic" if is_demo() else "project"},
    )
    plt.close(fig)

# --- notebook ---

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
        "clusters_clustering_gmm",
        "genre_support",
        "retrieval_coverage",
        "rating_residuals",
        "market_share",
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
        from scripts.api import snapshot
        r = snapshot()
        print("Снимок", r["run_id"], "версия данных", r["dataset_version"])
        return r
    if step == "00":
        if is_demo():
            generate(work() / "raw", settings())
        else:
            from scripts import notebook_workflow as workflow
            from scripts.common import STREAM, guard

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
        from scripts import notebook_workflow as workflow

        workflow.run("profile")
    if step in ("00", "01", "02"):
        return read(work() / "profile.json")
    if step in ("03", "04", "05"):
        src = processed() / ("catalog" if step == "03" else "features")
        if not src.exists():
            raise FileNotFoundError("Сначала выполните 01_data_preparation.ipynb")
        return dict(path=str(src))
    if step == "06" and is_demo():
        return {key: training_metrics(key) for key in ("genre", "hit", "rating")}
    if not is_demo():
        from scripts import notebook_workflow as workflow

        display(workflow.status())
    return {}


def project_transform(profile: Record) -> None:
    from scripts import notebook_workflow as workflow
    from scripts.common import config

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
            from scripts import notebook_workflow as workflow
            from scripts.common import client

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

        task = {"03": "genre", "04": "hit", "05": "rating"}[step]
        if is_demo():
            demo_train(task)
        else:
            from scripts import notebook_workflow as workflow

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

        if not is_demo():
            from IPython.display import Markdown

            from scripts import notebook_workflow as workflow

            workflow.run("evaluate")
            display(Markdown((REPORT / "metrics.md").read_text()))
            for name in ("hit", "rating"):
                display(Image(filename=str(REPORT / f"shap_{name}.png")))
            workflow.run("publish")
            project_serving()
            workflow._call("scripts.analytics", ["--build-only"], workflow._env(workflow.status()))
        else:
            from scripts import notebook_workflow as workflow
            workflow._call("scripts.analytics", ["--build-only"], os.environ.copy())
        from scripts.api import snapshot
        run = snapshot()
        display(summarize(run["models"]))
        specs = [s for s in run["charts"] if s["id"] in ("shap_hit", "shap_rating", "market_trend")]
        result = {
            "run_id": run["run_id"],
            "dataset_version": run["dataset_version"],
            "source": run["source"],
        }
    elif step == "07":

        if is_demo():
            sizes = {
                name: sum(p.stat().st_size for p in (work() / name).rglob("*") if p.is_file())
                for name in ("raw", "processed", "analytics")
            }
        else:
            from scripts import notebook_workflow as workflow
            from scripts.common import client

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
    base = output() / "notebooks" if is_demo() else REPORT / "notebooks"
    files = []
    for spec in computed["specs"]:
        import shutil
        dest = base / "after" / ctx["step"] / (spec["id"] + ".png")
        render(spec, dest)
        legacy = base / "after" / (spec["id"] + ".png")
        shutil.copyfile(dest, legacy)
        display(Image(filename=str(dest), width=860))
        files.append(
            {
                "id": spec["id"],
                "path": str(dest.relative_to(base)),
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
        base = output() / "notebooks" if is_demo() else REPORT / "notebooks"
        put(base / "records" / (ctx["step"] + ".numbers.json"), values)
        print("Проверено числовых значений", len(values), "· расчёт", info["run_id"])
    else:
        display(info)
    print("Режим", ctx["mode"], "· графиков", len(computed["specs"]))

def mark_notebooks_complete(run_id: str, completed_steps: list[str]) -> Record:
    """Commit a receipt only after all six analytical sections are rendered."""
    from scripts.api import snapshot

    if set(completed_steps) != set(EXTRA) or len(completed_steps) != len(EXTRA):
        raise RuntimeError("Not all analytical sections completed")
    run = snapshot()
    if run["run_id"] != run_id:
        raise RuntimeError("Current analytics snapshot changed during the notebook")
    receipt = dict(run_id=run_id, dataset_version=run["dataset_version"],
                   source=run["source"], steps=list(completed_steps))
    if not is_demo():
        from scripts import notebook_workflow as workflow
        state = workflow.status()
        if not all(stage in state["completed"] for stage in workflow.STAGES[:-1]):
            raise RuntimeError("Historical workflow is not complete")
        receipt["workflow_created"] = state["created"]
        receipt["workflow_updated"] = state.get("updated")
    put(store() / "notebooks_complete.json", receipt)
    return receipt


def require_notebooks_complete() -> Record:
    """Refuse cleanup against a stale or incomplete analytics calculation."""
    from scripts.api import snapshot

    path = store() / "notebooks_complete.json"
    if not path.is_file():
        raise RuntimeError("Complete notebook 03_evaluation_analytics first.")
    receipt = read(path)
    # A separately published Steam candidate may legitimately supersede
    # historical serving metrics. The historical receipt is bound to the
    # immutable archived snapshot and unchanged historical workflow.
    run = snapshot() if is_demo() else snapshot(receipt.get("run_id"))
    if (receipt.get("run_id") != run["run_id"]
            or receipt.get("dataset_version") != run["dataset_version"]
            or receipt.get("source") != run["source"]
            or set(receipt.get("steps", [])) != set(EXTRA)):
        raise RuntimeError("Notebook completion receipt no longer matches the current snapshot.")
    if not is_demo():
        from scripts import notebook_workflow as workflow
        state = workflow.status()
        if (receipt.get("workflow_created") != state["created"]
                or receipt.get("workflow_updated") != state.get("updated")):
            raise RuntimeError("The workflow changed since notebook 03.")
    return receipt


def cleanup_synthetic(confirm: str) -> Record:
    """Delete generated input/processed fixtures only; preserve models and reports."""
    import shutil

    if not is_demo() or confirm != "DELETE DATASETS":
        raise ValueError("Synthetic mode and explicit confirmation are required")
    receipt = require_notebooks_complete()
    base = work().absolute()
    if base.name != "synthetic" or base.resolve() != base:
        raise RuntimeError("Unsafe synthetic work directory")
    targets = [base / "raw", base / "processed"]
    for path in targets:
        if path.is_symlink() or path.resolve() != path or path.parent != base:
            raise RuntimeError(f"Unsafe cleanup target: {path}")
    before = shutil.disk_usage(base).free
    for path in targets:
        if path.exists():
            shutil.rmtree(path)
    result = dict(deleted=True, paths=[str(p) for p in targets], run_id=receipt["run_id"],
                  free_before=before, free_after=shutil.disk_usage(base).free)
    put(store() / "notebooks_cleanup.json", result)
    return result


# --- pipeline ---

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


def _training_dir() -> Path:
    base = processed()
    return (ART if base == CORE else base.parent / "artifacts") / "training"


def _attach_comparisons(bundle: Record) -> None:
    """Optional training artifacts stay out of the serving bundle and API RAM."""
    if not bundle.get("generation"):
        return
    for task in ("genres", "hit", "rating"):
        path = _training_dir() / (task + ".joblib")
        if path.is_file():
            saved = joblib.load(path)
            if saved.get("generation") == bundle["generation"] and saved.get("config") == bundle["config"]:
                bundle[task + "_candidates"] = saved.get("comparisons", {})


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
        if "generation" in bundle:
            # Same fingerprint as training, also for the isolated candidate.
            from scripts import train as published_train
            original_core = published_train.CORE
            try:
                published_train.CORE = processed()
                if published_train._generation() != bundle["generation"]:
                    raise ValueError("Published model and processed dataset generation differ")
            finally:
                published_train.CORE = original_core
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
        _attach_comparisons(bundle)
        m, research = text_models(cat, c["train_end"], c["valid_end"], bundle=bundle)
    series = {}
    errors = {}
    for task in ("hit", "rating"):
        result, p = score(task, bundle, tr, va, te)
        m.update(result)
        series[task], errors[task] = timeline(te.dropna(subset=[task]), task, p)
    m["hit_distribution"] = distribution(df)
    m["hit_distribution"]["test_prevalence"] = float(te.hit.mean())
    m["rating_model"]["splits"] = {"train": int(tr.rating.notna().sum()), "test": int(te.rating.notna().sum())}
    for model_key, row in m.items():
        if model_key.startswith("rating_"):
            row["splits"] = m["rating_model"]["splits"]
        elif model_key.startswith("genre_"):
            row["splits"] = {"train": int((cat.release_date < pd.Timestamp(c["train_end"])).sum()),
                             "test": int((cat.release_date >= pd.Timestamp(c["valid_end"])).sum())}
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
        if (work() / "review_dedup.json").exists() and (is_demo() or _historical_notebook() or not (REPORT / "steam_update.json").exists())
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

    if is_demo():
        generate(work() / "raw", settings())
        prepare()
        for task in ("genre", "hit", "rating"):
            demo_train(task)
        build()
    else:
        from scripts.notebook_workflow import _lock

        with _lock():
            build()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-only", action="store_true",
                        help="Build a snapshot using already prepared data and models")
    args = parser.parse_args()
    if args.build_only:
        if is_demo():
            build()
        else:
            from scripts.notebook_workflow import _lock
            with _lock():
                build()
    else:
        main()
