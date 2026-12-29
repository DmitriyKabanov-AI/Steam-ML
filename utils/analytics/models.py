"""Model adapters. Only offline fixtures write training files here."""

from __future__ import annotations

import os
from typing import Any

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRegressor, Pool
from sklearn import metrics as sk
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import MultiLabelBinarizer, normalize

from utils.common import ART

from .core import (
    CATEGORICAL,
    FEATURES,
    Record,
    aggregate,
    binary,
    matrix,
    multilabel,
    policy,
    psi,
    ranking,
    regression,
    split,
)
from .source import is_demo, load, put, read, settings, work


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
    c = settings()
    kw = dict(
        iterations=45 if is_demo() else 400,
        depth=6,
        random_seed=c["seed"],
        verbose=False,
        thread_count=int(os.getenv("ML_THREADS", "4")),
        cat_features=CATEGORICAL,
        allow_writing_files=False,
    )
    if task == "hit":
        if tr.hit.nunique() < 2 or va.hit.nunique() < 2:
            raise ValueError("Both hit classes required in training and validation")
        clf = CatBoostClassifier(**kw).fit(matrix(tr), tr.hit.astype(int))
        raw = clf.predict(matrix(va), prediction_type="RawFormulaVal").reshape(-1, 1)
        return {"classifier": clf, "calibrator": LogisticRegression().fit(raw, va.hit)}
    rt = tr.dropna(subset=["rating"])
    return {"regressor": CatBoostRegressor(**kw).fit(matrix(rt), rt.rating)}


def importance(model: Any, df: pd.DataFrame) -> Record:
    sample = df.sample(n=min(1000, len(df)), random_state=settings()["seed"]).sort_values("app_id")
    values = np.abs(
        model.get_feature_importance(
            Pool(matrix(sample), cat_features=CATEGORICAL),
            type="ShapValues",
            thread_count=int(os.getenv("ML_THREADS", "4")),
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
    if task == "hit":
        clf, cal = items["classifier"], items["calibrator"]

        def predict(frame: pd.DataFrame) -> Record:
            x = matrix(frame)
            raw = clf.predict(x, prediction_type="RawFormulaVal").reshape(-1, 1)
            return {
                "hit_baseline": np.full(len(x), tr.hit.mean()),
                "hit_uncalibrated": clf.predict_proba(x)[:, 1],
                "hit_calibrated": cal.predict_proba(raw)[:, 1],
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
    if detail:
        out["rating_model"].update(importance(items["regressor"], rt))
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
    tf = TfidfVectorizer(max_features=30000, ngram_range=(1, 2), min_df=2)
    tx = tf.fit_transform(tr.description.fillna(""))
    ex = tf.transform(te.description.fillna(""))
    base = OneVsRestClassifier(LogisticRegression(max_iter=500)).fit(tx, y)
    result = {"genre_tfidf": multilabel(true, base.predict(ex), mlb.classes_)}
    fitted = {"tfidf": tf, "genre_tfidf": base, "genre_labels": mlb}
    if is_demo():
        svd = TruncatedSVD(n_components=min(20, tx.shape[1] - 1), random_state=settings()["seed"])
        train_dense = normalize(svd.fit_transform(tx))
        test_dense = normalize(svd.transform(ex))
        dense = OneVsRestClassifier(LogisticRegression(max_iter=500)).fit(train_dense, y)
        fitted.update(svd=svd, genre_lsa=dense)
        name = "genre_lsa"
    elif bundle is not None:
        from sentence_transformers import SentenceTransformer

        path = ART / "encoder"
        if not (path / "modules.json").exists():
            raise ValueError("Published local encoder missing")
        enc = SentenceTransformer(str(path), device="cpu", local_files_only=True)
        if not np.array_equal(mlb.classes_, bundle["genre_labels"].classes_):
            raise ValueError("Incompatible genre labels")
        dense = bundle["genre_model"]
        test_dense = enc.encode(te.description.tolist(), normalize_embeddings=True)
        train_dense = enc.encode(
            tr.description.iloc[: min(len(tr), 10000)].tolist(), normalize_embeddings=True
        )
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
    if queries:
        for label, x, z in [
            ("retrieval_tfidf", tx[:cap], ex),
            ("retrieval_lsa" if is_demo() else "retrieval_embeddings", train_dense[:cap], test_dense),
        ]:
            scores = z[queries] @ x.T
            scores = scores.toarray() if hasattr(scores, "toarray") else scores
            order = np.argsort(-scores, axis=1, kind="stable")[:, :k]
            result[label] = ranking(ids[order].tolist(), truth, k)
    if len(test_dense) >= 5 and cap >= 4:
        km = KMeans(n_clusters=4, n_init=10, random_state=settings()["seed"]).fit(train_dense[:cap])
        sample = test_dense[:2000]
        clusters = km.predict(sample)
        if 1 < len(np.unique(clusters)) < len(sample):
            result["clustering_kmeans"] = dict(
                silhouette=sk.silhouette_score(sample, clusters),
                davies_bouldin=sk.davies_bouldin_score(sample, clusters),
                calinski_harabasz=sk.calinski_harabasz_score(sample, clusters),
            )
            research["segments"] = np.bincount(clusters, minlength=4).tolist()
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