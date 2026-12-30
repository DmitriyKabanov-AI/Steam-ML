"""Steam Launch Radar — analytics_metrics. Consolidated from: core."""
from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd
from sklearn import metrics as sk

# --- core ---

Record = dict[str, Any]

GROUPS = ('developers', 'publishers', 'genres')
HISTORY = [f'{g}_{x}' for g in GROUPS for x in ('past', 'mean_rating', 'hit_rate', 'days_since', 'recent')]
CATEGORICAL = ['genres', 'developers', 'publishers', 'categories', 'languages']
NUMERIC = ['price', 'required_age', 'windows', 'mac', 'linux', 'release_year', 'release_month', 'description_length'] + HISTORY
FEATURES = CATEGORICAL + NUMERIC


def matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Explicit allowlist; no outcome or popularity features."""
    x = df.copy()
    dates = pd.to_datetime(x['release_date'])
    x['release_year'] = dates.dt.year
    x['release_month'] = dates.dt.month
    x['description_length'] = x['description'].fillna('').str.len()
    for k in CATEGORICAL:
        x[k] = x[k].fillna('').astype(str) if k in x else ''
    for k in ("windows", "mac", "linux"):
        if k in x:
            raw = x[k]
            normalized = raw.astype(str).str.strip().str.lower().map({"true": 1.0, "false": 0.0, "yes": 1.0, "no": 0.0})
            x[k] = normalized.fillna(pd.to_numeric(raw, errors="coerce"))
    for k in NUMERIC:
        x[k] = pd.to_numeric(x[k], errors='coerce').astype(float) if k in x else float('nan')
    return x[FEATURES]


def vectors(actual: Any, estimate: Any, probability: bool = False) -> tuple[np.ndarray, np.ndarray]:
    y, p = np.asarray(actual, dtype=float), np.asarray(estimate, dtype=float)
    if y.ndim != 1 or y.shape != p.shape or not len(y) or not np.isfinite([y, p]).all():
        raise ValueError("Expected paired finite non-empty vectors")
    if probability and (not np.isin(y, [0, 1]).all() or np.any((p < 0) | (p > 1))):
        raise ValueError("Invalid binary target or probability")
    return y, p


def points(x: Any, y: Any, limit: int = 401) -> list:
    ids = np.linspace(0, len(x) - 1, min(limit, len(x)), dtype=int)
    return np.column_stack((x, y))[ids].tolist()


def calibration(y: Any, p: Any, bins: int = 10) -> Record:
    y, p = vectors(y, p, True)
    if bins < 1:
        raise ValueError("bins must be positive")
    ids = np.minimum((p * bins).astype(int), bins - 1)
    curve = []
    counts = []
    for i in np.unique(ids):
        mask = ids == i
        curve.append([float(p[mask].mean()), float(y[mask].mean())])
        counts.append(int(mask.sum()))
    return dict(
        calibration_curve=curve,
        bin_counts=counts,
        ece=float(np.average([abs(a - b) for a, b in curve], weights=counts)),
    )


def binary(y: Any, p: Any, threshold: float = 0.5) -> Record:
    y, p = vectors(y, p, True)
    if not 0 <= threshold <= np.nextafter(1.0, np.inf):
        raise ValueError("Invalid threshold")
    z = p >= threshold
    cm = sk.confusion_matrix(y, z, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    out = dict(
        precision=sk.precision_score(y, z, zero_division=0),
        recall=sk.recall_score(y, z, zero_division=0),
        f1=sk.f1_score(y, z, zero_division=0),
        f2=sk.fbeta_score(y, z, beta=2, zero_division=0),
        accuracy=sk.accuracy_score(y, z),
        mcc=sk.matthews_corrcoef(y, z) if len(np.unique(y)) > 1 else None,
        specificity=float(tn / (tn + fp)) if tn + fp else None,
        threshold=float(threshold),
        brier=sk.brier_score_loss(y, p),
        log_loss=sk.log_loss(y, p, labels=[0, 1]),
        confusion_matrix=cm.tolist(),
        roc_auc=None,
        pr_auc=None,
        **calibration(y, p),
    )
    if len(np.unique(y)) == 2:
        fpr, tpr, _ = sk.roc_curve(y, p)
        precision, recall, _ = sk.precision_recall_curve(y, p)
        out.update(
            roc_auc=sk.roc_auc_score(y, p),
            pr_auc=sk.average_precision_score(y, p),
            roc_curve=points(fpr, tpr),
            pr_curve=points(recall[::-1], precision[::-1]),
        )
    return out


def regression(y: Any, p: Any) -> Record:
    y, p = vectors(y, p)
    err = p - y
    delta = abs(err)
    nonzero = abs(y) > 1e-12
    denom = abs(y) + abs(p)
    return dict(
        mae=delta.mean(),
        rmse=np.sqrt(np.mean(err**2)),
        mape=100 * np.mean(delta[nonzero] / abs(y[nonzero])) if nonzero.any() else None,
        mape_excluded=int((~nonzero).sum()),
        smape=200 * np.mean(np.divide(delta, denom, out=np.zeros_like(delta), where=denom > 0)),
        wape=100 * delta.sum() / abs(y).sum() if abs(y).sum() else None,
        r2=sk.r2_score(y, p) if np.ptp(y) > 0 else None,
        bias=err.mean(),
        actual_vs_predicted=points(y, p, 800),
    )


def multilabel(y: np.ndarray, p: np.ndarray, names: Any) -> Record:
    if y.shape != p.shape or y.ndim != 2 or len(names) != y.shape[1] or not len(y):
        raise ValueError("Invalid multilabel matrix")
    return dict(
        micro_f1=sk.f1_score(y, p, average="micro", zero_division=0),
        macro_f1=sk.f1_score(y, p, average="macro", zero_division=0),
        micro_precision=sk.precision_score(y, p, average="micro", zero_division=0),
        micro_recall=sk.recall_score(y, p, average="micro", zero_division=0),
        micro_f2=sk.fbeta_score(y, p, average="micro", beta=2, zero_division=0),
        hamming_loss=sk.hamming_loss(y, p),
        subset_accuracy=sk.accuracy_score(y, p),
        per_genre_f1=dict(zip(names, sk.f1_score(y, p, average=None, zero_division=0).tolist())),
    )


def ranking(ranked: list[list[int]], truth: list[set[int]], k: int) -> Record:
    if k < 1 or len(ranked) != len(truth) or not ranked:
        raise ValueError("Invalid ranking input")
    scores = []
    discount = 1 / np.log2(np.arange(2, k + 2))
    for ids, rel in zip(ranked, truth):
        if not rel or len(set(ids)) != len(ids):
            raise ValueError("Empty relevance or duplicate result")
        hits = np.array([i in rel for i in ids[:k]], dtype=float)
        idx = np.flatnonzero(hits) + 1
        norm = min(k, len(rel))
        scores.append(
            [
                hits.sum() / k,
                hits.sum() / len(rel),
                hits @ discount[: len(hits)] / discount[:norm].sum(),
                (np.arange(1, len(idx) + 1) / idx).sum() / norm,
                1 / idx[0] if len(idx) else 0,
            ]
        )
    return dict(
        zip(
            ("precision_at_k", "recall_at_k", "ndcg_at_k", "map_at_k", "mrr"),
            np.mean(scores, axis=0).tolist(),
        )
    )


def policy(y: Any, p: Any, costs: tuple[float, float] | None) -> Record:
    """Threshold is selected exclusively on validation. Include all distinct decision sets."""
    y, p = vectors(y, p, True)
    if costs is None:
        return dict(threshold=0.5, rule="fixed")
    fp, fn = costs
    if not np.isfinite(costs).all() or min(costs) < 0 or not sum(costs) > 0:
        raise ValueError("Invalid costs")
    cuts = np.unique(np.r_[0.0, p, 0.5, 1.0, np.nextafter(1.0, np.inf)])
    order = np.argsort(p)
    i = np.searchsorted(p[order], cuts, side="left")
    false_negatives = np.r_[0, np.cumsum(y[order])][i]
    false_positives = len(p) - i - (y.sum() - false_negatives)
    loss = fp * false_positives + fn * false_negatives
    best = np.lexsort((abs(cuts - 0.5), loss))[0]
    ids = np.unique(np.r_[np.linspace(0, len(cuts) - 1, min(len(cuts), 201), dtype=int), best])
    return dict(
        threshold=float(cuts[best]),
        rule="validation_min",
        validation_cost=float(loss[best]),
        cost_curve=np.column_stack([cuts[ids], loss[ids]]).tolist(),
    )


def psi(train: pd.Series, test: pd.Series) -> float:
    """Train quantiles or top-20 categories. Missing values have a dedicated bin."""
    if train.empty or test.empty:
        raise ValueError("PSI needs both cohorts")
    if pd.api.types.is_numeric_dtype(train):
        cuts = np.unique(train.dropna().astype(float).quantile(np.arange(0, 1.01, 0.1)).dropna())

        def encode(s: pd.Series) -> np.ndarray:
            a = s.astype(float).to_numpy()
            return np.where(np.isnan(a), -1, np.searchsorted(cuts, a, side="right"))

    else:
        labels = {v: i for i, v in enumerate(train.dropna().astype(str).value_counts().head(20).index)}

        def encode(s: pd.Series) -> np.ndarray:
            return np.where(s.isna(), -1, s.astype(str).map(labels).fillna(-2).to_numpy())

    a, b = encode(train), encode(test)
    keys = np.union1d(a, b)

    def freq(c: np.ndarray) -> np.ndarray:
        sizes = np.array([(c == key).sum() for key in keys]) + 0.5
        return sizes / sizes.sum()

    base, now = freq(a), freq(b)
    return float(np.sum((now - base) * np.log(now / base)))


SPLIT_POLICY = "release_date_app_id_80_10_10_v1"


def holdout(frame: pd.DataFrame, task: str):
    """Full chronological holdout. The explicit date windows in split() are for backtests."""
    if task not in ("hit", "rating", "catalog"):
        raise ValueError(f"Unknown cohort: {task}")
    data = frame if task == "catalog" else frame.dropna(subset=[task])
    if data.app_id.isna().any() or data.app_id.duplicated().any() or data.release_date.isna().any():
        raise ValueError("Invalid app_id or release_date")
    # Resolve ties independently of Parquet partition order. No row is sampled out.
    data = data.sort_values(["release_date", "app_id"], kind="stable")
    n = len(data)
    a, b = (8 * n + 5) // 10, (9 * n + 5) // 10
    if not 0 < a < b < n:
        raise ValueError(f"Insufficient eligible games for {task} 80/10/10")
    tr, va, te = data.iloc[:a], data.iloc[a:b], data.iloc[b:]
    if task != "catalog":
        if data.label_available.isna().any() or (data.label_available <= data.release_date).any():
            raise ValueError("Invalid label horizon")
        if tr.label_available.max() >= te.release_date.min():
            raise ValueError(f"{task}: training outcomes are not mature at test start")
    return tr, va, te


def split_summary(tr, va, te):
    """Report inclusive release dates and actual counts, including the middle cohort."""
    out = {"policy": SPLIT_POLICY, "periods": {}}
    for key, frame in (("train", tr), ("calibration", va), ("test", te)):
        out[key] = len(frame)
        out["periods"][key] = {
            "start": frame.release_date.min().date().isoformat(),
            "end": frame.release_date.max().date().isoformat(),
        }
    return out


def split(
    df: pd.DataFrame, start: Any, end: Any, stop: Any = None
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    a, b = pd.Timestamp(start), pd.Timestamp(end)
    d, available = pd.to_datetime(df.release_date), pd.to_datetime(df.label_available)
    if (
        not a < b
        or (stop is not None and b >= pd.Timestamp(stop))
        or d.isna().any()
        or available.isna().any()
        or (available <= d).any()
    ):
        raise ValueError("Invalid dates or label horizon")
    if df.app_id.isna().any() or df.app_id.duplicated().any():
        raise ValueError("Duplicate or unknown app_id")
    tr = df[(d < a) & (available < a)]
    va = df[(d >= a) & (d < b) & (available < b)]
    te = df[d >= b] if stop is None else df[(d >= b) & (d < pd.Timestamp(stop))]
    if any(x.empty for x in (tr, va, te)):
        raise ValueError("Empty mature cohort")
    return tr, va, te


def aggregate(rows: list[Record]) -> Record:
    """Sample standard deviation over valid folds only."""
    fields = sorted({k for row in rows for k, v in row.items() if isinstance(v, (int, float, np.number))})
    out = {}
    for k in fields:
        vals = [
            row[k]
            for row in rows
            if isinstance(row.get(k), (int, float, np.number)) and np.isfinite(row[k])
        ]
        if vals:
            out[k] = {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else None,
                "n": len(vals),
            }
    return out

def prediction_history(row: pd.DataFrame, hist: pd.DataFrame) -> pd.DataFrame:
    """Apply the exact point-in-time history policy to prospective inference."""
    if len(row) != 1:
        raise ValueError("Expected one prediction row")
    out = row.copy()
    d = pd.Timestamp(out.iloc[0]["release_date"])
    release = pd.to_datetime(hist.release_date)
    available = pd.to_datetime(hist.label_available)
    prior = hist.loc[release < d].copy()
    prior["release_date"] = release.loc[prior.index]
    prior["label_available"] = available.loc[prior.index]
    def tags(v):
        return {x.strip().lower() for x in str(v).split(",") if x.strip()} if pd.notna(v) else set()
    for group in GROUPS:
        sets = prior[group].map(tags)
        vals = []
        for entity in tags(out.iloc[0].get(group, "")):
            subset = prior.loc[sets.map(lambda items: entity in items)]
            mature = subset.loc[subset.label_available < d]
            vals.append((len(subset), mature.rating.mean(), mature.hit.mean(),
                         (d - subset.release_date.max()).days if len(subset) else np.nan,
                         int((subset.release_date >= d - pd.Timedelta(days=365)).sum())))
        for i, suffix in enumerate(("past", "mean_rating", "hit_rate", "days_since", "recent")):
            out[f"{group}_{suffix}"] = pd.Series([v[i] for v in vals], dtype=float).mean()
    return out
