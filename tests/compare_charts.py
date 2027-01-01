"""Reproduce the original matplotlib calls on the SAME fixture, never run legacy ingest/cleanup."""

from __future__ import annotations

import hashlib
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from catboost import Pool
from PIL import Image

from scripts.api import snapshot
from scripts.analytics import is_demo, load, output, put, read, settings, work
from scripts.analytics_metrics import CATEGORICAL, holdout, matrix


def compare() -> None:
    if not is_demo():
        raise ValueError("Synthetic comparison only")
    run = snapshot()
    base = output() / "notebooks"
    prior = base / "before"
    after = base / "after"
    prior.mkdir(parents=True, exist_ok=True)
    spec = {c["id"]: c for c in run["charts"]}
    c = settings()
    df, _ = load()
    tr, _, _ = holdout(df, "hit")
    results = []

    def finish(key: str, numbers: list) -> None:
        fig = plt.gcf()
        old = prior / (key + ".png")
        new = after / (key + ".png")
        fig.savefig(old, dpi=120, metadata={"Description": "Original plotting recipe, synthetic fixture"})
        plt.close(fig)
        data = np.asarray(numbers, float).flatten()
        observed = np.array([p[1] for layer in spec[key]["series"] for p in layer["points"]], dtype=float)
        np.testing.assert_allclose(data, observed, atol=1e-6, rtol=0)

        def size(path: Path) -> str:
            with Image.open(path) as im:
                return "×".join(map(str, im.size))

        results.append(
            dict(
                id=key,
                title=spec[key]["title"],
                before=size(old),
                after=size(new),
                before_sha256=hashlib.sha256(old.read_bytes()).hexdigest(),
                after_sha256=hashlib.sha256(new.read_bytes()).hexdigest(),
                points=len(data),
                max_abs_error=float(abs(data - observed).max()),
            )
        )

    for i, m in enumerate(read(work() / "profile.json")["members"]):
        if m["years"]:
            y = pd.Series(m["years"]).sort_index()
            y.plot.bar(figsize=(10, 3), title="Parsed creation year: " + m["identity"]["member"])
            plt.tight_layout()
            finish("years_" + str(i), y.tolist())
    for key, values, bins, title in [
        ("review_hist", np.log10(1 + tr.n_reviews), 35, "Train log10(review count + 1)"),
        ("wilson_hist", tr.rating.dropna(), 25, "Train Wilson rating"),
    ]:
        ax = values.hist(bins=bins)
        plt.title(title)
        finish(key, [bar.get_height() for bar in ax.patches])
    m = read(work() / "genre_metrics.json")
    f1 = pd.DataFrame(
        {name: values["per_genre_f1"] for name, values in m.items() if "per_genre_f1" in values}
    )
    f1.sort_values("genre_lsa").plot.barh(
        figsize=(9, max(4, len(f1) * 0.32)), xlim=(0, 1), title="Test F1 by genre"
    )
    plt.tight_layout()
    finish("genres_f1", f1.sort_index().T.values.tolist())
    ratio = tr.n_positive / tr.n_reviews.clip(lower=1)
    q = pd.Series(
        {
            str(k): float(((tr.n_reviews >= k) & (ratio >= c["hit_min_positive"])).mean())
            for k in sorted({100, c["hit_min_reviews"], 500, 1000})
        }
    )
    q.plot.bar(title="Training hit prevalence by minimum reviews", ylabel="Share", rot=0)
    finish("hit_prevalence", q.tolist())
    frame = pd.DataFrame(read(work() / "rating_metrics.json")).T[["mae", "rmse"]].astype(float)
    frame.plot.bar(title="Test error (lower is better)", rot=0)
    finish("rating_error", frame.T.values.tolist())
    import shap

    for task, model in [("hit", "classifier"), ("rating", "regressor")]:
        clf = joblib.load(work() / f"{task}.joblib")[model]
        _, _, te = holdout(df, task)
        sample = te.sample(n=min(1000, len(te)), random_state=c["seed"]).sort_values("app_id")
        x = matrix(sample)
        values = clf.get_feature_importance(
            Pool(x, cat_features=CATEGORICAL), type="ShapValues", thread_count=2
        )
        expl = shap.Explanation(
            values=values[:, :-1], base_values=values[:, -1], feature_names=list(x.columns)
        )
        shap.plots.bar(expl, show=False)
        plt.tight_layout()
        finish("shap_" + task, sorted(abs(values[:, :-1]).mean(axis=0), reverse=True)[:15])
    put(base / "comparison.json", results)
    print(len(results), "prior charts compared", max(d["max_abs_error"] for d in results))


if __name__ == "__main__":
    compare()
