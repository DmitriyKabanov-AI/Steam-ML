from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from scripts import analytics_metrics as core
from scripts.analytics import backtest, costs, demo_train, quality, score, train
from scripts.analytics import build
from scripts.analytics import generate, history, labels, load, prepare, settings, verify_history, work
from scripts.analytics_metrics import FEATURES


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("RADAR_ANALYTICS_MODE", "synthetic")
        mp.setenv("RADAR_CHECK_DIR", str(tmp_path_factory.mktemp("lab")))
        generate(work() / "raw", settings())
        prepare()
        yield load()


def test_binary():
    a = core.binary([0, 1, 1, 0], [0.1, 0.4, 0.8, 0.85])
    assert a["confusion_matrix"] == [[1, 1], [1, 1]]
    assert a["f1"] == a["f2"] == a["recall"] == a["precision"] == 0.5
    assert a["brier"] == pytest.approx((0.01 + 0.36 + 0.04 + 0.85**2) / 4)
    assert core.binary([0, 0], [0, 0])["roc_auc"] is None
    assert core.calibration([0, 1], [0.0, 1.0])["ece"] == 0
    assert core.binary([0, 1], [0.0, 1.0])["pr_auc"] == 1


@pytest.mark.parametrize("args", [([], []), ([1], [0.5, 0.4]), ([1], [1.2]), ([2], [0.2]), ([1], [np.nan])])
def test_bad_vectors(args):
    with pytest.raises(ValueError):
        core.binary(*args)


def test_regression():
    r = core.regression([0, 0.5, 1], [0, 0.25, 0.5])
    assert r["mae"] == 0.25 and r["mape"] == 50 and r["wape"] == 50 and r["bias"] == -0.25
    assert r["mape_excluded"] == 1
    assert core.regression([0, 0], [0, 0])["wape"] is None
    assert core.regression([0, 0], [0, 0])["r2"] is None
    assert core.regression([0, 0], [0, 0])["smape"] == 0


def test_rank():
    r = core.ranking([[9, 4, 8]], [{4, 8}], 2)
    assert r["precision_at_k"] == r["recall_at_k"] == r["mrr"] == 0.5
    assert r["map_at_k"] == 0.25
    assert r["ndcg_at_k"] == pytest.approx(1 / np.log2(3) / (1 + 1 / np.log2(3)))
    for ids, rel in [([1, 1], {1}), ([2], set())]:
        with pytest.raises(ValueError):
            core.ranking([ids], [rel], 1)
    with pytest.raises(ValueError):
        core.ranking([], [], 0)


def test_policy(monkeypatch):
    y = [0, 0, 1, 1]
    p = [0.12, 0.51, 0.45, 0.87]
    assert core.policy(y, p, None)["threshold"] == 0.5
    assert core.policy(y, p, (1, 4))["threshold"] == 0.45
    assert core.policy(y, p, (4, 1))["threshold"] == 0.87
    assert core.policy(y, p, (1, 4))["validation_cost"] == 1
    for bad in [(-1, 1), (0, 0), (1, np.inf)]:
        with pytest.raises(ValueError):
            core.policy(y, p, bad)
    monkeypatch.setenv("RADAR_ANALYTICS_MODE", "project")
    monkeypatch.delenv("RADAR_COST_FN", raising=False)
    monkeypatch.delenv("RADAR_COST_FP", raising=False)
    assert costs() is None
    monkeypatch.setenv("RADAR_COST_FN", "5")
    with pytest.raises(ValueError):
        costs()


def test_windows(dataset):
    df, cat = dataset
    c = settings()
    tr, va, te = core.split(df, c["train_end"], c["valid_end"])
    assert tr.label_available.max() < va.release_date.min()
    assert va.label_available.max() < te.release_date.min()
    assert not set(FEATURES) & {
        "hit",
        "rating",
        "n_positive",
        "n_reviews",
        "owners",
        "peak_ccu",
        "label_available",
    }
    assert verify_history(df) > 0
    with pytest.raises(ValueError):
        core.split(df, c["valid_end"], c["train_end"])
    with pytest.raises(ValueError):
        core.split(pd.concat([df, df.head(1)]), c["train_end"], c["valid_end"])
    with pytest.raises(ValueError):
        core.split(df, "1995", "1997")
    assert all(row["psi"] >= 0 for row in quality(tr, te))
    assert core.psi(tr.price, tr.price) == 0
    assert core.psi(pd.Series(["A", None]), pd.Series(["B", "B"])) > 0


def test_full_holdout(dataset):
    df, cat = dataset
    df = df.copy()
    df.loc[df.index[::3], "rating"] = np.nan
    for task, data in [("hit", df), ("rating", df), ("catalog", cat)]:
        shuffled = data.sample(frac=1, random_state=21)
        tr, va, te = core.holdout(shuffled, task)
        eligible = data.dropna(subset=[task]) if task != "catalog" else data
        assert pd.concat([tr, va, te]).app_id.tolist() == eligible.sort_values(["release_date", "app_id"]).app_id.tolist()
        assert abs(len(tr) - len(eligible) * 0.8) <= 0.5
        assert abs(len(te) - len(eligible) * 0.1) <= 0.5
        assert abs(len(va) - len(eligible) * 0.1) <= 1
        if task != "catalog":
            assert tr.label_available.max() < te.release_date.min()
        summary = core.split_summary(tr, va, te)
        assert summary["periods"]["train"]["start"] == eligible.release_date.min().date().isoformat()
        assert summary["periods"]["test"]["end"] == eligible.release_date.max().date().isoformat()


def test_checkpoint_row_count(tmp_path, monkeypatch):
    from scripts import telemetry, transform
    from scripts.analytics import put, read

    monkeypatch.setattr(transform, "STREAM", tmp_path)
    monkeypatch.setattr(transform, "MANIFEST", tmp_path / "manifest.json")
    members = [dict(key=str(i), identity={"member": str(i)}, rows=n, chunks=2) for i, n in enumerate((123, 456))]
    put(transform.MANIFEST, {"complete": True, "members": members})
    for member in members:
        put(tmp_path / "members" / member["key"] / "complete.json", member)
    journal = tmp_path / "telemetry.json"
    with telemetry.scope(journal, "example", "profile"):
        transform.main(profile_only=True)
    stage, = read(journal)["stages"]
    assert stage["id"] == "profile" and stage["rows"] == 579 and "CSV" in stage["row_unit"]
    put(tmp_path / "members/0/complete.json", {**members[0], "rows": 124})
    with pytest.raises(RuntimeError, match="Inconsistent"):
        transform.verify_checkpoints()


def test_no_future_info(dataset):
    df, _ = dataset
    old = df.iloc[:110].copy()
    old["developers"] = "studio"
    old["publishers"] = "publisher"
    old.loc[1, "release_date"] = old.loc[0, "release_date"]
    old.loc[2, "release_date"] = old.loc[0, "label_available"]
    old = old.sort_values("release_date").reset_index(drop=True)
    ref = history(old)
    assert ref.developers_past.iloc[1] == 0
    check = ref.loc[ref.release_date == old.label_available.iloc[0]]
    assert check.developers_hit_rate.isna().all()
    changed = old.copy()
    changed.loc[60:, ["hit", "rating"]] = 0
    pd.testing.assert_frame_equal(history(changed).iloc[:60], ref.iloc[:60])


def test_etl(dataset):
    _, cat = dataset
    c = settings()
    g = cat.head(2)
    r = pd.DataFrame(
        {
            "review_id": [1, 1, 2, 3],
            "app_id": [1] * 4,
            "positive": [1, 1, 0, 0],
            "created": g.release_date.iloc[0] + pd.to_timedelta([0, 0, 90, -1], unit="D"),
        }
    )
    out, stats = labels(g, r, {**c, "complete_review_coverage": False})
    assert stats["label_window_duplicate_rows"] == 1 and out.n_reviews.iloc[0] == 1
    assert pd.isna(out.hit.iloc[1])
    r.loc[1, "positive"] = 0
    with pytest.raises(ValueError):
        labels(g, r, c)


def test_determinism(dataset):
    df, cat = dataset
    c = settings()
    tr, va, te = core.split(df, c["train_end"], c["valid_end"])
    for task in ("hit", "rating"):
        m = train(tr, va, task)
        out, p = score(task, m, tr, va, te)
        _, again = score(task, train(tr, va, task), tr, va, te, False)
        np.testing.assert_allclose(p, again, rtol=0, atol=1e-10)
        if task == "hit":
            changed = te.copy()
            changed["hit"] = 1 - te.hit
            second, _ = score(task, m, tr, va, changed, False)
            assert all(out[k]["threshold"] == second[k]["threshold"] for k in out)
    result = backtest(df, cat, c)
    assert len(result["folds"]) == 3
    for f in result["folds"]:
        assert f["train_label_max"] < f["train_end"] < f["test_start"]
        assert f["validation_label_max"] < f["test_start"] < f["test_end_exclusive"] <= c["valid_end"]
    assert result["summary"]["hit_calibrated"]["pr_auc"]["n"] == 3
    assert core.aggregate([{"x": 1}, {"x": 3}])["x"]["std"] == pytest.approx(np.sqrt(2))


def test_api(dataset, monkeypatch, tmp_path):
    from fastapi.testclient import TestClient

    from scripts.api import app

    # Never inspect published metrics from the server checkout during this test.
    monkeypatch.setattr("scripts.api.REPORT", tmp_path)
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/ready").status_code == 503
        assert client.get("/api/v1/metrics").status_code == 404
        for task in ["genre", "hit", "rating"]:
            demo_train(task)
        run = build()
        assert {"hit_logreg", "hit_random_forest", "rating_ridge", "rating_random_forest",
                "genre_svm", "clustering_gmm", "clustering_kmeans", "retrieval_hybrid"} <= run["models"].keys()
        assert {"hit_logreg", "rating_ridge", "genre_svm"} <= run["backtest"]["summary"].keys()
        assert {chart["task"] for chart in run["charts"]} >= {
            "hit", "rating", "genre", "retrieval", "clustering", "market"}
        for profiles in run["research"]["cluster_profiles"].values():
            assert sum(row["games"] for row in profiles) == run["research"]["genre_test"]
        for route in [
            "ready",
            "metrics",
            "api/v1/health",
            "api/v1/ready",
            "api/v1/runs",
            "api/v1/features",
            "api/v1/dq",
            "api/v1/drift",
            "api/v1/models",
            "api/v1/backtest",
            "api/v1/metrics",
            "api/v1/forecast",
            "openapi.json",
        ]:
            assert client.get("/" + route).status_code == 200, route
        assert client.get("/api/v1/metrics/" + run["run_id"]).json()["models"] == run["models"]
        assert client.get("/api/v1/metrics/invalid").status_code == 404
        assert client.get("/api/v1/forecast?limit=500").json()["error"]["code"] == "invalid_parameters"
        assert len(client.get("/api/v1/forecast?limit=2&offset=2").json()["items"]) == 2
        assert client.get("/api/v1/models?task=rating").json().keys() == {
            "rating_baseline", "rating_model", "rating_ridge", "rating_random_forest"
        }
        assert "model_ready" in client.get("/health").json()
        assert client.get("/dashboard/metrics").status_code == 404
        assert client.post("/predict", json={"price": -1}).status_code == 422


def test_published_contract(dataset, monkeypatch, tmp_path):
    """Use a local projection as an encoder double, never publish or load external weights."""
    import shutil
    import sys
    from types import SimpleNamespace

    import joblib

    from scripts import api, analytics as models
    pipeline = source = models

    df, cat = dataset
    c = settings()
    tr, va, te = core.holdout(cat, "catalog")
    demo_train("hit")
    demo_train("rating")
    dense, _ = models.text_models(cat, c["train_end"], c["valid_end"])
    local = joblib.load(work() / "genre.joblib")
    bundle = {
        "config": c,
        "genre_labels": local["genre_labels"],
        "genre_model": local["genre_lsa"],
        "split_policy": core.SPLIT_POLICY,
        **joblib.load(work() / "hit.joblib"),
        **joblib.load(work() / "rating.joblib"),
    }
    source_dir = work()
    art, report = tmp_path / "art", tmp_path / "report"
    for filename in ("profile.json", "review_dedup.json"):
        report.mkdir(exist_ok=True)
        shutil.copyfile(source_dir / filename, report / filename)
    source.put(report / "metrics.json", {"test": True})
    source.put(
        report / "review_policy.json",
        dict(
            train_end=c["train_end"],
            valid_end=c["valid_end"],
            cutoff=c["review_snapshot"],
            complete_coverage=True,
        ),
    )
    source.put(art / "encoder/modules.json", [])
    joblib.dump(bundle, art / "bundle.joblib")

    class EncoderDouble:
        def __init__(self, path, device, local_files_only):
            assert local_files_only and device == "cpu" and str(path) == str(art / "encoder")

        def encode(self, texts, normalize_embeddings, **kwargs):
            assert normalize_embeddings
            from sklearn.preprocessing import normalize
            return normalize(local["svd"].transform(local["tfidf"].transform(texts)))

    monkeypatch.setitem(
        sys.modules, "sentence_transformers", SimpleNamespace(SentenceTransformer=EncoderDouble)
    )
    monkeypatch.setattr(models, "ART", art)
    monkeypatch.setattr(models, "ml_threads", lambda: 2)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(set_num_threads=lambda n: None))
    monkeypatch.setattr(source, "REPORT", report)
    monkeypatch.setattr(source, "CORE", source_dir / "processed")
    monkeypatch.setenv("RADAR_ANALYTICS_MODE", "project")
    for key in ("RADAR_QRELS", "RADAR_COST_FP", "RADAR_COST_FN"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(pipeline, "backtest", lambda *args: {"folds": [], "summary": {}})
    result = pipeline.build()
    assert result["research"]["qrels_human"] is False
    saved_qrels = source.read_qrels(source.store() / result["research"]["qrels_artifact"])
    assert len(saved_qrels) == result["research"]["query_count"]
    assert result["research"]["candidates"] == len(tr)
    assert result["research"]["probe_count"] == len(te)
    assert 0 < result["splits"]["calibration_fit"] < result["splits"]["calibration"]
    assert result["research"]["validation_query_count"] == len(va)
    for name in ("genre_tfidf", "retrieval_hybrid", "clustering_kmeans"):
        assert result["models"][name]["splits"] == core.split_summary(tr, va, te)
        assert result["models"][name]["validation_metrics"]
    assert result["research"]["retrieved_unique"]["retrieval_hybrid"] > 0
    ranking = next(chart for chart in result["charts"] if chart["id"] == "ranking")
    assert len(ranking["series"]) == 4
    for series in ranking["series"]:
        assert len(series["points"]) == 5 and all(0 <= v <= 1 for _, v in series["points"])
    assert result["models"]["genre_embeddings"]["micro_f1"] == pytest.approx(dense["genre_lsa"]["micro_f1"])
    assert result["models"]["hit_calibrated"]["threshold"] == 0.5
    assert "cost" not in result["models"]["hit_calibrated"]
    assert api.snapshot()["run_id"] == result["run_id"]
    qrels = tmp_path / "qrels.json"
    monkeypatch.setenv("RADAR_QRELS", str(qrels))
    source.put(
        qrels, [dict(query_app_id=int(te.iloc[0].app_id), relevant_app_ids=[int(tr.iloc[0].app_id)])]
    )
    reranked, info = models.text_models(cat, c["train_end"], c["valid_end"], bundle=bundle)
    assert info["query_count"] == 1
    assert {"retrieval_embeddings", "retrieval_tfidf", "retrieval_lsa", "retrieval_hybrid"} <= reranked.keys()
    source.put(
        qrels, [dict(query_app_id=int(tr.iloc[0].app_id), relevant_app_ids=[int(tr.iloc[0].app_id)])]
    )
    with pytest.raises(ValueError, match="Qrels outside"):
        models.text_models(cat, c["train_end"], c["valid_end"], bundle=bundle)
    source.put(report / "metrics.json", {"test": False, "updated": True})
    with pytest.raises(api.AnalyticsError) as err:
        api.snapshot()
    assert err.value.status == 409
    assert api.snapshot(result["run_id"])["run_id"] == result["run_id"]


def test_retrieval_blas_limit(monkeypatch, tmp_path):
    """Check the actual BLAS limit before multiplying float32 query batches."""
    from scipy.sparse import csr_matrix
    from threadpoolctl import threadpool_info
    from scripts import train

    models = train.notebook_models()
    monkeypatch.setenv("RADAR_ANALYTICS_MODE", "project")
    monkeypatch.delenv("RADAR_QRELS", raising=False)
    monkeypatch.setattr(models.lab, "REPORT", tmp_path)
    monkeypatch.setattr(models.telemetry, "ml_threads", lambda: 20)
    batches = []

    class Queries(np.ndarray):
        def __matmul__(self, other):
            pools = [p for p in threadpool_info() if p["user_api"] == "blas"]
            assert all(p["num_threads"] == 1 for p in pools)
            batches.append(len(self))
            return np.asarray(self) @ other

    rng = np.random.default_rng(42)
    games = pd.DataFrame({"app_id": np.arange(600), "genres": "Action"})
    x = csr_matrix(rng.random((600, 8)))
    v = rng.standard_normal((600, 384), dtype=np.float32)
    result = {}
    info = models.retrieval(
        games[:300], games[450:], x[:300], x[450:], v[:300], v[450:].view(Queries), result, 42,
        validation=(games[300:450], x[300:450], v[300:450].view(Queries)),
    )
    assert sum(batches) == 300
    assert info["query_count"] == info["validation_query_count"] == 150
    assert len(result) == 4
    for row in result.values():
        assert row["ndcg_at_k"] == pytest.approx(1.0)
        assert row["validation_metrics"]["ndcg_at_k"] == pytest.approx(1.0)


def test_embedding_reuse(tmp_path, monkeypatch):
    from scripts import data_store

    path = tmp_path / "encoder"
    path.mkdir()
    marker = path / "modules.json"
    marker.write_text("[]")
    cache = tmp_path / "vectors.npz"
    calls = []

    def encode(texts, path, workers, threads, batch):
        calls.append(texts)
        assert 1 <= workers * threads <= 4
        return [[len(text), 1] for text in texts]

    monkeypatch.setattr(data_store, "_encode_missing", encode)
    monkeypatch.setattr(data_store, "guard", lambda *_: None)
    monkeypatch.setenv("ML_THREADS", "4")
    monkeypatch.setenv("EMBEDDING_WORKERS", "4")
    rows = pd.DataFrame({"app_id": [20, 10], "description": ["play", "battle"]})
    data_store.catalog_vectors(rows, path, cache, save=True)
    again = data_store.catalog_vectors(rows.iloc[::-1], path, cache)
    assert again[:, 0].tolist() == [6, 4] and calls == [["play", "battle"]]
    rows.loc[0, "description"] = "new"
    rows.loc[2] = [30, "explore"]
    assert data_store.catalog_vectors(rows, path, cache)[:, 0].tolist() == [3, 6, 7]
    assert calls[-1] == ["new", "explore"]
    marker.write_text("[{}]")
    data_store.catalog_vectors(rows, path, cache)
    assert calls[-1] == rows.description.tolist()
    cache.write_bytes(b"partial")
    data_store.catalog_vectors(rows, path, cache, save=True)
    assert len(calls) == 4


def test_weighted_resource_usage(monkeypatch, tmp_path):
    import json
    from scripts import telemetry
    from scripts.common import atomic_json

    monkeypatch.setenv("RADAR_HOST_CPUS", "24")
    report, journal = tmp_path / "report.json", tmp_path / "journal.json"
    atomic_json(report, {"hit_baseline": {"pr_auc": 0.1}})
    stages = [
        dict(group="training", name="fit", kind="ml", seconds=3, cpu_available=20,
             cpu_avg_pct=100, vectors_encoded=100),
        dict(group="training", name="publish", kind="storage", seconds=1, cpu_available=20,
             cpu_avg_pct=20, vectors_reused=100),
        dict(group="training", name="write", kind="storage", seconds=0.01, cpu_avg_pct=None),
    ]
    atomic_json(journal, {"run_id": "test", "stages": stages})
    telemetry.publish(report, journal, "test", ["training"])
    stats = json.loads(report.read_text())["spark"]
    assert stats["cpu_avg_pct"] == 80 and stats["cpu_avg_cores"] == 16
    assert stats["cpu_host_pct"] == pytest.approx(100 * 16 / 24)
    assert stats["vectors_encoded"] == stats["vectors_reused"] == 100


def test_training_lives_in_notebook():
    """The CLI, candidate refresh, and backtest must use the notebook definitions."""
    import ast
    import json
    from scripts import train as runner
    from scripts.common import ROOT

    def fit_calls(code):
        return [
            node.lineno for node in ast.walk(ast.parse(code))
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            and node.func.attr in {"fit", "fit_transform", "fit_predict", "partial_fit"}
        ]

    for folder in ("scripts", "airflow/scripts"):
        for path in (ROOT / folder).rglob("*.py"):
            assert not fit_calls(path.read_text(encoding="utf-8")), path

    notebook = json.loads(runner.MODEL_NOTEBOOK.read_text(encoding="utf-8"))
    fitted = {cell["id"] for cell in notebook["cells"]
              if cell["cell_type"] == "code" and fit_calls("".join(cell["source"]))}
    tagged = {cell["id"] for cell in notebook["cells"] if "steam-model" in cell["metadata"].get("tags", [])}
    assert fitted and fitted <= tagged
    definitions = runner.notebook_models()
    for name in ("train_genres", "train_hit", "train_rating", "fit_hit", "fit_rating", "fit_genre_model",
                 "fit_comparisons", "retrieval", "segments", "text_models", "backtest", "demo_train"):
        fn = getattr(definitions, name)
        file, cell_id = fn.__code__.co_filename.rsplit("#", 1)
        assert file == str(runner.MODEL_NOTEBOOK) and cell_id in tagged


def test_background_tasks_only_read_model_definitions(tmp_path, monkeypatch):
    import json
    from scripts import train as runner

    path = tmp_path / "source.ipynb"
    doc = json.loads(runner.MODEL_NOTEBOOK.read_text(encoding="utf-8"))
    extra = {"cell_type": "code", "metadata": {}, "id": "interactive", "source": "raise AssertionError()"}
    doc["cells"].insert(0, extra)
    path.write_text(json.dumps(doc))
    monkeypatch.setattr(runner, "MODEL_NOTEBOOK", path)
    definitions = runner.notebook_models()
    called = []
    for task in ("genres", "hit", "rating"):
        monkeypatch.setattr(definitions, "train_" + task, lambda task=task: called.append(task))
        runner.run_task(task)
    assert called == ["genres", "hit", "rating"]
    with pytest.raises(ValueError, match="Unknown notebook task"):
        runner.run_task("publish")
    extra["metadata"]["tags"] = ["steam-model"]
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="expected only imports"):
        runner.notebook_models()
