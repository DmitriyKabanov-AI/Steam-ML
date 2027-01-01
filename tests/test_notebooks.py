"""Execute the five consolidated notebooks in separate kernels and verify outputs."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import nbformat
import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from scripts.analytics import output, put, read, require_notebooks_complete, work
from scripts.common import ROOT

EXPECTED = {
    "00": {"source_rows"},
    "01": {"years_0"},
    "02": {"review_hist", "wilson_hist"},
    "03": {"genres_f1"},
    "04": {"hit_prevalence", "shap_hit"},
    "05": {"rating_error", "shap_rating"},
    "06": {"shap_hit", "shap_rating", "market_trend"},
    "07": {"storage"},
    "01_data_quality": {"missing", "source_rows"},
    "02_features_drift": {"drift", "shap_rating", "shap_hit"},
    "03_models_compare": {
        "roc_curve",
        "pr_curve",
        "confusion",
        "prediction",
        "genres_f1",
        "rating_error",
        "ranking",
        "clusters", "clusters_clustering_gmm", "genre_support",
        "retrieval_coverage", "rating_residuals", "market_share",
        "market_trend",
    },
    "04_backtest": {"fold_hit", "fold_rating", "fold_genre"},
    "05_calibration_threshold_cost": {"calibration_curve", "threshold_cost", "business"},
    "06_forecast_business_impact": {"time_hit", "time_rating", "business"},
}


def execute() -> None:
    from scripts.api import app

    base = output() / "notebooks"
    base.mkdir(parents=True, exist_ok=True)
    paths = sorted((ROOT / "models/notebooks").glob("*.ipynb"))
    sections = [key for key in EXPECTED if "_" in key]
    steps = {
        "00_download_data": [],
        "01_data_preparation": ["00", "01", "02"],
        "02_model_training": ["03", "04", "05"],
        "03_evaluation_analytics": ["06", *sections],
        "04_cleanup_datasets": ["07"],
    }
    assert [path.stem for path in paths] == list(steps)
    env = {
        **os.environ,
        "RADAR_ROOT": str(ROOT),
        "RADAR_CHECK_DIR": str(output().resolve()),
        "RADAR_ANALYTICS_MODE": "synthetic",
        "RADAR_COST_FP": "1",
        "RADAR_COST_FN": "4",
        "MPLBACKEND": "Agg",
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "ML_THREADS": "2",
        "PYTHONPATH": str(ROOT) + os.pathsep + os.getenv("PYTHONPATH", ""),
    }
    items = []
    mappings = {}
    with tempfile.TemporaryDirectory() as tmp:
        for path in paths:
            if path.stem.startswith("04_"):
                # Only preview storage. Never confirm deletion during a test run.
                note = nbformat.read(path, as_version=4)
                preview = next(i for i, cell in enumerate(note.cells)
                               if cell.cell_type == "code" and "confirmation = input(" in cell.source)
                note.cells = note.cells[:preview]
                path = Path(tmp) / path.name
                nbformat.write(note, path)
            print("EXECUTE", path.name, flush=True)
            command = [
                sys.executable,
                "-m",
                "nbconvert",
                "--execute",
                "--to",
                "notebook",
                "--ExecutePreprocessor.timeout=360",
                "--ExecutePreprocessor.kernel_name=python3",
                "--output-dir",
                tmp,
                str(path),
            ]
            if os.getenv("RADAR_NOTEBOOK_ENGINE") == "papermill":
                command = [
                    sys.executable,
                    str(ROOT / "tests/local_papermill.py"),
                    str(path),
                    str(Path(tmp) / path.name),
                ]
            result = subprocess.run(
                command,
                env=env,
                cwd=ROOT,
                timeout=600,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
            if result.returncode:
                raise AssertionError(result.stdout[-6000:])
            note = nbformat.read(Path(tmp) / path.name, as_version=4)
            cells = [c for c in note.cells if c.cell_type == "code"]
            assert cells and all(
                c.execution_count is not None and not any(o.output_type == "error" for o in c.outputs)
                for c in cells
            )
            ids = set()
            for step in steps[path.stem]:
                record = read(base / "records" / f"{step}.json")
                assert record["step"] == step and record["source"] == "synthetic"
                figures = record["charts"]
                step_ids = {r["id"] for r in figures}
                assert step_ids >= EXPECTED[step], (step, step_ids)
                ids.update(step_ids)
                for rec in figures:
                    dest = base / rec["path"]
                    assert hashlib.sha256(dest.read_bytes()).hexdigest() == rec["sha256"]
                    with Image.open(dest) as im:
                        assert im.width >= 600 and im.height >= 300 and np.asarray(im.convert("L")).std() > 3
                    if rec["id"] in mappings:
                        assert rec["series"] == mappings[rec["id"]], rec["id"]
                    mappings[rec["id"]] = rec["series"]
            items.append(
                dict(
                    name=path.name, code_cells=len(cells), executed=len(cells), errors=0, charts=sorted(ids)
                )
            )
    with TestClient(app) as api:
        res = api.get("/api/v1/metrics")
        assert res.status_code == 200
        snap = res.json()
        diffs = []
        for spec in snap["charts"]:
            assert spec["id"] in mappings, spec["id"]
            for a, b in zip(mappings[spec["id"]], spec["series"], strict=True):
                assert a["name"] == b["name"]
                for x, y in zip(a["points"], b["points"], strict=True):
                    assert len(x) == len(y)
                    for left, right in zip(x, y):
                        if isinstance(left, str):
                            assert left == right
                        else:
                            diffs.append(abs(left - right))
        receipt = require_notebooks_complete()
        assert receipt["run_id"] == snap["run_id"] and set(receipt["steps"]) == set(sections)
        assert (work() / "raw").is_dir() and (work() / "processed").is_dir()
        for step in sections:
            observed = read(base / "records" / f"{step}.numbers.json")
            for key, v in observed.items():
                model, metric = key.split(".", 1)
                diffs.append(abs(snap["models"][model][metric] - v))
        assert len(diffs) > 0 and max(diffs) <= 1e-6
        manifest = dict(
            engine=os.getenv("RADAR_NOTEBOOK_ENGINE", "nbconvert"),
            source=snap["source"],
            run_id=snap["run_id"],
            dataset_version=snap["dataset_version"],
            notebooks=items,
            unique_charts=len(mappings),
            numeric_comparisons=len(diffs),
            max_abs_error=max(diffs),
            tolerance=1e-6,
        )
        put(base / "manifest.json", manifest)
        print(json.dumps({k: v for k, v in manifest.items() if k != "notebooks"}), flush=True)


def test_notebooks(monkeypatch, tmp_path):
    monkeypatch.setenv("RADAR_CHECK_DIR", str(tmp_path))
    monkeypatch.setenv("RADAR_ANALYTICS_MODE", "synthetic")
    execute()


if __name__ == "__main__":
    os.environ["RADAR_ANALYTICS_MODE"] = "synthetic"
    execute()
