"""Generate completely independent inputs, refit, then compare with the notebook run."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from scripts.api import snapshot
from scripts.analytics import is_demo, output, put, read
from scripts.common import ROOT


def numbers(v: Any, path: str = "") -> dict[str, float]:
    if isinstance(v, dict):
        # Wall-clock timings vary across runs even for identical predictions.
        return {
            k: n for key, value in v.items()
            if key not in {"train_seconds", "vectorizer_fit_seconds"}
            for k, n in numbers(value, path + "/" + key).items()
        }
    if isinstance(v, list):
        return {k: n for i, value in enumerate(v) for k, n in numbers(value, f"{path}/{i}").items()}
    return {path: float(v)} if isinstance(v, (int, float)) else {}


def verify() -> None:
    if not is_demo():
        raise ValueError("This test runs only on synthetic data")
    manifest = read(output() / "notebooks/manifest.json")
    earlier = snapshot(manifest["run_id"])
    with tempfile.TemporaryDirectory() as tmp:
        env = {
            **os.environ,
            "RADAR_CHECK_DIR": tmp,
            "RADAR_COST_FP": "1",
            "RADAR_COST_FN": "4",
            "ML_THREADS": "2",
        }
        subprocess.run(
            [sys.executable, "-m", "scripts.analytics"], cwd=ROOT, env=env, check=True, timeout=600
        )
        base = Path(tmp) / "synthetic/analytics"
        latest = read(base / "latest.json")["run_id"]
        other = read(base / "runs" / f"{latest}.json")
    assert latest != earlier["run_id"]
    assert earlier["dataset_version"] == other["dataset_version"]
    diffs = []
    for field in ("models", "drift", "backtest", "forecast", "timeline", "market", "dq", "research"):
        a, b = [numbers(run[field]) for run in (earlier, other)]
        assert a.keys() == b.keys(), field
        diffs.extend(abs(a[k] - b[k]) for k in a)
    assert np.isfinite(diffs).all() and max(diffs) <= 1e-6
    result = dict(
        source=earlier["source"],
        dataset_version=earlier["dataset_version"],
        original=earlier["run_id"],
        repeat=latest,
        comparisons=len(diffs),
        max_abs_error=max(diffs),
        tolerance=1e-6,
    )
    put(output() / "checks/reproduce.json", result)
    print(result)


if __name__ == "__main__":
    verify()
