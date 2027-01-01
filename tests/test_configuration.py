"""Defaults, Compose interpolation and compatibility with prepared datasets."""

import hashlib
import json
import os
import re
import shlex
from unittest.mock import patch

import pytest
import yaml

from scripts import common, notebook_workflow as workflow


@pytest.fixture(autouse=True)
def clean_environment():
    # Ignore the developer's production credentials, paths and split overrides.
    with patch.dict(os.environ, {}, clear=True):
        yield


def test_builtin_defaults(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "ROOT", tmp_path)
    assert common.config() == {
        "mode": "sample",
        "seed": 42,
        "sample_percent": 5,
        "train_end": "2022-01-01",
        "valid_end": "2023-01-01",
        "review_snapshot": "",
        "complete_review_coverage": False,
        "horizon_days": 90,
        "hit_min_reviews": 500,
        "hit_min_positive": 0.8,
        "min_rating_reviews": 1,
        "review_dataset": "kieranpoc/steam-reviews",
        "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
        "hf_revision": "",
    }
    settings = common.config()
    settings["seed"] = -1
    assert common.config()["seed"] == 42


def test_overrides(monkeypatch):
    monkeypatch.setenv("RADAR_MODE", "full")
    monkeypatch.setenv("SAMPLE_PERCENT", "12")
    monkeypatch.setenv("HIT_MIN_POSITIVE", ".7")
    monkeypatch.setenv("REVIEW_SNAPSHOT", "2023-11-03")
    monkeypatch.setenv("COMPLETE_REVIEW_COVERAGE", "true")
    monkeypatch.setenv("HF_REVISION", "rev")
    assert common.config() == dict(
        common.DEFAULT_CONFIG,
        mode="full",
        sample_percent=12,
        hit_min_positive=0.7,
        review_snapshot="2023-11-03",
        complete_review_coverage=True,
        hf_revision="rev",
    )


@pytest.mark.parametrize(
    "name,value",
    [
        ("RADAR_MODE", "test"),
        ("SEED", "-1"),
        ("SAMPLE_PERCENT", "101"),
        ("HORIZON_DAYS", "0"),
        ("HIT_MIN_POSITIVE", "nan"),
        ("MIN_RATING_REVIEWS", "0"),
        ("COMPLETE_REVIEW_COVERAGE", "maybe"),
        ("RADAR_VALID_END", "2022-01-01"),
        ("REVIEW_SNAPSHOT", "2024-02-31"),
    ],
)
def test_invalid_config(monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError):
        common.config()


def test_runtime_services_share_defaults():
    compose = yaml.safe_load((common.ROOT / "docker-compose.yml").read_text())
    for name in ("engine", "notebook", "airflow", "api"):
        env = compose["services"][name]["environment"]
        assert "RADAR_CONFIG" not in env and "SPARK_CONF_DIR" not in env
        assert env["SPARK_LOCAL_DIRS"] == "/app/spark-state/notebook-tmp"
        args = shlex.split(env["PYSPARK_SUBMIT_ARGS"])
        assert args[-1] == "pyspark-shell"
        assert "spark.sql.session.timeZone=UTC" in args
        assert "spark.ui.showConsoleProgress=false" in args
        defaults = {}
        for key, value in env.items():
            match = re.fullmatch(r"\$\{\w+:-(.*)\}", str(value))
            if match:
                defaults[key] = match[1]
        with patch.dict(os.environ, defaults):
            assert common.config() == common.DEFAULT_CONFIG, name


def test_resume_and_reject_changed_config(tmp_path, monkeypatch):
    for name, filename in (
        ("LOCK", "run.lock"),
        ("STATE", "run.json"),
        ("TELEMETRY", "metrics.json"),
    ):
        monkeypatch.setattr(workflow, name, tmp_path / filename)
    calls = []
    monkeypatch.setattr(
        workflow, "_call", lambda module, args, env: calls.append((module, args))
    )
    monkeypatch.setenv("SPARK_LOCAL_DIRS", str(tmp_path / "scratch"))
    state = dict(
        created="2026-12-17",
        mode="full",
        snapshot="2023-11-03",
        coverage=False,
        train_end="2021-01-01",
        valid_end="2022-01-01",
        completed=["ingest", "profile"],
    )
    baseline = dict(
        common.config(),
        mode="full",
        review_snapshot=state["snapshot"],
        train_end=state["train_end"],
        valid_end=state["valid_end"],
    )
    digest = hashlib.sha256(json.dumps(baseline, sort_keys=True).encode()).hexdigest()
    assert workflow._env(state)["SPARK_LOCAL_DIRS"] == str(tmp_path / "scratch")
    workflow._write(state)
    workflow.run("transform")
    saved = workflow.status()
    assert saved["effective_config_sha256"] == digest
    assert "config_sha256" not in saved
    # The previous release wrote both digests. Only the effective values affect training.
    workflow._write(dict(saved, config_sha256="legacy-file-hash"))
    workflow.run("load")
    assert calls == [
        ("scripts.transform", ["--skip-profile"]),
        ("scripts.data_store", ["load"]),
    ]
    monkeypatch.setenv("HORIZON_DAYS", "60")
    with pytest.raises(RuntimeError, match="Configuration changed"):
        workflow.run("genres")
    assert len(calls) == 2
