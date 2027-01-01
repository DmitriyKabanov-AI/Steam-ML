"""Offline regression checks; run from repository root: python -m scripts.selfcheck."""
from __future__ import annotations

import importlib
import io
import json
import os
import sqlite3
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch, Mock

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from scripts import analytics as a, analytics_metrics as m, api, common, data_store, ingest, steam_client, telemetry, train


class Checks(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.addCleanup(self.temp.cleanup)

    def test_imports(self):
        for name in ("analytics", "analytics_metrics", "api", "common", "data_store", "ingest",
                     "notebook_workflow", "run_steam_refresh", "steam_client", "sync_steam_reviews",
                     "telemetry", "train", "transform"):
            with self.subTest(name=name):
                self.assertIsNotNone(importlib.import_module("scripts." + name))

    def test_default_config(self):
        with patch.dict(os.environ, {}, clear=True), patch.object(common, "ROOT", self.root):
            self.assertEqual(common.config(), common.DEFAULT_CONFIG)
            os.environ["RADAR_MODE"] = "full"
            self.assertEqual(common.config()["mode"], "full")
            self.assertEqual(common.DEFAULT_CONFIG["mode"], "sample")

    def test_external_config(self):
        p = self.root / "config.yaml"
        p.write_text("""mode: sample
seed: 42
sample_percent: 5
train_end: '2021-01-01'
valid_end: '2022-01-01'
review_snapshot: '2024-01-01'
complete_review_coverage: false
horizon_days: 90
hit_min_reviews: 500
hit_min_positive: 0.8
min_rating_reviews: 1
embedding_model: encoder
hf_revision: ''
review_dataset: kieranpoc/steam-reviews
""")
        with patch.dict(os.environ, {"RADAR_CONFIG": str(p), "SAMPLE_PERCENT": "12", "HORIZON_DAYS": "60",
                                     "HIT_MIN_REVIEWS": "250", "HIT_MIN_POSITIVE": ".7",
                                     "COMPLETE_REVIEW_COVERAGE": "true"}, clear=True):
            c = common.config()
            self.assertEqual((c["sample_percent"], c["horizon_days"], c["hit_min_reviews"], c["hit_min_positive"]),
                             (12, 60, 250, .7))
            self.assertTrue(c["complete_review_coverage"])
            os.environ["HORIZON_DAYS"] = "0"
            with self.assertRaises(ValueError):
                common.config()

    def test_temporal_history_and_matrix(self):
        hist = pd.DataFrame({"release_date": pd.to_datetime(["2020-01-01", "2020-03-01", "2020-04-01"]),
                             "label_available": pd.to_datetime(["2020-02-01", "2020-04-01", "2020-05-01"]),
                             "developers": ["Studio"]*3, "publishers": ["P"]*3, "genres": ["Action"]*3,
                             "rating": [.7, .9, .8], "hit": [1, 0, 1]})
        row = pd.DataFrame([{"release_date": "2020-04-01", "description": "abc", "developers": "studio",
                             "publishers": "P", "genres": "Action", "windows": "true", "mac": "false"}])
        res = m.prediction_history(row, hist)
        self.assertEqual(res.developers_past.iloc[0], 2)
        self.assertAlmostEqual(res.developers_mean_rating.iloc[0], .7)
        self.assertEqual(res.developers_hit_rate.iloc[0], 1)
        self.assertEqual(res.developers_days_since.iloc[0], 31)
        mat = m.matrix(res)
        self.assertEqual(list(mat.columns), m.FEATURES)
        self.assertEqual((mat.windows.iloc[0], mat.mac.iloc[0]), (1, 0))

    def test_metrics_and_threshold(self):
        self.assertEqual(m.binary([0, 1], [.1, .9])["f1"], 1)
        self.assertEqual(m.regression([0., .5], [0., .5])["mae"], 0)
        choice = m.policy([0, 0], [1., 1.], (1., 0.))
        self.assertEqual(choice["validation_cost"], 0)
        self.assertEqual(m.binary([0, 0], [1., 1.], choice["threshold"])["confusion_matrix"], [[2, 0], [0, 0]])
        self.assertEqual(m.ranking([[1, 2]], [{1}], 2)["recall_at_k"], 1)

    def test_synthetic_labels_and_history(self):
        c = dict(seed=42, horizon_days=90, hit_min_reviews=500, hit_min_positive=.8,
                 min_rating_reviews=1, review_snapshot="2024-01-01",
                 train_end="2021-01-01", valid_end="2022-01-01", complete_review_coverage=True, mode="synthetic")
        with patch.dict(os.environ, {"RADAR_ANALYTICS_MODE":"synthetic", "RADAR_CHECK_DIR": str(self.root)}), patch.object(a, "settings", return_value=c):
            a.generate(a.work() / "raw", c, size=250)
            a.prepare()
            df, cat = a.load()
            self.assertEqual(len(cat), 250)
            self.assertEqual(len(df), 250)
            self.assertGreater(a.verify_history(df), 0)
            self.assertEqual(a.read(a.work()/"review_dedup.json")["conflicting_ids"], 0)
            tr, va, te = m.split(df, c["train_end"], c["valid_end"])
            self.assertTrue(tr.label_available.max() < pd.Timestamp(c["train_end"]))
            self.assertTrue(va.label_available.max() < pd.Timestamp(c["valid_end"]))
            self.assertTrue(te.release_date.min() >= pd.Timestamp(c["valid_end"]))

    def test_api_contract(self):
        with patch.object(api, "REPORT", self.root):
            (self.root/"metrics.json").write_text(json.dumps({"hit_calibrated":{"pr_auc":.25},"spark":{"total_seconds":1}}))
            client = TestClient(api.app)
            r = client.get("/dashboard/metrics")
            self.assertEqual(r.status_code, 200)
            self.assertEqual(r.json()["metrics"]["hit_calibrated"]["pr_auc"], .25)
            self.assertEqual(r.json()["metrics"]["spark"]["total_seconds"], 1)
            self.assertEqual(client.post("/predict", json={"release_date":"not a date"}).status_code, 422)
            self.assertEqual(client.post("/predict", json={"price":-1}).status_code, 422)
            self.assertEqual(client.get("/api/v1/unknown").status_code, 404)
        with self.assertRaises(Exception):
            api._min_sim("NaN")
        with self.assertRaises(Exception):
            data_store._filters(pd.Timestamp("2022-01-01"), pd.Timestamp("2021-01-01"))

    def test_prediction_contract(self):
        marker = self.root/"file"
        marker.touch()
        cat = Mock()
        cat.predict.return_value = np.array([0.3])
        cat.get_feature_importance.return_value = np.zeros((1, len(m.FEATURES)+1))
        cal = Mock()
        cal.predict_proba.return_value = np.array([[.4,.6]])
        reg = Mock()
        reg.predict.return_value = np.array([.7])
        reg.get_feature_importance.return_value = np.zeros((1,len(m.FEATURES)+1))
        genre = Mock()
        genre.predict.return_value = np.array([[1,0]])
        enc = Mock()
        enc.encode.return_value = np.zeros((1,384))
        hist = pd.DataFrame({"release_date": ["2019-01-01"],"label_available":["2019-04-01"],
                             "developers":["S"],"publishers":["P"],"genres":["Action"],"rating":[.7],"hit":[1]})
        b = {"classifier":cat,"calibrator":cal,"regressor":reg,"genre_model":genre,
             "genre_labels":SimpleNamespace(classes_=["Action","Puzzle"])}
        with patch.object(api,"BUNDLE",marker),patch.object(api,"HISTORY",marker),patch.object(api,"ENCODER_OK",marker),patch.object(api,"bundle",return_value=b),patch.object(api,"history_frame",return_value=hist),patch.object(api,"encoder",return_value=enc),patch.dict(sys.modules,{"catboost":SimpleNamespace(Pool=lambda x,**kw:x)}):
            r=TestClient(api.app).post("/predict",json={"release_date":"2020-01-01","description":"abc","genres":"Action","developers":"S"})
            self.assertEqual(r.status_code,200,r.text)
            self.assertEqual(r.json()["genres"],["Action"])
            self.assertEqual(r.json()["hit_probability"],.6)
            self.assertIsNone(r.json()["wilson_low"])
            self.assertEqual(len(r.json()["hit_factors"]),10)
            self.assertEqual(cat.predict.call_args.args[0].developers_past.iloc[0],1)

    def test_remote_range(self):
        payload=io.BytesIO()
        with zipfile.ZipFile(payload,"w") as z:
            z.writestr("a.csv","id,value\n1,ok\n")
        content=payload.getvalue()
        class Reply:
            status_code=206
            def __init__(self,start,end):
                self.headers={"Content-Range":f"bytes {start}-{end}/{len(content)}","ETag":"test"}
                self.data=content[start:end+1]
            def __enter__(self): return self
            def __exit__(self,*args): return False
            def iter_content(self,chunk_size): yield self.data
        class Session:
            def get(self,url,headers,**kwargs):
                start,end=map(int,headers["Range"].split("=")[1].split("-"))
                return Reply(start,end)
        # HTTP is entirely mocked; requests is only needed for its exception classes.
        with patch.dict(sys.modules,{"requests":SimpleNamespace(RequestException=OSError,ConnectionError=ConnectionError)}):
            with ingest.RemoteZip("https://example.invalid",Session(),block=32) as remote, zipfile.ZipFile(remote) as z:
                self.assertEqual(z.read("a.csv"),b"id,value\n1,ok\n")

    def test_steam_cache(self):
        w=self.root/"work"; w.mkdir()
        (w/"probe.json").write_text(json.dumps({"verified":[1,2]}))
        db_file=w/"counts.sqlite"
        with sqlite3.connect(db_file) as db:
            db.execute("CREATE TABLE queue(app_id INTEGER PRIMARY KEY,start_ts INTEGER,end_ts INTEGER,n_reviews INTEGER,n_positive INTEGER,observed_at TEXT,error TEXT)")
            db.executemany("INSERT INTO queue VALUES(?,?,?,?,?,?,?)",[(1,0,90*86400,10,8,"now",None),(2,0,90*86400,None,None,"now","unknown"),(3,0,60*86400,4,3,"now",None)])
        with patch.object(steam_client,"STATE",self.root/"state"),patch.object(steam_client,"guard",return_value=100):
            self.assertEqual(steam_client.save_counts(w),1)
            with sqlite3.connect(db_file) as db:
                db.execute("UPDATE queue SET n_reviews=NULL,n_positive=NULL,observed_at=NULL,error=NULL")
            self.assertEqual(steam_client.reuse_counts(w),1)
            with sqlite3.connect(db_file) as db:
                self.assertEqual(db.execute("SELECT n_reviews FROM queue WHERE app_id=1").fetchone()[0],10)
                self.assertIsNone(db.execute("SELECT n_reviews FROM queue WHERE app_id=2").fetchone()[0])

    def test_evaluate_report(self):
        metrics={}
        for name in ("genre_tfidf","genre_embeddings"):
            metrics[name]={"micro_f1":.5,"macro_f1":.4,"hamming_loss":.1}
        for name in ("hit_baseline","hit_uncalibrated","hit_calibrated"):
            metrics[name]={"pr_auc":.2,"roc_auc":.5,"f1":.1,"brier":.2}
        for name in ("rating_baseline","rating_model"):
            metrics[name]={"mae":.2,"rmse":.3,"r2":.1}
        common.atomic_json(self.root/"metrics.json",metrics)
        for task in ("hit","rating"):
            (self.root/f"shap_{task}.png").write_bytes(b"fixture")
        with patch.object(train,"REPORT",self.root):
            train.evaluate()
        self.assertIn("rating_model | mae | 0.200000",(self.root/"metrics.md").read_text())

    def test_telemetry(self):
        journal=self.root/"journal.json"
        report=self.root/"metrics.json"
        common.atomic_json(report,{"hit_calibrated":{"pr_auc":.2}})
        with telemetry.scope(journal,"test","unit"):
            with telemetry.measure("test","test","ml"):
                telemetry.rows(12,"rows")
        telemetry.publish(report,journal,"test",["unit"])
        self.assertEqual(json.loads(report.read_text())["spark"]["stages"][0]["rows"],12)


if __name__ == "__main__":
    unittest.main(verbosity=2)
