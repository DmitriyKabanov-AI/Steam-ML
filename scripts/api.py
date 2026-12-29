"""Steam Launch Radar: read-only serving API.

Serves the single-page dashboard, the analytics routes (attached from
utils.analytics.api as /api/v1/*, /ready, /metrics) and the original
mart/search/live-scoring endpoints. No training and no writes at request time.

Run: uvicorn scripts.api:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import json
import math
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from utils.analytics.api import attach
from utils.analytics.core import FEATURES, matrix
from utils.common import ART, REPORT, ROOT, client
from utils.search import encoder, search as vector_search

FRONTEND = ROOT / "frontend"
BUNDLE = ART / "bundle.joblib"
HISTORY = ART / "prediction_history.parquet"
ENCODER_OK = ART / "encoder" / "modules.json"

app = FastAPI(title="Steam Launch Radar", version="1.0")
attach(app)  # /api/v1/*, /ready, /metrics


# --- serving artifacts ------------------------------------------------------


@lru_cache(maxsize=1)
def bundle() -> dict[str, Any]:
    return joblib.load(BUNDLE)


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "model_ready": BUNDLE.is_file(),
        "prediction_history_ready": HISTORY.is_file(),
        "local_encoder_ready": ENCODER_OK.is_file(),
    }


# --- live scoring -----------------------------------------------------------


class PredictIn(BaseModel):
    description: str = ""
    genres: str = ""
    price: float = 0.0
    developers: str = ""
    publishers: str = ""
    release_date: str = Field(default_factory=lambda: date.today().isoformat())


def wilson(p: float, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson score interval for a predicted hit share."""
    n = max(int(n), 1)
    denom = 1 + z * z / n
    centre = p + z * z / (2 * n)
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (centre - margin) / denom, (centre + margin) / denom


@app.post("/predict")
def predict(body: PredictIn) -> dict[str, Any]:
    if not BUNDLE.is_file():
        raise HTTPException(503, "Модель не опубликована: запустите обучение и публикацию артефактов")
    b = bundle()
    row = pd.DataFrame(
        [
            {
                "description": body.description,
                "genres": body.genres,
                "price": body.price,
                "developers": body.developers,
                "publishers": body.publishers,
                "release_date": body.release_date,
            }
        ]
    )
    x = matrix(row)
    raw = b["classifier"].predict(x, prediction_type="RawFormulaVal").reshape(-1, 1)
    hit = float(b["calibrator"].predict_proba(raw)[0, 1])
    rating = float(np.clip(b["regressor"].predict(x)[0], 0.0, 1.0))
    low, high = wilson(hit, b.get("config", {}).get("hit_min_reviews", 500))

    genres: list[str] = []
    try:
        pred = np.asarray(b["genre_model"].predict([body.description])).reshape(-1)
        genres = [str(t) for t, v in zip(b["genre_labels"], pred) if v]
    except Exception:
        pass

    shap: dict[str, Any] = {}
    try:
        sv = np.asarray(b["classifier"].get_feature_importance(type="ShapValues", data=x))[0]
        base, contrib = float(sv[-1]), sv[:-1]
        top = sorted(zip(FEATURES, contrib), key=lambda kv: -abs(kv[1]))[:10]
        shap = {"base_value": base, "values": {f: float(v) for f, v in top}}
    except Exception:
        pass

    return {
        "hit_probability": hit,
        "wilson_low": low,
        "wilson_high": high,
        "rating": rating,
        "genres": genres,
        "shap": shap,
    }


# --- vector search ----------------------------------------------------------


@app.get("/search")
def search_games(q: str = Query(..., min_length=1), k: int = Query(10, ge=1, le=100)) -> list[dict[str, Any]]:
    vec = encoder().encode([q], normalize_embeddings=True)[0]
    return vector_search(client(), vec, k=k)


@app.get("/lookup")
def lookup(q: str = Query(..., min_length=1), k: int = Query(10, ge=1, le=100)) -> list[dict[str, Any]]:
    return client().query(
        "SELECT app_id, name, genres, release_date FROM marts.embeddings "
        "WHERE positionCaseInsensitive(name, {q:String}) > 0 "
        "ORDER BY release_date DESC LIMIT {k:UInt32}",
        parameters={"q": q, "k": k},
    ).named_results()


@app.get("/similar/{app_id}")
def similar(app_id: int, k: int = Query(10, ge=1, le=100)) -> list[dict[str, Any]]:
    ch = client()
    rows = ch.query(
        "SELECT embedding FROM marts.embeddings WHERE app_id = {a:UInt64}",
        parameters={"a": app_id},
    ).result_rows
    if not rows:
        raise HTTPException(404, "Игра не найдена в поисковом индексе")
    return vector_search(ch, rows[0][0], k=k, exclude=app_id)


# --- marts ------------------------------------------------------------------


def ch_rows(sql: str, parameters: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    try:
        return client().query(sql, parameters=parameters or {}).named_results()
    except Exception as exc:
        raise HTTPException(503, f"ClickHouse недоступен или запрос не выполнен: {exc}") from exc


@app.get("/trends")
def trends() -> list[dict[str, Any]]:
    return ch_rows("SELECT * FROM marts.genre_year ORDER BY year DESC, releases DESC LIMIT 500")


@app.get("/developers")
def developers() -> list[dict[str, Any]]:
    try:
        return ch_rows("SELECT * FROM marts.developers ORDER BY releases DESC LIMIT 100")
    except HTTPException:
        return ch_rows("SELECT * FROM marts.developers LIMIT 100")


# --- dashboard --------------------------------------------------------------


@app.get("/dashboard/overview")
def dashboard_overview() -> dict[str, Any]:
    out = ch_rows(
        "SELECT count() AS games, avg(hit) AS hit_share, "
        "min(release_date) AS first_release, max(release_date) AS last_release, "
        "sum(n_reviews) AS reviews FROM core.games"
    )[0]
    profile = REPORT / "profile.json"
    if profile.is_file():
        out["profile"] = json.loads(profile.read_text(encoding="utf-8"))
    return out


@app.get("/dashboard/market")
def dashboard_market() -> dict[str, Any]:
    return {
        "annual": ch_rows(
            "SELECT toYear(release_date) AS year, count() AS releases, avg(hit) AS hit_share "
            "FROM core.games GROUP BY year ORDER BY year"
        ),
        "genres": ch_rows("SELECT * FROM marts.genre_saturation"),
        "top_developers": developers(),
    }


@app.get("/dashboard/metrics")
def dashboard_metrics() -> dict[str, Any]:
    p = REPORT / "metrics.json"
    if not p.is_file():
        raise HTTPException(404, "Нет опубликованных метрик (запустите ноутбук аналитики)")
    return json.loads(p.read_text(encoding="utf-8"))


@app.get("/dashboard/shap/{task}")
def dashboard_shap(task: str):
    if task not in ("hit", "rating"):
        raise HTTPException(404, "Неизвестная задача")
    p = REPORT / f"shap_{task}.png"
    if not p.is_file():
        raise HTTPException(404, "SHAP-изображение не найдено")
    return FileResponse(p)


# --- single-page frontend (must stay the last routes: catch-all) -------------


def _index() -> Path:
    for base in (FRONTEND / "dist", FRONTEND / "src"):
        p = base / "index.html"
        if p.is_file():
            return p
    return FRONTEND / "src" / "index.html"


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(_index())


@app.get("/{full_path:path}", include_in_schema=False)
def spa(full_path: str):
    root = FRONTEND.resolve()
    for base in (FRONTEND / "dist", FRONTEND / "src"):
        candidate = (base / full_path).resolve()
        if candidate.is_file() and root in candidate.parents:
            return FileResponse(candidate)
    return FileResponse(_index())
