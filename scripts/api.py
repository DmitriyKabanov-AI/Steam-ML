"""Steam Launch Radar: read-only serving API.

Serves the single-page dashboard, the analytics routes (attached from
utils.analytics.api as /api/v1/*, /ready, /metrics) and the original
mart/search/live-scoring endpoints. No training and no writes at request time.

Frontend contract (frontend/src):
  GET  /health                      -> {status, model_ready, prediction_history_ready, local_encoder_ready}
  GET  /dashboard/overview          -> live counts + profile.json + review_policy.json + label_summary
  GET  /dashboard/market            -> {annual, genres, saturation, developers}
  GET  /dashboard/search-bounds     -> {min_year, max_year}   (year-picker bounds)
  GET  /dashboard/metrics           -> docs/reports/metrics.json
  GET  /dashboard/shap/{task}       -> docs/reports/shap_{task}.png
  GET  /search?q=&k=  /lookup?q=&k=  /similar/{app_id}?k=
  POST /predict                     -> hit probability, Wilson interval, rating, genres, SHAP
  GET  /trends  /developers         -> legacy mart endpoints

Run: uvicorn scripts.api:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import calendar
import json
import math
import traceback
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from utils.analytics.api import attach
from utils.analytics.core import FEATURES, matrix
from utils.common import ART, REPORT, ROOT, client, config
from utils.search import encoder, examples as catalog_examples, lookup_query, search as vector_search

FRONTEND = ROOT / "frontend"
BUNDLE = ART / "bundle.joblib"
HISTORY = ART / "prediction_history.parquet"
ENCODER_OK = ART / "encoder" / "modules.json"

app = FastAPI(title="Steam Launch Radar", version="1.0")
attach(app)  # /api/v1/*, /ready, /metrics


@app.exception_handler(Exception)
async def unhandled(request: Request, exc: Exception) -> JSONResponse:
    traceback.print_exc()
    return JSONResponse(status_code=500, content={"error": {"code": "internal", "message": str(exc)}})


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
    categories: str = ""
    languages: str = ""
    required_age: float = 0.0
    windows: bool = True
    mac: bool = False
    linux: bool = False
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
                "categories": body.categories,
                "languages": body.languages,
                "required_age": body.required_age,
                "windows": body.windows,
                "mac": body.mac,
                "linux": body.linux,
                "release_date": body.release_date,
            }
        ]
    )
    x = matrix(row)
    raw = b["classifier"].predict(x, prediction_type="RawFormulaVal").reshape(-1, 1)
    hit = float(b["calibrator"].predict_proba(raw)[0, 1])
    rating = float(np.clip(b["regressor"].predict(x)[0], 0.0, 1.0))
    low, high = wilson(hit, (b.get("config") or {}).get("hit_min_reviews", 500))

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


def _expand_bound(key: str | None, is_start: bool) -> date | None:
    """YearPicker range keys: 'YYYY' | 'YYYY-MM' | 'YYYY-MM-DD' -> inclusive Date bound."""
    if not key:
        return None
    parts = str(key).split("-")
    try:
        if len(parts) == 1:
            y = int(parts[0])
            return date(y, 1, 1) if is_start else date(y, 12, 31)
        if len(parts) == 2:
            y, m = int(parts[0]), int(parts[1])
            return date(y, m, 1) if is_start else date(y, m, calendar.monthrange(y, m)[1])
        return date.fromisoformat(str(key))
    except ValueError:
        return None


def _min_sim(value: str | None) -> float | None:
    """Accepts '0.2' or percent '20'."""
    if value in (None, ""):
        return None
    v = float(value)
    return v / 100.0 if v > 1 else v


@app.get("/search")
def search_games(
    q: str = Query(..., min_length=1),
    k: int = Query(10, ge=1, le=100),
    from_: str | None = Query(None, alias="from"),
    to: str | None = Query(None),
    genres: str | None = Query(None),
    min_similarity: str | None = Query(None),
) -> list[dict[str, Any]]:
    vec = encoder().encode([q], normalize_embeddings=True)[0]
    return list(
        vector_search(
            client(),
            vec,
            k=k,
            date_from=_expand_bound(from_, True),
            date_to=_expand_bound(to, False),
            genres=genres,
            min_similarity=_min_sim(min_similarity),
        )
    )


@app.get("/lookup")
def lookup(
    q: str = Query(..., min_length=1),
    k: int = Query(10, ge=1, le=100),
    from_: str | None = Query(None, alias="from"),
    to: str | None = Query(None),
    genres: str | None = Query(None),
) -> list[dict[str, Any]]:
    return lookup_query(
        client(),
        q,
        k=k,
        date_from=_expand_bound(from_, True),
        date_to=_expand_bound(to, False),
        genres=genres,
    )


@app.get("/similar/{app_id}")
def similar(
    app_id: int,
    k: int = Query(10, ge=1, le=100),
    from_: str | None = Query(None, alias="from"),
    to: str | None = Query(None),
    genres: str | None = Query(None),
    min_similarity: str | None = Query(None),
) -> list[dict[str, Any]]:
    ch = client()
    rows = ch.query(
        "SELECT embedding FROM marts.embeddings WHERE app_id = {a:UInt64}",
        parameters={"a": app_id},
    ).result_rows
    if not rows:
        raise HTTPException(404, "Игра не найдена в поисковом индексе")
    return list(
        vector_search(
            ch,
            rows[0][0],
            k=k,
            exclude=app_id,
            date_from=_expand_bound(from_, True),
            date_to=_expand_bound(to, False),
            genres=genres,
            min_similarity=_min_sim(min_similarity),
        )
    )


@app.get("/dashboard/search-examples")
def search_examples(
    from_: str | None = Query(None, alias="from"),
    to: str | None = Query(None),
    genres: str | None = Query(None),
    seed: int = Query(0, ge=0),
    n: int = Query(3, ge=1, le=10),
) -> dict[str, Any]:
    """Try-chips for the search page, derived from the currently filtered catalog.

    `seed` changes on every UI refresh click, so the shuffle button gets new examples.
    """
    try:
        return catalog_examples(
            client(),
            date_from=_expand_bound(from_, True),
            date_to=_expand_bound(to, False),
            genres=genres,
            seed=seed,
            n=n,
        )
    except Exception as exc:
        raise HTTPException(503, f"ClickHouse недоступен или запрос не выполнен: {exc}") from exc


# --- ClickHouse helpers -----------------------------------------------------


def ch_rows(sql: str, parameters: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    try:
        # named_results() returns a GENERATOR in clickhouse-connect: materialize it.
        return list(client().query(sql, parameters=parameters or {}).named_results())
    except Exception as exc:
        raise HTTPException(503, f"ClickHouse недоступен или запрос не выполнен: {exc}") from exc


def _read_json(path: Path) -> dict[str, Any]:
    try:
        if path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
    except Exception:
        pass
    return {}


def _pick(row: dict[str, Any], *needles: str) -> Any:
    low = {str(k).lower(): v for k, v in row.items()}
    for needle in needles:
        for k, v in low.items():
            if needle in k:
                return v
    return None


def _norm(rows: list[dict[str, Any]], **fields: tuple[str, ...]) -> list[dict[str, Any]]:
    return [{name: _pick(r, *needles) for name, needles in fields.items()} for r in rows]


# --- dashboard --------------------------------------------------------------


@app.get("/dashboard/search-bounds")
def search_bounds() -> dict[str, Any]:
    """Release-year bounds of the searchable catalog (drives the UI year picker).

    Never fails: ClickHouse errors are skipped, the published data profile is
    the fallback, and the last resort is {null, null} (UI shows "Все даты").
    """
    for table in ("marts.embeddings", "core.games"):
        try:
            rows = ch_rows(
                f"SELECT min(toYear(release_date)) AS min_year, max(toYear(release_date)) AS max_year FROM {table}"
            )
            if rows:
                lo, hi = rows[0].get("min_year"), rows[0].get("max_year")
                if lo is not None and hi is not None:
                    return {"min_year": int(lo), "max_year": int(hi)}
        except Exception:
            continue
    try:
        dates = _read_json(REPORT / "profile.json").get("games_dates") or {}
        lo, hi = dates.get("min"), dates.get("max")
        if lo and hi:
            return {"min_year": pd.Timestamp(lo).year, "max_year": pd.Timestamp(hi).year}
    except Exception:
        pass
    return {"min_year": None, "max_year": None}


@app.get("/dashboard/overview")
def dashboard_overview() -> dict[str, Any]:
    profile = _read_json(REPORT / "profile.json")
    policy = _read_json(REPORT / "review_policy.json")
    try:
        c = config()
    except Exception:
        c = {}
    games = profile.get("games") or {}
    reviews = profile.get("reviews") or {}
    members = profile.get("members") or []
    dates = profile.get("games_dates") or games.get("dates") or {}

    stats: dict[str, Any] = {"core_games": None, "hits": 0, "unknown_label_games": None, "indexed_games": None}
    try:
        stats.update(
            ch_rows(
                "SELECT count() AS core_games, sum(hit) AS hits, "
                "countIf(hit IS NULL) AS unknown_label_games FROM core.games"
            )[0]
        )
        stats["indexed_games"] = ch_rows("SELECT count() AS indexed_games FROM marts.embeddings")[0]["indexed_games"]
    except HTTPException:
        pass

    return {
        "core_games": stats["core_games"],
        "hits": stats["hits"] or 0,
        "indexed_games": stats["indexed_games"],
        "source_game_rows": games.get("rows"),
        "review_rows": sum(int(m.get("rows") or 0) for m in members) or reviews.get("rows"),
        "primary_review_rows": reviews.get("rows"),
        "review_files": len(members),
        "review_dates": profile.get("review_dates"),
        "first_release": dates.get("min"),
        "last_release": dates.get("max"),
        "unknown_label_games": stats["unknown_label_games"],
        "label_summary": {
            "review_snapshot": policy.get("cutoff") or c.get("review_snapshot"),
            "complete_review_coverage": policy.get("complete_coverage", c.get("complete_review_coverage")),
            "horizon_days": c.get("horizon_days"),
            "mode": c.get("mode"),
        },
    }


@app.get("/dashboard/market")
def dashboard_market() -> dict[str, Any]:
    annual = _norm(
        ch_rows(
            "SELECT toYear(release_date) AS year, count() AS releases, avg(rating) AS rating "
            "FROM core.games GROUP BY year ORDER BY year"
        ),
        year=("year",),
        releases=("release", "count"),
        rating=("rating",),
    )
    genres = _norm(
        ch_rows("SELECT * FROM marts.genre_year"),
        year=("year",),
        genre=("genre", "tag"),
        releases=("release", "count"),
        rating=("rating",),
    )
    try:
        saturation = _norm(
            ch_rows("SELECT * FROM marts.genre_saturation"),
            genre=("genre", "tag"),
            releases=("release", "count"),
        )
    except HTTPException:
        saturation = []
    try:
        developers = ch_rows("SELECT * FROM marts.developers ORDER BY releases DESC LIMIT 100")
    except HTTPException:
        developers = ch_rows("SELECT * FROM marts.developers LIMIT 100")
    developers = _norm(
        developers,
        developer=("developer", "studio", "name"),
        releases=("release", "count"),
        rating=("rating",),
    )
    return {"annual": annual, "genres": genres, "saturation": saturation, "developers": developers}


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


# --- legacy mart endpoints --------------------------------------------------


@app.get("/trends")
def trends() -> list[dict[str, Any]]:
    return ch_rows("SELECT * FROM marts.genre_year ORDER BY year DESC, releases DESC LIMIT 500")


@app.get("/developers")
def developers() -> list[dict[str, Any]]:
    try:
        return ch_rows("SELECT * FROM marts.developers ORDER BY releases DESC LIMIT 100")
    except HTTPException:
        return ch_rows("SELECT * FROM marts.developers LIMIT 100")


# --- single-page frontend (must stay the last routes: catch-all) -------------


def _index() -> Path | None:
    for base in (FRONTEND / "dist", FRONTEND / "src"):
        p = base / "index.html"
        if p.is_file():
            return p
    return None


def _no_frontend() -> JSONResponse:
    return JSONResponse(
        status_code=404,
        content={"error": {"code": "frontend_not_built", "message": "Нет frontend/dist/index.html или frontend/src/index.html — соберите фронт (профиль frontend)"}},
    )


@app.get("/", include_in_schema=False)
def index():
    p = _index()
    return FileResponse(p) if p else _no_frontend()


@app.get("/{full_path:path}", include_in_schema=False)
def spa(full_path: str):
    root = FRONTEND.resolve()
    for base in (FRONTEND / "dist", FRONTEND / "src"):
        candidate = (base / full_path).resolve()
        if candidate.is_file() and root in candidate.parents:
            return FileResponse(candidate)
    p = _index()
    return FileResponse(p) if p else _no_frontend()
