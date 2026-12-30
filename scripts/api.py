"""Steam Launch Radar — api. Consolidated from: api(8), api(9)."""
from __future__ import annotations

import re
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from typing import Any, Literal
from fastapi import APIRouter, FastAPI, Query, Request, HTTPException
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, PlainTextResponse, FileResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator
from scripts.analytics import is_demo, read, store, work
import calendar
from contextlib import closing
import json
import math
import traceback
from datetime import date
import joblib
import numpy as np
import pandas as pd
from scripts.analytics_metrics import CATEGORICAL, FEATURES, matrix, prediction_history
from scripts.common import ART, REPORT, ROOT, client, config
from scripts.data_store import encoder, examples as catalog_examples, lookup_query, search as vector_search

# --- api(8) ---

Task = Literal["hit", "rating", "genre", "retrieval", "clustering", "market"]
Data = dict[str, Any]


class Summary(BaseModel):
    run_id: str
    source: Literal["project", "synthetic"]
    dataset_version: str
    started_at: str
    finished_at: str


class Snapshot(Summary):
    model_config = ConfigDict(extra="allow")
    schema_version: Literal[1]
    models: dict[str, Data]
    charts: list[Data]
    config: Data
    backtest: Data
    forecast: dict[str, list[Data]]
    drift: list[Data]
    events: list[Data]
    dq: Data


class Page(BaseModel):
    total: int
    limit: int
    offset: int
    items: list[Data]


class AnalyticsError(Exception):
    def __init__(self, status: int, code: str, detail: str):
        self.status = status
        self.code = code
        self.detail = detail


@lru_cache(maxsize=6)
def _load(path: Path, stamp: int, size: int) -> Data:
    if size > 32 * 1024**2:
        raise ValueError("Snapshot too large")
    return Snapshot.model_validate(read(path)).model_dump()


@lru_cache(maxsize=2)
def _fingerprint(path: Path, stamp: int) -> str:
    return sha256(path.read_bytes()).hexdigest()


def snapshot(run_id: str | None = None) -> Data:
    try:
        current = run_id is None
        if current:
            run_id = read(store() / "latest.json")["run_id"]
        if not isinstance(run_id, str) or not re.fullmatch("[0-9a-f]{32}", run_id):
            raise AnalyticsError(404, "unknown_run", "Расчёт не найден")
        path = store() / "runs" / f"{run_id}.json"
        stat = path.stat()
        r = _load(path, stat.st_mtime_ns, stat.st_size)
        if r["run_id"] != run_id or (r["source"] == "synthetic") != is_demo():
            raise ValueError("Source mismatch")
        if current and not is_demo():
            manifest = work() / "metrics.json"
            if r.get("report_version") != _fingerprint(manifest, manifest.stat().st_mtime_ns):
                raise AnalyticsError(409, "stale", "Опубликован другой отчёт. Пересчитайте аналитику.")
        return r
    except FileNotFoundError as ex:
        raise AnalyticsError(404, "not_available", "Нет расчёта. Выполните ноутбук 03_evaluation_analytics.") from ex
    except (OSError, ValueError, TypeError, KeyError) as ex:
        raise AnalyticsError(503, "invalid_snapshot", "Не удалось прочитать отчёт") from ex


def page(items: list[Data], limit: int, offset: int) -> Page:
    return Page(total=len(items), limit=limit, offset=offset, items=items[offset : offset + limit])


def attach(app: FastAPI) -> None:
    router = APIRouter(prefix="/api/v1", tags=["Аналитика"])

    @app.exception_handler(AnalyticsError)
    async def known(request: Request, exc: AnalyticsError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status,
            content={"error": {"code": exc.code, "message": exc.detail}, "detail": exc.detail},
        )

    @app.exception_handler(RequestValidationError)
    async def invalid(request: Request, exc: RequestValidationError) -> Any:
        if not request.url.path.startswith("/api/v1/"):
            return await request_validation_exception_handler(request, exc)
        return await known(
            request, AnalyticsError(422, "invalid_parameters", "Проверьте параметры запроса")
        )

    @router.get("/health")
    def live() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/ready", tags=["Аналитика"])
    @router.get("/ready")
    def ready() -> Data:
        try:
            r = snapshot()
        except AnalyticsError as exc:
            raise AnalyticsError(503, "not_ready", exc.detail) from exc
        return dict(status="ready", run_id=r["run_id"], source=r["source"])

    @app.get("/metrics", response_class=PlainTextResponse, tags=["Аналитика"])
    def counters() -> str:
        try:
            r = snapshot()
            count = len(r["models"]) - int("hit_distribution" in r["models"])
            ok = 1
        except AnalyticsError:
            ok = count = 0
        return f"# TYPE radar_analytics_ready gauge\nradar_analytics_ready {ok}\n# TYPE radar_analytics_models gauge\nradar_analytics_models {count}\n"

    @router.get("/runs", response_model=Page)
    def runs(limit: int = Query(20, ge=1, le=100), offset: int = Query(0, ge=0, le=1000000)) -> Page:
        paths = sorted((store() / "runs").glob("*.json"), key=lambda p: p.stat().st_mtime_ns, reverse=True)
        items = [
            Summary.model_validate(snapshot(p.stem)).model_dump() for p in paths[offset : offset + limit]
        ]
        return Page(total=len(paths), limit=limit, offset=offset, items=items)

    @router.get("/metrics", response_model=Snapshot)
    def latest() -> Data:
        return snapshot()

    @router.get("/metrics/{run_id}", response_model=Snapshot)
    def metrics(run_id: str) -> Data:
        return snapshot(run_id)

    @router.get("/models")
    def models(task: Task | None = None, run_id: str | None = None) -> dict[str, Data]:
        return {
            k: v
            for k, v in snapshot(run_id)["models"].items()
            if k != "hit_distribution" and (not task or k.startswith(task + "_"))
        }

    @router.get("/forecast", response_model=Page)
    def forecasts(
        task: Literal["hit", "rating"] = "hit",
        limit: int = Query(10, ge=1, le=100),
        offset: int = Query(0, ge=0, le=1000000),
        run_id: str | None = None,
    ) -> Page:
        """Largest observed holdout errors. Live scoring continues at POST /predict."""
        return page(snapshot(run_id)["forecast"][task], limit, offset)

    @router.get("/features")
    def features(task: Literal["hit", "rating"] = "hit", run_id: str | None = None) -> Data:
        row = snapshot(run_id)["models"]["hit_calibrated" if task == "hit" else "rating_model"]
        return {key: row[key] for key in ("feature_importance", "segments", "shap_n")}

    @router.get("/drift")
    def drift(run_id: str | None = None) -> list[Data]:
        return snapshot(run_id)["drift"]

    @router.get("/dq")
    def dq(run_id: str | None = None) -> Data:
        return snapshot(run_id)["dq"]

    @router.get("/backtest")
    def backtest(run_id: str | None = None) -> Data:
        return snapshot(run_id)["backtest"]

    app.include_router(router)

# --- api(9) ---

FRONTEND = ROOT / "frontend"
BUNDLE = ART / "bundle.joblib"
HISTORY = ART / "prediction_history.parquet"
ENCODER_OK = ART / "encoder" / "modules.json"

app = FastAPI(title="Steam Launch Radar", version="1.0")
attach(app)  # /api/v1/*, /ready, /metrics


@app.exception_handler(Exception)
async def unhandled(request: Request, exc: Exception) -> JSONResponse:
    traceback.print_exc()
    return JSONResponse(status_code=500, content={"error": {"code": "internal", "message": "Internal server error"}})


# --- serving artifacts ------------------------------------------------------


@lru_cache(maxsize=1)
def _load_bundle(path: Path, mtime: int, size: int) -> dict[str, Any]:
    return joblib.load(path)

def bundle() -> dict[str, Any]:
    stat = BUNDLE.stat()
    return _load_bundle(BUNDLE, stat.st_mtime_ns, stat.st_size)

@lru_cache(maxsize=1)
def _load_history(path: Path, mtime: int, size: int) -> pd.DataFrame:
    return pd.read_parquet(path)

def history_frame() -> pd.DataFrame:
    stat = HISTORY.stat()
    return _load_history(HISTORY, stat.st_mtime_ns, stat.st_size)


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
    price: float = Field(0.0, ge=0, allow_inf_nan=False)
    developers: str = ""
    publishers: str = ""
    categories: str = ""
    languages: str = ""
    required_age: float = Field(0.0, ge=0, le=120, allow_inf_nan=False)
    windows: bool = True
    mac: bool = False
    linux: bool = False
    release_date: str = Field(default_factory=lambda: date.today().isoformat())

    @field_validator("release_date")
    @classmethod
    def valid_release_date(cls, value: str) -> str:
        return date.fromisoformat(value).isoformat()


def wilson(p: float, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson score interval for a predicted hit share."""
    n = max(int(n), 1)
    denom = 1 + z * z / n
    centre = p + z * z / (2 * n)
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (centre - margin) / denom, (centre + margin) / denom


@app.post("/predict")
def predict(body: PredictIn) -> dict[str, Any]:
    if not all(p.is_file() for p in (BUNDLE, HISTORY, ENCODER_OK)):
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
    x = matrix(prediction_history(row, history_frame()))
    raw = b["classifier"].predict(x, prediction_type="RawFormulaVal").reshape(-1, 1)
    hit = float(b["calibrator"].predict_proba(raw)[0, 1])
    rating = float(np.clip(b["regressor"].predict(x)[0], 0.0, 1.0))
    # The hit probability is calibrated per game, not a binomial sample of 500 reviews.
    # No defensible uncertainty interval is available from the saved model.
    genres: list[str] = []
    pred = np.asarray(b["genre_model"].predict(encoder().encode(
        [body.description], normalize_embeddings=True))).reshape(-1)
    genres = [str(t) for t, v in zip(b["genre_labels"].classes_, pred) if v]

    from catboost import Pool
    def factors(model):
        sv = np.asarray(model.get_feature_importance(data=Pool(x, cat_features=CATEGORICAL), type="ShapValues"))[0]
        top = sorted(zip(FEATURES, sv[:-1]), key=lambda kv: -abs(kv[1]))[:10]
        return float(sv[-1]), [{"feature": f, "shap": float(v)} for f, v in top]
    base, hit_factors = factors(b["classifier"])
    _, rating_factors = factors(b["regressor"])
    return {
        "hit_probability": hit, "wilson_low": None, "wilson_high": None,
        "rating": rating, "genres": genres,
        "hit_factors": hit_factors, "rating_factors": rating_factors,
        "shap": {"base_value": base, "values": {r["feature"]: r["shap"] for r in hit_factors}},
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
    except ValueError as exc:
        raise HTTPException(422, "Invalid date range") from exc


def _min_sim(value: str | None) -> float | None:
    """Accepts '0.2' or percent '20'."""
    if value in (None, ""):
        return None
    try:
        v = float(value)
        v = v / 100.0 if v > 1 else v
        if not math.isfinite(v) or not 0 <= v <= 1:
            raise ValueError
        return v
    except ValueError as exc:
        raise HTTPException(422, "Invalid similarity threshold") from exc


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
    with closing(client()) as ch:
        return list(vector_search(
            ch,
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
    with closing(client()) as ch:
        return lookup_query(
        ch,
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
    if not 0 < app_id < 2**64:
        raise HTTPException(422, "Invalid app_id")
    with closing(client()) as ch:
        rows = ch.query("SELECT embedding FROM marts.embeddings WHERE app_id = {a:UInt64}",
                        parameters={"a": app_id}).result_rows
        if not rows:
            raise HTTPException(404, "Игра не найдена в поисковом индексе")
        return vector_search(ch, rows[0][0], k=k, exclude=app_id,
            date_from=_expand_bound(from_, True), date_to=_expand_bound(to, False),
            genres=genres, min_similarity=_min_sim(min_similarity))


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
        with closing(client()) as ch:
            return catalog_examples(
            ch,
            date_from=_expand_bound(from_, True),
            date_to=_expand_bound(to, False),
            genres=genres,
            seed=seed,
            n=n,
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(503, "ClickHouse недоступен или запрос не выполнен") from exc


# --- ClickHouse helpers -----------------------------------------------------


def _json_safe(value):
    """Distinguish unavailable measurements from real zero; never emit NaN/Inf."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_safe(v) for v in value]
    return value


def ch_rows(sql: str, parameters: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    try:
        # named_results() returns a GENERATOR in clickhouse-connect: materialize it.
        with closing(client()) as ch:
            return _json_safe(list(ch.query(sql, parameters=parameters or {}).named_results()))
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(503, "ClickHouse недоступен или запрос не выполнен") from exc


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


@app.get("/dashboard/search-index")
def search_index() -> dict[str, Any]:
    """Published index coverage, independent of the labelled evaluation set."""
    return {"annual": ch_rows(
        "SELECT toYear(release_date) AS year, count() AS games "
        "FROM marts.embeddings GROUP BY year ORDER BY year"
    )}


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
                if lo is not None and hi is not None and 1900 <= int(lo) <= int(hi):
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

    summary = profile.get("label_summary") or {}
    stats: dict[str, Any] = {"core_games": None, "hits": None, "unknown_label_games": summary.get("unknown_label_games"), "indexed_games": None}
    try:
        stats.update(
            ch_rows(
                "SELECT count() AS core_games, sum(hit) AS hits, avg(rating) AS mean_rating, sum(n_reviews) AS label_reviews FROM core.games"
            )[0]
        )
        stats["indexed_games"] = ch_rows("SELECT count() AS indexed_games FROM marts.embeddings")[0]["indexed_games"]
    except (HTTPException, IndexError, KeyError):
        pass

    return {
        "core_games": stats["core_games"],
        "hits": stats["hits"],
        "mean_rating": stats.get("mean_rating") if stats.get("mean_rating") is not None and math.isfinite(stats["mean_rating"]) else None,
        "label_reviews": stats.get("label_reviews"),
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
            **summary,
            "review_snapshot": summary.get("review_snapshot") or policy.get("cutoff") or c.get("review_snapshot"),
            "complete_review_coverage": summary.get("complete_review_coverage", policy.get("complete_coverage", c.get("complete_review_coverage"))),
            "horizon_days": summary.get("horizon_days", c.get("horizon_days")),
            "mode": summary.get("mode", c.get("mode")),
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


@lru_cache(maxsize=1)
def _staged_tfidf_dimension(path: Path, stamp: int, size: int, report_stamp: int) -> int | None:
    """Optional older-report fallback: read only a bounded, matching training artifact."""
    if size > 64 * 1024**2 or stamp > report_stamp:
        return None
    try:
        published = _read_json(REPORT / "metrics.json")
        published = published.get("metrics", published)
        saved = joblib.load(path)
        # Reject staging from a different/unpublished training run.
        metrics = saved.get("metrics", {})
        for key in ("genre_tfidf", "genre_svm", "genre_embeddings"):
            if not isinstance(metrics.get(key), dict) or metrics[key] != published.get(key):
                return None
        vectorizer = saved.get("comparisons", {}).get("tfidf")
        vocabulary = getattr(vectorizer, "vocabulary_", None)
        return len(vocabulary) if isinstance(vocabulary, dict) and vocabulary else None
    except Exception:
        return None


@app.get("/dashboard/model-data-context")
def dashboard_model_data_context() -> dict[str, Any]:
    """Feature-space context for the current model-data tab, not historical quality."""
    dimension = None
    try:
        rows = ch_rows("SELECT length(embedding) AS dimensions FROM marts.embeddings LIMIT 1")
        if rows and isinstance(rows[0].get("dimensions"), int) and rows[0]["dimensions"] > 0:
            dimension = rows[0]["dimensions"]
    except HTTPException:
        pass
    tfidf_dimensions = None
    path = ART / "training" / "genres.joblib"
    try:
        stamp = path.stat()
        tfidf_dimensions = _staged_tfidf_dimension(
            path, stamp.st_mtime_ns, stamp.st_size, (REPORT / "metrics.json").stat().st_mtime_ns
        )
    except OSError:
        pass
    tfidf_limit = None
    try:
        # The configured maximum is not the measured vocabulary size.
        from scripts.train import notebook_models
        limit = notebook_models().vocabulary().max_features
        if isinstance(limit, int) and limit > 0:
            tfidf_limit = limit
    except Exception:
        pass
    return {"embedding_dimensions": dimension, "tfidf_dimensions": tfidf_dimensions, "tfidf_limit": tfidf_limit}


@app.get("/dashboard/metrics")
def dashboard_metrics() -> dict[str, Any]:
    p = REPORT / "metrics.json"
    if not p.is_file():
        raise HTTPException(404, "Нет опубликованных метрик (запустите ноутбук аналитики)")
    data = json.loads(p.read_text(encoding="utf-8"))
    metrics = data.get("metrics") if isinstance(data.get("metrics"), dict) else dict(data)
    if "spark" in data and "spark" not in metrics:
        metrics["spark"] = data["spark"]
    return _json_safe({**data, "metrics": metrics,
            "shap": {task: (REPORT / f"shap_{task}.png").is_file() for task in ("hit", "rating")}})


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
    if full_path.startswith(("api/", "dashboard/", "similar/")):
        raise HTTPException(404, "Unknown API route")
    for base in (FRONTEND / "dist",):
        candidate = (base / full_path).resolve()
        if candidate.is_file() and base.resolve() in candidate.parents:
            return FileResponse(candidate)
    p = _index()
    return FileResponse(p) if p else _no_frontend()
