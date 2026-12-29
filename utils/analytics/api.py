"""Read-only, bounded analytics endpoints. No training or writes at request time."""

from __future__ import annotations

import re
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, FastAPI, Query, Request
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, PlainTextResponse
from pydantic import BaseModel, ConfigDict

from .source import is_demo, read, store, work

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
        raise AnalyticsError(404, "not_available", "Нет расчёта. Выполните ноутбук 06.") from ex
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
