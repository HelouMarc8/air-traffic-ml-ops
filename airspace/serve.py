"""HTTP service that forecasts the number of airborne aircraft 30 minutes ahead.

    GET /health    200 once the model is loaded, 503 before (use it as the readiness probe)
    GET /forecast  forecast from the latest bucket that has a full hour of history
    POST /predict  forecast from five counts sent by the caller
    GET /metrics   model quality, data freshness and request counts, for Prometheus

The model comes from the MLflow registry (``MODEL_NAME`` at alias ``MODEL_ALIAS``) and is loaded
once, in the background, retrying until MLflow answers. The curated series is read again on every
request, so a fresh run of ``airspace.curate`` shows up without a restart.

Every request except /health and /metrics writes one JSON line to stdout, with the same request ID
as the response's X-Request-ID header. The lines never contain the payload.

Usage: python -m airspace.serve   (MLflow server running and a model registered, see README)

Settings (environment): MLFLOW_TRACKING_URI, MODEL_NAME, MODEL_ALIAS, DATA_DIR, HOST, PORT,
FORECAST_STALE_MINUTES, MODEL_RETRY_SECONDS, METRICS_REFRESH_SECONDS.
"""

import json
import logging
import os
import sys
import threading
import time
import uuid
from collections.abc import Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

import mlflow
import mlflow.spark
import uvicorn
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.exception_handlers import http_exception_handler, request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST
from pydantic import AwareDatetime, BaseModel, Field
from pyspark.ml import PipelineModel
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from starlette.exceptions import HTTPException as StarletteHTTPException

from airspace import train
from airspace.metrics import Metrics, score_last_day
from airspace.spark import get_spark

log = logging.getLogger("airspace.serve")
access_log = logging.getLogger("airspace.access")

SERIES_FILE = Path("curated") / "airborne_15min.parquet"
HORIZON_MINUTES = train.HORIZON * 15
# The newest bucket can be up to 15 minutes old, plus the time between two curation runs.
DEFAULT_STALE_MINUTES = 45
DEFAULT_RETRY_SECONDS = 10
DEFAULT_METRICS_SECONDS = 60
PATHS = {"/health", "/forecast", "/predict", "/metrics"}
UNLOGGED_PATHS = {"/health", "/metrics"}  # called every few seconds by Kubernetes and Prometheus
BUCKET_SECONDS = 15 * 60


@dataclass(frozen=True)
class LoadedModel:
    model: PipelineModel
    name: str
    version: str
    run_id: str

    def info(self) -> dict:
        return {"name": self.name, "version": self.version, "run_id": self.run_id}


class PredictRequest(BaseModel):
    """The last hour of traffic, which is all the model looks at."""

    time: AwareDatetime = Field(
        description="When the last count was taken, with a time zone",
        examples=["2026-12-18T19:45:00Z"],
    )
    airborne: list[Annotated[float, Field(ge=0, allow_inf_nan=False)]] = Field(
        min_length=5,
        max_length=5,
        description="Airborne aircraft 60, 45, 30, 15 and 0 minutes before that time",
        examples=[[609, 581, 565, 542, 556]],
    )


def load_registered_model() -> LoadedModel:
    """Resolve the alias to a version, then load that exact version."""
    # The service retries the whole load every MODEL_RETRY_SECONDS. MLflow's own retries (7, with
    # growing waits) would hide the error from /health and delay readiness by about a minute.
    os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "0")
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5001"))
    name = os.environ.get("MODEL_NAME", train.MODEL_NAME)
    alias = os.environ.get("MODEL_ALIAS", train.ALIAS)
    version = mlflow.MlflowClient().get_model_version_by_alias(name, alias)
    model = mlflow.spark.load_model(f"models:/{name}/{version.version}")
    return LoadedModel(model, name, str(version.version), version.run_id)


def latest_features(series: DataFrame) -> DataFrame:
    """The most recent bucket with a full hour of history. Its target is in the future."""
    return train.add_features(series).dropna(subset=train.FEATURES).orderBy(F.desc("t")).limit(1)


def predict_latest(model: PipelineModel, series: DataFrame) -> dict | None:
    """Time, current count and forecast for the latest usable bucket, or None without one."""
    row = model.transform(latest_features(series)).select("t", "current", "prediction").first()
    return None if row is None else row.asDict()


def series_from_counts(spark: SparkSession, end: float, counts: list[float]) -> DataFrame:
    """A curated series made of these counts, 15 minutes apart, the last one at ``end``."""
    first = int(end) - (len(counts) - 1) * BUCKET_SECONDS
    rows = [(first + i * BUCKET_SECONDS, float(count)) for i, count in enumerate(counts)]
    return spark.createDataFrame(rows, "t long, airborne double").selectExpr(
        "timestamp_seconds(t) AS bucket_start", "airborne"
    )


def utc_iso(epoch_seconds: float) -> str:
    return datetime.fromtimestamp(epoch_seconds, UTC).isoformat().replace("+00:00", "Z")


def create_app(
    *,
    load_model: Callable[[], LoadedModel] = load_registered_model,
    spark: SparkSession | None = None,
    data_dir: Path | None = None,
    now: Callable[[], float] = time.time,
    stale_minutes: float | None = None,
    retry_seconds: float | None = None,
    metrics_seconds: float | None = None,
) -> FastAPI:
    """Build the app. Tests pass their own model loader, Spark session, data folder and clock."""
    series_file = Path(data_dir or os.environ.get("DATA_DIR", "data")) / SERIES_FILE
    if stale_minutes is None:
        stale_minutes = float(os.environ.get("FORECAST_STALE_MINUTES", DEFAULT_STALE_MINUTES))
    if retry_seconds is None:
        retry_seconds = float(os.environ.get("MODEL_RETRY_SECONDS", DEFAULT_RETRY_SECONDS))
    if metrics_seconds is None:
        metrics_seconds = float(os.environ.get("METRICS_REFRESH_SECONDS", DEFAULT_METRICS_SECONDS))

    metrics = Metrics()
    state: dict = {"model": None, "error": None, "spark": spark}
    stop = threading.Event()

    def load_until_ready():
        while not stop.is_set():
            try:
                loaded = load_model()
            except Exception as error:  # MLflow down, no model registered yet, ...
                state["error"] = f"{type(error).__name__}: {error}"
                log.warning("Model not loaded (%s); retrying in %ss", state["error"], retry_seconds)
                stop.wait(retry_seconds)
            else:
                state["model"], state["error"] = loaded, None
                metrics.model_loaded.set(1)
                metrics.model_info.labels(loaded.name, loaded.version, loaded.run_id).set(1)
                log.info("Loaded model %s version %s", loaded.name, loaded.version)
                return

    def refresh_metrics():
        """Score the model again whenever the curated file has changed."""
        loaded, scored_file = state["model"], None
        while not stop.is_set():
            try:
                current_file = series_file.stat().st_mtime_ns if series_file.is_file() else None
                if current_file != scored_file:
                    series = state["spark"].read.parquet(str(series_file))
                    metrics.set(loaded.version, predict_latest(loaded.model, series) or {})
                    metrics.set(loaded.version, score_last_day(loaded.model, series) or {})
                    scored_file = current_file
            except Exception:  # The forecasts must go on; the next round tries again.
                if not stop.is_set():
                    metrics.refresh_errors.inc()
                    log.exception("Could not update the model metrics")
            stop.wait(metrics_seconds)

    def background():
        load_until_ready()
        if state["model"] is not None:
            refresh_metrics()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        owns_spark = state["spark"] is None
        if owns_spark:
            state["spark"] = get_spark("airspace-serve")
        threading.Thread(target=background, name="model-loader", daemon=True).start()
        yield
        stop.set()
        if owns_spark:
            state["spark"].stop()

    app = FastAPI(title="Airspace forecast", lifespan=lifespan)

    @app.middleware("http")
    async def record_request(request: Request, call_next):
        # One series per known path: any other path would let callers create unlimited series.
        path = request.url.path if request.url.path in PATHS else "other"
        request_id = uuid.uuid4().hex
        request.state.reason = None  # the error handlers below fill it in
        start = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            response.headers["X-Request-ID"] = request_id
            return response
        except Exception as error:
            request.state.reason = type(error).__name__
            raise
        finally:
            seconds = time.perf_counter() - start
            metrics.requests.labels(path, status).inc()
            metrics.latency.labels(path, status).observe(seconds)
            if path not in UNLOGGED_PATHS:
                entry = {
                    "time": datetime.now(UTC).isoformat(timespec="milliseconds"),
                    "request_id": request_id,
                    "method": request.method,
                    "path": request.url.path,
                    "status": status,
                    "duration_ms": round(seconds * 1000, 1),
                    "reason": request.state.reason,
                }
                access_log.info(json.dumps(entry))

    @app.exception_handler(StarletteHTTPException)
    async def note_http_error(request: Request, error: StarletteHTTPException):
        request.state.reason = str(error.detail)
        return await http_exception_handler(request, error)

    @app.exception_handler(RequestValidationError)
    async def note_invalid_request(request: Request, error: RequestValidationError):
        # Which field and which rule, not the value that was sent.
        request.state.reason = "; ".join(
            f"{'.'.join(str(part) for part in e['loc'])}: {e['type']}" for e in error.errors()
        )
        return await request_validation_exception_handler(request, error)

    @app.get("/metrics", include_in_schema=False)
    def prometheus_metrics():
        return Response(metrics.render(), media_type=CONTENT_TYPE_LATEST)

    @app.get("/health")
    def health():
        loaded = state["model"]
        if loaded is None:
            return JSONResponse(
                status_code=503, content={"status": "loading", "error": state["error"]}
            )
        return {"status": "ok", "model": loaded.info()}

    @app.get("/forecast")
    def forecast():
        loaded = state["model"]
        if loaded is None:
            raise HTTPException(503, "The model is not loaded yet; see /health.")
        if not series_file.is_file():
            raise HTTPException(503, "No curated series yet; run airspace.curate.")

        row = predict_latest(loaded.model, state["spark"].read.parquet(str(series_file)))
        if row is None:
            raise HTTPException(503, "No bucket has a full hour of history yet.")

        age_minutes = (now() - row["t"]) / 60
        return {
            "based_on_bucket": utc_iso(row["t"]),
            "forecast_for": utc_iso(row["t"] + HORIZON_MINUTES * 60),
            "horizon_minutes": HORIZON_MINUTES,
            "current_airborne": row["current"],
            "forecast_airborne": row["prediction"],
            "data_age_minutes": round(age_minutes, 1),
            "stale": age_minutes > stale_minutes,
            "model": loaded.info(),
        }

    @app.post("/predict")
    def predict(body: PredictRequest):
        loaded = state["model"]
        if loaded is None:
            raise HTTPException(503, "The model is not loaded yet; see /health.")

        series = series_from_counts(state["spark"], body.time.timestamp(), body.airborne)
        row = predict_latest(loaded.model, series)
        return {
            "forecast_for": utc_iso(row["t"] + HORIZON_MINUTES * 60),
            "horizon_minutes": HORIZON_MINUTES,
            "current_airborne": row["current"],
            "forecast_airborne": row["prediction"],
            "model": loaded.info(),
        }

    return app


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    # The access lines are complete JSON documents: no prefix, and not repeated by the root logger.
    lines = logging.StreamHandler(sys.stdout)
    lines.setFormatter(logging.Formatter("%(message)s"))
    access_log.addHandler(lines)
    access_log.propagate = False
    uvicorn.run(
        create_app(),
        host=os.environ.get("HOST", "127.0.0.1"),
        port=int(os.environ.get("PORT", "8000")),
        access_log=False,  # replaced by the JSON lines
    )


if __name__ == "__main__":
    main()
