"""Prediction API.

Follows the `champion` alias: promotions and rollbacks take effect without a redeploy. If the
registry is unreachable, the model already in memory keeps serving.
"""

from __future__ import annotations

import asyncio
import hmac
import logging
import os
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass

from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)
from pydantic import BaseModel, ConfigDict, Field

from . import registry
from .config import PipelineConfig, load_config, state_dir
from .modeling import score
from .prediction_log import PredictionLog
from .registry import LoadedModel
from .schema import CustomerFeatures, to_frame

log = logging.getLogger(__name__)
MAX_BATCH = 500


@dataclass(frozen=True)
class ServeSettings:
    api_key: str | None
    reload_seconds: float = 30.0

    @classmethod
    def from_env(cls) -> ServeSettings:
        key = os.environ.get("CHURNOPS_API_KEY") or None
        if key is None and os.environ.get("CHURNOPS_ALLOW_ANONYMOUS") != "true":
            raise RuntimeError(
                "Set CHURNOPS_API_KEY, or CHURNOPS_ALLOW_ANONYMOUS=true for local development"
            )
        return cls(key, float(os.environ.get("CHURNOPS_RELOAD_SECONDS", "30")))


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    customers: list[CustomerFeatures] = Field(min_length=1, max_length=MAX_BATCH)  # type: ignore[valid-type]


class Prediction(BaseModel):
    prediction_id: str  # store this: true outcomes are joined on it later
    churn_probability: float
    will_churn: bool


class PredictResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    model_version: str
    threshold: float
    predictions: list[Prediction]


class ModelHolder:
    def __init__(self, cfg: PipelineConfig) -> None:
        self._name = cfg.model_name
        self.current: LoadedModel | None = None

    def refresh(self) -> bool:
        """Load the champion if it changed. Returns True when the model was swapped."""
        client = registry.connect()
        version = registry.alias_version(client, self._name, registry.CHAMPION)
        if version is None or (self.current and self.current.version == version):
            return False
        self.current = registry.load_version(client, self._name, version)
        log.info("serving model version %s", version)
        return True


def create_app(cfg: PipelineConfig | None = None, settings: ServeSettings | None = None) -> FastAPI:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    cfg = cfg or load_config()
    settings = settings or ServeSettings.from_env()
    holder = ModelHolder(cfg)
    prediction_log = PredictionLog(state_dir() / "predictions")

    prom = CollectorRegistry()
    requests = Counter(
        "churnops_requests_total", "HTTP requests", ["path", "status"], registry=prom
    )
    latency = Histogram(
        "churnops_request_seconds",
        "Request latency",
        ["path"],
        registry=prom,
        buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5),
    )
    scores = Histogram(
        "churnops_score",
        "Predicted churn probability",
        registry=prom,
        buckets=[i / 10 for i in range(1, 11)],
    )
    model_info = Gauge(
        "churnops_model_info", "1 for the served version", ["version"], registry=prom
    )
    reload_errors = Counter(
        "churnops_model_reload_errors_total", "Failed model reloads", registry=prom
    )
    log_errors = Counter(
        "churnops_prediction_log_errors_total", "Failed prediction log writes", registry=prom
    )

    def refresh() -> None:
        try:
            if holder.refresh() and holder.current:
                model_info.clear()
                model_info.labels(holder.current.version).set(1)
        except Exception:
            reload_errors.inc()
            log.exception("model refresh failed; keeping the current model")

    async def poll() -> None:
        while True:
            await asyncio.to_thread(refresh)
            await asyncio.sleep(settings.reload_seconds)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        task = asyncio.create_task(poll())
        yield
        task.cancel()

    app = FastAPI(title="Churn prediction API", lifespan=lifespan)

    @app.middleware("http")
    async def observe(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        start, status = time.perf_counter(), 500
        try:
            response = await call_next(request)
            status = response.status_code
            return response
        finally:
            # Label by route template: raw paths would let a scanner create endless series.
            path = getattr(request.scope.get("route"), "path", "unmatched")
            requests.labels(path, str(status)).inc()
            latency.labels(path).observe(time.perf_counter() - start)

    def authenticate(x_api_key: str | None = Header(default=None)) -> None:
        if settings.api_key is None:
            return
        if not hmac.compare_digest((x_api_key or "").encode(), settings.api_key.encode()):
            raise HTTPException(401, "invalid or missing X-API-Key")

    def loaded_model() -> LoadedModel:
        if holder.current is None:
            raise HTTPException(503, "no model loaded")
        return holder.current

    @app.get("/health/live")
    def live() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/health/ready")
    def ready() -> dict[str, str]:
        return {"status": "ok", "model_version": loaded_model().version}

    @app.get("/metrics")
    def prometheus() -> Response:
        return Response(generate_latest(prom), media_type=CONTENT_TYPE_LATEST)

    @app.get("/model", dependencies=[Depends(authenticate)])
    def model_details() -> dict[str, object]:
        current = loaded_model()
        keys = ("algorithm", "threshold", "metrics", "data_sha256")
        return {"version": current.version, **{k: current.bundle[k] for k in keys}}

    @app.post("/predict", dependencies=[Depends(authenticate)])
    def predict(body: PredictRequest) -> PredictResponse:
        current = loaded_model()  # one reference, so a swap mid-request cannot mix versions
        rows = body.model_dump()["customers"]
        probabilities = score(current.model, to_frame(rows)).tolist()
        predictions = [
            Prediction(
                prediction_id=str(uuid.uuid4()),
                churn_probability=p,
                will_churn=p >= current.threshold,
            )
            for p in probabilities
        ]
        for p in probabilities:
            scores.observe(p)
        try:
            prediction_log.append(
                [
                    {
                        "prediction_id": pred.prediction_id,
                        "model_version": current.version,
                        "probability": pred.churn_probability,
                        "features": row,
                    }
                    for pred, row in zip(predictions, rows, strict=True)
                ]
            )
        except OSError:
            # Losing monitoring data is better than failing the caller, but it must be visible.
            log_errors.inc()
            log.exception("could not write the prediction log")
        return PredictResponse(
            model_version=current.version, threshold=current.threshold, predictions=predictions
        )

    return app
