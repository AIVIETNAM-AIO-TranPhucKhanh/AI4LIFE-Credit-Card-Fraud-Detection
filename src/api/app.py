"""Loopback scoring API. State is scoped to a single request."""

import io
import os
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from starlette.concurrency import run_in_threadpool

from src.models.registry import (
    DEFAULT_REGISTRY,
    BundleError,
    ModelUnavailable,
    Registry,
)
from src.pipeline.inference import (
    InputError,
    csv_chunks,
    parse_json,
    record_frame,
    replay_clock,
    scoring_session,
)

MAX_BYTES = 2 * 1024 * 1024
MAX_ROWS = 1000
Selector = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,95}$")]
Transaction = dict[str, str | int | float | bool | None]


class Selection(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    dataset: Selector
    version: Selector | None = None


class SingleRequest(Selection):
    transaction: Transaction
    history: Annotated[list[Transaction], Field(max_length=MAX_ROWS - 1)] = Field(
        default_factory=list
    )


class BatchRequest(Selection):
    transactions: Annotated[list[Transaction], Field(min_length=1, max_length=MAX_ROWS)]


class Prediction(BaseModel):
    transaction_id: str
    dataset: str
    feature_profile: str
    model_name: str
    model_version: str
    risk_score: float
    applied_threshold: float
    review_alert: bool
    decision: Literal["normal_processing", "manual_review"]


class AvailableModel(BaseModel):
    dataset: str
    model_version: str
    model_name: str
    feature_profile: str
    schema_version: str
    threshold: float
    raw_fields: list[str]
    is_default: bool
    score_semantics: str
    validation_ap: float | None = None
    validation_roc_auc: float | None = None
    validation: dict | None = None


async def bounded_body(request, media_type):
    if (
        request.headers.get("content-type", "").split(";")[0].strip().lower()
        != media_type
    ):
        raise HTTPException(415, f"Use Content-Type {media_type}.")
    payload = bytearray()
    async for chunk in request.stream():
        if len(payload) + len(chunk) > MAX_BYTES:
            raise HTTPException(413, "Maximum request size is 2 MiB.")
        payload.extend(chunk)
    return bytes(payload)


async def json_body(request, schema):
    payload = await bounded_body(request, "application/json")
    try:
        return schema.model_validate(parse_json(payload))
    except ValidationError:
        raise HTTPException(422, "Invalid request shape or selector.") from None


def request_spec(schema):
    return {
        "requestBody": {
            "required": True,
            "content": {"application/json": {"schema": schema.model_json_schema()}},
        }
    }


def create_app(registry=None):
    registry = (
        registry
        if registry is not None
        else Registry(Path(os.getenv("AI4LIFE_REGISTRY", DEFAULT_REGISTRY)))
    )
    app = FastAPI(
        title="AI4LIFE Core Engine",
        version="0.1.1",
        docs_url=None,
        redoc_url=None,
        telemetry={
            "logs": False,
            "metrics": False,
            "tracing": False,
            "auto_configure": False,
        },
    )

    @app.exception_handler(RequestValidationError)
    @app.exception_handler(ValidationError)
    async def bad_schema(request, exc):
        return JSONResponse(
            {"detail": "Invalid request shape or selector."}, status_code=422
        )

    @app.exception_handler(InputError)
    async def invalid_input(request, exc):
        return JSONResponse({"detail": str(exc)}, status_code=422)

    @app.exception_handler(ModelUnavailable)
    async def unavailable(request, exc):
        return JSONResponse(
            {"detail": "No compatible model for this selection."}, status_code=404
        )

    @app.exception_handler(BundleError)
    async def invalid_bundle(request, exc):
        return JSONResponse(
            {"detail": "Model bundle failed validation."}, status_code=503
        )

    def score(dataset, version, frame, *, replay=False, history=None):
        if history and dataset != "sparkov":
            raise InputError("Explicit history is supported only for Sparkov.")
        session = scoring_session(
            registry, dataset, version, history=replay or bool(history)
        )
        if history:
            session.seed_sparkov(record_frame(history, dataset), frame)
        return session.score(frame)

    @app.get("/health")
    def health():
        return {"status": "ok", "registered_models": len(registry.list_models())}

    @app.get("/models", response_model=list[AvailableModel])
    def models():
        return [
            {
                **m,
                "validation_ap": m["evaluation"].get("average_precision"),
                "validation_roc_auc": m["evaluation"].get("roc_auc"),
                "validation": {
                    key: m["evaluation"][key]
                    for key in (
                        "context",
                        "cohort",
                        "rows",
                        "fraud_cases",
                        "budgets",
                        "n_alerts",
                        "alert_rate",
                        "precision",
                        "recall",
                        "fpr",
                        "tp",
                        "fp",
                        "operating_budget",
                    )
                    if key in m["evaluation"]
                }
                if "budgets" in m["evaluation"]
                else None,
            }
            for m in registry.list_models()
        ]

    @app.post(
        "/predict", response_model=Prediction, openapi_extra=request_spec(SingleRequest)
    )
    async def single(request: Request):
        body = await json_body(request, SingleRequest)
        rows = await run_in_threadpool(
            score,
            body.dataset,
            body.version,
            record_frame([body.transaction], body.dataset),
            history=body.history,
        )
        return rows[0]

    @app.post(
        "/predict/batch",
        response_model=list[Prediction],
        openapi_extra=request_spec(BatchRequest),
    )
    async def batch(request: Request):
        body = await json_body(request, BatchRequest)
        return await run_in_threadpool(
            score,
            body.dataset,
            body.version,
            record_frame(body.transactions, body.dataset),
        )

    @app.post(
        "/predict/csv",
        response_model=list[Prediction],
        openapi_extra={
            "requestBody": {
                "required": True,
                "content": {"text/csv": {"schema": {"type": "string"}}},
            }
        },
    )
    async def csv_upload(
        request: Request,
        dataset: Selector,
        version: Selector | None = None,
        replay: bool = False,
    ):
        payload = await bounded_body(request, "text/csv")

        def run():
            stream = io.TextIOWrapper(
                io.BytesIO(payload), encoding="utf-8-sig", newline=""
            )
            frame = next(csv_chunks(stream, MAX_ROWS + 1))
            if len(frame) > MAX_ROWS:
                raise HTTPException(413, "Maximum batch size is 1000 transactions.")
            if replay:
                replay_clock(dataset, frame)
            return score(dataset, version, frame, replay=replay)

        return await run_in_threadpool(run)

    return app


app = create_app()
