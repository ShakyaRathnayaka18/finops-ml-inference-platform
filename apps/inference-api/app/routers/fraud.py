"""Track B Fraud Detection (ONNX Runtime) and Live PSI/KS Drift API endpoints."""

from __future__ import annotations

from typing import Any

import numpy as np
from fastapi import APIRouter, HTTPException, Request, status
from pydantic import BaseModel, Field

from app.metrics import (
    FRAUD_PREDICTIONS_TOTAL,
    INFERENCE_LATENCY_SECONDS,
    INFERENCE_REQUESTS_TOTAL,
)
from app.services.drift_monitor import DriftMonitor
from app.services.fraud_service import DEFAULT_FRAUD_FEATURES, FraudInferenceService

router = APIRouter(prefix="/api/v1/fraud", tags=["fraud-onnx"])


class FraudTransactionRequest(BaseModel):
    transaction_id: str | None = None
    amount: float = Field(..., ge=0.01, le=1_000_000.0)
    hour_of_day: int = Field(..., ge=0, le=23)
    tx_velocity_1h: int = Field(..., ge=0, le=500)
    geo_distance_km: float = Field(..., ge=0.0, le=25_000.0)
    device_trust_score: float = Field(..., ge=0.0, le=1.0)
    account_age_days: int = Field(..., ge=0, le=36_500)
    card_present: int = Field(..., ge=0, le=1)
    is_international: int = Field(..., ge=0, le=1)
    merchant_risk_score: float = Field(..., ge=0.0, le=1.0)

    def to_feature_vector(self, feature_columns: tuple[str, ...] = DEFAULT_FRAUD_FEATURES) -> list[float]:
        return [float(getattr(self, col)) for col in feature_columns]


class FraudPredictionResponse(BaseModel):
    transaction_id: str | None
    fraud_probability: float
    is_fraud: bool
    decision: str
    threshold: float
    model_name: str
    model_version: str
    latency_ms: float


class FraudBatchRequest(BaseModel):
    transactions: list[FraudTransactionRequest] = Field(..., min_length=1, max_length=1000)


class FraudBatchResponse(BaseModel):
    count: int
    fraud_count: int
    model_name: str
    model_version: str
    total_latency_ms: float
    predictions: list[FraudPredictionResponse]


def _get_fraud_service(request: Request) -> FraudInferenceService:
    svc: FraudInferenceService | None = getattr(request.app.state, "fraud_service", None)
    if svc is None or not svc.is_ready:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Fraud ONNX model is not loaded. Run `ml/fraud/train.py` to generate artifacts/fraud/fraud_model.onnx.",
        )
    return svc


def _get_drift_monitor(request: Request) -> DriftMonitor:
    monitor: DriftMonitor | None = getattr(request.app.state, "drift_monitor", None)
    if monitor is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Drift monitor is not initialized.",
        )
    return monitor


@router.post("/predict", response_model=FraudPredictionResponse)
async def predict_fraud(
    payload: FraudTransactionRequest,
    request: Request,
) -> FraudPredictionResponse:
    svc = _get_fraud_service(request)
    monitor: DriftMonitor | None = getattr(request.app.state, "drift_monitor", None)

    vec = np.asarray([payload.to_feature_vector(svc.feature_columns)], dtype=np.float32)
    try:
        preds, elapsed_ms = svc.predict_matrix(vec, transaction_ids=[payload.transaction_id])
    except Exception as exc:
        INFERENCE_REQUESTS_TOTAL.labels(model="fraud_onnx", status="error").inc()
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc)) from exc

    pred = preds[0]
    INFERENCE_LATENCY_SECONDS.labels(model="fraud_onnx").observe(elapsed_ms / 1000.0)
    INFERENCE_REQUESTS_TOTAL.labels(model="fraud_onnx", status="ok").inc()
    FRAUD_PREDICTIONS_TOTAL.labels(decision=pred.decision).inc()

    if monitor is not None and monitor.is_ready:
        monitor.record_batch(vec)

    return FraudPredictionResponse(
        transaction_id=pred.transaction_id,
        fraud_probability=pred.fraud_probability,
        is_fraud=pred.is_fraud,
        decision=pred.decision,
        threshold=pred.threshold,
        model_name=pred.model_name,
        model_version=pred.model_version,
        latency_ms=pred.latency_ms,
    )


@router.post("/predict/batch", response_model=FraudBatchResponse)
async def predict_fraud_batch(
    payload: FraudBatchRequest,
    request: Request,
) -> FraudBatchResponse:
    svc = _get_fraud_service(request)
    monitor: DriftMonitor | None = getattr(request.app.state, "drift_monitor", None)

    matrix = np.asarray(
        [tx.to_feature_vector(svc.feature_columns) for tx in payload.transactions],
        dtype=np.float32,
    )
    tx_ids = [tx.transaction_id for tx in payload.transactions]

    try:
        preds, elapsed_ms = svc.predict_matrix(matrix, transaction_ids=tx_ids)
    except Exception as exc:
        INFERENCE_REQUESTS_TOTAL.labels(model="fraud_onnx", status="error").inc()
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc)) from exc

    INFERENCE_LATENCY_SECONDS.labels(model="fraud_onnx").observe(elapsed_ms / 1000.0)
    INFERENCE_REQUESTS_TOTAL.labels(model="fraud_onnx", status="ok").inc()
    fraud_count = sum(1 for p in preds if p.is_fraud)
    legit_count = len(preds) - fraud_count
    if fraud_count:
        FRAUD_PREDICTIONS_TOTAL.labels(decision="fraud").inc(fraud_count)
    if legit_count:
        FRAUD_PREDICTIONS_TOTAL.labels(decision="legit").inc(legit_count)

    if monitor is not None and monitor.is_ready:
        monitor.record_batch(matrix)

    return FraudBatchResponse(
        count=len(preds),
        fraud_count=fraud_count,
        model_name=svc.model_name,
        model_version=svc.model_version,
        total_latency_ms=round(elapsed_ms, 4),
        predictions=[
            FraudPredictionResponse(
                transaction_id=p.transaction_id,
                fraud_probability=p.fraud_probability,
                is_fraud=p.is_fraud,
                decision=p.decision,
                threshold=p.threshold,
                model_name=p.model_name,
                model_version=p.model_version,
                latency_ms=p.latency_ms,
            )
            for p in preds
        ],
    )


@router.get("/drift")
async def get_drift_status(request: Request) -> dict[str, Any]:
    monitor = _get_drift_monitor(request)
    return monitor.get_status()


@router.post("/drift/reset")
async def reset_drift_window(request: Request) -> dict[str, Any]:
    monitor = _get_drift_monitor(request)
    return monitor.reset()
