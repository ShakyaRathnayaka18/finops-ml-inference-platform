"""Healthcheck and Prometheus metrics endpoints."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

import app.metrics  # noqa: F401  # ensure custom Prometheus collectors are registered
from app.config import Settings, get_settings
from app.services.drift_monitor import DriftMonitor
from app.services.fraud_service import FraudInferenceService, resolve_artifact_path

router = APIRouter(tags=["system"])


@router.get("/health")
async def health_check(
    request: Request,
    settings: Annotated[Settings, Depends(get_settings)],
) -> dict:
    fraud_svc: FraudInferenceService | None = getattr(request.app.state, "fraud_service", None)
    drift_mon: DriftMonitor | None = getattr(request.app.state, "drift_monitor", None)
    onnx_ready = fraud_svc.is_ready if fraud_svc is not None else resolve_artifact_path(settings.fraud_onnx_model_path).exists()
    gguf_ready = resolve_artifact_path(settings.slm_gguf_path).exists()
    return {
        "status": "ok",
        "service": settings.app_name,
        "version": settings.app_version,
        "tracks": {
            "track_a_slm": {
                "backend": settings.slm_backend,
                "gguf_artifact_present": gguf_ready,
            },
            "track_b_fraud_onnx": {
                "onnx_artifact_present": onnx_ready,
                "model_name": fraud_svc.model_name if fraud_svc is not None else "unloaded",
                "threshold": fraud_svc.threshold if fraud_svc is not None else settings.fraud_threshold,
                "drift_reference_loaded": drift_mon.is_ready if drift_mon is not None else False,
            },
        },
        "mlflow_tracking_uri": settings.mlflow_tracking_uri,
        "aws_endpoint_url": settings.aws_endpoint_url,
    }


@router.get("/metrics")
async def prometheus_metrics() -> Response:
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)
