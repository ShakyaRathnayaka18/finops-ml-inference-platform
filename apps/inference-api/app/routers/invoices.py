"""Track A Quantized SLM Invoice Extraction API endpoints."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request, status
from pydantic import BaseModel, Field

from app.metrics import (
    INFERENCE_LATENCY_SECONDS,
    INFERENCE_REQUESTS_TOTAL,
    SLM_SCHEMA_VALIDITY_TOTAL,
)
from app.services.slm_service import InvoiceExtractionSchema, SLMExtractionService

router = APIRouter(prefix="/api/v1/invoices", tags=["slm-invoices"])


class InvoiceExtractRequest(BaseModel):
    raw_text: str = Field(..., min_length=10, max_length=20_000)


class InvoiceExtractResponse(BaseModel):
    valid: bool
    extraction: InvoiceExtractionSchema | None
    error: str | None
    attempts: int
    backend: str
    model_id: str
    latency_ms: float
    tokens_generated: int
    tokens_per_sec: float


def _get_slm_service(request: Request) -> SLMExtractionService:
    svc: SLMExtractionService | None = getattr(request.app.state, "slm_service", None)
    if svc is None or not svc.is_ready:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="SLM extraction service is not ready. Check SLM_BACKEND and GGUF artifact path.",
        )
    return svc


@router.post("/extract", response_model=InvoiceExtractResponse)
async def extract_invoice(
    payload: InvoiceExtractRequest,
    request: Request,
) -> InvoiceExtractResponse:
    svc = _get_slm_service(request)

    try:
        result = svc.extract(payload.raw_text)
    except Exception as exc:
        INFERENCE_REQUESTS_TOTAL.labels(model="slm_extract", status="error").inc()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        ) from exc

    INFERENCE_LATENCY_SECONDS.labels(model="slm_extract").observe(result.latency_ms / 1000.0)
    INFERENCE_REQUESTS_TOTAL.labels(model="slm_extract", status="ok").inc()
    SLM_SCHEMA_VALIDITY_TOTAL.labels(valid="true" if result.valid else "false").inc()

    return InvoiceExtractResponse(
        valid=result.valid,
        extraction=result.extraction,
        error=result.error,
        attempts=result.attempts,
        backend=result.backend,
        model_id=result.model_id,
        latency_ms=result.latency_ms,
        tokens_generated=result.tokens_generated,
        tokens_per_sec=result.tokens_per_sec,
    )
