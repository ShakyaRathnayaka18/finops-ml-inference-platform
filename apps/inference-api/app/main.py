"""FastAPI application entry point for FinOps ML & SLM Inference Platform."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import Settings, get_settings
from app.routers import fraud, health, invoices
from app.services.drift_monitor import DriftMonitor
from app.services.fraud_service import FraudInferenceService
from app.services.slm_service import SLMExtractionService


def create_app(settings: Settings | None = None) -> FastAPI:
    cfg = settings or get_settings()

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        application.state.settings = cfg
        application.state.fraud_service = FraudInferenceService(
            onnx_model_path=cfg.fraud_onnx_model_path,
            metadata_path=cfg.fraud_metadata_path,
            default_threshold=cfg.fraud_threshold,
        )
        application.state.drift_monitor = DriftMonitor(
            reference_stats_path=cfg.fraud_reference_stats_path,
            window_size=cfg.drift_window_size,
            min_samples=cfg.drift_min_samples,
            warning_threshold=cfg.drift_psi_warning,
            critical_threshold=cfg.drift_psi_critical,
        )
        application.state.slm_service = SLMExtractionService(
            backend=cfg.slm_backend,
            gguf_path=cfg.slm_gguf_path,
            vllm_base_url=cfg.slm_vllm_base_url,
        )
        yield

    app = FastAPI(
        title=cfg.app_name,
        version=cfg.app_version,
        description=(
            "Async FastAPI serving platform for Track A (QLoRA Fine-Tuned SLM Invoice Extraction) "
            "and Track B (ONNX Runtime Payment Fraud Detection with PSI/KS Drift Alerts)."
        ),
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(health.router)
    app.include_router(fraud.router)
    app.include_router(invoices.router)
    return app


app = create_app()
