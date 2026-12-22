"""Typed settings for FinOps ML & SLM Inference API."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=("../../.env", ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "FinOps ML & SLM Inference API"
    app_version: str = "0.1.0"
    log_level: str = "INFO"

    # MLflow & AWS/LocalStack
    mlflow_tracking_uri: str = "http://localhost:5000"
    aws_region: str = "us-east-1"
    aws_endpoint_url: str = "http://localhost:4566"

    # Track A (SLM)
    slm_backend: Literal["mock", "llama_cpp", "vllm"] = "mock"
    slm_gguf_path: str = "artifacts/slm/qwen25-3b-invoice-q4_k_m.gguf"
    slm_vllm_base_url: str = "http://localhost:8002/v1"

    # Track B (ONNX Fraud)
    fraud_onnx_model_path: str = "artifacts/fraud/fraud_model.onnx"
    fraud_metadata_path: str = "artifacts/fraud/model_metadata.json"
    fraud_reference_stats_path: str = "artifacts/fraud/reference_stats.json"
    fraud_threshold: float = 0.50
    drift_psi_warning: float = 0.10
    drift_psi_critical: float = 0.25
    drift_window_size: int = 500
    drift_min_samples: int = 30


@lru_cache
def get_settings() -> Settings:
    return Settings()
