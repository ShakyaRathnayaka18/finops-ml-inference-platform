"""Thread-safe ONNX Runtime fraud scoring service for sub-50ms p95 CPU inference."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort

DEFAULT_FRAUD_FEATURES: tuple[str, ...] = (
    "amount",
    "hour_of_day",
    "tx_velocity_1h",
    "geo_distance_km",
    "device_trust_score",
    "account_age_days",
    "card_present",
    "is_international",
    "merchant_risk_score",
)


def resolve_artifact_path(path_str: str) -> Path:
    """Resolve an artifact path relative to cwd, app dir, or monorepo root."""
    candidate = Path(path_str)
    if candidate.is_absolute() or candidate.exists():
        return candidate

    repo_root = Path(__file__).resolve().parents[4]
    repo_candidate = repo_root / candidate
    if repo_candidate.exists():
        return repo_candidate

    return candidate


@dataclass(frozen=True)
class FraudPrediction:
    transaction_id: str | None
    fraud_probability: float
    is_fraud: bool
    decision: str
    threshold: float
    model_name: str
    model_version: str
    latency_ms: float


class FraudInferenceService:
    """Manages an ONNX Runtime InferenceSession and metadata for Track B fraud scoring."""

    def __init__(
        self,
        onnx_model_path: str,
        metadata_path: str | None = None,
        default_threshold: float = 0.50,
    ) -> None:
        self.onnx_path = resolve_artifact_path(onnx_model_path)
        self.metadata_path = resolve_artifact_path(metadata_path) if metadata_path else None
        self.default_threshold = float(default_threshold)

        self.session: ort.InferenceSession | None = None
        self.input_name: str = "float_input"
        self.feature_columns: tuple[str, ...] = DEFAULT_FRAUD_FEATURES
        self.model_name: str = "unloaded"
        self.model_version: str = "0"
        self.threshold: float = self.default_threshold

        self._load()

    def _load(self) -> None:
        if self.metadata_path and self.metadata_path.exists():
            meta: dict[str, Any] = json.loads(self.metadata_path.read_text(encoding="utf-8"))
            self.model_name = str(meta.get("winning_model", "fraud_onnx"))
            self.model_version = str(meta.get("registry_model_version") or "1")
            if "decision_threshold" in meta:
                self.threshold = float(meta["decision_threshold"])
            if "feature_columns" in meta:
                self.feature_columns = tuple(meta["feature_columns"])

        if not self.onnx_path.exists():
            return

        sess_options = ort.SessionOptions()
        sess_options.intra_op_num_threads = 1
        sess_options.inter_op_num_threads = 1
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self.session = ort.InferenceSession(
            str(self.onnx_path),
            sess_options=sess_options,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name
        if self.model_name == "unloaded":
            self.model_name = self.onnx_path.stem

    @property
    def is_ready(self) -> bool:
        return self.session is not None

    def _extract_fraud_probabilities(self, raw_outputs: list[Any]) -> np.ndarray:
        prob_output = raw_outputs[1] if len(raw_outputs) > 1 else raw_outputs[0]
        if isinstance(prob_output, list):
            return np.asarray(
                [float(row.get(1, row.get("1", 0.0))) for row in prob_output],
                dtype=np.float64,
            )
        arr = np.asarray(prob_output, dtype=np.float64)
        if arr.ndim == 2 and arr.shape[1] >= 2:
            return arr[:, 1]
        return arr.reshape(-1)

    def predict_matrix(
        self,
        feature_matrix: np.ndarray,
        transaction_ids: list[str | None] | None = None,
    ) -> tuple[list[FraudPrediction], float]:
        """Run vectorized ONNX inference on [N, F] float32 matrix and return predictions + total ms."""
        if self.session is None:
            raise RuntimeError(
                f"Fraud ONNX model is not loaded (expected at {self.onnx_path}). "
                "Run `ml/fraud/train.py` first."
            )

        x_f32 = np.asarray(feature_matrix, dtype=np.float32)
        if x_f32.ndim == 1:
            x_f32 = x_f32.reshape(1, -1)

        t0 = time.perf_counter()
        raw_outputs = self.session.run(None, {self.input_name: x_f32})
        probs = self._extract_fraud_probabilities(raw_outputs)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        n_rows = len(probs)
        per_item_ms = elapsed_ms / max(n_rows, 1)
        ids = transaction_ids if transaction_ids is not None else [None] * n_rows

        predictions: list[FraudPrediction] = []
        for tx_id, prob in zip(ids, probs, strict=True):
            prob_val = float(np.clip(prob, 0.0, 1.0))
            is_fraud = prob_val >= self.threshold
            predictions.append(
                FraudPrediction(
                    transaction_id=tx_id,
                    fraud_probability=round(prob_val, 6),
                    is_fraud=is_fraud,
                    decision="fraud" if is_fraud else "legit",
                    threshold=round(self.threshold, 6),
                    model_name=self.model_name,
                    model_version=self.model_version,
                    latency_ms=round(per_item_ms, 4),
                )
            )
        return predictions, elapsed_ms
