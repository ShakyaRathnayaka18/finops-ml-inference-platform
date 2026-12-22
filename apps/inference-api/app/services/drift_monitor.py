"""Rolling-window PSI & KS-test feature drift monitor backed by Prometheus gauges."""

from __future__ import annotations

import json
import threading
from collections import deque
from typing import Any

import numpy as np
from scipy.stats import ks_2samp

from app.metrics import (
    FEATURE_DRIFT_KS_PVALUE,
    FEATURE_DRIFT_KS_STAT,
    FEATURE_DRIFT_PSI,
)
from app.services.fraud_service import resolve_artifact_path


def _parse_bin_edges(raw_edges: list[Any]) -> np.ndarray:
    parsed: list[float] = []
    for edge in raw_edges:
        if edge is None or edge == "-inf":
            parsed.append(-np.inf)
        elif edge == "inf" or edge == "+inf":
            parsed.append(np.inf)
        else:
            parsed.append(float(edge))
    return np.asarray(parsed, dtype=np.float64)


def _compute_psi(
    expected_proportions: np.ndarray,
    bin_edges: np.ndarray,
    actual_values: np.ndarray,
    eps: float = 1e-6,
) -> float:
    if actual_values.size == 0:
        return 0.0
    counts, _ = np.histogram(actual_values, bins=bin_edges)
    actual = counts.astype(np.float64) / float(actual_values.size)
    actual = np.clip(actual, eps, 1.0)
    actual = actual / actual.sum()
    psi = float(np.sum((actual - expected_proportions) * np.log(actual / expected_proportions)))
    return max(psi, 0.0)


class DriftMonitor:
    """Tracks recent production fraud features and updates PSI/KS Prometheus gauges."""

    def __init__(
        self,
        reference_stats_path: str,
        window_size: int = 500,
        min_samples: int = 30,
        warning_threshold: float = 0.10,
        critical_threshold: float = 0.25,
        recompute_every: int = 25,
    ) -> None:
        self.reference_path = resolve_artifact_path(reference_stats_path)
        self.window_size = max(int(window_size), 10)
        self.min_samples = max(int(min_samples), 1)
        self.warning_threshold = float(warning_threshold)
        self.critical_threshold = float(critical_threshold)
        self.recompute_every = max(int(recompute_every), 1)

        self._lock = threading.Lock()
        self.feature_columns: list[str] = []
        self._reference: dict[str, dict[str, Any]] = {}
        self._windows: dict[str, deque[float]] = {}
        self._latest_report: dict[str, Any] = {}
        self._total_observed: int = 0
        self._since_last_compute: int = 0
        self._dirty: bool = False

        self._load_reference()

    def _load_reference(self) -> None:
        if not self.reference_path.exists():
            return

        payload = json.loads(self.reference_path.read_text(encoding="utf-8"))
        self.feature_columns = list(payload.get("feature_columns", []))
        features_raw: dict[str, Any] = payload.get("features", {})

        for col in self.feature_columns:
            ref = features_raw[col]
            expected = np.asarray(ref["expected_proportions"], dtype=np.float64)
            expected = np.clip(expected, 1e-6, 1.0)
            expected = expected / expected.sum()
            self._reference[col] = {
                "bin_edges": _parse_bin_edges(ref["bin_edges"]),
                "expected_proportions": expected,
                "ks_reference_sample": np.asarray(ref.get("ks_reference_sample", []), dtype=np.float64),
                "mean": float(ref.get("mean", 0.0)),
            }
            self._windows[col] = deque(maxlen=self.window_size)
            FEATURE_DRIFT_PSI.labels(feature=col).set(0.0)
            FEATURE_DRIFT_KS_STAT.labels(feature=col).set(0.0)
            FEATURE_DRIFT_KS_PVALUE.labels(feature=col).set(1.0)

        self._latest_report = self._build_empty_report()

    @property
    def is_ready(self) -> bool:
        return bool(self._reference)

    def _classify(self, psi: float) -> str:
        if psi >= self.critical_threshold:
            return "critical"
        if psi >= self.warning_threshold:
            return "warning"
        return "ok"

    def _build_empty_report(self) -> dict[str, Any]:
        return {
            "ready": self.is_ready,
            "overall_status": "insufficient_data",
            "window_size": 0,
            "window_capacity": self.window_size,
            "min_samples": self.min_samples,
            "total_observed": self._total_observed,
            "max_psi": 0.0,
            "warning_threshold": self.warning_threshold,
            "critical_threshold": self.critical_threshold,
            "critical_features": [],
            "warning_features": [],
            "features": {},
        }

    def _recompute_locked(self) -> dict[str, Any]:
        current_window_size = len(self._windows[self.feature_columns[0]])
        if current_window_size < self.min_samples:
            self._latest_report = {
                **self._build_empty_report(),
                "window_size": current_window_size,
                "total_observed": self._total_observed,
            }
            self._dirty = False
            self._since_last_compute = 0
            return self._latest_report

        per_feature: dict[str, dict[str, Any]] = {}
        max_psi = 0.0
        critical_features: list[str] = []
        warning_features: list[str] = []

        for col_name in self.feature_columns:
            ref = self._reference[col_name]
            actual_vals = np.asarray(self._windows[col_name], dtype=np.float64)
            psi = _compute_psi(ref["expected_proportions"], ref["bin_edges"], actual_vals)
            ks_res = ks_2samp(ref["ks_reference_sample"], actual_vals)
            ks_stat = float(ks_res.statistic)
            ks_pvalue = float(ks_res.pvalue)
            status = self._classify(psi)

            FEATURE_DRIFT_PSI.labels(feature=col_name).set(psi)
            FEATURE_DRIFT_KS_STAT.labels(feature=col_name).set(ks_stat)
            FEATURE_DRIFT_KS_PVALUE.labels(feature=col_name).set(ks_pvalue)

            max_psi = max(max_psi, psi)
            if status == "critical":
                critical_features.append(col_name)
            elif status == "warning":
                warning_features.append(col_name)

            per_feature[col_name] = {
                "psi": round(psi, 6),
                "ks_statistic": round(ks_stat, 6),
                "ks_pvalue": ks_pvalue,
                "status": status,
                "actual_mean": round(float(np.mean(actual_vals)), 4),
                "reference_mean": round(ref["mean"], 4),
            }

        self._latest_report = {
            "ready": True,
            "overall_status": self._classify(max_psi),
            "window_size": current_window_size,
            "window_capacity": self.window_size,
            "min_samples": self.min_samples,
            "total_observed": self._total_observed,
            "max_psi": round(max_psi, 6),
            "warning_threshold": self.warning_threshold,
            "critical_threshold": self.critical_threshold,
            "critical_features": critical_features,
            "warning_features": warning_features,
            "features": per_feature,
        }
        self._dirty = False
        self._since_last_compute = 0
        return self._latest_report

    def record_batch(self, feature_matrix: np.ndarray) -> dict[str, Any]:
        """Append incoming feature vectors [N, F] and periodically recompute PSI/KS metrics."""
        if not self.is_ready:
            return self._build_empty_report()

        arr = np.asarray(feature_matrix, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)

        with self._lock:
            n_rows = arr.shape[0]
            self._total_observed += n_rows
            self._since_last_compute += n_rows
            self._dirty = True
            for col_idx, col_name in enumerate(self.feature_columns):
                self._windows[col_name].extend(arr[:, col_idx].tolist())

            current_window_size = len(self._windows[self.feature_columns[0]])
            if current_window_size >= self.min_samples and (
                self._since_last_compute >= self.recompute_every or n_rows >= self.min_samples
            ):
                return self._recompute_locked()
            return self._latest_report

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            if self.is_ready and self._dirty:
                return dict(self._recompute_locked())
            return dict(self._latest_report)

    def reset(self) -> dict[str, Any]:
        with self._lock:
            self._total_observed = 0
            self._since_last_compute = 0
            self._dirty = False
            for col_name in self.feature_columns:
                self._windows[col_name].clear()
                FEATURE_DRIFT_PSI.labels(feature=col_name).set(0.0)
                FEATURE_DRIFT_KS_STAT.labels(feature=col_name).set(0.0)
                FEATURE_DRIFT_KS_PVALUE.labels(feature=col_name).set(1.0)
            self._latest_report = self._build_empty_report()
            return dict(self._latest_report)
