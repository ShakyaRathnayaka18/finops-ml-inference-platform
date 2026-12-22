"""Prometheus metrics registry for inference latency, predictions, and feature drift."""

from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram

INFERENCE_REQUESTS_TOTAL = Counter(
    "finops_inference_requests_total",
    "Total inference requests served",
    ["model", "status"],
)

INFERENCE_LATENCY_SECONDS = Histogram(
    "finops_inference_latency_seconds",
    "Model inference latency in seconds",
    ["model"],
    buckets=(0.002, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0),
)

FEATURE_DRIFT_PSI = Gauge(
    "finops_feature_drift_psi",
    "Latest Population Stability Index (PSI) drift score per input feature",
    ["feature"],
)

FEATURE_DRIFT_KS_STAT = Gauge(
    "finops_feature_drift_ks_stat",
    "Latest Kolmogorov-Smirnov (KS) two-sample statistic per input feature",
    ["feature"],
)

FEATURE_DRIFT_KS_PVALUE = Gauge(
    "finops_feature_drift_ks_pvalue",
    "Latest Kolmogorov-Smirnov (KS) two-sample p-value per input feature",
    ["feature"],
)

FRAUD_PREDICTIONS_TOTAL = Counter(
    "finops_fraud_predictions_total",
    "Total fraud vs legit predictions made by ONNX fraud model",
    ["decision"],
)

SLM_SCHEMA_VALIDITY_TOTAL = Counter(
    "finops_slm_schema_validity_total",
    "Count of valid vs invalid structured JSON extractions from SLM",
    ["valid"],
)
