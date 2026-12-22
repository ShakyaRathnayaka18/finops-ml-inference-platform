"""Milestone 3 Tests: ONNX FastAPI Fraud Serving, <50ms p95 SLO, and Live PSI/KS Drift Alerts."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from ml.fraud.drift import evaluate_dataframe_drift

from app.main import create_app
from data.schemas import FRAUD_FEATURE_NAMES

ROOT_DIR = Path(__file__).resolve().parents[3]


def _row_to_payload(row: pd.Series, tx_id: str) -> dict:
    return {
        "transaction_id": tx_id,
        "amount": float(row["amount"]),
        "hour_of_day": int(row["hour_of_day"]),
        "tx_velocity_1h": int(row["tx_velocity_1h"]),
        "geo_distance_km": float(row["geo_distance_km"]),
        "device_trust_score": float(row["device_trust_score"]),
        "account_age_days": int(row["account_age_days"]),
        "card_present": int(row["card_present"]),
        "is_international": int(row["is_international"]),
        "merchant_risk_score": float(row["merchant_risk_score"]),
    }


def test_offline_drift_engine_separates_baseline_and_drifted_batches() -> None:
    ref_path = ROOT_DIR / "artifacts" / "fraud" / "reference_stats.json"
    test_csv = ROOT_DIR / "data" / "processed" / "fraud" / "test.csv"
    drifted_csv = ROOT_DIR / "data" / "processed" / "fraud" / "drifted_batch.csv"

    baseline_report = evaluate_dataframe_drift(ref_path, test_csv)
    assert baseline_report["overall_status"] == "ok"
    assert baseline_report["max_psi"] < 0.10

    drifted_report = evaluate_dataframe_drift(ref_path, drifted_csv)
    assert drifted_report["overall_status"] == "critical"
    assert drifted_report["max_psi"] > 0.25
    assert "tx_velocity_1h" in drifted_report["critical_features"]
    assert "device_trust_score" in drifted_report["critical_features"]
    assert drifted_report["features"]["tx_velocity_1h"]["ks_pvalue"] < 1e-6


def test_fraud_single_and_batch_onnx_endpoints() -> None:
    test_df = pd.read_csv(ROOT_DIR / "data" / "processed" / "fraud" / "test.csv")
    sample_payload = _row_to_payload(test_df.iloc[0], tx_id="tx-single-1")
    batch_payloads = [_row_to_payload(test_df.iloc[i], tx_id=f"tx-batch-{i}") for i in range(25)]

    with TestClient(create_app()) as client:
        health = client.get("/health").json()
        assert health["tracks"]["track_b_fraud_onnx"]["onnx_artifact_present"] is True
        assert health["tracks"]["track_b_fraud_onnx"]["drift_reference_loaded"] is True

        single = client.post("/api/v1/fraud/predict", json=sample_payload)
        assert single.status_code == 200
        body = single.json()
        assert body["transaction_id"] == "tx-single-1"
        assert 0.0 <= body["fraud_probability"] <= 1.0
        assert body["decision"] in {"fraud", "legit"}
        assert body["latency_ms"] < 50.0

        batch = client.post("/api/v1/fraud/predict/batch", json={"transactions": batch_payloads})
        assert batch.status_code == 200
        b_body = batch.json()
        assert b_body["count"] == 25
        assert len(b_body["predictions"]) == 25
        assert b_body["total_latency_ms"] < 50.0


def test_live_api_drift_detection_updates_prometheus_gauges() -> None:
    test_df = pd.read_csv(ROOT_DIR / "data" / "processed" / "fraud" / "test.csv")[list(FRAUD_FEATURE_NAMES)]
    drifted_df = pd.read_csv(ROOT_DIR / "data" / "processed" / "fraud" / "drifted_batch.csv")[
        list(FRAUD_FEATURE_NAMES)
    ]

    baseline_batch = [_row_to_payload(test_df.iloc[i], tx_id=f"b-{i}") for i in range(250)]
    drifted_batch = [_row_to_payload(drifted_df.iloc[i], tx_id=f"d-{i}") for i in range(250)]

    with TestClient(create_app()) as client:
        client.post("/api/v1/fraud/drift/reset")

        resp = client.post("/api/v1/fraud/predict/batch", json={"transactions": baseline_batch})
        assert resp.status_code == 200
        base_status = client.get("/api/v1/fraud/drift").json()
        assert base_status["overall_status"] == "ok"
        assert base_status["max_psi"] < 0.15

        # Reset and push drifted wave
        client.post("/api/v1/fraud/drift/reset")
        resp2 = client.post("/api/v1/fraud/predict/batch", json={"transactions": drifted_batch})
        assert resp2.status_code == 200
        drift_status = client.get("/api/v1/fraud/drift").json()
        assert drift_status["overall_status"] == "critical"
        assert drift_status["max_psi"] > 0.25
        assert len(drift_status["critical_features"]) >= 3

        metrics_text = client.get("/metrics").text
        assert 'finops_feature_drift_psi{feature="tx_velocity_1h"}' in metrics_text
        assert 'finops_feature_drift_ks_stat{feature="tx_velocity_1h"}' in metrics_text
        assert 'finops_fraud_predictions_total{decision=' in metrics_text


def test_fraud_predict_api_meets_50ms_p95_slo() -> None:
    test_df = pd.read_csv(ROOT_DIR / "data" / "processed" / "fraud" / "test.csv")
    payloads = [_row_to_payload(test_df.iloc[i], tx_id=f"slo-{i}") for i in range(100)]

    latencies_ms: list[float] = []
    with TestClient(create_app()) as client:
        # Warmup
        for i in range(10):
            assert client.post("/api/v1/fraud/predict", json=payloads[i]).status_code == 200

        for payload in payloads:
            t0 = time.perf_counter()
            resp = client.post("/api/v1/fraud/predict", json=payload)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            assert resp.status_code == 200

    p95_ms = float(np.percentile(latencies_ms, 95))
    assert p95_ms < 50.0, f"API p95 latency {p95_ms:.2f} ms exceeded 50ms SLO"


def test_grafana_dashboard_json_is_valid() -> None:
    dash_path = (
        ROOT_DIR
        / "infra"
        / "grafana"
        / "provisioning"
        / "dashboards"
        / "finops_fraud_drift.json"
    )
    payload = json.loads(dash_path.read_text(encoding="utf-8"))
    assert payload["uid"] == "finops-fraud-onnx-drift"
    assert len(payload["panels"]) >= 4
