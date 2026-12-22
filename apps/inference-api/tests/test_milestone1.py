"""Milestone 1 Tests: Data Contracts, Leak-Free Splits, Drift Shift, and FastAPI Serving."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.main import create_app
from data.schemas import FraudTransaction, InvoiceExtraction, InvoiceLineItem
from data.scripts.build_fraud_dataset import generate_fraud_dataframe, stratified_split
from data.scripts.build_invoice_dataset import generate_synthetic_records, split_leak_free


def test_invoice_extraction_rejects_arithmetic_mismatch() -> None:
    with pytest.raises(ValidationError):
        InvoiceExtraction(
            invoice_number="INV-2026-0001",
            vendor_name="CloudScale Hosting LLC",
            invoice_date="2026-05-01",
            currency="USD",
            subtotal_cents=10_000,
            tax_cents=1_000,
            total_cents=99_999,  # Wrong total
            line_items=[
                InvoiceLineItem(
                    description="GPU Node",
                    quantity=1,
                    unit_price_cents=10_000,
                    line_total_cents=10_000,
                )
            ],
        )


def test_track_a_invoice_dataset_is_deduplicated_and_leak_free() -> None:
    records = generate_synthetic_records(count=120, seed=42)
    assert len(records) == 120

    train, val, test = split_leak_free(records, seed=42)
    assert len(train) == 96
    assert len(val) == 12
    assert len(test) == 12

    h_train = {r["content_hash"] for r in train}
    h_val = {r["content_hash"] for r in val}
    h_test = {r["content_hash"] for r in test}
    assert h_train.isdisjoint(h_val)
    assert h_train.isdisjoint(h_test)
    assert h_val.isdisjoint(h_test)

    # Every generated ground_truth must pass strict Pydantic validation
    for sample in test:
        parsed = InvoiceExtraction.model_validate(sample["ground_truth"])
        assert parsed.subtotal_cents + parsed.tax_cents == parsed.total_cents


def test_track_b_fraud_dataset_preserves_imbalance_and_creates_real_drift() -> None:
    df = generate_fraud_dataframe(rows=4_000, seed=42, drifted=False)
    train, _val, test = stratified_split(df, seed=42)

    assert abs(train["is_fraud"].mean() - test["is_fraud"].mean()) < 0.005
    assert 0.005 < train["is_fraud"].mean() < 0.06  # Realistic rare fraud class

    drifted = generate_fraud_dataframe(rows=2_000, seed=99, drifted=True)
    # Drifted production batch should clearly shift key distributions
    assert drifted["tx_velocity_1h"].mean() > df["tx_velocity_1h"].mean() * 2.5
    assert drifted["is_international"].mean() > df["is_international"].mean() * 2.5
    assert drifted["device_trust_score"].mean() < df["device_trust_score"].mean() * 0.6


def test_fraud_transaction_feature_vector_order() -> None:
    tx = FraudTransaction(
        amount=250.50,
        hour_of_day=2,
        tx_velocity_1h=9,
        geo_distance_km=1200.0,
        device_trust_score=0.18,
        account_age_days=12,
        card_present=0,
        is_international=1,
        merchant_risk_score=0.82,
    )
    vec = tx.to_feature_vector()
    assert len(vec) == 9
    assert vec[0] == 250.50
    assert vec[-1] == 0.82


def test_health_and_prometheus_metrics_endpoints() -> None:
    with TestClient(create_app()) as client:
        health = client.get("/health")
        assert health.status_code == 200
        body = health.json()
        assert body["status"] == "ok"
        assert body["tracks"]["track_a_slm"]["backend"] == "mock"

        metrics = client.get("/metrics")
        assert metrics.status_code == 200
        assert "finops_inference_latency_seconds" in metrics.text
        assert "finops_feature_drift_psi" in metrics.text
