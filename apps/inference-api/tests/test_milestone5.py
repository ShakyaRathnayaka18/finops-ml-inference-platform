"""Milestone 5 Tests: Track A SLM Extraction API, Retry/Repair Loop & Head-to-Head Benchmark."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient
from ml.slm.benchmark import MockRunner, estimate_cost_per_10k, evaluate_runner, format_markdown_table
from ml.slm.prompts import load_jsonl_records

from app.main import create_app
from app.services.slm_service import SLMExtractionService

ROOT_DIR = Path(__file__).resolve().parents[3]


def test_invoices_extract_endpoint_returns_strict_validated_json() -> None:
    test_records = load_jsonl_records(ROOT_DIR / "data" / "processed" / "invoices" / "test.jsonl")[:5]

    with TestClient(create_app()) as client:
        for rec in test_records:
            resp = client.post("/api/v1/invoices/extract", json={"raw_text": rec["input_text"]})
            assert resp.status_code == 200
            body = resp.json()
            assert body["valid"] is True
            assert body["error"] is None
            assert body["attempts"] == 1
            ext = body["extraction"]
            assert ext["invoice_number"] == rec["ground_truth"]["invoice_number"]
            assert ext["subtotal_cents"] + ext["tax_cents"] == ext["total_cents"]

        metrics = client.get("/metrics").text
        assert 'finops_slm_schema_validity_total{valid="true"}' in metrics
        assert 'finops_inference_requests_total{model="slm_extract",status="ok"}' in metrics


def test_slm_service_retry_repair_recovers_from_invalid_first_attempt(monkeypatch) -> None:
    svc = SLMExtractionService(backend="mock", max_retries=1)
    valid_json = json.dumps(
        {
            "invoice_number": "INV-2026-9001",
            "vendor_name": "Helix Security Labs",
            "invoice_date": "2026-06-01",
            "due_date": "2026-07-01",
            "currency": "USD",
            "subtotal_cents": 10_000,
            "tax_cents": 1_000,
            "total_cents": 11_000,
            "line_items": [
                {
                    "description": "Audit Connector",
                    "quantity": 1,
                    "unit_price_cents": 10_000,
                    "line_total_cents": 10_000,
                }
            ],
            "risk_flags": [],
        }
    )
    calls = {"count": 0}

    def fake_generate(_prompt: str, repair_hint: str | None = None) -> tuple[str, int]:
        calls["count"] += 1
        if calls["count"] == 1:
            return '{"invoice_number": "INV-BAD", "total_cents": 999}', 12
        assert repair_hint is not None
        return valid_json, 45

    monkeypatch.setattr(svc, "_generate_raw", fake_generate)
    result = svc.extract("Invoice INV-2026-9001 from Helix Security Labs Total $110.00")
    assert result.valid is True
    assert result.attempts == 2
    assert result.extraction is not None
    assert result.extraction.total_cents == 11_000


def test_track_a_benchmark_runner_and_cost_estimator() -> None:
    test_records = load_jsonl_records(ROOT_DIR / "data" / "processed" / "invoices" / "test.jsonl")[:20]
    row = evaluate_runner(MockRunner(), test_records)
    assert row.samples == 20
    assert row.schema_validity_pct == 100.0
    assert row.field_f1 >= 0.90
    assert row.est_cost_per_10k_usd == 0.0

    md = format_markdown_table([row])
    assert "Rule/Mock Baseline" in md
    assert "self-hosted" in md

    gemini_cost = estimate_cost_per_10k("gemini-2.5-flash", avg_input_tokens=300, avg_output_tokens=180)
    bedrock_cost = estimate_cost_per_10k(
        "anthropic.claude-3-5-haiku-20241022-v1:0", avg_input_tokens=300, avg_output_tokens=180
    )
    assert 0.0 < gemini_cost < bedrock_cost
