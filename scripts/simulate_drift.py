"""Simulate baseline vs. drifted production traffic against the Fraud ONNX API to trigger PSI alerts."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import httpx
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
API_DIR = ROOT_DIR / "apps" / "inference-api"
for p in (str(ROOT_DIR), str(API_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from data.schemas import FRAUD_FEATURE_NAMES


def df_to_payloads(df: pd.DataFrame, prefix: str, limit: int) -> list[dict[str, Any]]:
    subset = df.iloc[:limit]
    records: list[dict[str, Any]] = []
    for idx, row in subset.iterrows():
        records.append(
            {
                "transaction_id": f"{prefix}-{idx}",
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
        )
    return records


def _post_batches(client: Any, payloads: list[dict[str, Any]], batch_size: int = 100) -> int:
    total_fraud = 0
    for start in range(0, len(payloads), batch_size):
        chunk = payloads[start : start + batch_size]
        resp = client.post("/api/v1/fraud/predict/batch", json={"transactions": chunk})
        resp.raise_for_status()
        total_fraud += int(resp.json()["fraud_count"])
    return total_fraud


def run_simulation(
    base_url: str | None = None,
    in_process: bool = False,
    samples: int = 300,
    batch_size: int = 100,
) -> dict[str, Any]:
    test_csv = ROOT_DIR / "data" / "processed" / "fraud" / "test.csv"
    drifted_csv = ROOT_DIR / "data" / "processed" / "fraud" / "drifted_batch.csv"

    baseline_df = pd.read_csv(test_csv)[list(FRAUD_FEATURE_NAMES)]
    drifted_df = pd.read_csv(drifted_csv)[list(FRAUD_FEATURE_NAMES)]

    baseline_payloads = df_to_payloads(baseline_df, prefix="base", limit=samples)
    drifted_payloads = df_to_payloads(drifted_df, prefix="drift", limit=samples)

    if in_process:
        from app.main import create_app
        from fastapi.testclient import TestClient

        ctx = TestClient(create_app())
    else:
        ctx = httpx.Client(base_url=base_url or "http://localhost:8000", timeout=30.0)

    with ctx as client:
        client.post("/api/v1/fraud/drift/reset").raise_for_status()

        baseline_frauds = _post_batches(client, baseline_payloads, batch_size=batch_size)
        baseline_drift = client.get("/api/v1/fraud/drift").json()

        # Reset window and send drifted production wave
        client.post("/api/v1/fraud/drift/reset").raise_for_status()
        drifted_frauds = _post_batches(client, drifted_payloads, batch_size=batch_size)
        drifted_drift = client.get("/api/v1/fraud/drift").json()

        metrics_text = client.get("/metrics").text

    return {
        "samples_per_phase": samples,
        "baseline_fraud_flagged": baseline_frauds,
        "baseline_drift": baseline_drift,
        "drifted_fraud_flagged": drifted_frauds,
        "drifted_drift": drifted_drift,
        "prometheus_has_psi_gauge": "finops_feature_drift_psi{" in metrics_text,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Simulate baseline & drifted fraud traffic against FastAPI.")
    parser.add_argument("--base-url", default="http://localhost:8000")
    parser.add_argument(
        "--in-process",
        action="store_true",
        help="Run against in-process FastAPI TestClient instead of a remote HTTP server.",
    )
    parser.add_argument("--samples", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=100)
    args = parser.parse_args()

    result = run_simulation(
        base_url=args.base_url,
        in_process=args.in_process,
        samples=args.samples,
        batch_size=args.batch_size,
    )
    b = result["baseline_drift"]
    d = result["drifted_drift"]
    print("=== Phase 1: Baseline Traffic ===")
    print(f"Status: {b['overall_status'].upper()} | Max PSI: {b['max_psi']:.4f} | Flagged: {result['baseline_fraud_flagged']}/{args.samples}")
    print("=== Phase 2: Drifted Production Traffic ===")
    print(f"Status: {d['overall_status'].upper()} | Max PSI: {d['max_psi']:.4f} | Flagged: {result['drifted_fraud_flagged']}/{args.samples}")
    print(f"Critical Features (PSI > 0.25): {d['critical_features']}")
    for feat, stats in d["features"].items():
        print(
            f"  - {feat:20s} | PSI: {stats['psi']:.4f} | KS: {stats['ks_statistic']:.4f} "
            f"(p={stats['ks_pvalue']:.2e}) | {stats['status'].upper()}"
        )


if __name__ == "__main__":
    main()
