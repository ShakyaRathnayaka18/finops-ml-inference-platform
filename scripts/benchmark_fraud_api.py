"""Benchmark end-to-end FastAPI Track B ONNX fraud scoring latency against < 50ms p95 SLO."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
API_DIR = ROOT_DIR / "apps" / "inference-api"
for p in (str(ROOT_DIR), str(API_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from data.schemas import FRAUD_FEATURE_NAMES


def run_benchmark(
    base_url: str | None = None,
    in_process: bool = False,
    n_requests: int = 200,
    warmup: int = 20,
    max_p95_ms: float = 50.0,
) -> dict[str, Any]:
    test_csv = ROOT_DIR / "data" / "processed" / "fraud" / "test.csv"
    df = pd.read_csv(test_csv)[list(FRAUD_FEATURE_NAMES)]

    payloads = [
        {
            "transaction_id": f"bench-{idx}",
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
        for idx, row in df.iloc[: max(n_requests, warmup)].iterrows()
    ]

    if in_process:
        from app.main import create_app
        from fastapi.testclient import TestClient

        ctx = TestClient(create_app())
    else:
        ctx = httpx.Client(base_url=base_url or "http://localhost:8000", timeout=30.0)

    e2e_latencies_ms: list[float] = []
    onnx_latencies_ms: list[float] = []

    with ctx as client:
        for i in range(warmup):
            resp = client.post("/api/v1/fraud/predict", json=payloads[i % len(payloads)])
            resp.raise_for_status()

        t_start = time.perf_counter()
        for i in range(n_requests):
            t0 = time.perf_counter()
            resp = client.post("/api/v1/fraud/predict", json=payloads[i % len(payloads)])
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            resp.raise_for_status()
            e2e_latencies_ms.append(elapsed_ms)
            onnx_latencies_ms.append(float(resp.json()["latency_ms"]))
        total_sec = time.perf_counter() - t_start

    e2e = np.asarray(e2e_latencies_ms, dtype=np.float64)
    onnx = np.asarray(onnx_latencies_ms, dtype=np.float64)
    p95 = float(np.percentile(e2e, 95))

    return {
        "mode": "in_process" if in_process else (base_url or "http://localhost:8000"),
        "requests": n_requests,
        "throughput_rps": round(n_requests / max(total_sec, 1e-6), 2),
        "e2e_mean_ms": round(float(np.mean(e2e)), 3),
        "e2e_p50_ms": round(float(np.percentile(e2e, 50)), 3),
        "e2e_p95_ms": round(p95, 3),
        "e2e_p99_ms": round(float(np.percentile(e2e, 99)), 3),
        "onnx_p95_ms": round(float(np.percentile(onnx, 95)), 4),
        "slo_target_ms": max_p95_ms,
        "slo_passed": p95 < max_p95_ms,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Track B ONNX FastAPI endpoint latency.")
    parser.add_argument("--base-url", default="http://localhost:8000")
    parser.add_argument("--in-process", action="store_true")
    parser.add_argument("--requests", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--max-p95-ms", type=float, default=50.0)
    args = parser.parse_args()

    report = run_benchmark(
        base_url=args.base_url,
        in_process=args.in_process,
        n_requests=args.requests,
        warmup=args.warmup,
        max_p95_ms=args.max_p95_ms,
    )
    print(json.dumps(report, indent=2))
    if not report["slo_passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
