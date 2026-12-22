"""Track A Head-to-Head Benchmark: Base SLM vs. Fine-Tuned SLM vs. Gemini / Amazon Bedrock.

Evaluates held-out `data/processed/invoices/test.jsonl` on:
- Field-Level F1 & Exact-Match %
- Strict Pydantic v2 JSON Schema Validity % (including arithmetic consistency)
- Throughput (tokens/sec) & p50/p95 Latency (ms)
- Estimated Cost per 10,000 requests
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parents[2]
API_DIR = ROOT_DIR / "apps" / "inference-api"
for p in (str(ROOT_DIR), str(API_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from data.schemas import InvoiceExtraction
from ml.slm.prompts import (
    SYSTEM_PROMPT,
    compute_invoice_f1,
    format_chatml,
    load_jsonl_records,
    parse_and_validate_invoice,
)

# Public per-1M-token reference pricing (USD) for cost-per-10k-requests estimation
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "mock": (0.0, 0.0),
    "llama_cpp": (0.0, 0.0),
    "vllm": (0.0, 0.0),
    "gemini-2.5-flash": (0.15, 0.60),
    "anthropic.claude-3-5-haiku-20241022-v1:0": (0.80, 4.00),
}


@dataclass(frozen=True)
class BenchmarkRow:
    label: str
    backend: str
    hardware: str
    samples: int
    field_f1: float
    exact_match_pct: float
    schema_validity_pct: float
    throughput_tok_s: float
    p50_latency_ms: float
    p95_latency_ms: float
    est_cost_per_10k_usd: float


def estimate_cost_per_10k(
    pricing_key: str,
    avg_input_tokens: float,
    avg_output_tokens: float,
) -> float:
    in_price, out_price = MODEL_PRICING_PER_1M.get(pricing_key, (0.0, 0.0))
    per_req = (avg_input_tokens * in_price + avg_output_tokens * out_price) / 1_000_000.0
    return round(per_req * 10_000.0, 2)


class BaseRunner:
    label: str
    backend: str
    hardware: str
    pricing_key: str

    def generate(self, input_text: str) -> tuple[str, int, int]:
        """Return (raw_text, input_tokens, output_tokens)."""
        raise NotImplementedError


class MockRunner(BaseRunner):
    def __init__(self) -> None:
        from app.services.slm_service import _mock_extract_invoice_json

        self._fn = _mock_extract_invoice_json
        self.label = "Rule/Mock Baseline"
        self.backend = "mock"
        self.hardware = "CPU (Local)"
        self.pricing_key = "mock"

    def generate(self, input_text: str) -> tuple[str, int, int]:
        out = self._fn(input_text)
        return out, max(len(input_text) // 4, 1), max(len(out) // 4, 1)


class LlamaCppRunner(BaseRunner):
    def __init__(self, gguf_path: Path, label: str, hardware: str = "RTX 3050 / CPU") -> None:
        from llama_cpp import Llama

        self.label = label
        self.backend = "llama_cpp"
        self.hardware = hardware
        self.pricing_key = "llama_cpp"
        self._llm = Llama(model_path=str(gguf_path), n_ctx=2048, n_gpu_layers=-1, verbose=False)

    def generate(self, input_text: str) -> tuple[str, int, int]:
        prompt = format_chatml(
            [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": input_text}],
            add_generation_prompt=True,
        )
        out = self._llm(prompt, max_tokens=512, temperature=0.0, stop=["<|im_end|>"])
        text = str(out["choices"][0]["text"])
        usage = out.get("usage", {})
        in_tok = int(usage.get("prompt_tokens", max(len(prompt) // 4, 1)))
        out_tok = int(usage.get("completion_tokens", max(len(text) // 4, 1)))
        return text, in_tok, out_tok


class VLLMRunner(BaseRunner):
    def __init__(self, base_url: str, model_id: str, label: str, hardware: str = "vLLM GPU") -> None:
        self.base_url = base_url.rstrip("/")
        self.model_id = model_id
        self.label = label
        self.backend = "vllm"
        self.hardware = hardware
        self.pricing_key = "vllm"

    def generate(self, input_text: str) -> tuple[str, int, int]:
        resp = httpx.post(
            f"{self.base_url}/chat/completions",
            json={
                "model": self.model_id,
                "temperature": 0.0,
                "max_tokens": 512,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": input_text},
                ],
            },
            timeout=60.0,
        )
        resp.raise_for_status()
        data = resp.json()
        text = str(data["choices"][0]["message"]["content"])
        usage = data.get("usage", {})
        in_tok = int(usage.get("prompt_tokens", max(len(input_text) // 4, 1)))
        out_tok = int(usage.get("completion_tokens", max(len(text) // 4, 1)))
        return text, in_tok, out_tok


class GeminiRunner(BaseRunner):
    def __init__(self, api_key: str, model_id: str = "gemini-2.5-flash") -> None:
        self.api_key = api_key
        self.model_id = model_id
        self.label = f"Frontier API ({model_id})"
        self.backend = "gemini"
        self.hardware = "Managed API"
        self.pricing_key = model_id

    def generate(self, input_text: str) -> tuple[str, int, int]:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model_id}:generateContent"
        resp = httpx.post(
            url,
            params={"key": self.api_key},
            json={
                "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
                "contents": [{"parts": [{"text": input_text}]}],
                "generationConfig": {
                    "temperature": 0.0,
                    "responseMimeType": "application/json",
                },
            },
            timeout=60.0,
        )
        resp.raise_for_status()
        data = resp.json()
        text = str(data["candidates"][0]["content"]["parts"][0]["text"])
        usage = data.get("usageMetadata", {})
        in_tok = int(usage.get("promptTokenCount", max(len(input_text) // 4, 1)))
        out_tok = int(usage.get("candidatesTokenCount", max(len(text) // 4, 1)))
        return text, in_tok, out_tok


class BedrockRunner(BaseRunner):
    def __init__(self, model_id: str = "anthropic.claude-3-5-haiku-20241022-v1:0") -> None:
        import boto3

        self.model_id = model_id
        self.label = f"Amazon Bedrock ({model_id.split('.')[1] if '.' in model_id else model_id})"
        self.backend = "bedrock"
        self.hardware = "Managed API"
        self.pricing_key = model_id
        self._client = boto3.client("bedrock-runtime", region_name=os.getenv("AWS_REGION", "us-east-1"))

    def generate(self, input_text: str) -> tuple[str, int, int]:
        resp = self._client.converse(
            modelId=self.model_id,
            system=[{"text": SYSTEM_PROMPT}],
            messages=[{"role": "user", "content": [{"text": input_text}]}],
            inferenceConfig={"temperature": 0.0, "maxTokens": 512},
        )
        text = str(resp["output"]["message"]["content"][0]["text"])
        usage = resp.get("usage", {})
        in_tok = int(usage.get("inputTokens", max(len(input_text) // 4, 1)))
        out_tok = int(usage.get("outputTokens", max(len(text) // 4, 1)))
        return text, in_tok, out_tok


def evaluate_runner(runner: BaseRunner, records: list[dict[str, Any]]) -> BenchmarkRow:
    """Evaluate a runner across held-out invoice records and aggregate quality/latency/cost metrics."""
    valid_count = 0
    exact_matches: list[float] = []
    f1_scores: list[float] = []
    latencies_ms: list[float] = []
    tps_list: list[float] = []
    in_tokens: list[int] = []
    out_tokens: list[int] = []

    for rec in records:
        t0 = time.perf_counter()
        raw_text, in_tok, out_tok = runner.generate(rec["input_text"])
        elapsed_sec = time.perf_counter() - t0

        pred, _err = parse_and_validate_invoice(raw_text)
        truth = InvoiceExtraction.model_validate(rec["ground_truth"])
        if pred is not None:
            valid_count += 1

        scores = compute_invoice_f1(pred, truth)
        exact_matches.append(scores["exact_match"])
        f1_scores.append(scores["f1"])
        latencies_ms.append(elapsed_sec * 1000.0)
        tps_list.append(out_tok / max(elapsed_sec, 1e-6))
        in_tokens.append(in_tok)
        out_tokens.append(out_tok)

    n = max(len(records), 1)
    est_cost = estimate_cost_per_10k(
        pricing_key=runner.pricing_key,
        avg_input_tokens=float(np.mean(in_tokens)),
        avg_output_tokens=float(np.mean(out_tokens)),
    )

    return BenchmarkRow(
        label=runner.label,
        backend=runner.backend,
        hardware=runner.hardware,
        samples=len(records),
        field_f1=round(float(np.mean(f1_scores)), 4),
        exact_match_pct=round(100.0 * float(np.mean(exact_matches)), 2),
        schema_validity_pct=round(100.0 * valid_count / n, 2),
        throughput_tok_s=round(float(np.mean(tps_list)), 2),
        p50_latency_ms=round(float(np.percentile(latencies_ms, 50)), 2),
        p95_latency_ms=round(float(np.percentile(latencies_ms, 95)), 2),
        est_cost_per_10k_usd=est_cost,
    )


def format_markdown_table(rows: list[BenchmarkRow]) -> str:
    header = (
        "| Model | Hardware | Field F1 | Exact-Match % | Schema Validity % | "
        "Throughput (tok/s) | p95 Latency (ms) | Est. Cost / 10k Reqs |\n"
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |"
    )
    lines = [header]
    for r in rows:
        cost_str = "~$0 (self-hosted)" if r.est_cost_per_10k_usd == 0.0 else f"${r.est_cost_per_10k_usd:.2f}"
        lines.append(
            f"| {r.label} | {r.hardware} | {r.field_f1:.4f} | {r.exact_match_pct:.1f}% | "
            f"{r.schema_validity_pct:.1f}% | {r.throughput_tok_s:.1f} | {r.p95_latency_ms:.1f} | {cost_str} |"
        )
    return "\n".join(lines)


def main() -> None:
    load_dotenv(ROOT_DIR / ".env", override=False)
    parser = argparse.ArgumentParser(description="Benchmark Track A SLM vs. Frontier APIs on test.jsonl.")
    parser.add_argument(
        "--test-path",
        type=Path,
        default=ROOT_DIR / "data" / "processed" / "invoices" / "test.jsonl",
    )
    parser.add_argument("--max-samples", type=int, default=50)
    parser.add_argument(
        "--backends",
        nargs="+",
        choices=["mock", "llama_cpp", "vllm", "gemini", "bedrock"],
        default=["mock"],
    )
    parser.add_argument(
        "--gguf-path",
        type=Path,
        default=ROOT_DIR / "artifacts" / "slm" / "qwen25-3b-invoice-q4_k_m.gguf",
    )
    parser.add_argument("--vllm-url", default=os.getenv("SLM_VLLM_BASE_URL", "http://localhost:8002/v1"))
    parser.add_argument("--vllm-model", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument(
        "--out-json",
        type=Path,
        default=ROOT_DIR / "artifacts" / "slm" / "benchmark_results.json",
    )
    args = parser.parse_args()

    records = load_jsonl_records(args.test_path, validate=True)[: args.max_samples]
    runners: list[BaseRunner] = []

    for backend in args.backends:
        if backend == "mock":
            runners.append(MockRunner())
        elif backend == "llama_cpp":
            if not args.gguf_path.exists():
                print(f"[Skip] GGUF not found at {args.gguf_path}", file=sys.stderr)
                continue
            runners.append(LlamaCppRunner(args.gguf_path, label=f"QLoRA GGUF ({args.gguf_path.name})"))
        elif backend == "vllm":
            runners.append(VLLMRunner(args.vllm_url, args.vllm_model, label=f"vLLM ({args.vllm_model})"))
        elif backend == "gemini":
            key = os.getenv("GEMINI_API_KEY", "").strip()
            if not key or key == "your_gemini_api_key_here":
                print("[Skip] GEMINI_API_KEY not configured.", file=sys.stderr)
                continue
            runners.append(GeminiRunner(key, model_id=os.getenv("GEMINI_BENCHMARK_MODEL", "gemini-2.5-flash")))
        elif backend == "bedrock":
            runners.append(
                BedrockRunner(
                    model_id=os.getenv("BEDROCK_MODEL_ID", "anthropic.claude-3-5-haiku-20241022-v1:0")
                )
            )

    rows = [evaluate_runner(r, records) for r in runners]
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps([asdict(r) for r in rows], indent=2), encoding="utf-8")

    print(format_markdown_table(rows))
    print(f"\nSaved benchmark report -> {args.out_json}")


if __name__ == "__main__":
    main()
