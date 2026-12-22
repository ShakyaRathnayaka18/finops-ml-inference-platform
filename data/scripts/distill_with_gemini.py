"""Optional Gemini Teacher Distillation Helper for Track A Messy Invoice Generation.

Uses Gemini 2.5 Flash (via GEMINI_API_KEY) to synthesize harder, more varied OCR/email
vendor invoices with strict Pydantic v2 `InvoiceExtraction` validation and SHA-256 dedup.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv
from pydantic import ValidationError

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from data.schemas import InvoiceExtraction
from ml.slm.prompts import SYSTEM_PROMPT, build_messages, extract_json_string

TEACHER_PROMPT_TEMPLATE = """Generate {batch_size} realistic, messy B2B FinOps vendor invoices.
Vary formats wildly: OCR scan typos, forwarded email threads, European/UK/USD/LKR currencies,
multi-line SaaS/cloud/logistics invoices, and occasional duplicate or high-value risk flags.

Return a JSON array of objects, each with exactly two keys:
- "input_text": the messy raw invoice text
- "ground_truth": an object strictly matching:
  {{
    "invoice_number": "string (min 3 chars)",
    "vendor_name": "string",
    "invoice_date": "YYYY-MM-DD",
    "due_date": "YYYY-MM-DD or null",
    "currency": "USD" | "EUR" | "GBP" | "LKR",
    "subtotal_cents": integer,
    "tax_cents": integer,
    "total_cents": integer,
    "line_items": [
      {{"description": "string", "quantity": int>=1, "unit_price_cents": int>=0, "line_total_cents": int>=0}}
    ],
    "risk_flags": ["optional strings"]
  }}

CRITICAL ARITHMETIC RULES:
1. Every line_item MUST satisfy quantity * unit_price_cents == line_total_cents.
2. subtotal_cents MUST equal sum(line_total_cents).
3. subtotal_cents + tax_cents MUST equal total_cents.
Return ONLY the JSON array.
"""


def validate_and_format_distilled_items(
    raw_items: list[dict[str, Any]],
    seen_hashes: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Validate teacher-generated items against InvoiceExtraction and deduplicate by SHA-256."""
    hashes = seen_hashes if seen_hashes is not None else set()
    accepted: list[dict[str, Any]] = []

    for item in raw_items:
        input_text = str(item.get("input_text", "")).strip()
        gt_raw = item.get("ground_truth")
        if not input_text or not isinstance(gt_raw, dict):
            continue

        try:
            validated = InvoiceExtraction.model_validate(gt_raw)
        except ValidationError:
            # Skip samples that violate InvoiceExtraction schema or arithmetic rules
            continue

        content_hash = hashlib.sha256(input_text.encode("utf-8")).hexdigest()
        if content_hash in hashes:
            continue
        hashes.add(content_hash)

        gt_dict = validated.model_dump()
        accepted.append(
            {
                "id": validated.invoice_number,
                "content_hash": content_hash,
                "source": "gemini_distilled",
                "messages": build_messages(
                    input_text=input_text,
                    ground_truth=gt_dict,
                    system_prompt=SYSTEM_PROMPT,
                ),
                "input_text": input_text,
                "ground_truth": gt_dict,
            }
        )
    return accepted


def call_gemini_teacher(
    api_key: str,
    model: str = "gemini-2.5-flash",
    batch_size: int = 5,
    timeout_sec: float = 60.0,
) -> list[dict[str, Any]]:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    payload = {
        "contents": [{"parts": [{"text": TEACHER_PROMPT_TEMPLATE.format(batch_size=batch_size)}]}],
        "generationConfig": {
            "temperature": 0.9,
            "responseMimeType": "application/json",
        },
    }
    resp = httpx.post(url, params={"key": api_key}, json=payload, timeout=timeout_sec)
    resp.raise_for_status()
    data = resp.json()
    text = data["candidates"][0]["content"]["parts"][0]["text"]
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        parsed = json.loads(extract_json_string(text))
    return parsed if isinstance(parsed, list) else []


def main() -> None:
    load_dotenv(ROOT_DIR / ".env", override=False)
    parser = argparse.ArgumentParser(description="Distill diverse messy invoices via Gemini Teacher API.")
    parser.add_argument("--count", type=int, default=50, help="Target number of validated samples.")
    parser.add_argument("--batch-size", type=int, default=5)
    parser.add_argument("--model", default=os.getenv("GEMINI_BENCHMARK_MODEL", "gemini-2.5-flash"))
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT_DIR / "data" / "processed" / "invoices" / "gemini_distilled.jsonl",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.dry_run:
        print(
            json.dumps(
                {
                    "mode": "dry_run",
                    "model": args.model,
                    "target_count": args.count,
                    "batch_size": args.batch_size,
                    "output_path": str(args.out),
                },
                indent=2,
            )
        )
        return

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or api_key == "your_gemini_api_key_here":
        print("Error: Set GEMINI_API_KEY in .env before running distillation.", file=sys.stderr)
        sys.exit(1)

    seen_hashes: set[str] = set()
    collected: list[dict[str, Any]] = []
    max_rounds = max((args.count // max(args.batch_size, 1)) * 3, 5)

    for _ in range(max_rounds):
        if len(collected) >= args.count:
            break
        raw_items = call_gemini_teacher(api_key=api_key, model=args.model, batch_size=args.batch_size)
        valid_items = validate_and_format_distilled_items(raw_items, seen_hashes=seen_hashes)
        collected.extend(valid_items)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for rec in collected[: args.count]:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"Distilled {len(collected[: args.count])} validated invoices -> {args.out}")


if __name__ == "__main__":
    main()
