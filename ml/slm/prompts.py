"""Shared prompt templates, JSON extraction, Pydantic validation, and F1 scoring for Track A SLM."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

from pydantic import ValidationError

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from data.schemas import InvoiceExtraction

SYSTEM_PROMPT = (
    "You are a precision FinOps invoice extraction model. Extract the invoice into strict JSON "
    "matching the InvoiceExtraction schema with all monetary amounts in integer cents. "
    "Return ONLY valid JSON with no markdown fences or commentary."
)

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)


def load_jsonl_records(path: Path, validate: bool = True) -> list[dict[str, Any]]:
    """Load JSONL invoice records and optionally validate every ground_truth with Pydantic v2."""
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            item = json.loads(stripped)
            if validate and "ground_truth" in item:
                try:
                    InvoiceExtraction.model_validate(item["ground_truth"])
                except ValidationError as exc:
                    raise ValueError(f"Invalid ground_truth at {path}:{line_num}: {exc}") from exc
            records.append(item)
    return records


def build_messages(
    input_text: str,
    ground_truth: dict[str, Any] | None = None,
    system_prompt: str = SYSTEM_PROMPT,
) -> list[dict[str, str]]:
    """Build standard chat messages list for training or inference."""
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": input_text},
    ]
    if ground_truth is not None:
        messages.append(
            {
                "role": "assistant",
                "content": json.dumps(ground_truth, separators=(",", ":"), ensure_ascii=False),
            }
        )
    return messages


def format_chatml(
    messages: list[dict[str, str]],
    add_generation_prompt: bool = False,
) -> str:
    """Render messages in Qwen2.5 ChatML format deterministically (no tokenizer required)."""
    parts: list[str] = []
    for msg in messages:
        role = msg["role"]
        content = msg["content"]
        parts.append(f"<|im_start|>{role}\n{content}<|im_end|>")
    if add_generation_prompt:
        parts.append("<|im_start|>assistant\n")
    return "\n".join(parts)


def format_record_for_sft(
    record: dict[str, Any],
    tokenizer: Any | None = None,
) -> str:
    """Format a dataset record into a single supervised fine-tuning text string."""
    messages = record.get("messages") or build_messages(
        input_text=record["input_text"],
        ground_truth=record["ground_truth"],
    )
    if tokenizer is not None and hasattr(tokenizer, "apply_chat_template"):
        return str(tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False))
    return format_chatml(messages, add_generation_prompt=False)


def extract_json_string(raw_text: str) -> str:
    """Extract the first JSON object from raw LLM output (handles markdown fences and chatter)."""
    text = raw_text.strip()
    fence_match = _JSON_FENCE_RE.search(text)
    if fence_match:
        return fence_match.group(1).strip()

    first_brace = text.find("{")
    last_brace = text.rfind("}")
    if first_brace != -1 and last_brace != -1 and last_brace > first_brace:
        return text[first_brace : last_brace + 1].strip()
    return text


def parse_and_validate_invoice(raw_text: str) -> tuple[InvoiceExtraction | None, str | None]:
    """Parse raw model text into a validated InvoiceExtraction, returning (model, error_msg)."""
    json_str = extract_json_string(raw_text)
    try:
        parsed = json.loads(json_str)
    except json.JSONDecodeError as exc:
        return None, f"JSONDecodeError: {exc}"

    try:
        validated = InvoiceExtraction.model_validate(parsed)
    except ValidationError as exc:
        return None, f"ValidationError: {exc.errors()[0]['msg']}"
    return validated, None


def _flatten_invoice_fields(invoice: InvoiceExtraction) -> dict[str, Any]:
    """Flatten top-level fields and line items into comparable key-value pairs for F1 scoring."""
    flat: dict[str, Any] = {
        "invoice_number": invoice.invoice_number.strip(),
        "vendor_name": invoice.vendor_name.strip().lower(),
        "invoice_date": invoice.invoice_date,
        "due_date": invoice.due_date,
        "currency": invoice.currency,
        "subtotal_cents": invoice.subtotal_cents,
        "tax_cents": invoice.tax_cents,
        "total_cents": invoice.total_cents,
        "risk_flags": sorted(invoice.risk_flags),
    }
    for idx, item in enumerate(invoice.line_items):
        flat[f"line_items[{idx}].description"] = item.description.strip().lower()
        flat[f"line_items[{idx}].quantity"] = item.quantity
        flat[f"line_items[{idx}].unit_price_cents"] = item.unit_price_cents
        flat[f"line_items[{idx}].line_total_cents"] = item.line_total_cents
    return flat


def compute_invoice_f1(
    pred: InvoiceExtraction | None,
    truth: InvoiceExtraction,
) -> dict[str, float]:
    """Compute field-level precision, recall, F1, and full-document exact match."""
    truth_fields = _flatten_invoice_fields(truth)
    if pred is None:
        return {
            "exact_match": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
        }

    pred_fields = _flatten_invoice_fields(pred)
    matches = sum(1 for k, v in pred_fields.items() if k in truth_fields and truth_fields[k] == v)
    precision = matches / max(len(pred_fields), 1)
    recall = matches / max(len(truth_fields), 1)
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    exact_match = 1.0 if pred_fields == truth_fields else 0.0
    return {
        "exact_match": exact_match,
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(f1, 6),
    }
