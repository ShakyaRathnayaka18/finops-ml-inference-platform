"""Quantized SLM Invoice Extraction Service supporting mock, llama_cpp (GGUF), and vLLM backends."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from typing import Any, Literal

import httpx
from pydantic import BaseModel, Field, ValidationError, model_validator

from app.services.fraud_service import resolve_artifact_path

SYSTEM_PROMPT = (
    "You are a precision FinOps invoice extraction model. Extract the invoice into strict JSON "
    "matching the InvoiceExtraction schema with all monetary amounts in integer cents. "
    "Return ONLY valid JSON with no markdown fences or commentary."
)

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)


class InvoiceLineItemSchema(BaseModel):
    description: str = Field(..., min_length=1, max_length=200)
    quantity: int = Field(..., ge=1, le=100_000)
    unit_price_cents: int = Field(..., ge=0)
    line_total_cents: int = Field(..., ge=0)

    @model_validator(mode="after")
    def verify_line_total(self) -> InvoiceLineItemSchema:
        expected = self.quantity * self.unit_price_cents
        if self.line_total_cents != expected:
            raise ValueError(
                f"line_total_cents ({self.line_total_cents}) != quantity * unit_price_cents ({expected})"
            )
        return self


class InvoiceExtractionSchema(BaseModel):
    invoice_number: str = Field(..., min_length=3, max_length=64)
    vendor_name: str = Field(..., min_length=2, max_length=120)
    invoice_date: str = Field(..., pattern=r"^\d{4}-\d{2}-\d{2}$")
    due_date: str | None = Field(default=None, pattern=r"^\d{4}-\d{2}-\d{2}$")
    currency: Literal["USD", "EUR", "GBP", "LKR"] = "USD"
    subtotal_cents: int = Field(..., ge=0)
    tax_cents: int = Field(..., ge=0)
    total_cents: int = Field(..., ge=0)
    line_items: list[InvoiceLineItemSchema] = Field(..., min_length=1)
    risk_flags: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def verify_totals(self) -> InvoiceExtractionSchema:
        items_sum = sum(item.line_total_cents for item in self.line_items)
        if self.subtotal_cents != items_sum:
            raise ValueError(
                f"subtotal_cents ({self.subtotal_cents}) != sum(line_items) ({items_sum})"
            )
        if self.subtotal_cents + self.tax_cents != self.total_cents:
            raise ValueError(
                f"subtotal_cents + tax_cents ({self.subtotal_cents + self.tax_cents}) != total_cents ({self.total_cents})"
            )
        return self


def _extract_json_string(raw_text: str) -> str:
    text = raw_text.strip()
    fence = _JSON_FENCE_RE.search(text)
    if fence:
        return fence.group(1).strip()
    first = text.find("{")
    last = text.rfind("}")
    if first != -1 and last != -1 and last > first:
        return text[first : last + 1].strip()
    return text


def _money_to_cents(raw: str) -> int:
    cleaned = re.sub(r"[^0-9.]", "", raw)
    return round(float(cleaned) * 100)


def _mock_extract_invoice_json(raw_text: str) -> str:
    """Deterministic zero-GPU invoice extractor for CI & local smoke tests."""
    inv_match = re.search(r"(?:INV#|Invoice|Ref=)\s*[:=]?\s*([A-Z0-9\-]{3,})", raw_text, re.IGNORECASE)
    invoice_number = inv_match.group(1).strip(".;,") if inv_match else "INV-2026-0000"

    vendor_name = "Unknown Vendor"
    star_vendor = re.search(r"\*{3}\s*(.+?)\s*\*{3}", raw_text)
    from_vendor = re.search(r"Subject:\s*Invoice\s+\S+\s+from\s+(.+)", raw_text)
    slash_vendor = re.search(r"^(.+?)\s*//\s*BILLING STATEMENT", raw_text, re.MULTILINE)
    if star_vendor:
        vendor_name = star_vendor.group(1).strip().title()
    elif from_vendor:
        vendor_name = from_vendor.group(1).strip()
    elif slash_vendor:
        vendor_name = slash_vendor.group(1).strip()

    dates = re.findall(r"\b(\d{4}-\d{2}-\d{2})\b", raw_text)
    invoice_date = dates[0] if dates else "2026-01-01"
    due_date = dates[1] if len(dates) > 1 else None

    currency: Literal["USD", "EUR", "GBP", "LKR"] = "USD"
    for curr in ("EUR", "GBP", "LKR", "USD"):
        if re.search(rf"\b{curr}\b", raw_text):
            currency = curr
            break

    line_items: list[dict[str, Any]] = []
    patterns = [
        # ocr_scan: 2x Description @ $136.52 => $273.04
        re.compile(
            r"^\s*(\d+)x\s+(.+?)\s+@\s*(?:[$]|EUR\s*|GBP\s*|LKR\s*)([\d,]+\.\d{2})\s*=>\s*(?:[$]|EUR\s*|GBP\s*|LKR\s*)([\d,]+\.\d{2})",
            re.MULTILINE,
        ),
        # email_forward: 1) Description — Qty 3 x EUR 198.88 = EUR 596.64
        re.compile(
            r"^\s*\d+\)\s+(.+?)\s+[—-]\s+Qty\s+(\d+)\s+x\s+(?:[$]|EUR\s*|GBP\s*|LKR\s*)([\d,]+\.\d{2})\s*=\s*(?:[$]|EUR\s*|GBP\s*|LKR\s*)([\d,]+\.\d{2})",
            re.MULTILINE,
        ),
        # compact_receipt: [ITEM] Description | qty=2 | unit=$10.00 | amt=$20.00
        re.compile(
            r"\[ITEM\]\s+(.+?)\s*\|\s*qty=(\d+)\s*\|\s*unit=(?:[$]|EUR\s*|GBP\s*|LKR\s*)([\d,]+\.\d{2})\s*\|\s*amt=(?:[$]|EUR\s*|GBP\s*|LKR\s*)([\d,]+\.\d{2})",
            re.MULTILINE,
        ),
    ]

    for idx, pat in enumerate(patterns):
        matches = pat.findall(raw_text)
        if matches:
            for m in matches:
                if idx == 0:
                    qty, desc, unit_s, _tot_s = int(m[0]), m[1].strip(), m[2], m[3]
                else:
                    desc, qty, unit_s, _tot_s = m[0].strip(), int(m[1]), m[2], m[3]
                unit_c = _money_to_cents(unit_s)
                line_items.append(
                    {
                        "description": desc,
                        "quantity": qty,
                        "unit_price_cents": unit_c,
                        "line_total_cents": qty * unit_c,
                    }
                )
            break

    if not line_items:
        line_items = [
            {
                "description": "Parsed Invoice Service",
                "quantity": 1,
                "unit_price_cents": 10_000,
                "line_total_cents": 10_000,
            }
        ]

    subtotal_cents = sum(item["line_total_cents"] for item in line_items)
    tax_match = re.search(
        r"(?:Tax/VAT:|Tax)\s*(?:[$]|EUR\s*|GBP\s*|LKR\s*)([\d,]+\.\d{2})",
        raw_text,
        re.IGNORECASE,
    )
    tax_cents = _money_to_cents(tax_match.group(1)) if tax_match else 0
    total_cents = subtotal_cents + tax_cents

    risk_flags: list[str] = []
    if re.search(r"duplicate|re-?submitted", raw_text, re.IGNORECASE):
        risk_flags.append("duplicate_invoice_suspected")
    if total_cents >= 1_000_000:
        risk_flags.append("high_value_approval_required")

    payload = {
        "invoice_number": invoice_number,
        "vendor_name": vendor_name,
        "invoice_date": invoice_date,
        "due_date": due_date,
        "currency": currency,
        "subtotal_cents": subtotal_cents,
        "tax_cents": tax_cents,
        "total_cents": total_cents,
        "line_items": line_items,
        "risk_flags": risk_flags,
    }
    return json.dumps(payload, separators=(",", ":"))


@dataclass(frozen=True)
class ExtractionResult:
    extraction: InvoiceExtractionSchema | None
    valid: bool
    error: str | None
    attempts: int
    backend: str
    model_id: str
    latency_ms: float
    tokens_generated: int
    tokens_per_sec: float


class SLMExtractionService:
    """Serves structured invoice JSON extraction over mock, llama_cpp GGUF, or vLLM backends."""

    def __init__(
        self,
        backend: Literal["mock", "llama_cpp", "vllm"] = "mock",
        gguf_path: str = "artifacts/slm/qwen25-3b-invoice-q4_k_m.gguf",
        vllm_base_url: str = "http://localhost:8002/v1",
        vllm_model_id: str = "Qwen/Qwen2.5-3B-Instruct",
        max_retries: int = 1,
    ) -> None:
        self.backend = backend
        self.gguf_path = resolve_artifact_path(gguf_path)
        self.vllm_base_url = vllm_base_url.rstrip("/")
        self.vllm_model_id = vllm_model_id
        self.max_retries = max(int(max_retries), 0)
        self._llama: Any | None = None

        if self.backend == "llama_cpp" and self.gguf_path.exists():
            self._init_llama_cpp()

    def _init_llama_cpp(self) -> None:
        from llama_cpp import Llama

        self._llama = Llama(
            model_path=str(self.gguf_path),
            n_ctx=2048,
            n_gpu_layers=-1,
            verbose=False,
        )

    @property
    def is_ready(self) -> bool:
        if self.backend == "mock":
            return True
        if self.backend == "llama_cpp":
            return self._llama is not None
        return True  # vllm is checked at request time

    @property
    def model_id(self) -> str:
        if self.backend == "mock":
            return "mock-deterministic-parser"
        if self.backend == "llama_cpp":
            return self.gguf_path.name
        return self.vllm_model_id

    def _generate_raw(self, prompt_text: str, repair_hint: str | None = None) -> tuple[str, int]:
        user_content = prompt_text
        if repair_hint:
            user_content = (
                f"{prompt_text}\n\n"
                f"Previous output failed schema validation with error: {repair_hint}. "
                "Fix the JSON and return ONLY valid JSON."
            )

        if self.backend == "mock":
            raw = _mock_extract_invoice_json(prompt_text)
            return raw, max(len(raw) // 4, 1)

        if self.backend == "llama_cpp":
            if self._llama is None:
                raise RuntimeError(
                    f"llama_cpp backend selected but GGUF model not loaded at {self.gguf_path}."
                )
            chatml = (
                f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
                f"<|im_start|>user\n{user_content}<|im_end|>\n"
                "<|im_start|>assistant\n"
            )
            out = self._llama(
                chatml,
                max_tokens=512,
                temperature=0.0,
                stop=["<|im_end|>"],
            )
            text = str(out["choices"][0]["text"])
            tokens = int(out.get("usage", {}).get("completion_tokens", max(len(text) // 4, 1)))
            return text, tokens

        if self.backend == "vllm":
            resp = httpx.post(
                f"{self.vllm_base_url}/chat/completions",
                json={
                    "model": self.vllm_model_id,
                    "temperature": 0.0,
                    "max_tokens": 512,
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_content},
                    ],
                },
                timeout=60.0,
            )
            resp.raise_for_status()
            data = resp.json()
            text = str(data["choices"][0]["message"]["content"])
            tokens = int(data.get("usage", {}).get("completion_tokens", max(len(text) // 4, 1)))
            return text, tokens

        raise ValueError(f"Unsupported SLM backend: {self.backend}")

    def extract(self, raw_invoice_text: str) -> ExtractionResult:
        """Run structured extraction with Pydantic v2 validation and automatic retry/repair."""
        t0 = time.perf_counter()
        last_error: str | None = None
        total_tokens = 0
        attempts = 0

        for attempt in range(1, self.max_retries + 2):
            attempts = attempt
            raw_output, tokens = self._generate_raw(raw_invoice_text, repair_hint=last_error)
            total_tokens += tokens

            json_str = _extract_json_string(raw_output)
            try:
                parsed = json.loads(json_str)
                validated = InvoiceExtractionSchema.model_validate(parsed)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                tps = total_tokens / max(elapsed_ms / 1000.0, 1e-6)
                return ExtractionResult(
                    extraction=validated,
                    valid=True,
                    error=None,
                    attempts=attempts,
                    backend=self.backend,
                    model_id=self.model_id,
                    latency_ms=round(elapsed_ms, 3),
                    tokens_generated=total_tokens,
                    tokens_per_sec=round(tps, 2),
                )
            except (json.JSONDecodeError, ValidationError) as exc:
                last_error = str(exc)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        tps = total_tokens / max(elapsed_ms / 1000.0, 1e-6)
        return ExtractionResult(
            extraction=None,
            valid=False,
            error=last_error,
            attempts=attempts,
            backend=self.backend,
            model_id=self.model_id,
            latency_ms=round(elapsed_ms, 3),
            tokens_generated=total_tokens,
            tokens_per_sec=round(tps, 2),
        )
