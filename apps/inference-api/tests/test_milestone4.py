"""Milestone 4 Tests: Track A QLoRA Config, ChatML Formatting, Dry-Run, Distillation & Colab Notebook."""

from __future__ import annotations

import json
from pathlib import Path

from ml.slm.prompts import (
    compute_invoice_f1,
    format_chatml,
    format_record_for_sft,
    load_jsonl_records,
    parse_and_validate_invoice,
)
from ml.slm.train_qlora import train_qlora

from data.schemas import InvoiceExtraction
from data.scripts.distill_with_gemini import validate_and_format_distilled_items

ROOT_DIR = Path(__file__).resolve().parents[3]


def test_prompt_formatting_and_json_extraction_f1() -> None:
    train_path = ROOT_DIR / "data" / "processed" / "invoices" / "train.jsonl"
    records = load_jsonl_records(train_path, validate=True)[:5]
    assert len(records) == 5

    sft_text = format_record_for_sft(records[0])
    assert "<|im_start|>system" in sft_text
    assert "<|im_start|>user" in sft_text
    assert "<|im_start|>assistant" in sft_text
    assert "<|im_end|>" in sft_text

    gen_prompt = format_chatml(records[0]["messages"][:2], add_generation_prompt=True)
    assert gen_prompt.endswith("<|im_start|>assistant\n")

    gt_json = json.dumps(records[0]["ground_truth"])
    fenced = f"Here is the extracted invoice:\n```json\n{gt_json}\n```"
    parsed, err = parse_and_validate_invoice(fenced)
    assert err is None
    assert parsed is not None

    truth = InvoiceExtraction.model_validate(records[0]["ground_truth"])
    scores = compute_invoice_f1(parsed, truth)
    assert scores["exact_match"] == 1.0
    assert scores["f1"] == 1.0


def test_qlora_train_dry_run_validates_config_and_splits() -> None:
    cfg_path = ROOT_DIR / "configs" / "qwen25_3b_qlora.yaml"
    summary = train_qlora(config_path=cfg_path, dry_run=True)

    assert summary["mode"] == "dry_run"
    assert summary["base_model_id"] == "Qwen/Qwen2.5-3B-Instruct"
    assert summary["quantization"] == "4bit-nf4"
    assert summary["lora_r"] == 16
    assert summary["train_samples"] > 0
    assert summary["val_samples"] > 0
    assert summary["test_samples"] > 0
    assert summary["effective_batch_size"] == 16


def test_gemini_distillation_validator_filters_bad_math_and_deduplicates() -> None:
    valid_gt = {
        "invoice_number": "INV-DIST-001",
        "vendor_name": "Meridian SaaS Analytics",
        "invoice_date": "2026-08-01",
        "due_date": "2026-08-31",
        "currency": "USD",
        "subtotal_cents": 20_000,
        "tax_cents": 2_000,
        "total_cents": 22_000,
        "line_items": [
            {
                "description": "Cloud Node",
                "quantity": 2,
                "unit_price_cents": 10_000,
                "line_total_cents": 20_000,
            }
        ],
        "risk_flags": [],
    }
    bad_math_gt = {**valid_gt, "invoice_number": "INV-DIST-BAD", "total_cents": 99_999}

    raw_items = [
        {"input_text": "Invoice INV-DIST-001 Total $220.00", "ground_truth": valid_gt},
        {"input_text": "Invoice INV-DIST-001 Total $220.00", "ground_truth": valid_gt},  # duplicate
        {"input_text": "Invoice INV-DIST-BAD Total $999.99", "ground_truth": bad_math_gt},  # invalid math
    ]
    accepted = validate_and_format_distilled_items(raw_items)
    assert len(accepted) == 1
    assert accepted[0]["id"] == "INV-DIST-001"
    assert accepted[0]["source"] == "gemini_distilled"


def test_colab_qlora_runner_notebook_is_valid_nbformat() -> None:
    nb_path = ROOT_DIR / "notebooks" / "colab_qlora_runner.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 8
    all_source = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
    assert "ml/slm/train_qlora.py" in all_source
    assert "llama-quantize" in all_source
    assert "Q4_K_M" in all_source
