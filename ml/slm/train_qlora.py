"""Track A QLoRA Fine-Tuning Pipeline for Qwen2.5-3B-Instruct (Google Colab Free T4 15GB Profile).

Reproducible training script supporting:
- 4-bit NF4 QLoRA via `bitsandbytes` + `peft` + `trl` SFTTrainer
- Deterministic seeding (`seed=42`), cosine LR schedule, gradient checkpointing
- MLflow experiment tracking (remote server or automatic local SQLite fallback)
- Optional LoRA merge into FP16 weights for `llama.cpp` Q4_K_M GGUF conversion
- `--dry-run` mode to validate config, leak-free splits, and ChatML formatting on CPU / CI
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import yaml
from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ml.slm.prompts import format_record_for_sft, load_jsonl_records


def load_qlora_config(config_path: Path) -> dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_mlflow_tracking_uri(requested_uri: str | None = None) -> tuple[str, bool]:
    """Use remote MLflow server if reachable; otherwise fall back to local SQLite store."""
    candidate = requested_uri or os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
    parsed = urlparse(candidate)

    if parsed.scheme in {"http", "https"}:
        health_url = f"{candidate.rstrip('/')}/health"
        try:
            with urllib.request.urlopen(health_url, timeout=2.0) as resp:
                if resp.status < 500:
                    return candidate, True
        except (OSError, urllib.error.URLError, ValueError):
            pass

        local_mlflow_dir = ROOT_DIR / "artifacts" / "mlflow"
        local_mlflow_dir.mkdir(parents=True, exist_ok=True)
        db_path = (local_mlflow_dir / "mlflow.db").as_posix()
        return f"sqlite:///{db_path}", False

    return candidate, True


def verify_splits_leak_free(
    train_records: list[dict[str, Any]],
    val_records: list[dict[str, Any]],
    test_records: list[dict[str, Any]],
) -> None:
    """Assert zero SHA-256 content_hash overlap across train/val/test splits."""
    h_train = {r["content_hash"] for r in train_records if "content_hash" in r}
    h_val = {r["content_hash"] for r in val_records if "content_hash" in r}
    h_test = {r["content_hash"] for r in test_records if "content_hash" in r}

    if not h_train.isdisjoint(h_val) or not h_train.isdisjoint(h_test) or not h_val.isdisjoint(h_test):
        raise ValueError("Data leakage detected: overlapping content_hash across train/val/test splits.")


def run_dry_run(
    cfg: dict[str, Any],
    train_records: list[dict[str, Any]],
    val_records: list[dict[str, Any]],
    test_records: list[dict[str, Any]],
) -> dict[str, Any]:
    """Validate config, dataset schema, leak-free splits, and ChatML formatting without GPU."""
    sample_formatted = [format_record_for_sft(r) for r in train_records[:5]]
    avg_chars = sum(len(s) for s in sample_formatted) / max(len(sample_formatted), 1)
    est_tokens = int(avg_chars / 3.8)

    model_cfg = cfg["model"]
    lora_cfg = cfg["lora"]
    train_cfg = cfg["training"]
    export_cfg = cfg["export"]

    return {
        "mode": "dry_run",
        "experiment_name": cfg.get("experiment_name", "finops-slm-invoice-extraction"),
        "seed": int(cfg.get("seed", 42)),
        "base_model_id": model_cfg["base_model_id"],
        "quantization": f"4bit-{model_cfg.get('bnb_4bit_quant_type', 'nf4')}",
        "lora_r": int(lora_cfg["r"]),
        "lora_alpha": int(lora_cfg["lora_alpha"]),
        "target_modules": list(lora_cfg["target_modules"]),
        "train_samples": len(train_records),
        "val_samples": len(val_records),
        "test_samples": len(test_records),
        "avg_sample_chars": round(avg_chars, 1),
        "est_sample_tokens": est_tokens,
        "max_seq_length": int(model_cfg.get("max_seq_length", 1024)),
        "epochs": int(train_cfg.get("num_train_epochs", 3)),
        "effective_batch_size": (
            int(train_cfg.get("per_device_train_batch_size", 2))
            * int(train_cfg.get("gradient_accumulation_steps", 8))
        ),
        "adapter_dir": export_cfg["adapter_dir"],
        "gguf_output_path": export_cfg["gguf_output_path"],
        "sample_preview_chars": len(sample_formatted[0]) if sample_formatted else 0,
    }


def train_qlora(
    config_path: Path,
    tracking_uri: str | None = None,
    output_dir: Path | None = None,
    max_train_samples: int | None = None,
    max_val_samples: int | None = None,
    merge_and_save: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Execute QLoRA fine-tuning (or dry-run validation) from YAML config."""
    load_dotenv(ROOT_DIR / ".env", override=False)
    cfg = load_qlora_config(config_path)

    seed = int(cfg.get("seed", 42))
    data_cfg = cfg["data"]
    train_records = load_jsonl_records(ROOT_DIR / data_cfg["train_path"], validate=True)
    val_records = load_jsonl_records(ROOT_DIR / data_cfg["val_path"], validate=True)
    test_records = load_jsonl_records(ROOT_DIR / data_cfg["test_path"], validate=True)

    verify_splits_leak_free(train_records, val_records, test_records)

    if max_train_samples is not None:
        train_records = train_records[:max_train_samples]
    if max_val_samples is not None:
        val_records = val_records[:max_val_samples]

    if dry_run:
        return run_dry_run(cfg, train_records, val_records, test_records)

    # Heavy GPU / HF imports are loaded lazily so CPU CI can import & test dry-run cleanly.
    import mlflow
    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        set_seed,
    )
    from trl import SFTConfig, SFTTrainer

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU is required for 4-bit QLoRA training. "
            "Run on Google Colab Free T4 (notebooks/colab_qlora_runner.ipynb) or pass --dry-run on CPU."
        )

    set_seed(seed)
    model_cfg = cfg["model"]
    lora_cfg = cfg["lora"]
    train_cfg = cfg["training"]
    export_cfg = cfg["export"]

    base_model_id: str = str(model_cfg["base_model_id"])
    max_seq_length = int(model_cfg.get("max_seq_length", 1024))
    adapter_dir = (output_dir or (ROOT_DIR / export_cfg["adapter_dir"])).resolve()
    adapter_dir.mkdir(parents=True, exist_ok=True)

    compute_dtype_str = str(model_cfg.get("bnb_4bit_compute_dtype", "float16"))
    compute_dtype = torch.bfloat16 if compute_dtype_str == "bfloat16" else torch.float16

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=bool(model_cfg.get("load_in_4bit", True)),
        bnb_4bit_quant_type=str(model_cfg.get("bnb_4bit_quant_type", "nf4")),
        bnb_4bit_use_double_quant=bool(model_cfg.get("bnb_4bit_use_double_quant", True)),
        bnb_4bit_compute_dtype=compute_dtype,
    )

    tokenizer = AutoTokenizer.from_pretrained(base_model_id, trust_remote_code=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(
        base_model_id,
        quantization_config=bnb_config,
        device_map="auto",
        dtype=compute_dtype,
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    peft_config = LoraConfig(
        r=int(lora_cfg.get("r", 16)),
        lora_alpha=int(lora_cfg.get("lora_alpha", 32)),
        lora_dropout=float(lora_cfg.get("lora_dropout", 0.05)),
        bias=str(lora_cfg.get("bias", "none")),
        task_type="CAUSAL_LM",
        target_modules=list(lora_cfg["target_modules"]),
    )
    model = get_peft_model(model, peft_config)
    # Eliminate any residual bfloat16 tensors on T4 GPUs (SM 7.5 lacks native bf16)
    for param in model.parameters():
        if param.dtype == torch.bfloat16:
            param.data = param.data.to(torch.float32 if param.requires_grad else torch.float16)
        elif param.requires_grad and param.dtype != torch.float32:
            param.data = param.data.to(torch.float32)

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_pct = 100.0 * trainable_params / max(total_params, 1)

    train_ds = Dataset.from_list([{"text": format_record_for_sft(r, tokenizer)} for r in train_records])
    val_ds = Dataset.from_list([{"text": format_record_for_sft(r, tokenizer)} for r in val_records])

    sft_params = set(inspect.signature(SFTConfig.__init__).parameters.keys())
    eff_bs = int(train_cfg.get("per_device_train_batch_size", 2)) * int(
        train_cfg.get("gradient_accumulation_steps", 8)
    )
    total_steps = max(
        int((len(train_records) / max(eff_bs, 1)) * float(train_cfg.get("num_train_epochs", 3))),
        1,
    )
    warmup_ratio = float(train_cfg.get("warmup_ratio", 0.05))
    warmup_steps = max(int(total_steps * warmup_ratio), 1)

    sft_kwargs: dict[str, Any] = {
        "output_dir": str(adapter_dir / "checkpoints"),
        "num_train_epochs": float(train_cfg.get("num_train_epochs", 3)),
        "per_device_train_batch_size": int(train_cfg.get("per_device_train_batch_size", 2)),
        "per_device_eval_batch_size": int(train_cfg.get("per_device_train_batch_size", 2)),
        "gradient_accumulation_steps": int(train_cfg.get("gradient_accumulation_steps", 8)),
        "learning_rate": float(train_cfg.get("learning_rate", 2e-4)),
        "lr_scheduler_type": str(train_cfg.get("lr_scheduler_type", "cosine")),
        "weight_decay": float(train_cfg.get("weight_decay", 0.01)),
        "logging_steps": int(train_cfg.get("logging_steps", 10)),
        "eval_strategy": str(train_cfg.get("eval_strategy", "epoch")),
        "save_strategy": str(train_cfg.get("save_strategy", "epoch")),
        "save_total_limit": 2,
        "fp16": False,
        "bf16": False,
        "optim": "paged_adamw_8bit",
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "seed": seed,
        "report_to": "none",
        "dataset_text_field": "text",
        "packing": False,
    }
    if "warmup_ratio" in sft_params:
        sft_kwargs["warmup_ratio"] = warmup_ratio
    elif "warmup_steps" in sft_params:
        sft_kwargs["warmup_steps"] = warmup_steps

    if "max_length" in sft_params:
        sft_kwargs["max_length"] = max_seq_length
    elif "max_seq_length" in sft_params:
        sft_kwargs["max_seq_length"] = max_seq_length

    sft_config = SFTConfig(**sft_kwargs)

    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
    )

    resolved_uri, _is_remote = resolve_mlflow_tracking_uri(tracking_uri)
    mlflow.set_tracking_uri(resolved_uri)
    experiment_name = str(cfg.get("experiment_name", "finops-slm-invoice-extraction"))
    mlflow.set_experiment(experiment_name)

    t0 = time.perf_counter()
    with mlflow.start_run(run_name="qwen25-3b-qlora") as run:
        mlflow.log_params(
            {
                "base_model_id": base_model_id,
                "seed": seed,
                "max_seq_length": max_seq_length,
                "lora_r": lora_cfg["r"],
                "lora_alpha": lora_cfg["lora_alpha"],
                "lora_dropout": lora_cfg["lora_dropout"],
                "epochs": train_cfg["num_train_epochs"],
                "learning_rate": train_cfg["learning_rate"],
                "train_samples": len(train_records),
                "val_samples": len(val_records),
                "trainable_params": trainable_params,
                "trainable_pct": round(trainable_pct, 4),
                "gpu_name": torch.cuda.get_device_name(0),
            }
        )

        train_result = trainer.train()
        eval_metrics = trainer.evaluate()
        elapsed_sec = time.perf_counter() - t0

        mlflow.log_metrics(
            {
                "train_loss": float(train_result.training_loss),
                "eval_loss": float(eval_metrics.get("eval_loss", 0.0)),
                "train_runtime_sec": round(elapsed_sec, 2),
            }
        )

        trainer.model.save_pretrained(str(adapter_dir))
        tokenizer.save_pretrained(str(adapter_dir))

        merged_dir: Path | None = None
        if merge_and_save:
            merged_dir = adapter_dir.parent / f"{adapter_dir.name}-merged-fp16"
            merged_dir.mkdir(parents=True, exist_ok=True)
            del trainer, model
            torch.cuda.empty_cache()

            from peft import PeftModel

            base_fp16 = AutoModelForCausalLM.from_pretrained(
                base_model_id,
                dtype=torch.float16,
                device_map="cpu",
            )
            merged_model = PeftModel.from_pretrained(base_fp16, str(adapter_dir)).merge_and_unload()
            merged_model.save_pretrained(str(merged_dir), safe_serialization=True)
            tokenizer.save_pretrained(str(merged_dir))

        summary = {
            "experiment_name": experiment_name,
            "mlflow_run_id": run.info.run_id,
            "base_model_id": base_model_id,
            "seed": seed,
            "gpu_name": torch.cuda.get_device_name(0),
            "trainable_params": trainable_params,
            "total_params": total_params,
            "trainable_pct": round(trainable_pct, 4),
            "train_samples": len(train_records),
            "val_samples": len(val_records),
            "train_loss": float(train_result.training_loss),
            "eval_loss": float(eval_metrics.get("eval_loss", 0.0)),
            "train_runtime_sec": round(elapsed_sec, 2),
            "adapter_dir": str(adapter_dir),
            "merged_fp16_dir": str(merged_dir) if merged_dir else None,
        }
        summary_path = adapter_dir / "training_summary.json"
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        mlflow.log_artifact(str(summary_path), artifact_path="summary")

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune Qwen2.5-3B-Instruct with 4-bit QLoRA.")
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT_DIR / "configs" / "qwen25_3b_qlora.yaml",
    )
    parser.add_argument("--tracking-uri", type=str, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    parser.add_argument(
        "--merge-and-save",
        action="store_true",
        help="Merge LoRA adapter into FP16 weights for llama.cpp Q4_K_M GGUF conversion.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate config, leak-free splits, and ChatML formatting without GPU.",
    )
    args = parser.parse_args()

    result = train_qlora(
        config_path=args.config,
        tracking_uri=args.tracking_uri,
        output_dir=args.output_dir,
        max_train_samples=args.max_train_samples,
        max_val_samples=args.max_val_samples,
        merge_and_save=args.merge_and_save,
        dry_run=args.dry_run,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
