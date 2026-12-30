"""Publish Track A FinOps QLoRA adapter + Q4_K_M GGUF + Model Card to Hugging Face Hub.

Usage (Colab or local):
    export HF_TOKEN="hf_..."
    python ml/slm/publish_to_hf.py --repo-id Shakya18/finops-qwen2.5-3b-invoice-json
"""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi

ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_REPO_ID = "Shakya18/finops-qwen2.5-3b-invoice-json"
DEFAULT_CARD_PATH = ROOT_DIR / "ml" / "slm" / "HF_MODEL_CARD.md"
DEFAULT_CONFIG_PATH = ROOT_DIR / "configs" / "qwen25_3b_qlora.yaml"
DEFAULT_ADAPTER_DIR = ROOT_DIR / "artifacts" / "slm" / "qwen25-3b-invoice-lora"
DEFAULT_GGUF_PATH = ROOT_DIR / "artifacts" / "slm" / "qwen25-3b-invoice-q4_k_m.gguf"
DEFAULT_BENCHMARK_PATH = ROOT_DIR / "artifacts" / "slm" / "benchmark_results.json"


def render_benchmark_section(benchmark_path: Path) -> str | None:
    """Format benchmark_results.json as a Markdown table if real GGUF/API rows exist."""
    if not benchmark_path.exists():
        return None
    rows: list[dict[str, Any]] = json.loads(benchmark_path.read_text(encoding="utf-8"))
    if not rows:
        return None

    lines = [
        "## Held-Out Benchmark Results",
        "",
        "| Model / Backend | Hardware | Samples | Field F1 | Exact Match | Schema Validity | Throughput (tok/s) | p50 / p95 Latency | Est. Cost / 10k Reqs |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for row in rows:
        cost = float(row.get("est_cost_per_10k_usd", 0.0))
        cost_str = "~$0 (self-hosted)" if cost == 0 else f"${cost:.2f}"
        lines.append(
            f"| {row.get('label', row.get('backend', 'unknown'))} "
            f"| {row.get('hardware', '-')} "
            f"| {row.get('samples', '-')} "
            f"| **{float(row.get('field_f1', 0.0)):.4f}** "
            f"| {float(row.get('exact_match_pct', 0.0)):.1f}% "
            f"| **{float(row.get('schema_validity_pct', 0.0)):.1f}%** "
            f"| {float(row.get('throughput_tok_s', 0.0)):,.1f} "
            f"| {float(row.get('p50_latency_ms', 0.0)):.1f} ms / {float(row.get('p95_latency_ms', 0.0)):.1f} ms "
            f"| {cost_str} |"
        )
    return "\n".join(lines)


def build_model_card(card_template_path: Path, benchmark_path: Path) -> str:
    card_text = card_template_path.read_text(encoding="utf-8")
    bench_md = render_benchmark_section(benchmark_path)
    if bench_md:
        card_text = re.sub(
            r"<!-- BENCHMARK_TABLE_START -->.*?<!-- BENCHMARK_TABLE_END -->",
            f"<!-- BENCHMARK_TABLE_START -->\n{bench_md}\n<!-- BENCHMARK_TABLE_END -->",
            card_text,
            flags=re.DOTALL,
        )
    return card_text


def publish(
    repo_id: str,
    gguf_path: Path,
    adapter_dir: Path,
    config_path: Path,
    card_path: Path,
    benchmark_path: Path,
    private: bool = False,
) -> str:
    token = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_HUB_TOKEN")
    api = HfApi(token=token)

    api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
    print(f"[HF] Repo ready: https://huggingface.co/{repo_id}")

    # 1. Upload rendered README.md (Model Card)
    rendered_card = build_model_card(card_path, benchmark_path)
    api.upload_file(
        path_or_fileobj=rendered_card.encode("utf-8"),
        path_in_repo="README.md",
        repo_id=repo_id,
        repo_type="model",
        commit_message="Update Hugging Face Model Card and benchmark results",
    )
    print("[HF] Uploaded README.md (Model Card)")

    # 2. Upload reproducible training config
    if config_path.exists():
        api.upload_file(
            path_or_fileobj=str(config_path),
            path_in_repo=config_path.name,
            repo_id=repo_id,
            repo_type="model",
            commit_message="Add QLoRA training configuration",
        )
        print(f"[HF] Uploaded {config_path.name}")

    # 3. Upload PEFT LoRA adapter folder (if weights exist)
    has_adapter_weights = (adapter_dir / "adapter_model.safetensors").exists() or (
        adapter_dir / "adapter_model.bin"
    ).exists()
    if has_adapter_weights:
        api.upload_folder(
            folder_path=str(adapter_dir),
            path_in_repo="lora_adapter",
            repo_id=repo_id,
            repo_type="model",
            ignore_patterns=["checkpoint-*", "*.pt"],
            commit_message="Upload QLoRA PEFT adapter weights and tokenizer",
        )
        print("[HF] Uploaded lora_adapter/")
    elif (adapter_dir / "training_summary.json").exists():
        api.upload_file(
            path_or_fileobj=str(adapter_dir / "training_summary.json"),
            path_in_repo="training_summary.json",
            repo_id=repo_id,
            repo_type="model",
            commit_message="Upload training_summary.json",
        )
        print("[HF] Uploaded training_summary.json (adapter weights not found locally)")

    # 4. Upload quantized Q4_K_M GGUF (if present)
    if gguf_path.exists():
        size_gb = gguf_path.stat().st_size / (1024**3)
        print(f"[HF] Uploading {gguf_path.name} ({size_gb:.2f} GB)...")
        api.upload_file(
            path_or_fileobj=str(gguf_path),
            path_in_repo=gguf_path.name,
            repo_id=repo_id,
            repo_type="model",
            commit_message=f"Upload {gguf_path.name} (Q4_K_M quantized GGUF)",
        )
        print(f"[HF] Uploaded {gguf_path.name}")
    else:
        print(f"[HF] WARNING: GGUF not found at {gguf_path} — run Colab export or pass --gguf-path")

    # 5. Upload benchmark_results.json if present
    if benchmark_path.exists():
        api.upload_file(
            path_or_fileobj=str(benchmark_path),
            path_in_repo="benchmark_results.json",
            repo_id=repo_id,
            repo_type="model",
            commit_message="Upload benchmark_results.json",
        )
        print("[HF] Uploaded benchmark_results.json")

    if not has_adapter_weights and not gguf_path.exists():
        raise SystemExit(
            "Model card & metadata uploaded, but neither GGUF nor LoRA adapter weights were found on disk. "
            "Pass --gguf-path <path-to-gguf> or run from Google Colab after training."
        )

    return f"https://huggingface.co/{repo_id}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Publish FinOps QLoRA model to Hugging Face Hub.")
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    parser.add_argument("--gguf-path", type=Path, default=DEFAULT_GGUF_PATH)
    parser.add_argument("--adapter-dir", type=Path, default=DEFAULT_ADAPTER_DIR)
    parser.add_argument("--config-path", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--card-path", type=Path, default=DEFAULT_CARD_PATH)
    parser.add_argument("--benchmark-path", type=Path, default=DEFAULT_BENCHMARK_PATH)
    parser.add_argument("--private", action="store_true")
    args = parser.parse_args()

    url = publish(
        repo_id=args.repo_id,
        gguf_path=args.gguf_path,
        adapter_dir=args.adapter_dir,
        config_path=args.config_path,
        card_path=args.card_path,
        benchmark_path=args.benchmark_path,
        private=args.private,
    )
    print(f"\nPublished successfully: {url}")


if __name__ == "__main__":
    main()
