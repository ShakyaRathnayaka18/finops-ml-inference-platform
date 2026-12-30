---
language:
- en
license: apache-2.0
base_model: Qwen/Qwen2.5-3B-Instruct
library_name: peft
pipeline_tag: text-generation
tags:
- qlora
- peft
- gguf
- qwen2.5
- finops
- invoice-extraction
- structured-output
- pydantic
- quantized
model-index:
- name: finops-qwen2.5-3b-invoice-json
  results:
  - task:
      type: text-generation
      name: Structured Invoice Extraction (JSON)
    dataset:
      name: FinOps Leak-Free Invoice Benchmark (seed=42)
      type: synthetic-finops-invoices
    metrics:
    - name: Eval Token Accuracy
      type: accuracy
      value: 94.15
    - name: Eval Cross-Entropy Loss
      type: loss
      value: 0.1465
---

# FinOps `Qwen2.5-3B-Instruct` — Structured Invoice-to-JSON Extractor (QLoRA + Q4_K_M GGUF)

A domain-specialized **3B Small Language Model (SLM)** fine-tuned with **4-bit NF4 QLoRA** from [`Qwen/Qwen2.5-3B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct) to extract unstructured vendor invoices and payment logs into **strict, Pydantic v2-validated JSON** with integer-cent arithmetic invariants.

Built as Track A of the **[FinOps ML & SLM Inference Platform](https://github.com/ShakyaRathnayaka18/finops-ml-inference-platform)** — designed to train on a free **Google Colab Tesla T4 (15 GB)** and serve locally on consumer GPUs (e.g., **RTX 3050** / ~2.3 GB VRAM) or CPU via a compact **1.83 GB `Q4_K_M` GGUF**.

- **Author:** [Shakya Rathnayaka](https://shakyarathnayaka.vercel.app)
- **Architecture Deep-Dive:** [FinOps ML & SLM Inference Platform Article](https://shakyarathnayaka.vercel.app/articles/finops-ml-slm-inference-platform)
- **Source Code & Training Pipeline:** [github.com/ShakyaRathnayaka18/finops-ml-inference-platform](https://github.com/ShakyaRathnayaka18/finops-ml-inference-platform)

---

## Included Artifacts

| Path | Format | Purpose |
| :--- | :--- | :--- |
| `qwen25-3b-invoice-q4_k_m.gguf` | `GGUF` (`Q4_K_M`, ~1.83 GB) | Low-memory local / edge serving via `llama.cpp`, `llama-cpp-python`, or Ollama |
| `lora_adapter/` | PEFT SafeTensors (`r=16, alpha=32`) | Lightweight LoRA adapter weights + tokenizer for `transformers` / `peft` / vLLM |
| `qwen25_3b_qlora.yaml` | YAML | Exact reproducible training configuration (`seed=42`) |
| `training_summary.json` | JSON | MLflow run metadata, parameter counts, and final train/eval losses |

---

## Training Summary & Reproducibility

Trained on **Google Colab Free Tesla T4 (15 GB)** using leak-free SHA-256 deduplicated train/val/test splits (`seed=42`):

| Parameter | Value |
| :--- | :--- |
| **Base Model** | `Qwen/Qwen2.5-3B-Instruct` |
| **Quantization (Training)** | 4-bit NF4 (`bnb_4bit_use_double_quant=true`, `fp16` compute) |
| **LoRA Config** | `r=16`, `lora_alpha=32`, `lora_dropout=0.05`, `bias="none"` |
| **Target Modules** | `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` |
| **Trainable Parameters** | `29,933,568` / `1,728,606,208` (**1.73%**) |
| **Schedule** | 3 epochs, effective batch size 16 (`2 × 8`), cosine LR `2e-4`, warmup `0.05` |
| **Train Loss** | `0.3633` |
| **Eval Loss** | `0.1465` |
| **Eval Token Accuracy** | **`94.15%`** |
| **Runtime (T4)** | `1,832.7 s` (~30.5 min) |

<!-- BENCHMARK_TABLE_START -->
## Held-Out Evaluation

> Run `python ml/slm/benchmark.py --backends mock llama_cpp --max-samples 50` (included in `notebooks/colab_qlora_runner.ipynb`) to populate live held-out Field F1, JSON Schema Validity %, and tok/s latency on your target hardware.
<!-- BENCHMARK_TABLE_END -->

---

## Output Contract (`InvoiceExtraction` Schema)

The model emits **raw JSON only** (no markdown fences or commentary), with all monetary amounts represented in **integer cents** satisfying three Pydantic v2 arithmetic validators:
1. `line_item.quantity * line_item.unit_price_cents == line_item.line_total_cents`
2. `sum(line_item.line_total_cents) == subtotal_cents`
3. `subtotal_cents + tax_cents == total_cents`

```json
{
  "invoice_number": "INV-2026-04182",
  "vendor_name": "CloudScale Infrastructure Ltd",
  "invoice_date": "2026-11-14",
  "due_date": "2026-12-14",
  "currency": "USD",
  "subtotal_cents": 149000,
  "tax_cents": 11920,
  "total_cents": 160920,
  "line_items": [
    {
      "description": "Managed PostgreSQL Cluster (Nov 2026)",
      "quantity": 2,
      "unit_price_cents": 74500,
      "line_total_cents": 149000
    }
  ],
  "risk_flags": []
}
```

---

## Quick Start

### 1. Local Inference with `llama-cpp-python` (GGUF `Q4_K_M`)

```python
from huggingface_hub import hf_hub_download
from llama_cpp import Llama

gguf_path = hf_hub_download(
    repo_id="Shakya18/finops-qwen2.5-3b-invoice-json",
    filename="qwen25-3b-invoice-q4_k_m.gguf",
)

llm = Llama(model_path=gguf_path, n_ctx=2048, n_gpu_layers=-1, verbose=False)

system_prompt = (
    "You are a precision FinOps invoice extraction model. Extract the invoice into strict JSON "
    "matching the InvoiceExtraction schema with all monetary amounts in integer cents. "
    "Return ONLY valid JSON with no markdown fences or commentary."
)

invoice_text = "INVOICE #INV-9041 | Vendor: Apex Hosting | Date: 2026-11-10 | 2x GPU Node @ $120.00 | Tax: $24.00 | Total: $264.00 USD"

prompt = (
    f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
    f"<|im_start|>user\n{invoice_text}<|im_end|>\n"
    "<|im_start|>assistant\n"
)

out = llm(prompt, max_tokens=512, temperature=0.0, stop=["<|im_end|>"])
print(out["choices"][0]["text"])
```

### 2. Loading the LoRA Adapter with `transformers` + `peft`

```python
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base_id = "Qwen/Qwen2.5-3B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(base_id)
base_model = AutoModelForCausalLM.from_pretrained(
    base_id,
    torch_dtype=torch.float16,
    device_map="auto",
)
model = PeftModel.from_pretrained(
    base_model,
    "Shakya18/finops-qwen2.5-3b-invoice-json",
    subfolder="lora_adapter",
)
```

---

## Limitations & Intended Use

- Designed for **structured FinOps invoice/receipt extraction** into the `InvoiceExtraction` JSON schema (`USD`, `EUR`, `GBP`, `LKR`).
- Always validate outputs through the Pydantic v2 schema (`data/schemas.py`) in production before posting ledger entries; reject or route arithmetic mismatches to human review.
- Not intended for general-purpose open-ended chat.
