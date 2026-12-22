# Track A: Fine-Tuned SLM Extraction Pipeline (`ml/slm`)

Implemented in **Milestone 4**:
- `prompts.py` — Shared Qwen2.5 ChatML formatting, JSON fence stripping, Pydantic v2 `InvoiceExtraction` validation, and field-level Exact-Match / F1 scoring
- `train_qlora.py` — Reproducible PyTorch + HF Transformers + PEFT + 4-bit NF4 `bitsandbytes` QLoRA fine-tuning (`Qwen2.5-3B-Instruct`, `seed=42`, MLflow tracking, optional FP16 LoRA merge, and CPU `--dry-run` validator)
- `requirements.txt` — Colab / CUDA QLoRA training dependencies
- `notebooks/colab_qlora_runner.ipynb` — Thin Google Colab Free T4 runner + `llama.cpp` `Q4_K_M` GGUF quantization export
- `data/scripts/distill_with_gemini.py` — Optional Gemini 2.5 Flash Teacher distillation helper with strict Pydantic validation & SHA-256 deduplication

Implemented in **Milestone 5**:
- `benchmark.py` — Head-to-head evaluator on held-out `test.jsonl` across `mock`, `llama_cpp` (local GGUF), `vllm`, `gemini` (Gemini 2.5 Flash), and `bedrock` (Amazon Bedrock Haiku), reporting Field F1, Exact-Match %, Schema Validity %, tok/s, p95 latency, and est. cost / 10k requests
- FastAPI `POST /api/v1/invoices/extract` (`apps/inference-api/app/services/slm_service.py` + `app/routers/invoices.py`) with strict Pydantic v2 validation, automatic retry/repair loop, and Prometheus `finops_slm_schema_validity_total` metrics

## Usage

```powershell
# Local CPU dry-run (validates YAML config, leak-free splits, and ChatML formatting)
.\apps\inference-api\.venv\Scripts\python.exe ml\slm\train_qlora.py --dry-run

# On Google Colab Free T4 (or Linux CUDA GPU): train + merge LoRA into FP16
python ml/slm/train_qlora.py --config configs/qwen25_3b_qlora.yaml --merge-and-save

# Run Track A head-to-head benchmark (add llama_cpp, gemini, bedrock as configured)
.\apps\inference-api\.venv\Scripts\python.exe ml\slm\benchmark.py --backends mock --max-samples 50
```
