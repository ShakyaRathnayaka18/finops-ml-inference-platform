# Project Plan & Engineering Handoff — FinOps ML & SLM Inference Platform

> **Purpose of this file:** Single source of truth for continuing development across new chat sessions. Open `finops-ml-inference-platform` as your workspace and reference `@PROJECT_PLAN.md` at the start of any new chat.

---

## 1. Project Overview & Locked Decisions

- **Blueprint Reference:** Project 2 from `../2026_portfolio_projects_blueprint.md` (Weeks 7–9) + AWS services roadmap from `../AWS_Services.md`
- **Target Roles:** AI / ML Engineer (Primary), Python Backend Engineer (ML Serving), MLOps Engineer
- **Combined Theme (Track A + Track B):** **FinOps Invoice Extraction & Payment Fraud ML Platform**
  - **Track A (Fine-Tuned SLM):** Fine-tune `Qwen2.5-3B-Instruct` with 4-bit QLoRA (`PyTorch` + `PEFT` + `bitsandbytes`) on **Google Colab Free T4 (15 GB VRAM)** to extract strict Pydantic JSON from messy invoices; serve quantized (`Q4_K_M` GGUF) locally on **Laptop RTX 3050** / CPU behind FastAPI; benchmark head-to-head vs. Base SLM and Frontier API (**Google Gemini** / **Amazon Bedrock**).
  - **Track B (Classical ML + ONNX + Drift):** Imbalanced payment fraud detection (`scikit-learn`, `XGBoost`, `LightGBM`, `PyTorch` MLP) trained locally, logged & registered in **MLflow**, exported to **ONNX Runtime** (< 50ms p95 FastAPI serving), with **PSI / KS-test data-drift alerts** in **Prometheus + Grafana**.
- **Repository Root:** `c:\Users\Setha\Documents\My Projects\finops-ml-inference-platform`

---

## 2. Local Hardware & Windows Dev Notes

- **GPU Split:**
  - **Laptop RTX 3050 (4–6 GB VRAM):** Local Track B training (seconds), ONNX serving, and local **Q4_K_M GGUF** inference for `Qwen2.5-3B` (~2.3 GB VRAM).
  - **Google Colab Free T4 (15 GB VRAM):** Track A 4-bit QLoRA training (~15–25 min) via clean reproducible `ml/slm/train_qlora.py` + thin Colab runner notebook.
- **OS / Shell:** Windows + Windows PowerShell 5.1 (use `;` not `&&` when chaining commands).
- **Python:** System default is Python 3.15; **use `py -3.13`** locally (Docker uses `python:3.12-slim`).
  - Existing API venv: `apps/inference-api/.venv`
  - Tests: `.\apps\inference-api\.venv\Scripts\pytest.exe apps\inference-api\tests -v`
  - Linter: `.\apps\inference-api\.venv\Scripts\ruff.exe check apps\inference-api data ml`
- **AWS Credit-Safety Guardrails (From `../AWS_Services.md`):**
  - Use **LocalStack S3** locally (`s3://finops-ml-datasets`, `s3://finops-mlflow-artifacts`) for \$0 dev.
  - On real AWS: S3 + ephemeral **ECS Fargate** (ONNX FastAPI serving) + ephemeral **SageMaker AI** training/endpoint benchmark script — **shut down SageMaker endpoints immediately after benchmarking** so you never drain your \$200 credits. Zero NAT Gateways, zero EKS.

---

## 3. Shared Data Contracts & Dataset Engineering (`data/`)

- **Track A Schema (`InvoiceExtraction` in `data/schemas.py`):**
  - `invoice_number`, `vendor_name`, `invoice_date` (`YYYY-MM-DD`), `due_date`, `currency` (`USD|EUR|GBP|LKR`), `subtotal_cents`, `tax_cents`, `total_cents`, `line_items[]`, `risk_flags[]`
  - Enforces strict arithmetic consistency (`subtotal_cents + tax_cents == total_cents` validator).
  - Builder (`data/scripts/build_invoice_dataset.py`): supports `--source synthetic` (deterministic messy invoices with OCR typos, mixed formats, extra noise — zero network needed for CI) and `--source cord_v2` (downloads `naver-clova-ix/cord-v2` from Hugging Face). Performs **exact SHA-256 content deduplication** and deterministic **80/10/10 leak-free `train/val/test` splits** with zero vendor/template overlap across splits where applicable.
- **Track B Schema (`FraudTransaction` in `data/schemas.py`):**
  - Features: `amount`, `hour_of_day`, `tx_velocity_1h`, `geo_distance_km`, `device_trust_score`, `account_age_days`, `card_present`, `is_international`, `merchant_risk_score`
  - Builder (`data/scripts/build_fraud_dataset.py`): supports `--source synthetic` (seeded 50k imbalanced payment fraud ~1.8% fraud rate + **drifted production batch** with shifted velocity/international/amount distributions) and `--source openml` (downloads real public creditcard fraud benchmark via `fetch_openml`). Uses stratified `train/val/test` splits.

---

## 4. Milestone Tracker

### [x] Milestone 1: Monorepo, MLflow/S3/Prometheus/Grafana Stack, Dataset Builders & API Skeleton *(DONE)*
- Created `docker-compose.yml` (PostgreSQL, LocalStack S3, MLflow server, FastAPI inference API, Prometheus with PSI & p95 alert rules, Grafana auto-provisioned datasource)
- Created `configs/fraud_training.yaml` & `configs/qwen25_3b_qlora.yaml`
- Created Pydantic v2 data contracts (`data/schemas.py`), Track A invoice builder (`data/scripts/build_invoice_dataset.py`), and Track B fraud + drift builder (`data/scripts/build_fraud_dataset.py`)
- Created `apps/inference-api` FastAPI skeleton with `/health`, `/metrics` (Prometheus latency histogram, request counters, PSI drift gauges), and unit tests verifying zero-leakage splits & drift shift

### [x] Milestone 2: Track B — Classical ML Training, MLflow Registry & ONNX Export *(DONE)*
- Built reproducible training pipeline (`ml/fraud/train.py`, `ml/fraud/models.py`, `ml/fraud/metrics_utils.py`) comparing **Logistic Regression**, **XGBoost**, **LightGBM**, and **PyTorch Tabular MLP** with Stratified 5-Fold CV (`seed=42`).
- Logged hyperparameters, CV/val/test metrics (`PR-AUC`, `ROC-AUC`, `Recall@1%FPR`, `F1`), ROC/PR/confusion-matrix plots, and ONNX artifacts to **MLflow** (remote server with automatic local SQLite + Model Registry fallback), registering champion `xgboost` (`finops-fraud-detector`).
- Exported winning model to **ONNX** (`ml/fraud/export_onnx.py` -> `artifacts/fraud/fraud_model.onnx`), verifying numerical parity (`max_abs_diff = 8.73e-08 < 1e-4`) and sub-millisecond CPU latency (`0.075 ms` p95 on champion standalone check).
- Built S3 artifact & dataset sync helper (`ml/fraud/sync_s3.py`) and saved baseline `artifacts/fraud/reference_stats.json` for Milestone 3 drift detection.

### [x] Milestone 3: Track B — < 50ms ONNX FastAPI Serving & Live Drift Alerting *(DONE)*
- Wired thread-safe ONNX Runtime session (`apps/inference-api/app/services/fraud_service.py`) into FastAPI (`POST /api/v1/fraud/predict` + `POST /api/v1/fraud/predict/batch`) with `model_metadata.json` threshold loading and Prometheus latency/decision metrics.
- Implemented **Population Stability Index (PSI)** + **Kolmogorov-Smirnov (KS)** drift engine (`ml/fraud/drift.py` + `apps/inference-api/app/services/drift_monitor.py`) comparing rolling production windows against `artifacts/fraud/reference_stats.json`, exporting `finops_feature_drift_psi`, `finops_feature_drift_ks_stat`, and `finops_feature_drift_ks_pvalue` gauges + `GET /api/v1/fraud/drift` & `POST /api/v1/fraud/drift/reset`.
- Added `scripts/simulate_drift.py` (Baseline `Max PSI = 0.0384` → Drifted `Max PSI = 9.4087` triggering `HighFeatureDataDriftPSI`), `scripts/benchmark_fraud_api.py` (end-to-end API **p95 = `7.58 ms`** vs `< 50 ms` SLO), and auto-provisioned Grafana dashboard (`infra/grafana/provisioning/dashboards/finops_fraud_drift.json`).

### [x] Milestone 4: Track A — QLoRA Fine-Tuning (`Qwen2.5-3B-Instruct`) & Colab T4 Runner *(DONE)*
- Implemented shared Track A prompt & evaluation utilities (`ml/slm/prompts.py`) and reproducible 4-bit NF4 QLoRA trainer (`ml/slm/train_qlora.py` + `ml/slm/requirements.txt`) with PEFT LoRA (`r=16`, `alpha=32`), cosine schedule, `seed=42`, MLflow logging, FP16 LoRA merge (`--merge-and-save`), and CPU `--dry-run` validation.
- Created thin Google Colab Free T4 notebook (`notebooks/colab_qlora_runner.ipynb`) that runs `ml/slm/train_qlora.py`, builds `llama.cpp`, quantizes the merged model to `Q4_K_M` GGUF (`artifacts/slm/qwen25-3b-invoice-q4_k_m.gguf`), and smoke-tests on held-out `test.jsonl`.
- Added optional Gemini 2.5 Flash Teacher distillation helper (`data/scripts/distill_with_gemini.py`) with strict Pydantic v2 arithmetic validation and SHA-256 deduplication.

### [x] Milestone 5: Track A — Quantized SLM Serving & Head-to-Head Benchmark *(DONE)*
- Added `POST /api/v1/invoices/extract` (`apps/inference-api/app/services/slm_service.py` + `apps/inference-api/app/routers/invoices.py`) supporting `mock`, `llama_cpp` (`Q4_K_M` GGUF), and OpenAI-compatible `vllm` backends with strict Pydantic v2 validation, automatic retry/repair loop, and Prometheus `finops_slm_schema_validity_total` & latency metrics.
- Built `ml/slm/benchmark.py` evaluating held-out `data/processed/invoices/test.jsonl` across `mock`, `llama_cpp`, `vllm`, `gemini` (Gemini 2.5 Flash), and `bedrock` (Amazon Bedrock Haiku) — publishing Field F1, Exact-Match %, JSON Schema Validity %, throughput (tok/s), p95 latency, and est. cost / 10k requests.

### [x] Milestone 6: AWS Terraform IaC, SageMaker Script, CI & Portfolio Polish *(DONE)*
- Authored cost-safe `infra/terraform/` (`versions.tf`, `variables.tf`, `s3_iam.tf`, `ecs_fargate.tf`, `cloudwatch.tf`, `outputs.tf`, `terraform.tfvars.example`) — encrypted versioned S3 buckets, least-privilege IAM roles with `aws:SourceAccount` trust conditions, ECR + ECS Fargate ONNX inference (`256 CPU / 512 MB`, zero NAT Gateways, zero EKS), and CloudWatch alarms (`p95 > 50ms`, `PSI > 0.25`, `CPU > 80%`). Validated with `terraform fmt -check` and `terraform validate`.
- Built credit-safe ephemeral SageMaker launcher (`infra/sagemaker/run_ephemeral_job.py`) using managed Spot `ml.m5.large` capped at 600s with guaranteed `try ... finally` endpoint/config/model cleanup and `--dry-run` mode.
- Added GitHub Actions CI (`.github/workflows/ci.yml`) running `ruff`, leak-free dataset generation, Track B ONNX training & parity, QLoRA & SageMaker dry-runs, full `pytest` suite, `<50ms` p95 SLO & PSI drift checks, and `terraform validate`.

---

## 5. Prompt to Resume in a New Chat

Copy-paste this when opening a fresh chat in `finops-ml-inference-platform`:

> All 6 milestones are complete! To deploy or run live benchmarks:
> - Run local stack: `docker compose up --build -d`
> - Run Track A Colab QLoRA + GGUF export: `notebooks/colab_qlora_runner.ipynb`
> - Run Track A benchmark: `python ml/slm/benchmark.py --backends mock llama_cpp gemini --max-samples 50`
> - Validate/deploy AWS IaC: `cd infra/terraform && terraform init && terraform plan`
