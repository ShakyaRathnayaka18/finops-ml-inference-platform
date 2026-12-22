# FinOps ML & SLM Inference Platform

> **Status:** Complete (Milestones 1–6: Monorepo, Track B ONNX Serving & Live PSI/KS Drift + Grafana, Track A QLoRA Fine-Tuning & Quantized SLM Serving/Benchmarks, AWS Terraform IaC, Ephemeral SageMaker & GitHub Actions CI)

An end-to-end **Machine Learning Engineering & MLOps platform** combining two production tracks under one cohesive FinOps domain:
1. **Track A — Fine-Tuned SLM (`Qwen2.5-3B-Instruct`, QLoRA/PEFT):** Extracts strict, Pydantic-validated JSON from messy vendor invoices & payment logs, served quantized (`Q4_K_M` GGUF / vLLM) and benchmarked head-to-head against **Base SLM** and **Frontier APIs (Google Gemini & Amazon Bedrock)**.
2. **Track B — Classical ML + ONNX Runtime + Drift Engine:** Imbalanced payment fraud detection (`scikit-learn`, `XGBoost`, `LightGBM`, `PyTorch` MLP), tracked & registered in **MLflow**, exported to **ONNX Runtime** for **< 50ms p95** async FastAPI inference, with live **PSI / KS-test data-drift alerts** in **Prometheus + Grafana**.

---

## Architecture

![FinOps ML & SLM Inference Platform Architecture](docs/architecture.png)

```mermaid
flowchart LR
    DATA["Dataset Pipelines (HF CORD-v2 + Synthetic Distillation & Fraud Generator)"]
    S3["Amazon S3 / LocalStack (Versioned Datasets & Model Artifacts)"]
    TRB["Track B Training (XGBoost / LightGBM / PyTorch -> ONNX)"]
    TRA["Track A Training (Colab T4 QLoRA PEFT -> GGUF / vLLM)"]
    MLF["MLflow (Experiment Tracking + Model Registry)"]
    API["Async FastAPI Inference Service (ONNX <50ms + Quantized SLM)"]
    MON["Prometheus + Grafana (p95 Latency + PSI Data-Drift Alerts)"]

    DATA --> S3
    S3 --> TRB
    S3 --> TRA
    TRB --> MLF
    TRA --> MLF
    MLF --> API
    API --> MON
```

### Key Architectural Trade-Offs

| Decision | Choice | Why |
| :--- | :--- | :--- |
| **Track A Training vs. Serving Hardware** | Train 4-bit QLoRA on **Colab T4 (15GB)**; serve **Q4_K_M GGUF** locally on **RTX 3050 / CPU** | Avoids 4–6GB laptop VRAM OOM during fine-tuning while proving quantized 3B models run cheaply on edge/consumer GPUs (~2.3GB VRAM). |
| **Track B Inference Engine** | **ONNX Runtime** inside **FastAPI / ECS Fargate** | Sub-50ms p95 CPU latency without paying for idle GPU instances or always-on SageMaker endpoints. |
| **Experiment & Artifact Lineage** | **MLflow** backed by PostgreSQL + **S3** (LocalStack locally, real S3 on AWS) | Reproducible run parameters, metrics, seeds, and stage transitions (`Staging` → `Production`). |
| **Drift Observability** | **PSI + KS-Test** exported via `/metrics` → **Prometheus Alertmanager + Grafana** | Catches silent covariate shift before fraud recall degrades in production. |

---

## Quick Start (Local)

1. **Copy environment variables:**
   ```bash
   cp .env.example .env
   ```

2. **Boot MLflow, LocalStack S3, Prometheus, Grafana, and FastAPI:**
   ```bash
   docker compose up --build -d
   ```
   - FastAPI docs: `http://localhost:8000/docs`
   - Prometheus metrics: `http://localhost:8000/metrics` & `http://localhost:9090`
   - MLflow UI: `http://localhost:5000`
   - Grafana: `http://localhost:3000` (`admin` / `admin`)

3. **Generate leak-free Track A & Track B datasets:**
   ```bash
   python data/scripts/build_invoice_dataset.py --source synthetic --count 1500 --seed 42
   python data/scripts/build_fraud_dataset.py --source synthetic --rows 50000 --seed 42
   ```

---

## Benchmarks & Reproducibility

> *Populated in Milestones 2–5 with exact seeds and hardware specs.*

### Track A: Structured Invoice Extraction (Base SLM vs. Fine-Tuned SLM vs. Frontier API)

*QLoRA fine-tuning verified on Google Colab Free **Tesla T4 (15 GB)** (`Qwen/Qwen2.5-3B-Instruct`, 4-bit NF4, LoRA `r=16`, `alpha=32`, `29.9M` trainable params = `1.73%`, `seed=42`): **Train loss `0.3633`**, **Eval loss `0.1465` (`94.15%` token accuracy)**, quantized to **`1.83 GB` `Q4_K_M` GGUF**. Run `python ml/slm/benchmark.py --backends mock llama_cpp gemini --max-samples 50` to populate live GGUF/API latency on your hardware.*

| Model | Hardware | Field F1 | JSON Schema Validity % | Throughput (tok/s) | p95 Latency | Est. Cost / 10k Reqs |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Rule/Mock Baseline | Local CPU | 0.9566 | 100.0% | 522,738 | 0.4 ms | ~\$0 (self-hosted) |
| `Qwen2.5-3B-Instruct` (**QLoRA Fine-Tuned `Q4_K_M`**) | Trained: Colab T4 (seed=42) / Served: RTX 3050 | _Run `benchmark.py --backends llama_cpp`_ | _1.83 GB GGUF_ | _Local_ | _Local_ | ~\$0 (self-hosted) |
| Frontier API (`Gemini 2.5 Flash` / `Bedrock Haiku`) | Managed API | _Run `benchmark.py --backends gemini bedrock`_ | _API_ | _API_ | _API_ | ~\$1.53–\$9.60 |

### Track B: Payment Fraud Detection (ONNX Runtime Serving)

*Evaluated on held-out `test.csv` (7,502 rows, 2.13% fraud rate, `seed=42`) after 5-fold Stratified CV on `train.csv` (34,999 rows); ONNX Runtime CPU single-request latency.*

| Model | PR-AUC | Recall @ 1% FPR | F1 | ONNX p95 Latency (ms) | Target |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression (Baseline) | 0.1872 | 0.1750 | 0.2850 | 0.063 ms | Baseline |
| **XGBoost (Champion ONNX)** | **0.5182** | 0.3563 | 0.4229 | **0.168 ms** | **< 50ms p95** |
| LightGBM (ONNX) | 0.5024 | **0.4063** | **0.4295** | **0.106 ms** | **< 50ms p95** |
| PyTorch Tabular MLP (ONNX) | 0.4028 | 0.3500 | 0.4103 | **0.066 ms** | **< 50ms p95** |

**End-to-End FastAPI Serving & Drift Verification (Milestone 3):**
- `POST /api/v1/fraud/predict` (200 reqs, XGBoost ONNX): **p50 = `2.79 ms`**, **p95 = `7.58 ms`** (`< 50ms` SLO), **269.9 req/s**
- Drift simulation (`scripts/simulate_drift.py`): Baseline `Max PSI = 0.0384` (`OK`) → Drifted wave `Max PSI = 9.4087` (`CRITICAL`, triggers `HighFeatureDataDriftPSI` alert & Grafana dashboard `finops-fraud-onnx-drift`)

---

## Live Platform Screenshots

| MLflow 4-Model Leaderboard | MLflow `@champion` Model Registry |
| :---: | :---: |
| ![MLflow Experiments](docs/screenshots/01_mlflow_experiments.png) | ![MLflow Model Registry](docs/screenshots/02_mlflow_model_registry.png) |

| FastAPI ONNX Fraud Prediction (`0.77 ms`) | Live PSI & KS-Test Drift Alert (`CRITICAL`) |
| :---: | :---: |
| ![FastAPI Fraud Predict](docs/screenshots/04_swagger_fraud_predict_response.png) | ![Live Drift Report](docs/screenshots/05_live_fraud_drift_critical.png) |
