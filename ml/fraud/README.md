# Track B: Classical ML Fraud Pipeline (`ml/fraud`)

Implemented in **Milestone 2**:
- `models.py` — Stratified-imbalance model builders for Logistic Regression (`StandardScaler` pipeline), XGBoost, LightGBM, and PyTorch `TabularFraudNet` / `PyTorchFraudClassifier`
- `metrics_utils.py` — Imbalanced evaluation (`PR-AUC`, `ROC-AUC`, `Recall@1%FPR`, `F1`), ROC/PR/confusion matrix plots, and baseline `reference_stats.json` builder
- `train.py` — Stratified 5-Fold CV across all 4 models, MLflow tracking & model registry (`finops-fraud-detector`), and winning ONNX export
- `export_onnx.py` — Unified ONNX exporter, `onnx.checker` validator, numerical parity check (`np.allclose`), and single-row CPU latency benchmark
- `sync_s3.py` — Uploads versioned datasets and ONNX artifacts to LocalStack / AWS S3

Implemented in **Milestone 3**:
- `drift.py` — Population Stability Index (PSI) & KS-test feature drift calculation and CLI report against `artifacts/fraud/reference_stats.json`

## Usage

```powershell
# Train, compare all 4 models, log to MLflow, and export champion ONNX
.\apps\inference-api\.venv\Scripts\python.exe ml\fraud\train.py --config configs\fraud_training.yaml

# Re-verify ONNX export, parity, and CPU latency standalone
.\apps\inference-api\.venv\Scripts\python.exe ml\fraud\export_onnx.py

# Offline PSI + KS drift report on drifted batch
.\apps\inference-api\.venv\Scripts\python.exe ml\fraud\drift.py

# Simulate baseline vs drifted traffic against FastAPI (or --base-url http://localhost:8000)
.\apps\inference-api\.venv\Scripts\python.exe scripts\simulate_drift.py --in-process

# Benchmark end-to-end FastAPI p95 latency (< 50ms SLO)
.\apps\inference-api\.venv\Scripts\python.exe scripts\benchmark_fraud_api.py --in-process

# Dry-run or execute S3 sync (LocalStack or AWS)
.\apps\inference-api\.venv\Scripts\python.exe ml\fraud\sync_s3.py --dry-run
```
