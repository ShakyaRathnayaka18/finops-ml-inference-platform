"""Milestone 2 Tests: Track B Fraud Training, ONNX Export Parity, Latency & S3 Sync."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from ml.fraud.export_onnx import (
    benchmark_onnx_latency,
    export_model_to_onnx,
    verify_onnx_parity,
)
from ml.fraud.models import build_candidate_models
from ml.fraud.sync_s3 import collect_fraud_sync_targets, sync_targets_to_s3
from ml.fraud.train import load_yaml_config, train_and_evaluate_pipeline

from data.schemas import FRAUD_FEATURE_NAMES
from data.scripts.build_fraud_dataset import generate_fraud_dataframe


@pytest.mark.parametrize(
    "model_name",
    ["logistic_regression", "xgboost", "lightgbm", "pytorch_mlp"],
)
def test_all_models_export_to_onnx_with_numerical_parity(
    tmp_path: Path,
    model_name: str,
) -> None:
    df = generate_fraud_dataframe(rows=1_200, seed=42, drifted=False)
    x = df[list(FRAUD_FEATURE_NAMES)].to_numpy(dtype=np.float32)
    y = df["is_fraud"].to_numpy(dtype=int)

    x_train, x_test = x[:900], x[900:]
    y_train = y[:900]

    spw = float(np.sum(y_train == 0) / max(np.sum(y_train == 1), 1))
    cfg = load_yaml_config(Path("configs/fraud_training.yaml").resolve()) if Path("configs/fraud_training.yaml").exists() else {
        "logistic_regression": {"C": 1.0, "class_weight": "balanced", "max_iter": 500},
        "xgboost": {"n_estimators": 20, "max_depth": 4, "learning_rate": 0.1},
        "lightgbm": {"n_estimators": 20, "num_leaves": 15, "learning_rate": 0.1},
        "pytorch_mlp": {"hidden_dims": [32, 16], "dropout": 0.1, "epochs": 3, "batch_size": 128, "lr": 0.002},
    }
    models_cfg = cfg.get("models", cfg)
    # Use fast epochs for unit test of pytorch_mlp
    models_cfg = {
        **models_cfg,
        "pytorch_mlp": {**models_cfg.get("pytorch_mlp", {}), "epochs": 3},
    }

    estimator = build_candidate_models(models_cfg, scale_pos_weight=spw, seed=42)[model_name]
    estimator.fit(x_train, y_train)

    onnx_path = tmp_path / f"{model_name}.onnx"
    export_model_to_onnx(
        model_name=model_name,
        model=estimator,
        n_features=len(FRAUD_FEATURE_NAMES),
        output_path=onnx_path,
        opset_version=17,
    )
    assert onnx_path.exists()

    parity = verify_onnx_parity(estimator, onnx_path, x_test, atol=1e-4)
    assert parity["parity_passed"] is True
    assert parity["max_abs_diff"] < 1e-4

    latency = benchmark_onnx_latency(onnx_path, x_test, n_iters=60, warmup_iters=10)
    assert latency["p95_ms"] < 50.0


def test_end_to_end_training_pipeline_and_s3_dry_run(tmp_path: Path) -> None:
    root_dir = Path(__file__).resolve().parents[3]
    config_path = root_dir / "configs" / "fraud_training.yaml"
    mlflow_db = (tmp_path / "mlflow_test.db").as_posix()

    test_artifacts_dir = tmp_path / "artifacts"
    result = train_and_evaluate_pipeline(
        config_path=config_path,
        tracking_uri=f"sqlite:///{mlflow_db}",
        sync_s3=False,
        registry_model_name="finops-fraud-detector-test",
        max_train_rows=3_500,
        artifacts_dir=test_artifacts_dir,
    )

    leaderboard = result["leaderboard"]
    metadata = result["metadata"]
    assert len(leaderboard) == 4
    assert metadata["winning_model"] == leaderboard[0]["model_name"]
    assert metadata["parity"]["parity_passed"] is True
    assert metadata["latency"]["p95_ms"] < 50.0
    assert metadata["registry_model_version"] == "1"

    onnx_file = Path(metadata["onnx_model_path"])
    ref_file = Path(metadata["reference_stats_path"])
    if not onnx_file.is_absolute():
        onnx_file = root_dir / onnx_file
    if not ref_file.is_absolute():
        ref_file = root_dir / ref_file
    assert onnx_file.exists()
    assert ref_file.exists()

    targets = collect_fraud_sync_targets(version="test-v1")
    dry_lines = sync_targets_to_s3(targets, dry_run=True)
    assert any("fraud_model.onnx" in line for line in dry_lines)
    assert any("train.csv" in line for line in dry_lines)
