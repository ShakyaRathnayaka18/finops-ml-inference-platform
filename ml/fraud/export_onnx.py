"""ONNX export, graph validation, numerical parity check, and CPU latency benchmark for Track B."""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxmltools.convert import convert_lightgbm, convert_xgboost
from onnxmltools.convert.common.data_types import (
    FloatTensorType as OnnxToolsFloatTensorType,
)
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType as SklFloatTensorType
from sklearn.linear_model import LogisticRegression

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ml.fraud.models import PyTorchFraudClassifier


def export_model_to_onnx(
    model_name: str,
    model: Any,
    n_features: int,
    output_path: Path,
    opset_version: int = 17,
) -> Path:
    """Export any supported Track B fraud model to ONNX and validate the resulting graph."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if model_name == "logistic_regression":
        onnx_model = convert_sklearn(
            model,
            initial_types=[("float_input", SklFloatTensorType([None, n_features]))],
            target_opset=opset_version,
            options={LogisticRegression: {"zipmap": False}},
        )
        onnx.save_model(onnx_model, str(output_path))
    elif model_name == "xgboost":
        # onnxmltools 1.17 supports ONNX opset up to 15
        xgb_opset = min(opset_version, 15)
        onnx_model = convert_xgboost(
            model,
            initial_types=[("float_input", OnnxToolsFloatTensorType([None, n_features]))],
            target_opset=xgb_opset,
        )
        onnx.save_model(onnx_model, str(output_path))
    elif model_name == "lightgbm":
        lgb_opset = min(opset_version, 15)
        onnx_model = convert_lightgbm(
            model,
            initial_types=[("float_input", OnnxToolsFloatTensorType([None, n_features]))],
            target_opset=lgb_opset,
            zipmap=False,
        )
        onnx.save_model(onnx_model, str(output_path))
    elif model_name == "pytorch_mlp":
        if not isinstance(model, PyTorchFraudClassifier) or model.module_ is None:
            raise ValueError("pytorch_mlp model must be a fitted PyTorchFraudClassifier.")
        module = model.module_.eval().cpu()
        dummy_input = torch.zeros((1, n_features), dtype=torch.float32)
        torch.onnx.export(
            module,
            dummy_input,
            str(output_path),
            input_names=["float_input"],
            output_names=["probabilities"],
            dynamic_axes={
                "float_input": {0: "batch_size"},
                "probabilities": {0: "batch_size"},
            },
            opset_version=opset_version,
            dynamo=False,
        )
    else:
        raise ValueError(f"Unsupported model_name for ONNX export: {model_name}")

    checked = onnx.load(str(output_path))
    onnx.checker.check_model(checked)
    return output_path


def create_onnx_session(onnx_path: Path) -> ort.InferenceSession:
    """Create a CPU ONNX Runtime session tuned for low-latency single/batch inference."""
    sess_options = ort.SessionOptions()
    sess_options.intra_op_num_threads = 1
    sess_options.inter_op_num_threads = 1
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(
        str(onnx_path),
        sess_options=sess_options,
        providers=["CPUExecutionProvider"],
    )


def predict_onnx_probabilities(session: ort.InferenceSession, X: np.ndarray) -> np.ndarray:
    """Run ONNX Runtime inference and return 1D positive-class (fraud) probabilities."""
    input_name = session.get_inputs()[0].name
    x_f32 = np.asarray(X, dtype=np.float32)
    outputs = session.run(None, {input_name: x_f32})

    # Prefer the probability tensor (2nd output for classifiers, 1st for PyTorch MLP)
    prob_output = outputs[1] if len(outputs) > 1 else outputs[0]

    if isinstance(prob_output, list):
        # ZipMap fallback: list[dict[int, float]]
        return np.asarray([float(row.get(1, row.get("1", 0.0))) for row in prob_output], dtype=np.float64)

    arr = np.asarray(prob_output, dtype=np.float64)
    if arr.ndim == 2 and arr.shape[1] >= 2:
        return arr[:, 1]
    return arr.reshape(-1)


def verify_onnx_parity(
    native_model: Any,
    onnx_path: Path,
    X_sample: np.ndarray,
    atol: float = 1e-4,
    rtol: float = 1e-3,
) -> dict[str, Any]:
    """Assert numerical parity between native model predict_proba and ONNX Runtime."""
    x_f32 = np.asarray(X_sample, dtype=np.float32)
    native_probs = np.asarray(native_model.predict_proba(x_f32), dtype=np.float64)[:, 1]

    session = create_onnx_session(onnx_path)
    onnx_probs = predict_onnx_probabilities(session, x_f32)

    abs_diff = np.abs(native_probs - onnx_probs)
    max_abs_diff = float(np.max(abs_diff))
    mean_abs_diff = float(np.mean(abs_diff))
    passed = bool(np.allclose(native_probs, onnx_probs, atol=atol, rtol=rtol))

    if not passed:
        raise AssertionError(
            f"ONNX numerical parity failed for {onnx_path}: "
            f"max_abs_diff={max_abs_diff:.6e} > atol={atol:.6e}"
        )

    return {
        "parity_passed": passed,
        "samples_checked": len(x_f32),
        "max_abs_diff": max_abs_diff,
        "mean_abs_diff": mean_abs_diff,
        "atol": atol,
        "rtol": rtol,
    }


def benchmark_onnx_latency(
    onnx_path: Path,
    X_sample: np.ndarray,
    n_iters: int = 200,
    warmup_iters: int = 25,
) -> dict[str, float]:
    """Measure single-request CPU ONNX Runtime latency percentiles in milliseconds."""
    session = create_onnx_session(onnx_path)
    input_name = session.get_inputs()[0].name
    x_f32 = np.asarray(X_sample, dtype=np.float32)
    n_rows = len(x_f32)

    for idx in range(warmup_iters):
        row = x_f32[idx % n_rows : (idx % n_rows) + 1]
        session.run(None, {input_name: row})

    latencies_ms: list[float] = []
    for idx in range(n_iters):
        row = x_f32[idx % n_rows : (idx % n_rows) + 1]
        t0 = time.perf_counter()
        session.run(None, {input_name: row})
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.asarray(latencies_ms, dtype=np.float64)
    return {
        "iterations": float(n_iters),
        "mean_ms": float(np.mean(arr)),
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "p99_ms": float(np.percentile(arr, 99)),
        "max_ms": float(np.max(arr)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Export trained fraud model to ONNX & verify parity.")
    parser.add_argument(
        "--model-pkl",
        type=Path,
        default=ROOT_DIR / "artifacts" / "fraud" / "winning_model.pkl",
        help="Path to pickled native winning model.",
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        default=ROOT_DIR / "artifacts" / "fraud" / "model_metadata.json",
        help="Path to model metadata JSON.",
    )
    parser.add_argument(
        "--test-csv",
        type=Path,
        default=ROOT_DIR / "data" / "processed" / "fraud" / "test.csv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT_DIR / "artifacts" / "fraud" / "fraud_model.onnx",
    )
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()

    import pandas as pd

    metadata = json.loads(args.metadata.read_text(encoding="utf-8"))
    model_name = metadata["winning_model"]
    feature_cols = metadata["feature_columns"]

    with args.model_pkl.open("rb") as f:
        native_model = pickle.load(f)

    test_df = pd.read_csv(args.test_csv)
    x_sample = test_df[feature_cols].to_numpy(dtype=np.float32)[:500]

    onnx_path = export_model_to_onnx(
        model_name=model_name,
        model=native_model,
        n_features=len(feature_cols),
        output_path=args.output,
        opset_version=args.opset,
    )
    parity = verify_onnx_parity(native_model, onnx_path, x_sample)
    latency = benchmark_onnx_latency(onnx_path, x_sample)
    print(json.dumps({"onnx_path": str(onnx_path), "parity": parity, "latency": latency}, indent=2))


if __name__ == "__main__":
    main()
