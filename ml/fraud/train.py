"""Track B Training Pipeline: Stratified K-Fold CV, MLflow Tracking/Registry, and ONNX Export."""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import urllib.error
import urllib.request
from dataclasses import asdict
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import mlflow
import mlflow.onnx
import numpy as np
import onnx
import pandas as pd
import yaml
from dotenv import load_dotenv
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from sklearn.model_selection import StratifiedKFold

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ml.fraud.export_onnx import (
    benchmark_onnx_latency,
    export_model_to_onnx,
    verify_onnx_parity,
)
from ml.fraud.metrics_utils import (
    compute_reference_stats,
    evaluate_predictions,
    find_best_f1_threshold,
    save_diagnostic_plots,
    save_reference_stats,
)
from ml.fraud.models import build_candidate_models
from ml.fraud.sync_s3 import collect_fraud_sync_targets, sync_targets_to_s3


def load_yaml_config(config_path: Path) -> dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_mlflow_tracking_uri(requested_uri: str | None = None) -> tuple[str, bool]:
    """Use configured MLflow server if reachable; otherwise fall back to local SQLite store."""
    candidate = requested_uri or os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
    parsed = urlparse(candidate)

    if parsed.scheme in {"http", "https"}:
        health_url = f"{candidate.rstrip('/')}/health"
        try:
            with urllib.request.urlopen(health_url, timeout=2.0) as resp:
                if resp.status < 500:
                    return candidate, True
        except (OSError, urllib.error.URLError, ValueError) as exc:
            print(
                f"[Info] MLflow server unreachable at {candidate} ({exc}); using local SQLite store.",
                file=sys.stderr,
            )

        local_mlflow_dir = ROOT_DIR / "artifacts" / "mlflow"
        local_mlflow_dir.mkdir(parents=True, exist_ok=True)
        db_path = (local_mlflow_dir / "mlflow.db").as_posix()
        return f"sqlite:///{db_path}", False

    return candidate, True


def ensure_experiment(client: MlflowClient, experiment_name: str, is_remote: bool) -> str:
    existing = client.get_experiment_by_name(experiment_name)
    if existing is not None:
        return existing.experiment_id

    if is_remote:
        return client.create_experiment(experiment_name)

    artifact_root = (ROOT_DIR / "artifacts" / "mlflow" / "mlruns").resolve().as_uri()
    return client.create_experiment(experiment_name, artifact_location=artifact_root)


def flatten_model_params(model_name: str, model_cfg: dict[str, Any]) -> dict[str, Any]:
    params = dict(model_cfg.get(model_name, {}))
    return {f"model_{k}": json.dumps(v) if isinstance(v, (list, dict)) else v for k, v in params.items()}


def run_stratified_cv(
    model_name: str,
    model_cfg: dict[str, Any],
    X_train: np.ndarray,
    y_train: np.ndarray,
    n_splits: int,
    seed: int,
) -> dict[str, float]:
    """Evaluate a candidate model family using Stratified K-Fold CV."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    fold_metrics: list[dict[str, float]] = []

    for fold_idx, (tr_idx, va_idx) in enumerate(skf.split(X_train, y_train)):
        x_tr, y_tr = X_train[tr_idx], y_train[tr_idx]
        x_va, y_va = X_train[va_idx], y_train[va_idx]

        n_pos = int(np.sum(y_tr == 1))
        n_neg = int(np.sum(y_tr == 0))
        spw = float(n_neg / max(n_pos, 1))

        estimator = build_candidate_models(model_cfg, scale_pos_weight=spw, seed=seed + fold_idx)[
            model_name
        ]
        estimator.fit(x_tr, y_tr)
        va_prob = np.asarray(estimator.predict_proba(x_va), dtype=np.float64)[:, 1]
        fold_eval = evaluate_predictions(y_va, va_prob, threshold=0.5)
        fold_metrics.append(fold_eval.to_dict())

    summary: dict[str, float] = {}
    for metric_key in ("pr_auc", "roc_auc", "f1", "precision", "recall", "recall_at_1pct_fpr"):
        vals = [m[metric_key] for m in fold_metrics]
        summary[f"cv_{metric_key}_mean"] = float(np.mean(vals))
        summary[f"cv_{metric_key}_std"] = float(np.std(vals))
    return summary


def train_and_evaluate_pipeline(
    config_path: Path,
    tracking_uri: str | None = None,
    sync_s3: bool = False,
    s3_version: str = "v1",
    registry_model_name: str = "finops-fraud-detector",
    max_train_rows: int | None = None,
    artifacts_dir: Path | None = None,
) -> dict[str, Any]:
    """Run full Track B training, MLflow logging/registration, and ONNX export."""
    load_dotenv(ROOT_DIR / ".env", override=False)
    cfg = load_yaml_config(config_path)

    seed = int(cfg.get("seed", 42))
    data_cfg = cfg["data"]
    cv_cfg = cfg.get("cv", {})
    model_cfg = cfg.get("models", {})
    export_cfg = cfg.get("export", {})

    feature_cols: list[str] = list(data_cfg["feature_columns"])
    target_col: str = str(data_cfg["target_column"])
    n_splits = int(cv_cfg.get("n_splits", 5))
    primary_metric = str(cv_cfg.get("primary_metric", "pr_auc"))
    opset_version = int(export_cfg.get("opset_version", 17))
    max_p95_ms = float(export_cfg.get("max_p95_latency_ms", 50.0))

    train_df = pd.read_csv(ROOT_DIR / data_cfg["train_path"])
    val_df = pd.read_csv(ROOT_DIR / data_cfg["val_path"])
    test_df = pd.read_csv(ROOT_DIR / data_cfg["test_path"])

    if max_train_rows is not None and len(train_df) > max_train_rows:
        train_df = train_df.iloc[:max_train_rows].copy()

    x_train = train_df[feature_cols].to_numpy(dtype=np.float32)
    y_train = train_df[target_col].to_numpy(dtype=int)
    x_val = val_df[feature_cols].to_numpy(dtype=np.float32)
    y_val = val_df[target_col].to_numpy(dtype=int)
    x_test = test_df[feature_cols].to_numpy(dtype=np.float32)
    y_test = test_df[target_col].to_numpy(dtype=int)

    resolved_artifacts_dir = (artifacts_dir or (ROOT_DIR / "artifacts" / "fraud")).resolve()
    plots_dir = resolved_artifacts_dir / "plots"
    candidates_onnx_dir = resolved_artifacts_dir / "candidates"
    resolved_artifacts_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)
    candidates_onnx_dir.mkdir(parents=True, exist_ok=True)

    # Save training baseline feature stats for Milestone 3 PSI / KS drift detector
    ref_stats = compute_reference_stats(train_df, feature_cols)
    ref_stats_path = save_reference_stats(ref_stats, resolved_artifacts_dir / "reference_stats.json")

    resolved_uri, is_remote = resolve_mlflow_tracking_uri(tracking_uri)
    mlflow.set_tracking_uri(resolved_uri)
    client = MlflowClient(tracking_uri=resolved_uri)
    experiment_name = str(cfg.get("experiment_name", "finops-fraud-detection"))
    experiment_id = ensure_experiment(client, experiment_name, is_remote=is_remote)

    n_pos = int(np.sum(y_train == 1))
    n_neg = int(np.sum(y_train == 0))
    scale_pos_weight = float(n_neg / max(n_pos, 1))
    candidate_models = build_candidate_models(model_cfg, scale_pos_weight=scale_pos_weight, seed=seed)

    leaderboard: list[dict[str, Any]] = []
    trained_estimators: dict[str, Any] = {}
    candidate_onnx_paths: dict[str, Path] = {}
    candidate_run_ids: dict[str, str] = {}

    for model_name, estimator in candidate_models.items():
        with mlflow.start_run(experiment_id=experiment_id, run_name=model_name) as run:
            cv_summary = run_stratified_cv(
                model_name=model_name,
                model_cfg=model_cfg,
                X_train=x_train,
                y_train=y_train,
                n_splits=n_splits,
                seed=seed,
            )

            estimator.fit(x_train, y_train)
            val_probs = np.asarray(estimator.predict_proba(x_val), dtype=np.float64)[:, 1]
            best_threshold = find_best_f1_threshold(y_val, val_probs)
            val_metrics = evaluate_predictions(y_val, val_probs, threshold=best_threshold)

            test_probs = np.asarray(estimator.predict_proba(x_test), dtype=np.float64)[:, 1]
            test_metrics = evaluate_predictions(y_test, test_probs, threshold=best_threshold)

            # Export candidate to ONNX, verify numerical parity, and measure CPU p95 latency
            cand_onnx_path = candidates_onnx_dir / f"{model_name}.onnx"
            export_model_to_onnx(
                model_name=model_name,
                model=estimator,
                n_features=len(feature_cols),
                output_path=cand_onnx_path,
                opset_version=opset_version,
            )
            parity_report = verify_onnx_parity(estimator, cand_onnx_path, x_test[:500])
            latency_report = benchmark_onnx_latency(cand_onnx_path, x_test[:500], n_iters=200)

            plot_paths = save_diagnostic_plots(
                model_name=model_name,
                y_true=y_test,
                y_prob=test_probs,
                threshold=best_threshold,
                output_dir=plots_dir,
            )

            params_to_log: dict[str, Any] = {
                "model_family": model_name,
                "seed": seed,
                "cv_splits": n_splits,
                "train_rows": len(x_train),
                "val_rows": len(x_val),
                "test_rows": len(x_test),
                "scale_pos_weight": round(scale_pos_weight, 4),
                "decision_threshold": round(best_threshold, 4),
                "onnx_opset": opset_version,
                **flatten_model_params(model_name, model_cfg),
            }
            mlflow.log_params(params_to_log)

            metrics_to_log = {
                **cv_summary,
                **{f"val_{k}": v for k, v in val_metrics.to_dict().items()},
                **{f"test_{k}": v for k, v in test_metrics.to_dict().items()},
                "onnx_max_abs_diff": parity_report["max_abs_diff"],
                "onnx_p50_ms": latency_report["p50_ms"],
                "onnx_p95_ms": latency_report["p95_ms"],
            }
            mlflow.log_metrics(metrics_to_log)

            for plot_file in plot_paths.values():
                mlflow.log_artifact(str(plot_file), artifact_path="plots")
            mlflow.log_artifact(str(ref_stats_path), artifact_path="drift_reference")

            onnx_proto = onnx.load(str(cand_onnx_path))
            sample_input = x_test[:5]
            sample_output = np.column_stack([1.0 - test_probs[:5], test_probs[:5]]).astype(np.float32)
            signature = infer_signature(sample_input, sample_output)
            mlflow.onnx.log_model(
                onnx_model=onnx_proto,
                artifact_path="onnx_model",
                signature=signature,
            )

            trained_estimators[model_name] = estimator
            candidate_onnx_paths[model_name] = cand_onnx_path
            candidate_run_ids[model_name] = run.info.run_id

            leaderboard.append(
                {
                    "model_name": model_name,
                    "run_id": run.info.run_id,
                    "cv_pr_auc_mean": cv_summary["cv_pr_auc_mean"],
                    "cv_pr_auc_std": cv_summary["cv_pr_auc_std"],
                    "val_pr_auc": val_metrics.pr_auc,
                    "test_pr_auc": test_metrics.pr_auc,
                    "test_roc_auc": test_metrics.roc_auc,
                    "test_recall_at_1pct_fpr": test_metrics.recall_at_1pct_fpr,
                    "test_f1": test_metrics.f1,
                    "test_precision": test_metrics.precision,
                    "test_recall": test_metrics.recall,
                    "decision_threshold": best_threshold,
                    "onnx_p50_ms": latency_report["p50_ms"],
                    "onnx_p95_ms": latency_report["p95_ms"],
                    "onnx_max_abs_diff": parity_report["max_abs_diff"],
                }
            )

    sort_key = f"cv_{primary_metric}_mean"
    leaderboard.sort(
        key=lambda row: (row.get(sort_key, row["cv_pr_auc_mean"]), row["val_pr_auc"]),
        reverse=True,
    )
    winner = leaderboard[0]
    winner_name = winner["model_name"]
    winner_estimator = trained_estimators[winner_name]

    # Export canonical winning ONNX model to configured export path (or custom artifacts_dir)
    if artifacts_dir is not None:
        final_onnx_path = resolved_artifacts_dir / "fraud_model.onnx"
    else:
        final_onnx_path = ROOT_DIR / str(
            export_cfg.get("onnx_output_path", "artifacts/fraud/fraud_model.onnx")
        )
    export_model_to_onnx(
        model_name=winner_name,
        model=winner_estimator,
        n_features=len(feature_cols),
        output_path=final_onnx_path,
        opset_version=opset_version,
    )
    winner_parity = verify_onnx_parity(winner_estimator, final_onnx_path, x_test[:1000])
    winner_latency = benchmark_onnx_latency(final_onnx_path, x_test[:500], n_iters=300)
    if winner_latency["p95_ms"] >= max_p95_ms:
        raise RuntimeError(
            f"Winning ONNX model p95 latency ({winner_latency['p95_ms']:.2f} ms) "
            f"exceeded target ({max_p95_ms:.2f} ms)"
        )

    winning_pkl_path = resolved_artifacts_dir / "winning_model.pkl"
    with winning_pkl_path.open("wb") as f:
        pickle.dump(winner_estimator, f)

    # Register winning ONNX model in MLflow Model Registry
    winner_run_id = candidate_run_ids[winner_name]
    model_uri = f"runs:/{winner_run_id}/onnx_model"
    registered_version: str | None = None
    try:
        mv = mlflow.register_model(model_uri=model_uri, name=registry_model_name)
        registered_version = str(mv.version)
        client.set_registered_model_alias(registry_model_name, "champion", mv.version)
    except (mlflow.exceptions.MlflowException, OSError) as exc:
        print(f"[Warn] MLflow Model Registry registration skipped/failed: {exc}", file=sys.stderr)

    try:
        onnx_rel = str(final_onnx_path.relative_to(ROOT_DIR)).replace("\\", "/")
    except ValueError:
        onnx_rel = str(final_onnx_path).replace("\\", "/")
    try:
        ref_rel = str(ref_stats_path.relative_to(ROOT_DIR)).replace("\\", "/")
    except ValueError:
        ref_rel = str(ref_stats_path).replace("\\", "/")

    metadata = {
        "experiment_name": experiment_name,
        "mlflow_tracking_uri": resolved_uri,
        "mlflow_remote_server": is_remote,
        "registry_model_name": registry_model_name,
        "registry_model_version": registered_version,
        "winning_model": winner_name,
        "winning_run_id": winner_run_id,
        "decision_threshold": float(winner["decision_threshold"]),
        "feature_columns": feature_cols,
        "onnx_model_path": onnx_rel,
        "reference_stats_path": ref_rel,
        "parity": winner_parity,
        "latency": winner_latency,
        "test_metrics": asdict(
            evaluate_predictions(
                y_test,
                np.asarray(winner_estimator.predict_proba(x_test), dtype=np.float64)[:, 1],
                threshold=float(winner["decision_threshold"]),
            )
        ),
    }

    (resolved_artifacts_dir / "model_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    (resolved_artifacts_dir / "leaderboard.json").write_text(
        json.dumps(leaderboard, indent=2), encoding="utf-8"
    )

    synced_uris: list[str] = []
    if sync_s3:
        targets = collect_fraud_sync_targets(version=s3_version)
        synced_uris = sync_targets_to_s3(targets, dry_run=False)

    return {
        "metadata": metadata,
        "leaderboard": leaderboard,
        "synced_s3_uris": synced_uris,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & compare Track B fraud models + export ONNX.")
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT_DIR / "configs" / "fraud_training.yaml",
    )
    parser.add_argument("--tracking-uri", type=str, default=None)
    parser.add_argument("--sync-s3", action="store_true")
    parser.add_argument("--s3-version", type=str, default="v1")
    args = parser.parse_args()

    result = train_and_evaluate_pipeline(
        config_path=args.config,
        tracking_uri=args.tracking_uri,
        sync_s3=args.sync_s3,
        s3_version=args.s3_version,
    )
    print("=== Track B Fraud Leaderboard ===")
    for row in result["leaderboard"]:
        print(
            f"- {row['model_name']:20s} | CV PR-AUC: {row['cv_pr_auc_mean']:.4f} "
            f"| Test PR-AUC: {row['test_pr_auc']:.4f} "
            f"| Recall@1%FPR: {row['test_recall_at_1pct_fpr']:.4f} "
            f"| F1: {row['test_f1']:.4f} "
            f"| ONNX p95: {row['onnx_p95_ms']:.3f} ms"
        )
    print(f"Winner: {result['metadata']['winning_model']} -> {result['metadata']['onnx_model_path']}")


if __name__ == "__main__":
    main()
