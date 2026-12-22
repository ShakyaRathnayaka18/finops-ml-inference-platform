"""Population Stability Index (PSI) & Kolmogorov-Smirnov (KS) feature drift detection for Track B."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


def parse_bin_edges(raw_edges: list[Any]) -> np.ndarray:
    """Convert serialized JSON bin edges (None / 'inf' / float) into a NumPy float64 array."""
    parsed: list[float] = []
    for edge in raw_edges:
        if edge is None or edge == "-inf":
            parsed.append(-np.inf)
        elif edge == "inf" or edge == "+inf":
            parsed.append(np.inf)
        else:
            parsed.append(float(edge))
    return np.asarray(parsed, dtype=np.float64)


def compute_psi(
    expected_proportions: np.ndarray | list[float],
    bin_edges: np.ndarray | list[Any],
    actual_values: np.ndarray | list[float],
    eps: float = 1e-6,
) -> float:
    """Compute Population Stability Index (PSI) between reference bins and actual feature values."""
    values = np.asarray(actual_values, dtype=np.float64)
    if values.size == 0:
        return 0.0

    edges = parse_bin_edges(list(bin_edges)) if not isinstance(bin_edges, np.ndarray) else bin_edges
    expected = np.asarray(expected_proportions, dtype=np.float64)
    expected = np.clip(expected, eps, 1.0)
    expected = expected / expected.sum()

    counts, _ = np.histogram(values, bins=edges)
    actual = counts.astype(np.float64) / float(values.size)
    actual = np.clip(actual, eps, 1.0)
    actual = actual / actual.sum()

    psi = float(np.sum((actual - expected) * np.log(actual / expected)))
    return max(psi, 0.0)


def compute_ks_test(
    reference_sample: np.ndarray | list[float],
    actual_values: np.ndarray | list[float],
) -> tuple[float, float]:
    """Run two-sample Kolmogorov-Smirnov test returning (ks_statistic, p_value)."""
    ref = np.asarray(reference_sample, dtype=np.float64)
    act = np.asarray(actual_values, dtype=np.float64)
    if ref.size == 0 or act.size == 0:
        return 0.0, 1.0

    result = ks_2samp(ref, act)
    return float(result.statistic), float(result.pvalue)


def classify_psi_status(
    psi: float,
    warning_threshold: float = 0.10,
    critical_threshold: float = 0.25,
) -> str:
    if psi >= critical_threshold:
        return "critical"
    if psi >= warning_threshold:
        return "warning"
    return "ok"


def evaluate_feature_drift(
    reference_stats: dict[str, Any],
    actual_features: dict[str, np.ndarray | list[float]],
    warning_threshold: float = 0.10,
    critical_threshold: float = 0.25,
) -> dict[str, Any]:
    """Evaluate PSI and KS drift for all features defined in reference_stats."""
    features_ref: dict[str, Any] = reference_stats.get("features", {})
    per_feature: dict[str, dict[str, Any]] = {}
    max_psi = 0.0
    drifted_features: list[str] = []
    warning_features: list[str] = []
    sample_count = 0

    for feature_name, ref in features_ref.items():
        raw_vals = actual_features.get(feature_name, [])
        values = np.asarray(raw_vals, dtype=np.float64)
        sample_count = max(sample_count, int(values.size))

        psi = compute_psi(
            expected_proportions=ref["expected_proportions"],
            bin_edges=ref["bin_edges"],
            actual_values=values,
        )
        ks_stat, ks_pvalue = compute_ks_test(
            reference_sample=ref.get("ks_reference_sample", []),
            actual_values=values,
        )
        status = classify_psi_status(
            psi=psi,
            warning_threshold=warning_threshold,
            critical_threshold=critical_threshold,
        )

        max_psi = max(max_psi, psi)
        if status == "critical":
            drifted_features.append(feature_name)
        elif status == "warning":
            warning_features.append(feature_name)

        per_feature[feature_name] = {
            "psi": round(psi, 6),
            "ks_statistic": round(ks_stat, 6),
            "ks_pvalue": float(ks_pvalue),
            "status": status,
            "actual_mean": float(np.mean(values)) if values.size > 0 else 0.0,
            "reference_mean": float(ref.get("mean", 0.0)),
        }

    overall_status = classify_psi_status(
        psi=max_psi,
        warning_threshold=warning_threshold,
        critical_threshold=critical_threshold,
    )
    return {
        "overall_status": overall_status,
        "sample_count": sample_count,
        "max_psi": round(max_psi, 6),
        "warning_threshold": warning_threshold,
        "critical_threshold": critical_threshold,
        "critical_features": drifted_features,
        "warning_features": warning_features,
        "features": per_feature,
    }


def evaluate_dataframe_drift(
    reference_stats_path: Path,
    batch_csv_path: Path,
    warning_threshold: float = 0.10,
    critical_threshold: float = 0.25,
) -> dict[str, Any]:
    """Load reference stats JSON + batch CSV and compute full PSI/KS drift report."""
    reference_stats = json.loads(reference_stats_path.read_text(encoding="utf-8"))
    batch_df = pd.read_csv(batch_csv_path)
    feature_cols: list[str] = reference_stats["feature_columns"]
    actual_features = {col: batch_df[col].to_numpy(dtype=np.float64) for col in feature_cols if col in batch_df}
    return evaluate_feature_drift(
        reference_stats=reference_stats,
        actual_features=actual_features,
        warning_threshold=warning_threshold,
        critical_threshold=critical_threshold,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute PSI & KS drift report for a fraud batch CSV.")
    parser.add_argument(
        "--reference",
        type=Path,
        default=ROOT_DIR / "artifacts" / "fraud" / "reference_stats.json",
    )
    parser.add_argument(
        "--batch",
        type=Path,
        default=ROOT_DIR / "data" / "processed" / "fraud" / "drifted_batch.csv",
    )
    parser.add_argument("--warning", type=float, default=0.10)
    parser.add_argument("--critical", type=float, default=0.25)
    args = parser.parse_args()

    report = evaluate_dataframe_drift(
        reference_stats_path=args.reference,
        batch_csv_path=args.batch,
        warning_threshold=args.warning,
        critical_threshold=args.critical,
    )
    print(f"=== Drift Report ({args.batch.name}, n={report['sample_count']}) ===")
    print(f"Overall Status: {report['overall_status'].upper()} | Max PSI: {report['max_psi']:.4f}")
    for feat, stats in report["features"].items():
        print(
            f"- {feat:20s} | PSI: {stats['psi']:.4f} | KS: {stats['ks_statistic']:.4f} "
            f"(p={stats['ks_pvalue']:.2e}) | {stats['status'].upper()}"
        )


if __name__ == "__main__":
    main()
