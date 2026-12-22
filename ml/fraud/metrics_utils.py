"""Evaluation metrics, baseline drift statistics, and diagnostic plotting for Track B fraud models."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt


@dataclass(frozen=True)
class FraudEvalMetrics:
    pr_auc: float
    roc_auc: float
    f1: float
    precision: float
    recall: float
    recall_at_1pct_fpr: float
    threshold: float

    def to_dict(self) -> dict[str, float]:
        return {k: float(v) for k, v in asdict(self).items()}


def compute_recall_at_fpr(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    max_fpr: float = 0.01,
) -> float:
    """Return the highest recall achievable while keeping False Positive Rate <= max_fpr."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_prob_arr = np.asarray(y_prob, dtype=float)
    if len(np.unique(y_true_arr)) < 2:
        return 0.0

    fpr, tpr, _ = roc_curve(y_true_arr, y_prob_arr)
    valid = tpr[fpr <= max_fpr]
    return float(np.max(valid)) if len(valid) > 0 else 0.0


def find_best_f1_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Choose the classification threshold that maximizes F1 on validation probabilities."""
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)
    if len(thresholds) == 0:
        return 0.5

    denom = precisions[:-1] + recalls[:-1]
    numerator = 2.0 * precisions[:-1] * recalls[:-1]
    f1_scores = np.divide(numerator, denom, out=np.zeros_like(denom, dtype=float), where=denom > 0)
    best_idx = int(np.argmax(f1_scores))
    return float(thresholds[best_idx])


def evaluate_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> FraudEvalMetrics:
    """Compute imbalanced fraud detection metrics from ground truth labels and fraud probabilities."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_prob_arr = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob_arr >= threshold).astype(int)

    pr_auc = float(average_precision_score(y_true_arr, y_prob_arr))
    roc_auc = float(roc_auc_score(y_true_arr, y_prob_arr)) if len(np.unique(y_true_arr)) > 1 else 0.0
    f1 = float(f1_score(y_true_arr, y_pred, zero_division=0))
    precision = float(precision_score(y_true_arr, y_pred, zero_division=0))
    recall = float(recall_score(y_true_arr, y_pred, zero_division=0))
    recall_1pct = compute_recall_at_fpr(y_true_arr, y_prob_arr, max_fpr=0.01)

    return FraudEvalMetrics(
        pr_auc=pr_auc,
        roc_auc=roc_auc,
        f1=f1,
        precision=precision,
        recall=recall,
        recall_at_1pct_fpr=recall_1pct,
        threshold=float(threshold),
    )


def save_diagnostic_plots(
    model_name: str,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    output_dir: Path,
) -> dict[str, Path]:
    """Save ROC curve, Precision-Recall curve, and Confusion Matrix PNGs."""
    output_dir.mkdir(parents=True, exist_ok=True)
    y_true_arr = np.asarray(y_true, dtype=int)
    y_prob_arr = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob_arr >= threshold).astype(int)

    # 1. ROC + PR curves side by side
    curves_path = output_dir / f"{model_name}_roc_pr.png"
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    fpr, tpr, _ = roc_curve(y_true_arr, y_prob_arr)
    roc_auc = roc_auc_score(y_true_arr, y_prob_arr)
    axes[0].plot(fpr, tpr, linewidth=2, label=f"ROC-AUC = {roc_auc:.4f}")
    axes[0].plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1)
    axes[0].axvline(0.01, linestyle=":", color="crimson", linewidth=1.2, label="1% FPR")
    axes[0].set_title(f"{model_name} — ROC Curve")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(loc="lower right")
    axes[0].grid(alpha=0.25)

    precisions, recalls, _ = precision_recall_curve(y_true_arr, y_prob_arr)
    pr_auc = average_precision_score(y_true_arr, y_prob_arr)
    axes[1].plot(recalls, precisions, linewidth=2, label=f"PR-AUC = {pr_auc:.4f}")
    axes[1].set_title(f"{model_name} — Precision-Recall Curve")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(loc="upper right")
    axes[1].grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(curves_path, dpi=140)
    plt.close(fig)

    # 2. Confusion Matrix
    cm_path = output_dir / f"{model_name}_confusion_matrix.png"
    cm = confusion_matrix(y_true_arr, y_pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(4.5, 4.0))
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax)
    ax.set_xticks([0, 1], labels=["Legit (0)", "Fraud (1)"])
    ax.set_yticks([0, 1], labels=["Legit (0)", "Fraud (1)"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"{model_name} Confusion Matrix (th={threshold:.2f})")

    thresh_color = cm.max() / 2.0 if cm.size > 0 else 0.0
    for i in range(2):
        for j in range(2):
            color = "white" if cm[i, j] > thresh_color else "black"
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", color=color, fontweight="bold")

    fig.tight_layout()
    fig.savefig(cm_path, dpi=140)
    plt.close(fig)

    return {"roc_pr_plot": curves_path, "confusion_matrix_plot": cm_path}


def compute_reference_stats(
    train_df: pd.DataFrame,
    feature_columns: list[str] | tuple[str, ...],
    n_bins: int = 10,
) -> dict[str, Any]:
    """Build baseline feature distributions (quantile bin edges, proportions, sample values) for PSI/KS."""
    features_stats: dict[str, Any] = {}
    for col in feature_columns:
        values = train_df[col].to_numpy(dtype=float)
        unique_vals = np.unique(values)

        if len(unique_vals) <= 2:
            # Binary feature bins: (-inf, 0.5], (0.5, +inf)
            bin_edges = [-np.inf, 0.5, np.inf]
        else:
            quantiles = np.linspace(0.0, 1.0, n_bins + 1)
            raw_edges = np.quantile(values, quantiles)
            deduped = np.unique(raw_edges)
            if len(deduped) < 3:
                deduped = np.linspace(float(values.min()), float(values.max()), min(n_bins + 1, 5))
            bin_edges = [-np.inf, *[float(x) for x in deduped[1:-1]], np.inf]

        counts, _ = np.histogram(values, bins=np.asarray(bin_edges, dtype=float))
        proportions = np.clip(counts / max(len(values), 1), 1e-6, 1.0)
        proportions = proportions / proportions.sum()

        # Store compact stratified quantile sample (500 points) for fast KS test at serving time
        sample_quantiles = np.quantile(values, np.linspace(0.0, 1.0, 500))

        features_stats[col] = {
            "bin_edges": [None if np.isinf(e) and e < 0 else ("inf" if np.isinf(e) else float(e)) for e in bin_edges],
            "expected_proportions": [float(p) for p in proportions],
            "mean": float(np.mean(values)),
            "std": float(np.std(values)),
            "min": float(np.min(values)),
            "max": float(np.max(values)),
            "ks_reference_sample": [float(x) for x in sample_quantiles],
        }

    return {
        "row_count": len(train_df),
        "feature_columns": list(feature_columns),
        "features": features_stats,
    }


def save_reference_stats(stats: dict[str, Any], output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return output_path
