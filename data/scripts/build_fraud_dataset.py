"""Track B Dataset Builder: Imbalanced Payment Fraud Data + Controlled Drift Batch.

Produces:
- `train.csv`, `val.csv`, `test.csv`: Stratified ~1.8% fraud imbalanced payment transactions
- `drifted_batch.csv`: Production traffic with intentional covariate shift (higher velocity,
  international spike, larger amounts, lower device trust) for deterministic PSI/KS drift alerts.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from data.schemas import FRAUD_FEATURE_NAMES


def generate_fraud_dataframe(
    rows: int = 50_000,
    seed: int = 42,
    drifted: bool = False,
) -> pd.DataFrame:
    """Generate realistic imbalanced payment transactions (or a drifted production batch)."""
    rng = np.random.default_rng(seed)

    if not drifted:
        amount = np.round(np.exp(rng.normal(loc=3.9, scale=1.05, size=rows)), 2)
        hour_of_day = rng.integers(0, 24, size=rows)
        tx_velocity_1h = rng.poisson(lam=1.6, size=rows)
        geo_distance_km = np.round(np.abs(rng.exponential(scale=45.0, size=rows)), 2)
        device_trust_score = np.round(np.clip(rng.beta(a=7.0, b=2.0, size=rows), 0.0, 1.0), 4)
        account_age_days = rng.integers(1, 1800, size=rows)
        card_present = rng.binomial(1, 0.55, size=rows)
        is_international = rng.binomial(1, 0.14, size=rows)
        merchant_risk_score = np.round(np.clip(rng.beta(a=2.0, b=6.0, size=rows), 0.0, 1.0), 4)
    else:
        # Simulated covariate drift: cross-border card-not-present high-velocity wave
        amount = np.round(np.exp(rng.normal(loc=5.1, scale=1.15, size=rows)), 2)
        hour_of_day = rng.choice([0, 1, 2, 3, 4, 22, 23, 12, 15], size=rows)
        tx_velocity_1h = rng.poisson(lam=7.5, size=rows)
        geo_distance_km = np.round(np.abs(rng.exponential(scale=850.0, size=rows)), 2)
        device_trust_score = np.round(np.clip(rng.beta(a=2.2, b=5.5, size=rows), 0.0, 1.0), 4)
        account_age_days = rng.integers(1, 360, size=rows)
        card_present = rng.binomial(1, 0.15, size=rows)
        is_international = rng.binomial(1, 0.68, size=rows)
        merchant_risk_score = np.round(np.clip(rng.beta(a=4.5, b=3.0, size=rows), 0.0, 1.0), 4)

    amount = np.clip(amount, 1.0, 250_000.0)
    geo_distance_km = np.clip(geo_distance_km, 0.0, 20_000.0)

    # Non-linear ground-truth fraud log-odds calibrated to ~1.8% base fraud rate
    night_flag = (hour_of_day <= 4) | (hour_of_day >= 23)
    new_account = account_age_days < 75
    cnp_intl = (is_international == 1) & (card_present == 0)
    logit = (
        -6.40
        + 0.45 * np.log1p(amount / 100.0)
        + 5.80 * ((tx_velocity_1h >= 4) & (device_trust_score < 0.78))
        + 5.50 * (cnp_intl & (amount > 100.0))
        + 5.20 * ((geo_distance_km > 115.0) & (device_trust_score < 0.78))
        + 5.60 * ((merchant_risk_score > 0.40) & new_account)
        + 4.50 * (night_flag & new_account & (amount > 60.0))
        + 7.50 * np.maximum(merchant_risk_score - 0.50, 0.0)
        - 1.40 * device_trust_score
        + rng.normal(0.0, 0.25, size=rows)
    )
    prob = 1.0 / (1.0 + np.exp(-logit))
    is_fraud = (rng.random(rows) < prob).astype(int)

    df = pd.DataFrame(
        {
            "amount": amount,
            "hour_of_day": hour_of_day,
            "tx_velocity_1h": tx_velocity_1h,
            "geo_distance_km": geo_distance_km,
            "device_trust_score": device_trust_score,
            "account_age_days": account_age_days,
            "card_present": card_present,
            "is_international": is_international,
            "merchant_risk_score": merchant_risk_score,
            "is_fraud": is_fraud,
        }
    )
    return df[[*FRAUD_FEATURE_NAMES, "is_fraud"]]


def stratified_split(
    df: pd.DataFrame,
    seed: int = 42,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Stratified train/val/test split preserving rare fraud class ratio without sklearn dependency."""
    rng = np.random.default_rng(seed)
    train_parts, val_parts, test_parts = [], [], []

    for label in (0, 1):
        subset = df[df["is_fraud"] == label].copy()
        perm = rng.permutation(len(subset))
        subset = subset.iloc[perm]
        n = len(subset)
        t_end = int(n * train_ratio)
        v_end = t_end + int(n * val_ratio)
        train_parts.append(subset.iloc[:t_end])
        val_parts.append(subset.iloc[t_end:v_end])
        test_parts.append(subset.iloc[v_end:])

    train = pd.concat(train_parts, ignore_index=True).sample(frac=1.0, random_state=seed)
    val = pd.concat(val_parts, ignore_index=True).sample(frac=1.0, random_state=seed + 1)
    test = pd.concat(test_parts, ignore_index=True).sample(frac=1.0, random_state=seed + 2)
    return train, val, test


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Track B fraud detection dataset + drifted batch.")
    parser.add_argument("--source", choices=["synthetic"], default="synthetic")
    parser.add_argument("--rows", type=int, default=50_000)
    parser.add_argument("--drift-rows", type=int, default=5_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=ROOT_DIR / "data" / "processed" / "fraud")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    df = generate_fraud_dataframe(rows=args.rows, seed=args.seed, drifted=False)
    train, val, test = stratified_split(df, seed=args.seed)
    drifted = generate_fraud_dataframe(rows=args.drift_rows, seed=args.seed + 999, drifted=True)

    train.to_csv(args.out_dir / "train.csv", index=False)
    val.to_csv(args.out_dir / "val.csv", index=False)
    test.to_csv(args.out_dir / "test.csv", index=False)
    drifted.to_csv(args.out_dir / "drifted_batch.csv", index=False)

    print(
        f"Fraud dataset built (seed={args.seed}): "
        f"train={len(train)} (fraud={train['is_fraud'].mean():.2%}), "
        f"val={len(val)} (fraud={val['is_fraud'].mean():.2%}), "
        f"test={len(test)} (fraud={test['is_fraud'].mean():.2%}), "
        f"drifted={len(drifted)} (fraud={drifted['is_fraud'].mean():.2%}) -> {args.out_dir}"
    )


if __name__ == "__main__":
    main()
