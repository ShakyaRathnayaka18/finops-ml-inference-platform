"""Model definitions and factory builders for Track B imbalanced payment fraud detection."""

from __future__ import annotations

from typing import Any

import lightgbm as lgb
import numpy as np
import torch
import xgboost as xgb
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


class TabularFraudNet(nn.Module):
    """Feed-forward MLP with embedded feature normalization for self-contained ONNX export."""

    def __init__(
        self,
        input_dim: int,
        hidden_dims: list[int] | tuple[int, ...] = (64, 32),
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.register_buffer("feature_mean", torch.zeros(1, input_dim, dtype=torch.float32))
        self.register_buffer("feature_scale", torch.ones(1, input_dim, dtype=torch.float32))

        layers: list[nn.Module] = []
        in_features = input_dim
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(in_features, hidden_dim))
            layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.ReLU())
            if dropout > 0.0:
                layers.append(nn.Dropout(dropout))
            in_features = hidden_dim
        layers.append(nn.Linear(in_features, 1))
        self.network = nn.Sequential(*layers)

    def set_normalization(self, mean: np.ndarray, scale: np.ndarray) -> None:
        safe_scale = np.where(scale == 0.0, 1.0, scale).astype(np.float32)
        self.feature_mean.copy_(torch.from_numpy(mean.astype(np.float32)).view(1, -1))
        self.feature_scale.copy_(torch.from_numpy(safe_scale).view(1, -1))

    def forward_logits(self, x: torch.Tensor) -> torch.Tensor:
        normalized = (x - self.feature_mean) / self.feature_scale
        return self.network(normalized).squeeze(-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return [N, 2] class probabilities [P(legit), P(fraud)] for unified ONNX parity."""
        logits = self.forward_logits(x)
        prob_pos = torch.sigmoid(logits).unsqueeze(-1)
        prob_neg = 1.0 - prob_pos
        return torch.cat([prob_neg, prob_pos], dim=-1)


class PyTorchFraudClassifier(BaseEstimator, ClassifierMixin):
    """Scikit-learn compatible PyTorch tabular MLP classifier for imbalanced fraud detection."""

    def __init__(
        self,
        hidden_dims: list[int] | tuple[int, ...] = (64, 32),
        dropout: float = 0.2,
        epochs: int = 20,
        batch_size: int = 256,
        lr: float = 1e-3,
        seed: int = 42,
        device: str = "cpu",
    ) -> None:
        self.hidden_dims = list(hidden_dims)
        self.dropout = dropout
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.seed = seed
        self.device = device
        self.classes_ = np.array([0, 1])
        self.module_: TabularFraudNet | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> PyTorchFraudClassifier:
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        x_arr = np.asarray(X, dtype=np.float32)
        y_arr = np.asarray(y, dtype=np.float32)
        input_dim = x_arr.shape[1]

        mean = x_arr.mean(axis=0)
        std = x_arr.std(axis=0)
        std = np.where(std < 1e-6, 1.0, std)

        net = TabularFraudNet(
            input_dim=input_dim,
            hidden_dims=self.hidden_dims,
            dropout=self.dropout,
        ).to(self.device)
        net.set_normalization(mean=mean, scale=std)

        n_pos = float(np.sum(y_arr == 1.0))
        n_neg = float(np.sum(y_arr == 0.0))
        pos_weight_val = max(n_neg / max(n_pos, 1.0), 1.0)
        # Dampened pos_weight keeps probabilities well-calibrated while boosting rare fraud recall
        criterion = nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor([np.sqrt(pos_weight_val)], dtype=torch.float32, device=self.device)
        )
        optimizer = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=1e-4)

        dataset = TensorDataset(torch.from_numpy(x_arr), torch.from_numpy(y_arr))
        generator = torch.Generator().manual_seed(self.seed)
        loader = DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=True,
            generator=generator,
            drop_last=False,
        )

        net.train()
        for _epoch in range(self.epochs):
            for batch_x, batch_y in loader:
                if len(batch_x) < 2:
                    continue
                batch_x = batch_x.to(self.device)
                batch_y = batch_y.to(self.device)
                optimizer.zero_grad()
                logits = net.forward_logits(batch_x)
                loss = criterion(logits, batch_y)
                loss.backward()
                optimizer.step()

        net.eval()
        self.module_ = net
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.module_ is None:
            raise RuntimeError("PyTorchFraudClassifier must be fitted before calling predict_proba.")
        x_tensor = torch.from_numpy(np.asarray(X, dtype=np.float32)).to(self.device)
        self.module_.eval()
        with torch.no_grad():
            probs = self.module_(x_tensor).cpu().numpy()
        return probs

    def predict(self, X: np.ndarray) -> np.ndarray:
        probs = self.predict_proba(X)
        return (probs[:, 1] >= 0.5).astype(int)


def build_candidate_models(
    model_cfg: dict[str, Any],
    scale_pos_weight: float,
    seed: int = 42,
) -> dict[str, Any]:
    """Instantiate the four candidate Track B model families from YAML config."""
    lr_cfg = model_cfg.get("logistic_regression", {})
    xgb_cfg = model_cfg.get("xgboost", {})
    lgb_cfg = model_cfg.get("lightgbm", {})
    mlp_cfg = model_cfg.get("pytorch_mlp", {})

    logistic_pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    C=float(lr_cfg.get("C", 1.0)),
                    class_weight=lr_cfg.get("class_weight", "balanced"),
                    max_iter=int(lr_cfg.get("max_iter", 1000)),
                    random_state=seed,
                ),
            ),
        ]
    )

    xgb_model = xgb.XGBClassifier(
        n_estimators=int(xgb_cfg.get("n_estimators", 300)),
        max_depth=int(xgb_cfg.get("max_depth", 6)),
        learning_rate=float(xgb_cfg.get("learning_rate", 0.05)),
        subsample=float(xgb_cfg.get("subsample", 0.8)),
        colsample_bytree=float(xgb_cfg.get("colsample_bytree", 0.8)),
        scale_pos_weight=float(scale_pos_weight),
        eval_metric="aucpr",
        tree_method="hist",
        random_state=seed,
        n_jobs=-1,
    )

    lgb_model = lgb.LGBMClassifier(
        n_estimators=int(lgb_cfg.get("n_estimators", 300)),
        num_leaves=int(lgb_cfg.get("num_leaves", 31)),
        learning_rate=float(lgb_cfg.get("learning_rate", 0.05)),
        subsample=float(lgb_cfg.get("subsample", 0.8)),
        subsample_freq=1,
        scale_pos_weight=float(scale_pos_weight),
        random_state=seed,
        n_jobs=-1,
        verbose=-1,
    )

    mlp_model = PyTorchFraudClassifier(
        hidden_dims=list(mlp_cfg.get("hidden_dims", [64, 32])),
        dropout=float(mlp_cfg.get("dropout", 0.2)),
        epochs=int(mlp_cfg.get("epochs", 20)),
        batch_size=int(mlp_cfg.get("batch_size", 256)),
        lr=float(mlp_cfg.get("lr", 0.001)),
        seed=seed,
        device="cpu",
    )

    return {
        "logistic_regression": logistic_pipeline,
        "xgboost": xgb_model,
        "lightgbm": lgb_model,
        "pytorch_mlp": mlp_model,
    }
