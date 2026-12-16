"""C6: Two-layer feed-forward neural network in PyTorch for shortlist & sentiment classification."""

import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, TensorDataset

from .config import RANDOM_SEED


class TwoLayerMLP(nn.Module):
    """Two-layer feed-forward network: input -> hidden (ReLU) -> output logit."""

    def __init__(self, input_dim: int, hidden_dim: int = 64, dropout: float = 0.2):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.relu(self.fc1(x))
        h = self.dropout(h)
        return self.fc2(h).squeeze(-1)


class MLPClassifierWrapper:
    """Sklearn-like wrapper around TwoLayerMLP with reproducible training & learning curves."""

    def __init__(
        self,
        hidden_dim: int = 64,
        dropout: float = 0.2,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        epochs: int = 45,
        batch_size: int = 64,
        use_pos_weight: bool = True,
        seed: int = RANDOM_SEED,
    ):
        self.hidden_dim = hidden_dim
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.epochs = epochs
        self.batch_size = batch_size
        self.use_pos_weight = use_pos_weight
        self.seed = seed
        self.model: Optional[TwoLayerMLP] = None
        self.train_loss_history: List[float] = []
        self.val_loss_history: List[float] = []
        self.train_f1_history: List[float] = []
        self.val_f1_history: List[float] = []
        self.train_time_s: float = 0.0

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> "MLPClassifierWrapper":
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        X_tr = torch.tensor(X_train, dtype=torch.float32)
        y_tr = torch.tensor(y_train, dtype=torch.float32)
        ds = TensorDataset(X_tr, y_tr)
        gen = torch.Generator().manual_seed(self.seed)
        loader = DataLoader(ds, batch_size=self.batch_size, shuffle=True, generator=gen)

        self.model = TwoLayerMLP(X_train.shape[1], self.hidden_dim, self.dropout)

        if self.use_pos_weight:
            n_pos = max(1, int((y_train == 1).sum()))
            n_neg = max(1, int((y_train == 0).sum()))
            pos_w = torch.tensor([n_neg / n_pos], dtype=torch.float32)
            criterion = nn.BCEWithLogitsLoss(pos_weight=pos_w)
        else:
            criterion = nn.BCEWithLogitsLoss()

        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay)

        self.train_loss_history = []
        self.val_loss_history = []
        self.train_f1_history = []
        self.val_f1_history = []

        t0 = time.perf_counter()
        for _ in range(self.epochs):
            self.model.train()
            batch_losses = []
            for xb, yb in loader:
                optimizer.zero_grad()
                logits = self.model(xb)
                loss = criterion(logits, yb)
                loss.backward()
                optimizer.step()
                batch_losses.append(float(loss.item()))

            self.train_loss_history.append(float(np.mean(batch_losses)))
            tr_preds = self.predict(X_train)
            self.train_f1_history.append(float(f1_score(y_train, tr_preds, average="macro", zero_division=0)))

            if X_val is not None and y_val is not None:
                self.model.eval()
                with torch.no_grad():
                    v_logits = self.model(torch.tensor(X_val, dtype=torch.float32))
                    v_loss = float(criterion(v_logits, torch.tensor(y_val, dtype=torch.float32)).item())
                self.val_loss_history.append(v_loss)
                v_preds = self.predict(X_val)
                self.val_f1_history.append(float(f1_score(y_val, v_preds, average="macro", zero_division=0)))

        self.train_time_s = time.perf_counter() - t0
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        assert self.model is not None
        self.model.eval()
        with torch.no_grad():
            logits = self.model(torch.tensor(X, dtype=torch.float32))
            probs = torch.sigmoid(logits).numpy()
        return probs

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X) >= threshold).astype(np.int64)


def compare_svm_vs_nn_scaling(
    X_train_raw: np.ndarray,
    y_train: np.ndarray,
    X_test_raw: np.ndarray,
    y_test: np.ndarray,
    X_train_scaled: np.ndarray,
    X_test_scaled: np.ndarray,
    svm_cls,
    svm_cfg: Dict,
    seed: int = RANDOM_SEED,
) -> Dict[str, Dict[str, float]]:
    """Compare C5 SVM and C6 NN on raw (unscaled) vs StandardScaled features."""
    results = {}

    for scale_label, Xtr, Xte in [
        ("unscaled", X_train_raw, X_test_raw),
        ("scaled", X_train_scaled, X_test_scaled),
    ]:
        t0 = time.perf_counter()
        svm = svm_cls(
            lr=svm_cfg["lr"],
            reg_lambda=svm_cfg["reg_lambda"],
            epochs=svm_cfg["epochs"],
            seed=seed,
        )
        svm.fit(Xtr, y_train)
        t_svm = time.perf_counter() - t0
        p_svm = svm.predict(Xte)
        results[f"svm_{scale_label}"] = {
            "accuracy": float(accuracy_score(y_test, p_svm)),
            "macro_f1": float(f1_score(y_test, p_svm, average="macro", zero_division=0)),
            "train_time_s": float(t_svm),
        }

        nn_clf = MLPClassifierWrapper(hidden_dim=64, epochs=45, lr=1e-3, seed=seed)
        nn_clf.fit(Xtr, y_train)
        p_nn = nn_clf.predict(Xte)
        results[f"nn_{scale_label}"] = {
            "accuracy": float(accuracy_score(y_test, p_nn)),
            "macro_f1": float(f1_score(y_test, p_nn, average="macro", zero_division=0)),
            "train_time_s": float(nn_clf.train_time_s),
        }

    return results
