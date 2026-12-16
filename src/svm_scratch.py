"""C5: Linear SVM implemented from scratch with hinge loss + L2 regularisation."""

import time
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from sklearn.svm import LinearSVC

from .config import RANDOM_SEED


class LinearSVMScratch:
    """Linear SVM trained with mini-batch subgradient descent on hinge loss + L2."""

    def __init__(
        self,
        lr: float = 0.05,
        reg_lambda: float = 0.01,
        epochs: int = 50,
        batch_size: int = 64,
        class_weight: Optional[str] = "balanced",
        seed: int = RANDOM_SEED,
    ):
        self.lr = lr
        self.reg_lambda = reg_lambda
        self.epochs = epochs
        self.batch_size = batch_size
        self.class_weight = class_weight
        self.seed = seed
        self.w: Optional[np.ndarray] = None
        self.b: float = 0.0
        self.loss_history: List[float] = []
        self.val_loss_history: List[float] = []

    def _compute_sample_weights(self, y01: np.ndarray) -> np.ndarray:
        if self.class_weight == "balanced":
            n = len(y01)
            n_pos = max(1, int((y01 == 1).sum()))
            n_neg = max(1, int((y01 == 0).sum()))
            w_pos = n / (2.0 * n_pos)
            w_neg = n / (2.0 * n_neg)
            return np.where(y01 == 1, w_pos, w_neg).astype(np.float64)
        return np.ones(len(y01), dtype=np.float64)

    def compute_loss(
        self, X: np.ndarray, y01: np.ndarray, sample_weights: Optional[np.ndarray] = None
    ) -> float:
        """Compute L2-regularised hinge loss."""
        y_signed = np.where(y01 == 1, 1.0, -1.0)
        margins = y_signed * (X @ self.w + self.b)
        hinge = np.maximum(0.0, 1.0 - margins)
        if sample_weights is not None:
            hinge = hinge * sample_weights
        reg_term = 0.5 * self.reg_lambda * float(np.dot(self.w, self.w))
        return float(np.mean(hinge) + reg_term)

    def fit(
        self,
        X: np.ndarray,
        y01: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> "LinearSVMScratch":
        rng = np.random.default_rng(self.seed)
        X = np.asarray(X, dtype=np.float64)
        y01 = np.asarray(y01, dtype=np.int64)
        n_samples, n_features = X.shape

        self.w = np.zeros(n_features, dtype=np.float64)
        self.b = 0.0
        self.loss_history = []
        self.val_loss_history = []

        sample_weights = self._compute_sample_weights(y01)
        val_weights = self._compute_sample_weights(y_val) if y_val is not None else None
        y_signed = np.where(y01 == 1, 1.0, -1.0)

        for _ in range(self.epochs):
            perm = rng.permutation(n_samples)
            for start in range(0, n_samples, self.batch_size):
                idx = perm[start : start + self.batch_size]
                Xb = X[idx]
                yb = y_signed[idx]
                swb = sample_weights[idx]
                m = len(idx)

                margins = yb * (Xb @ self.w + self.b)
                active = margins < 1.0  # hinge subgradient indicator

                if np.any(active):
                    coeff = -(swb[active] * yb[active])
                    grad_w = self.reg_lambda * self.w + (coeff @ Xb[active]) / m
                    grad_b = float(np.sum(coeff) / m)
                else:
                    grad_w = self.reg_lambda * self.w
                    grad_b = 0.0

                self.w -= self.lr * grad_w
                self.b -= self.lr * grad_b

            self.loss_history.append(self.compute_loss(X, y01, sample_weights))
            if X_val is not None and y_val is not None:
                self.val_loss_history.append(self.compute_loss(X_val, y_val, val_weights))

        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        return X @ self.w + self.b

    def predict_proba_approx(self, X: np.ndarray) -> np.ndarray:
        """Sigmoid-calibrated score in (0, 1) for ranking/shortlist explanation."""
        scores = np.clip(self.decision_function(X), -20.0, 20.0)
        return 1.0 / (1.0 + np.exp(-scores))

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.decision_function(X) >= 0.0).astype(np.int64)


def tune_svm_hyperparams(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    seed: int = RANDOM_SEED,
) -> Tuple[Dict, List[Dict]]:
    """Tune learning rate, regularisation lambda, and epochs on the validation set."""
    grid = [
        (lr, reg, ep)
        for lr in [0.01, 0.05, 0.1]
        for reg in [0.001, 0.01, 0.1]
        for ep in [40, 80]
    ]
    best_cfg = None
    best_f1 = -1.0
    results = []

    for lr, reg, ep in grid:
        svm = LinearSVMScratch(lr=lr, reg_lambda=reg, epochs=ep, seed=seed)
        svm.fit(X_train, y_train)
        preds = svm.predict(X_val)
        f1 = float(f1_score(y_val, preds, average="macro", zero_division=0))
        acc = float(accuracy_score(y_val, preds))
        rec = {"lr": lr, "reg_lambda": reg, "epochs": ep, "val_macro_f1": f1, "val_acc": acc}
        results.append(rec)
        if f1 > best_f1:
            best_f1 = f1
            best_cfg = rec

    return best_cfg, results


def run_svm_diagnostics(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    best_cfg: Dict,
    seed: int = RANDOM_SEED,
) -> Dict[str, List[float]]:
    """Run empirical diagnostic experiments: lr too high, lr too low, lambda=0 vs large lambda."""
    ep = best_cfg["epochs"]
    reg = best_cfg["reg_lambda"]
    lr = best_cfg["lr"]

    cases = {
        "tuned": LinearSVMScratch(lr=lr, reg_lambda=reg, epochs=ep, seed=seed),
        "lr_too_high": LinearSVMScratch(lr=2.5, reg_lambda=reg, epochs=ep, seed=seed),
        "lr_too_low": LinearSVMScratch(lr=1e-4, reg_lambda=reg, epochs=ep, seed=seed),
        "lambda_zero": LinearSVMScratch(lr=lr, reg_lambda=0.0, epochs=ep, seed=seed),
        "lambda_large": LinearSVMScratch(lr=lr, reg_lambda=5.0, epochs=ep, seed=seed),
    }

    histories: Dict[str, List[float]] = {}
    val_metrics: Dict[str, Dict[str, float]] = {}
    for name, model in cases.items():
        model.fit(X_train, y_train, X_val, y_val)
        histories[name] = model.loss_history
        preds = model.predict(X_val)
        val_metrics[name] = {
            "val_acc": float(accuracy_score(y_val, preds)),
            "val_macro_f1": float(f1_score(y_val, preds, average="macro", zero_division=0)),
            "weight_norm": float(np.linalg.norm(model.w)),
        }
    return {"loss_histories": histories, "val_metrics": val_metrics}


def benchmark_against_sklearn(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    best_cfg: Dict,
    seed: int = RANDOM_SEED,
) -> Dict[str, Dict[str, float]]:
    """Compare scratch SVM against sklearn LinearSVC (L2 and L1) on the same split."""
    t0 = time.perf_counter()
    scratch = LinearSVMScratch(
        lr=best_cfg["lr"],
        reg_lambda=best_cfg["reg_lambda"],
        epochs=best_cfg["epochs"],
        seed=seed,
    )
    scratch.fit(X_train, y_train)
    t_scratch = time.perf_counter() - t0
    p_scratch = scratch.predict(X_test)

    # Note: LinearSVC C ~ 1 / (N * lambda)
    c_val = 1.0 / max(1e-6, len(X_train) * best_cfg["reg_lambda"])
    c_val = float(np.clip(c_val, 0.01, 100.0))

    t0 = time.perf_counter()
    svc_l2 = LinearSVC(C=c_val, penalty="l2", loss="hinge", class_weight="balanced", random_state=seed, max_iter=5000)
    svc_l2.fit(X_train, y_train)
    t_l2 = time.perf_counter() - t0
    p_l2 = svc_l2.predict(X_test)

    t0 = time.perf_counter()
    svc_l1 = LinearSVC(C=c_val, penalty="l1", dual=False, class_weight="balanced", random_state=seed, max_iter=5000)
    svc_l1.fit(X_train, y_train)
    t_l1 = time.perf_counter() - t0
    p_l1 = svc_l1.predict(X_test)

    def _stats(y_p, elapsed, w_vec):
        return {
            "accuracy": float(accuracy_score(y_test, y_p)),
            "macro_f1": float(f1_score(y_test, y_p, average="macro", zero_division=0)),
            "train_time_s": float(elapsed),
            "nonzero_weights": int(np.sum(np.abs(w_vec) > 1e-6)),
            "total_weights": int(len(w_vec)),
        }

    return {
        "scratch_svm_l2": _stats(p_scratch, t_scratch, scratch.w),
        "sklearn_linearsvc_l2": _stats(p_l2, t_l2, svc_l2.coef_.ravel()),
        "sklearn_linearsvc_l1": _stats(p_l1, t_l1, svc_l1.coef_.ravel()),
    }
