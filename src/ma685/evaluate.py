"""Point metrics and threshold choice. (Uncertainty, model comparison tests and figures live in R.)"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve


def choose_threshold(y, p, policy: dict) -> float:
    """Pick the decision threshold on TRAINING out-of-fold predictions only."""
    y, p = np.asarray(y), np.asarray(p)
    kind = policy["kind"]
    if kind == "youden":
        fpr, tpr, thr = roc_curve(y, p)
        return float(np.clip(thr[np.argmax(tpr - fpr)], 0, 1))
    if kind == "sensitivity":
        # highest threshold that still reaches the target sensitivity
        fpr, tpr, thr = roc_curve(y, p)
        ok = np.where(tpr >= policy["target"])[0]
        return float(np.clip(thr[ok[0]], 0, 1))
    if kind == "ppv":
        order = np.argsort(-p)
        ppv = np.cumsum(y[order]) / np.arange(1, len(y) + 1)
        ok = np.where(ppv >= policy["target"])[0]
        return float(p[order][ok[-1]]) if len(ok) else 1.0
    if kind == "fixed":
        return float(policy["value"])
    raise ValueError(f"unknown threshold policy {kind}")


def compute_metrics(y, p, threshold: float) -> dict[str, float]:
    y, p = np.asarray(y).astype(int), np.asarray(p, dtype=float)
    pred = p >= threshold
    tp, fp = int(np.sum(pred & (y == 1))), int(np.sum(pred & (y == 0)))
    fn, tn = int(np.sum(~pred & (y == 1))), int(np.sum(~pred & (y == 0)))
    both = len(np.unique(y)) == 2

    def ratio(a, b):
        return a / b if b else float("nan")

    return {
        "n": float(len(y)), "prevalence": float(y.mean()) if len(y) else float("nan"),
        "auroc": roc_auc_score(y, p) if both else float("nan"),
        "auprc": average_precision_score(y, p) if both else float("nan"),
        "brier": brier_score_loss(y, p) if len(y) else float("nan"),
        "threshold": float(threshold),
        "sensitivity": ratio(tp, tp + fn), "specificity": ratio(tn, tn + fp),
        "ppv": ratio(tp, tp + fp), "npv": ratio(tn, tn + fn),
    }
