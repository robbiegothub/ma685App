"""Point metrics and threshold choice. (Uncertainty, model comparison tests and figures live in R.)"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve

DX_METRICS = ("macro_auroc", "macro_auprc", "brier_multiclass", "log_loss", "ece", "top1_acc", "top3_acc",
              "agreement_auroc", "alert_rate_when_correct", "flag_rate_when_incorrect", "precision_well_supported",
              "n", "n_classes", "n_in_scope", "initial_correct_rate_in_scope", "out_of_scope_share")


def compute_dx_metrics(true_class, proba, classes, support_prob=None, initial_correct=None,
                       agreement_level=None, ece_bins: int = 10) -> dict[str, float]:
    """dx_check metrics (docs/run_outputs.md, v2).

    - macro_auroc / macro_auprc: one-vs-rest per class, averaged over classes present (with both outcomes)
    - brier_multiclass: mean over rows of sum_k (p_k - 1[y = k])^2  (range 0-2)
    - log_loss: mean -log p_true (clipped at 1e-15)
    - ece: top-label expected calibration error, ``ece_bins`` equal-width bins of max p
    - top1_acc / top3_acc: true class is the argmax / among the 3 most probable
    - agreement_auroc: support_prob separating correct from incorrect initial diagnoses (in scope only)
    - alert_rate_when_correct: share of correct initial diagnoses shown not_well_supported
    - flag_rate_when_incorrect: share of incorrect (in-scope) initial diagnoses shown not_well_supported
    - precision_well_supported: share of well_supported cases whose initial diagnosis was correct
    - n, n_classes (K of the model), n_in_scope (rows with a support probability)
    - initial_correct_rate_in_scope (share of in-scope initial diagnoses confirmed) and out_of_scope_share
      (share of rows whose proposed diagnosis is not a modeled class); out-of-scope rows are never counted
      as incorrect
    The agreement metrics use only in-scope rows (proposed diagnosis is a modeled class).
    """
    classes = list(classes)
    P = np.asarray(proba, dtype=float)
    lookup = {c: i for i, c in enumerate(classes)}
    yi = np.array([lookup.get(c, -1) for c in np.asarray(true_class).tolist()])
    n, K = P.shape
    Y = np.zeros_like(P)
    known = yi >= 0
    Y[np.where(known)[0], yi[known]] = 1
    nan = float("nan")
    out: dict[str, float] = {"n": float(n), "n_classes": float(K)}
    aurocs, auprcs = [], []
    for k in range(K):
        if 0 < Y[:, k].sum() < n:
            aurocs.append(roc_auc_score(Y[:, k], P[:, k]))
            auprcs.append(average_precision_score(Y[:, k], P[:, k]))
    out["macro_auroc"] = float(np.mean(aurocs)) if aurocs else nan
    out["macro_auprc"] = float(np.mean(auprcs)) if auprcs else nan
    out["brier_multiclass"] = float(np.mean(((P - Y) ** 2).sum(axis=1))) if n else nan
    p_true = np.clip((P * Y).sum(axis=1), 1e-15, 1)
    out["log_loss"] = float(-np.mean(np.log(p_true))) if n else nan
    order = np.argsort(-P, axis=1)
    out["top1_acc"] = float(np.mean(order[:, 0] == yi)) if n else nan
    out["top3_acc"] = float(np.mean((order[:, :3] == yi[:, None]).any(axis=1))) if n else nan
    conf, hit = P.max(axis=1), (order[:, 0] == yi).astype(float)
    bins = np.minimum((conf * ece_bins).astype(int), ece_bins - 1)
    out["ece"] = float(sum(abs(hit[bins == b].mean() - conf[bins == b].mean()) * (bins == b).mean()
                           for b in range(ece_bins) if (bins == b).any())) if n else nan

    for m in ("agreement_auroc", "alert_rate_when_correct", "flag_rate_when_incorrect", "precision_well_supported"):
        out[m] = nan
    out["n_in_scope"] = 0.0
    out["initial_correct_rate_in_scope"] = out["out_of_scope_share"] = nan
    if support_prob is not None and initial_correct is not None:
        s = np.asarray(support_prob, dtype=float)
        c = np.asarray(initial_correct, dtype=float)
        ins = ~np.isnan(s)
        out["n_in_scope"] = float(ins.sum())
        out["out_of_scope_share"] = float(1 - ins.mean()) if len(ins) else nan
        s, c = s[ins], c[ins]
        out["initial_correct_rate_in_scope"] = float(c.mean()) if len(c) else nan
        if len(np.unique(c)) == 2:
            out["agreement_auroc"] = float(roc_auc_score(c, s))
        if agreement_level is not None:
            lv = np.asarray(agreement_level, dtype=object)[ins]
            flagged = lv == "not_well_supported"
            well = lv == "well_supported"
            if (c == 1).any():
                out["alert_rate_when_correct"] = float(flagged[c == 1].mean())
            if (c == 0).any():
                out["flag_rate_when_incorrect"] = float(flagged[c == 0].mean())
            if well.any():
                out["precision_well_supported"] = float(c[well].mean())
    return out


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
