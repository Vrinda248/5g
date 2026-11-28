"""Evaluation metrics for throughput forecasts and breach predictions."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


def mae(y, p):
    return float(np.mean(np.abs(y - p)))


def rmse(y, p):
    return float(np.sqrt(np.mean((y - p) ** 2)))


def pinball(y, q, tau):
    d = y - q
    return float(np.mean(np.maximum(tau * d, (tau - 1) * d)))


def coverage(y, lo, hi):
    return float(np.mean((y >= lo) & (y <= hi)))


def best_f1_threshold(y, s):
    """Threshold on score s maximising F1 (use on VAL only)."""
    y = np.asarray(y)
    if y.sum() == 0:
        return 0.5
    best, bt = -1.0, 0.5
    for t in np.unique(np.quantile(s, np.linspace(0.01, 0.99, 99))):
        pred = s >= t
        tp = (pred & (y == 1)).sum()
        fp = (pred & (y == 0)).sum()
        fn = (~pred & (y == 1)).sum()
        f1 = 2 * tp / max(2 * tp + fp + fn, 1)
        if f1 > best:
            best, bt = f1, t
    return float(bt)


def f1_prec_rec(y, s, thr):
    y = np.asarray(y)
    pred = s >= thr
    tp = int((pred & (y == 1)).sum())
    fp = int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum())
    p = tp / max(tp + fp, 1)
    r = tp / max(tp + fn, 1)
    return 2 * tp / max(2 * tp + fp + fn, 1), p, r


def breach_metrics(y, s, thr):
    """y in {0,1}; s = score (higher = more likely breach); thr tuned on val."""
    y = np.asarray(y)
    out = {"n": int(len(y)), "pos_rate": float(y.mean())}
    if y.min() == y.max():  # undefined when only one class present
        out.update(auroc=np.nan, auprc=np.nan, brier=np.nan)
    else:
        out["auroc"] = float(roc_auc_score(y, s))
        out["auprc"] = float(average_precision_score(y, s))
        out["brier"] = float(brier_score_loss(y, np.clip(s, 0, 1))) if s.min() >= 0 and s.max() <= 1 else np.nan
    f1, p, r = f1_prec_rec(y, s, thr)
    out.update(f1=f1, precision=p, recall=r)
    return out
