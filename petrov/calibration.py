"""Calibration and probabilistic metrics."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score


def fit_temperature(ensemble, xs, mask, obs, y, grid=np.linspace(0.5, 4.0, 71)):
    """Pick the single temperature that minimises validation NLL."""
    y = np.asarray(y)
    best_t, best_nll = 1.0, np.inf
    for t in grid:
        p = ensemble.predict(xs, mask, obs, temperature=float(t))["probs"]
        nll = -np.log(p[np.arange(len(y)), y].clip(1e-12)).mean()
        if nll < best_nll:
            best_t, best_nll = float(t), nll
    return best_t


def ece(probs, y, n_bins=15):
    conf = probs.max(1)
    pred = probs.argmax(1)
    bins = np.linspace(0, 1, n_bins + 1)
    e = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(e)


def reliability_curve(probs, y, n_bins=10):
    conf, pred = probs.max(1), probs.argmax(1)
    bins = np.linspace(0, 1, n_bins + 1)
    out = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            out.append((conf[m].mean(), (pred[m] == y[m]).mean(), int(m.sum())))
    return out


def prob_metrics(probs, y, conflict=2):
    y = np.asarray(y)
    onehot = np.eye(probs.shape[1])[y]
    out = {
        "accuracy": float((probs.argmax(1) == y).mean()),
        "macro_f1": float(f1_score(y, probs.argmax(1), average="macro")),
        "nll": float(-np.log(probs[np.arange(len(y)), y].clip(1e-12)).mean()),
        "brier": float(((probs - onehot) ** 2).sum(1).mean()),
        "ece": ece(probs, y),
    }
    try:
        out["auroc_conflict"] = float(roc_auc_score(y == conflict, probs[:, conflict]))
    except ValueError:
        out["auroc_conflict"] = float("nan")
    return out
