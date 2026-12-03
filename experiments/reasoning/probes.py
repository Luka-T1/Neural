"""Sonde posmatrača: šta se iz stanja mozga može pročitati o svetu (mozak ih ne koristi)."""
from __future__ import annotations

import numpy as np


def ridge_cv_r2(X, y, folds: int = 5, alpha: float = 10.0) -> float:
    """R² van uzorka, uzastopni blokovi vremena (bez curenja kroz susedne uzorke)."""
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    n = len(y)
    if n < 50 or float(np.var(y)) < 1e-12:
        return float("nan")
    idx = np.array_split(np.arange(n), folds)
    pred = np.zeros(n)
    for k in range(folds):
        te = idx[k]
        tr = np.setdiff1d(np.arange(n), np.concatenate([te, np.arange(max(0, te[0] - 20), min(n, te[-1] + 20))]))
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
        A = (X[tr] - mu) / sd
        ym = y[tr].mean()
        w = np.linalg.solve(A.T @ A + alpha * len(tr) / 100.0 * np.eye(A.shape[1]), A.T @ (y[tr] - ym))
        pred[te] = ((X[te] - mu) / sd) @ w + ym
    return float(1.0 - np.mean((y - pred) ** 2) / np.var(y))


def auc(score, label) -> float:
    """Površina ispod ROC krive: verovatnoća da je slučajni pozitivan uzorak veći od negativnog."""
    score = np.asarray(score, float)
    label = np.asarray(label, bool)
    p, q = score[label], score[~label]
    if len(p) < 5 or len(q) < 5:
        return float("nan")
    r = np.argsort(np.argsort(np.concatenate([p, q]))) + 1.0
    return float((r[: len(p)].sum() - len(p) * (len(p) + 1) / 2) / (len(p) * len(q)))
