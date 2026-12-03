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
