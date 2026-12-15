"""Expected goals: chance an unblocked attempt becomes a goal, from where and how
it was taken. Logistic regression fit on real attempts (never on the games it is
used to judge: the build fits it on games before the season being predicted)."""
from __future__ import annotations

import numpy as np
import pandas as pd

TYPES = ["wrist", "snap", "slap", "backhand", "tip-in", "deflected", "wrap-around", "poke", "bat", "between-legs", "cradle"]


def features(s: pd.DataFrame) -> np.ndarray:
    d = np.clip(s["dist"].values.astype(float), 1, 100)
    a = np.clip(s["angle"].values.astype(float), 0, 90) / 90
    cols = [np.ones(len(s)), np.log(d), d / 30, a, a * a, a * np.log(d),
            s["rebound"].values.astype(float),
            (s["state"] == "PP").values.astype(float), (s["state"] == "SH").values.astype(float),
            s["ot"].values.astype(float)]
    t = s["type"].values
    cols += [(t == k).astype(float) for k in TYPES[1:]]
    return np.column_stack(cols)


def fit(s: pd.DataFrame, lam: float = 1.0) -> list[float]:
    s = s[~s["empty_net"]]
    X, y = features(s), s["goal"].values.astype(float)
    w = np.zeros(X.shape[1])
    w[0] = np.log(y.mean() / (1 - y.mean()))
    for _ in range(30):
        p = 1 / (1 + np.exp(-(X @ w)))
        H = X.T @ (X * (p * (1 - p))[:, None]) + lam * np.eye(len(w))
        step = np.linalg.solve(H, X.T @ (y - p) - lam * w * (np.arange(len(w)) > 0))
        w += step
        if np.abs(step).max() < 1e-7:
            break
    return [float(v) for v in w]


def predict(w, s: pd.DataFrame) -> np.ndarray:
    p = 1 / (1 + np.exp(-(features(s) @ np.asarray(w))))
    # empty net: league rate on attempts at an empty net (distance still matters)
    en = s["empty_net"].values
    if en.any():
        d = np.clip(s["dist"].values[en], 1, 200)
        p[en] = np.clip(1.15 - 0.009 * d, 0.15, 0.97)
    return p
