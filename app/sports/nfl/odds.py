"""Probability estimates for props, both learned walk-forward from ACTUAL results.

1. Rough estimate (no simulation): a player's weighted average (default 10% last 5,
   20% last 10, 70% season) sets his expected level; the *shape* of outcomes around
   that level comes from every player with a similar average in earlier weeks
   (actual / expected ratios, so it captures boom-bust spread, zero games and
   regression to the mean). It is then blended with the player's own last-10 hit
   rate at that line (20 pseudo-games of the shape estimate). Backtested against
   the old normal-curve formula: lower error on every prop type.

2. Calibrated sim: the simulator's raw P(hit) is passed through a per-prop
   logistic correction  p' = expit(a + b * logit(p))  fit on earlier weeks'
   sim probabilities vs what actually happened (so "60%" means ~60%).

The front end mirrors rough_prob() and calibrate() in JavaScript.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .players import PROPS

ROUGH_W = (10, 20, 70)    # default weights: last 5 / last 10 / season
HIT_K = 20                 # pseudo-games of the shape estimate when blending the hit rate
N_BINS = 8
QS = np.linspace(0, 1, 101)


def weighted_mean(vals, w=ROUGH_W):
    v = np.asarray(vals, float)
    a, b, c = w
    return (a * v[-5:].mean() + b * v[-10:].mean() + c * v.mean()) / (a + b + c)


def eligible(pos, l10) -> list[str]:
    att, car, tgt = l10["attempts"].mean(), l10["carries"].mean(), l10["targets"].mean()
    el = []
    if pos == "QB" and att >= 12:
        el += ["pass_yds", "pass_tds"]
    if (pos == "RB" and car >= 3) or (pos == "QB" and att >= 12 and car >= 2):
        el += ["rush_yds", "rush_att"]
    if pos in ("RB", "WR", "TE") and tgt >= 1.5:
        el += ["rec_yds", "receptions"]
    if (pos != "QB" and car + tgt >= 2.5) or (pos == "QB" and att >= 12):
        el += ["anytime_td"]
    return el


def shape_pairs(logs: pd.DataFrame) -> pd.DataFrame:
    """(week, prop, expected level before that week, actual) for every player-game."""
    logs = logs.sort_values(["player_id", "week"])
    played = (logs["offense_snaps"].fillna(0) > 0) | (logs[["targets", "carries", "attempts"]].fillna(0).sum(axis=1) > 0)
    logs = logs[played]
    rows = []
    for _, g in logs.groupby("player_id"):
        pos = g["position"].iloc[-1]
        for i in range(3, len(g)):
            h, now = g.iloc[:i], g.iloc[i]
            for k in eligible(pos, h.tail(10)):
                col = PROPS[k]["col"]
                v = h[col].fillna(0).values
                a = now[col]
                rows.append((int(now["week"]), k, weighted_mean(v), 0.0 if pd.isna(a) else float(a)))
    return pd.DataFrame(rows, columns=["week", "prop", "mu", "act"])


def shape_tables(pairs: pd.DataFrame, week: int) -> dict:
    """Per prop: mu bin edges and, per bin, 101 quantiles of actual/expected."""
    tr = pairs[pairs["week"] < week]
    out = {}
    for k, g in tr.groupby("prop"):
        if len(g) < 200:
            continue
        mu = g["mu"].values
        edges = np.quantile(mu, np.linspace(0, 1, N_BINS + 1)[1:-1])
        b = np.searchsorted(edges, mu)
        r = g["act"].values / np.maximum(mu, 0.05)
        out[k] = {"edges": [round(float(e), 3) for e in edges],
                  "q": [[round(float(x), 4) for x in np.quantile(r[b == i], QS)] if (b == i).any() else [1.0] * 101
                        for i in range(N_BINS)]}
    return out


def _q_tail(q, x):
    """P(R >= x) from evenly spaced quantiles q (len n+1)."""
    n = len(q) - 1
    if x <= q[0]:
        return 1.0
    if x > q[n]:
        return 0.0
    i = 1
    while i < n and q[i] < x:
        i += 1
    lo, hi = q[i - 1], q[i]
    frac = 0.0 if hi <= lo else (x - lo) / (hi - lo)
    return 1 - (i - 1 + frac) / n


def rough_prob(shape: dict | None, key: str, vals, t: float, w=ROUGH_W) -> float | None:
    v = np.asarray(vals, float)
    if not len(v):
        return None
    mu = weighted_mean(v, w)
    s = shape.get(key) if shape else None
    k_ = math.ceil(t - 1e-9)
    if s:
        b = int(np.searchsorted(s["edges"], mu))
        p = _q_tail(s["q"][b], (k_ - 0.5) / max(mu, 0.05))
    else:  # fallback (early season): normal / Poisson around the average
        if key in ("anytime_td", "pass_tds"):
            lam = max(mu, 0.02)
            p = 1 - sum(math.exp(-lam) * lam ** i / math.factorial(i) for i in range(k_))
        else:
            sd = max(v[-10:].std(ddof=1) if len(v[-10:]) > 1 else 0, 0.3 * max(mu, 1), 1)
            p = 1 - 0.5 * (1 + math.erf((t - mu) / (sd * math.sqrt(2))))
    last = v[-10:]
    p = ((last >= t - 1e-9).sum() + HIT_K * p) / (len(last) + HIT_K)
    return min(max(p, 0.01), 0.99)


def _logit(p):
    p = np.clip(p, 0.005, 0.995)
    return np.log(p / (1 - p))


def fit_calibration(pairs: list[tuple[str, float, float]]) -> dict:
    """pairs = (prop, raw sim p, outcome 0/1) from earlier weeks -> {prop: [a, b]}."""
    if len(pairs) < 500:
        return {}
    df = pd.DataFrame(pairs, columns=["prop", "p", "y"])

    def fit(g, prior=(0.0, 1.0), lam=20.0):
        x, y = _logit(g["p"].values), g["y"].values
        w = np.array(prior, float)
        X = np.column_stack([np.ones(len(x)), x])
        for _ in range(25):
            p = 1 / (1 + np.exp(-(X @ w)))
            H = X.T @ (X * (p * (1 - p))[:, None]) + lam * np.eye(2)
            gr = X.T @ (y - p) - lam * (w - np.array(prior))
            step = np.linalg.solve(H, gr)
            w += step
            if np.abs(step).max() < 1e-8:
                break
        return w

    glob = fit(df)
    out = {"_all": [round(float(glob[0]), 4), round(float(glob[1]), 4)]}
    for k, g in df.groupby("prop"):
        w = fit(g, prior=glob, lam=200.0) if len(g) >= 100 else glob
        out[k] = [round(float(w[0]), 4), round(float(w[1]), 4)]
    return out


def calibrate(cal: dict | None, key: str, p: float | None) -> float | None:
    if p is None:
        return None
    ab = (cal or {}).get(key) or (cal or {}).get("_all")
    if not ab:
        return p
    z = ab[0] + ab[1] * float(_logit(p))
    return float(min(max(1 / (1 + math.exp(-z)), 0.005), 0.995))
