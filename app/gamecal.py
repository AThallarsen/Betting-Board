"""Walk-forward correction of the sim's game-bet probabilities (shared by NFL and NHL).

For each market (win, cover, over, ...) a logistic fit  p' = sigmoid(a + b * logit(p))
is learned from earlier days' / weeks' sim probabilities and how those bets actually
landed. The fit is pulled toward "no change" (a=0, b=1) so it only moves the sim
as far as the evidence supports. b > 1 means the sim was not confident enough.
"""
from __future__ import annotations

import math

import numpy as np

MIN_N = 60          # fewer finished bets than this in a market: leave the sim alone
B_MAX = 2.5


def _logit(p):
    p = np.clip(np.asarray(p, float), 0.005, 0.995)
    return np.log(p / (1 - p))


def fit(pairs, lam: float = 4.0) -> dict:
    """pairs: [(market, p, y)] with y in {0, 1}. Returns {market: [a, b, n]}."""
    by: dict[str, list] = {}
    for m, p, y in pairs:
        if p is None or y is None or not (0 < p < 1):
            continue
        by.setdefault(m, []).append((p, y))
    out = {}
    for m, rows in by.items():
        if len(rows) < MIN_N:
            continue
        x = _logit([r[0] for r in rows])
        y = np.array([r[1] for r in rows], float)
        a, b = 0.0, 1.0
        for _ in range(30):  # Newton steps on penalized log-likelihood
            z = a + b * x
            q = 1 / (1 + np.exp(-z))
            w = q * (1 - q)
            ga = np.sum(q - y) + lam * a
            gb = np.sum((q - y) * x) + lam * (b - 1)
            haa = np.sum(w) + lam
            hab = np.sum(w * x)
            hbb = np.sum(w * x * x) + lam
            det = haa * hbb - hab * hab
            if det <= 0:
                break
            da = (hbb * ga - hab * gb) / det
            db = (haa * gb - hab * ga) / det
            a, b = a - da, b - db
            if abs(da) + abs(db) < 1e-7:
                break
        out[m] = [round(float(a), 4), round(float(min(max(b, 0.3), B_MAX)), 4), len(rows)]
    return out


def apply(cal: dict | None, market: str, p):
    if p is None or not cal or market not in cal:
        return p
    a, b, _ = cal[market]
    z = a + b * float(_logit(p))
    return 1 / (1 + math.exp(-z))


def log_loss(p, y):
    p = np.clip(np.asarray(p, float), 0.005, 0.995)
    y = np.asarray(y, float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


class WalkForward:
    """Fits on earlier periods only, and switches a market's correction on only while it
    has beaten the raw sim on periods it had not seen (at least `min_test` bets)."""

    def __init__(self, lam: float = 10.0, min_test: int = 100):
        self.lam, self.min_test = lam, min_test
        self.pairs: list = []
        self.score: dict = {}  # market -> [n, raw log loss sum, corrected log loss sum]

    def current(self) -> dict:
        cal = fit(self.pairs, self.lam)
        return {m: v for m, v in cal.items()
                if m in self.score and self.score[m][0] >= self.min_test and self.score[m][2] < self.score[m][1] - 0.0005 * self.score[m][0]}

    def add(self, period_pairs):
        cal = fit(self.pairs, self.lam)
        for m, p, y in period_pairs:
            if m in cal and p is not None and 0 < p < 1:
                s = self.score.setdefault(m, [0, 0.0, 0.0])
                s[0] += 1
                s[1] += log_loss([p], [y])
                s[2] += log_loss([apply(cal, m, p)], [y])
        self.pairs += [x for x in period_pairs if x[1] is not None]

    def summary(self) -> dict:
        return {m: {"n": s[0], "ll_raw": round(s[1] / s[0], 4), "ll_cal": round(s[2] / s[0], 4)}
                for m, s in self.score.items() if s[0]}


# ---------------------------------------------------------------- bets
def grade(b: dict, hs, as_, outcome=None):
    """1 = won, 0 = lost, None = push / not gradable. b = {"t", "s", "l"}."""
    if hs is None or as_ is None:
        return None
    mg, tot = hs - as_, hs + as_
    s, l = b["s"], b.get("l")
    if b["t"] == "reg3":
        if outcome is None:
            return None
        reg = outcome == "REG"
        return float((s == "tie" and not reg) or (reg and ((s == "home" and mg > 0) or (s == "away" and mg < 0))))
    if s in ("home", "away") and l is None:          # moneyline
        x = mg if s == "home" else -mg
        return None if x == 0 else float(x > 0)
    if s in ("home", "away"):                          # spread / puck line, l = that side's line
        x = (mg if s == "home" else -mg) + l
    elif s in ("over", "under"):
        x = (tot - l) if s == "over" else (l - tot)
    else:                                              # team totals: home_o / home_u / away_o / away_u
        sc = hs if s.startswith("home") else as_
        x = (sc - l) if s.endswith("_o") else (l - sc)
    return None if x == 0 else float(x > 0)


def two_way(t, line_a, p_a, side_a, side_b, line_b=None, cal=None, extra=None):
    """Both sides of a two-way bet; p_a = chance side A wins (pushes excluded), corrected if `cal` has `t`."""
    if p_a is None:
        return []
    p = apply(cal, t, p_a) if cal else p_a
    e = {"grp": f"{t}:{side_a}:{line_a}", **(extra or {})}
    return [{"t": t, "s": side_a, "l": line_a, "p": round(float(p), 4), "raw": round(float(p_a), 4), **e},
            {"t": t, "s": side_b, "l": line_b if line_b is not None else line_a, "p": round(1 - float(p), 4),
             "raw": round(1 - float(p_a), 4), **e}]


def bet_pairs(bets, hs, as_, outcome=None) -> list:
    """(type, raw p, result) for the first side of every two-way bet (the side the correction is fit on)."""
    out, seen = [], set()
    for b in bets:
        if b["t"] == "reg3":
            continue
        k = b.get("grp")
        if k in seen:
            continue
        seen.add(k)
        y = grade(b, hs, as_, outcome)
        if y is not None:
            out.append((b["t"], b["raw"], y))
    return out
