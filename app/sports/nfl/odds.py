"""Estimated odds for player props.

For every player + prop we fit a probability distribution for next game's
stat, then the front end turns P(stat >= threshold) into fair American odds
for any line the user picks (auto line, custom number, or alt ladder).

Model
-----
1. Projection (mean)
   * recency-weighted average of the player's games (half-life `h` games)
   * x matchup: opponent's allowed-vs-position rate / league avg  (weight `a`)
   * x playstyle: opponent's allowed-vs-this-style rate / league   (weight `b`)
   * x game environment: team implied total / team season ppg     (weight `g`)
     (rush attempts use the point spread instead: favorites run more)
2. Spread around the mean
   * yards / receptions / rush attempts: gamma distribution whose coefficient
     of variation is the player's own CV shrunk toward the league CV for that
     prop (`m` pseudo-games). Counts use a continuity correction.
   * TDs: Poisson. The player's TD rate is shrunk toward what his usage
     (carries, targets) produces league-wide (`m` pseudo-games), because TD
     rates are mostly noise over a dozen games.
3. Final probability = (1-`w`) x model + `w` x smoothed hit rate (L10).

The weights below were fit on the 2026 season (weeks 3-13) by minimising log
loss of the predicted hit probability against actual results; see
calibrate_odds.py.
"""
from __future__ import annotations

import numpy as np

YARD_PROPS = {"pass_yds", "rush_yds", "rec_yds"}
COUNT_PROPS = {"receptions", "rush_att"}
TD_PROPS = {"pass_tds", "anytime_td"}

DEFAULT = {"h": 6.0, "a": 0.4, "b": 0.0, "g": 0.5, "m": 8.0, "w": 0.15}
PARAMS: dict[str, dict] = {k: dict(DEFAULT) for k in
                           ["pass_yds", "pass_tds", "rush_yds", "rush_att",
                            "rec_yds", "receptions", "anytime_td"]}


def weighted_mean_var(vals: np.ndarray, h: float):
    n = len(vals)
    if n == 0:
        return None, None
    age = np.arange(n)[::-1]
    w = np.ones(n) if h <= 0 else 0.5 ** (age / h)
    w = w / w.sum()
    mu = float((w * vals).sum())
    var = float((w * (vals - mu) ** 2).sum()) * n / max(n - 1, 1)
    return mu, var


def _ratio(x, lg, cap=(0.6, 1.6)):
    if x is None or lg is None or lg <= 0:
        return 1.0
    return float(np.clip(x / lg, *cap))


def priors_from_logs(hist) -> dict:
    """League-wide quantities from games before the week: CV per prop,
    TDs per carry / per target, pass TDs per game."""
    out = {"cv": {}}
    cols = {"pass_yds": "passing_yards", "rush_yds": "rushing_yards",
            "rec_yds": "receiving_yards", "receptions": "receptions", "rush_att": "carries"}
    use = {"pass_yds": ("attempts", 15), "rush_yds": ("carries", 5), "rush_att": ("carries", 5),
           "rec_yds": ("targets", 3), "receptions": ("targets", 3)}
    for key, col in cols.items():
        ucol, umin = use[key]
        g = hist[hist[ucol] >= umin].groupby("player_id")[col]
        st = g.agg(["mean", "std", "count"])
        st = st[(st["count"] >= 5) & (st["mean"] > 1)]
        out["cv"][key] = float((st["std"] / st["mean"]).median()) if len(st) else 0.7
    car, tgt = hist["carries"].sum(), hist["targets"].sum()
    out["td_per_carry"] = float(hist["rushing_tds"].sum() / car) if car else 0.03
    out["td_per_target"] = float(hist["receiving_tds"].sum() / tgt) if tgt else 0.045
    qb = hist[hist["attempts"] >= 15]
    out["pass_td_pg"] = float(qb["passing_tds"].mean()) if len(qb) else 1.4
    return out


def fit(key: str, vals: list[float], ctx: dict, pri: dict, prm: dict | None = None) -> dict | None:
    """Return the distribution for next game: {"d":"g","k":shape,"t":scale}
    or {"d":"p","l":lambda}, plus "mu" (projection) and "w" (blend weight)."""
    prm = prm or PARAMS[key]
    v = np.asarray(vals, dtype=float)
    if len(v) == 0:
        return None
    mu, var = weighted_mean_var(v, prm["h"])

    # matchup + environment multipliers
    f = 1.0
    f *= 1 + prm["a"] * (_ratio(ctx.get("dvp"), ctx.get("dvp_lg")) - 1)
    f *= 1 + prm["b"] * (_ratio(ctx.get("sty"), ctx.get("sty_lg"), (0.75, 1.3)) - 1)
    if key == "rush_att":
        sp = ctx.get("spread")  # team spread, negative = favorite
        if sp is not None:
            f *= 1 + prm["g"] * float(np.clip(-sp, -14, 14)) / 40
    else:
        f *= 1 + prm["g"] * (_ratio(ctx.get("implied"), ctx.get("team_ppg"), (0.6, 1.5)) - 1)

    n = len(v)
    if key in TD_PROPS:
        if key == "anytime_td":
            prior = ctx.get("car", 0) * pri["td_per_carry"] + ctx.get("tgt", 0) * pri["td_per_target"]
        else:
            prior = pri["pass_td_pg"] * min(ctx.get("att", 30) / 32, 1.3)
        lam = (n * mu + prm["m"] * prior) / (n + prm["m"])
        lam = max(lam * f, 0.01)
        return {"d": "p", "l": round(lam, 4), "mu": round(lam, 3), "w": prm["w"]}

    mu = max(mu * f, 0.5)
    cv_l = pri["cv"].get(key, 0.7)
    cv_p2 = var / max(mu, 0.5) ** 2 if var is not None else cv_l ** 2
    cv2 = (n * cv_p2 + prm["m"] * cv_l ** 2) / (n + prm["m"])
    cv2 = float(np.clip(cv2, 0.02, 4.0))
    k = 1 / cv2
    return {"d": "g", "k": round(k, 4), "t": round(mu / k, 4), "mu": round(mu, 2), "w": prm["w"]}


def prob_over(model: dict, t: float, vals=None) -> float:
    """P(stat >= t) for integer-valued stats. Python twin of the JS version
    (used for calibration)."""
    from scipy.special import gammaincc
    from scipy.stats import poisson
    ti = np.ceil(t - 1e-9)
    if model["d"] == "p":
        p = float(poisson.sf(ti - 1, model["l"]))
    else:
        x = max(ti - 0.5, 0)
        p = float(gammaincc(model["k"], x / model["t"])) if x > 0 else 1.0
    if vals is not None and model["w"] > 0:
        last = np.asarray(vals[-10:], dtype=float)
        emp = ((last >= t).sum() + 1) / (len(last) + 2)
        p = (1 - model["w"]) * p + model["w"] * emp
    return float(np.clip(p, 0.005, 0.995))
