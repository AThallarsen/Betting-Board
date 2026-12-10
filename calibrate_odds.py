"""Fit and validate the prop odds model on past weeks.

    pip install scipy
    python calibrate_odds.py            # prints results + best params

For every week W in the sample, it uses only games before W to fit each
player's distribution and scores P(stat >= threshold) against what actually
happened in week W, at every alt-ladder rung and at the auto line.
Params are tuned on the early weeks and reported on later (held-out) weeks.
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np

from app.sports.nfl import odds
from app.sports.nfl.players import PROPS
from app.sports.nfl.service import NFLService

GRID = {"h": [0.0, 3.0, 5.0, 8.0], "a": [0.0, 0.25, 0.5, 0.75, 1.0], "b": [0.0, 0.5, 1.0],
        "g": [0.0, 0.5, 1.0, 1.5], "m": [2.0, 5.0, 10.0, 20.0], "w": [0.0, 0.1, 0.2, 0.35]}


def collect(svc, weeks):
    rows = []  # (week, key, vals, ctx, pri, thresholds, actual)
    for wk in weeks:
        hist = svc.logs[svc.logs["week"] < wk]
        pri = odds.priors_from_logs(hist)
        for p in svc.props(wk)["players"]:
            for key, pr in p["props"].items():
                if pr["actual"] is None:
                    continue
                vals = [x[2] for x in pr["log"] if x[2] is not None]
                if len(vals) < 3:
                    continue
                auto = 0.5 if key == "anytime_td" else max(math.floor(np.mean(vals[-10:])) + 0.5, 0.5)
                th = sorted(set(PROPS[key]["ladder"]) | {auto})
                rows.append((wk, key, vals, pr["_ctx"], pri, th, auto, pr["actual"]))
    return rows


def score(rows, key, prm, near_only=False):
    ll, br, n = 0.0, 0.0, 0
    for wk, k, vals, ctx, pri, th, auto, act in rows:
        if k != key:
            continue
        m = odds.fit(key, vals, ctx, pri, prm)
        for t in ([auto] if near_only else th):
            p = odds.prob_over(m, t, vals)
            y = act >= t
            ll -= math.log(p if y else 1 - p)
            br += (p - y) ** 2
            n += 1
    return ll / max(n, 1), br / max(n, 1), n


def score_empirical(rows, key, near_only=False):
    ll, br, n = 0.0, 0.0, 0
    for wk, k, vals, ctx, pri, th, auto, act in rows:
        if k != key:
            continue
        last = np.asarray(vals[-10:])
        for t in ([auto] if near_only else th):
            p = ((last >= t).sum() + 1) / (len(last) + 2)
            y = act >= t
            ll -= math.log(p if y else 1 - p)
            br += (p - y) ** 2
            n += 1
    return ll / max(n, 1), br / max(n, 1), n


def tune(rows, key):
    prm = dict(odds.DEFAULT)
    best = score(rows, key, prm)[0]
    for _ in range(2):  # coordinate descent, two sweeps
        for name, cands in GRID.items():
            for c in cands:
                trial = {**prm, name: c}
                s = score(rows, key, trial)[0]
                if s < best - 1e-5:
                    best, prm = s, trial
    return prm, best


def calibration_table(rows, params):
    bins = np.linspace(0, 1, 11)
    agg = np.zeros((10, 3))
    for wk, k, vals, ctx, pri, th, auto, act in rows:
        m = odds.fit(k, vals, ctx, pri, params[k])
        for t in th:
            p = odds.prob_over(m, t, vals)
            i = min(int(p * 10), 9)
            agg[i] += [1, p, act >= t]
    return [{"bin": f"{bins[i]:.1f}-{bins[i+1]:.1f}", "n": int(a[0]),
             "pred": round(a[1] / a[0], 3), "actual": round(a[2] / a[0], 3)}
            for i, a in enumerate(agg) if a[0]]


def main():
    svc = NFLService(int(os.environ["NFL_SEASON"]) if os.environ.get("NFL_SEASON") else None)
    svc.load()
    cur = svc.weeks()["current"]
    weeks = list(range(3, cur))
    split = weeks[int(len(weeks) * 0.7)]
    rows = collect(svc, weeks)
    train = [r for r in rows if r[0] < split]
    test = [r for r in rows if r[0] >= split]
    print(f"rows: train {len(train)} (weeks 3-{split-1}), test {len(test)} (weeks {split}-{cur-1})")

    results, final = {}, {}
    for key in PROPS:
        prm, _ = tune(train, key)
        t_model = score(test, key, prm)
        t_def = score(test, key, odds.DEFAULT)
        t_emp = score_empirical(test, key)
        n_model = score(test, key, prm, near_only=True)
        n_emp = score_empirical(test, key, near_only=True)
        results[key] = {"params(train)": prm,
                        "test_logloss_model": round(t_model[0], 4), "test_logloss_default": round(t_def[0], 4),
                        "test_logloss_L10_hit_rate": round(t_emp[0], 4),
                        "test_brier_model": round(t_model[1], 4), "test_brier_L10": round(t_emp[1], 4),
                        "auto_line_logloss_model": round(n_model[0], 4),
                        "auto_line_logloss_L10": round(n_emp[0], 4), "n_test": t_model[2]}
        final[key], _ = tune(rows, key)  # refit on everything for production
        print(key, json.dumps(results[key]), flush=True)
    print("\nFINAL PARAMS (all weeks):")
    print(json.dumps(final, indent=1))
    print("\nCalibration on held-out weeks (train params):")
    for r in calibration_table(test, {k: results[k]["params(train)"] for k in PROPS}):
        print(r)
    if "--write" in sys.argv:
        with open("app/sports/nfl/odds_params.json", "w") as f:
            json.dump(final, f, indent=1)
        print("wrote app/sports/nfl/odds_params.json")


if __name__ == "__main__":
    main()
