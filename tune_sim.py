"""Tune the simulator's parameters walk-forward against ACTUAL results.

Coordinate descent: one parameter at a time, try a few values, keep the one with
the lowest backtest error on the training weeks (players' stat lines + game
scores), then report the untouched validation weeks. Nothing is fit to Vegas.

    python tune_sim.py 5 11 12 14        # train weeks 5-11, validate 12-14
    python tune_sim.py auto              # train on week 5..(last completed - 3), validate the last 3

Starts from the current sim_params.json and only overwrites it when the new
settings are at least as good on the held-out validation weeks.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

from app.sports.nfl import sim
from app.sports.nfl.service import NFLService
import backtest_sim

N = 300
GRID = {  # candidate values (multiplicative ones are relative to the current value)
    "pts_k": ("abs", [1.0, 1.04, 1.08, 1.12, 1.16]),
    "gain_k": ("abs", [1.0, 1.02, 1.04, 1.06, 1.08]),
    "tail_k": ("abs", [0.0, 0.1, 0.2, 0.3]),
    "rest_k": ("abs", [0.0, 0.01, 0.02, 0.03]),
    "bye_k": ("abs", [0.0, 0.01, 0.02]),
    "short_k": ("abs", [0.0, 0.01, 0.02]),
    "clock_k": ("abs", [0.92, 0.95, 0.98]),
    "hfa": ("abs", [0.0, 0.015, 0.025, 0.04, 0.06]),
    "s_def": ("mul", [0.25, 0.5, 2.0]),
    "def_w": ("abs", [0.75, 1.0, 1.25, 1.5]),
    "s_team_off": ("mul", [0.25, 0.5, 2.0]),
    "def_pass_w": ("abs", [0.25, 0.5, 0.75, 1.0]),
    "s_qb": ("mul", [0.25, 0.5, 2.0]),
    "s_pool_rec": ("mul", [0.33, 0.6, 1.6]),
    "s_pool_rush": ("mul", [0.33, 0.6, 1.6]),
    "s_catch": ("mul", [0.4, 0.7, 1.5]),
    "hl_stats": ("abs", [0.0, 3.0, 6.0, 10.0]),
    "hl_usage": ("abs", [2.0, 3.0, 4.0, 6.0, 9.0]),
    "usage_prior": ("abs", [0.25, 0.5, 1.0]),
    "funnel": ("abs", [0.0, 0.5, 1.0]),
    "rz_w": ("abs", [0.0, 0.5, 1.0, 1.5]),
}
SVC = None
WEEKS = None


def _eval(arg):
    params, weeks = arg if isinstance(arg, tuple) else (arg, WEEKS)
    m, _, _ = backtest_sim.evaluate(SVC, weeks, N, params)
    return m


def main():
    global SVC, WEEKS
    SVC = NFLService()
    SVC.load()
    if sys.argv[1] == "auto":
        last = SVC.weeks()["current"] - 1
        sched = SVC.sched
        while last > 0 and sched[sched["week"] == last]["home_score"].isna().any():
            last -= 1
        t1, t2, v1, v2 = 5, last - 3, last - 2, last
        passes = int(sys.argv[2]) if len(sys.argv) > 2 else 1
        if t2 - t1 < 3:
            print("not enough completed weeks to tune yet")
            return
    else:
        t1, t2, v1, v2 = map(int, sys.argv[1:5])
        passes = int(sys.argv[5]) if len(sys.argv) > 5 else 2
    start = dict(sim.P)                       # current best (sim_params.json)
    cur = dict(start)
    WEEKS = list(range(t1, t2 + 1))
    ctx = mp.get_context("fork")
    with ctx.Pool(4) as pool:
        best = pool.map(_eval, [cur])[0]
        print(f"start objective {best['objective']:.4f}", flush=True)
        for ps in range(passes):
            for name, (kind, vals) in GRID.items():
                cands = sorted({round(cur[name] * v, 4) if kind == "mul" else v for v in vals} - {cur[name]})
                trial = [{**cur, name: v} for v in cands]
                t0 = time.time()
                res = pool.map(_eval, trial)
                j = min(range(len(res)), key=lambda i: res[i]["objective"])
                msg = ", ".join(f"{c}:{r['objective']:.4f}" for c, r in zip(cands, res))
                if res[j]["objective"] < best["objective"] - 0.002:
                    cur, best = trial[j], res[j]
                    print(f"[{ps}] {name} -> {cur[name]}  obj {best['objective']:.4f}  ({msg}) {time.time()-t0:.0f}s", flush=True)
                else:
                    print(f"[{ps}] {name} keep {cur[name]}  ({msg})", flush=True)
        vw = list(range(v1, v2 + 1))   # workers were forked with the training weeks: pass these explicitly
        val_new, val_old = pool.map(_eval, [(cur, vw), (start, vw)])
    strip = lambda m: {k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items() if k != "by_prop"}
    keep = val_new["objective"] <= val_old["objective"]
    out = {"params": cur if keep else start, "train_weeks": [t1, t2], "validate_weeks": [v1, v2],
           "train": strip(best), "validate": strip(val_new if keep else val_old),
           "validate_previous": strip(val_old), "updated": keep}
    print(json.dumps(out, indent=1))
    if keep:
        Path("app/sports/nfl/sim_params.json").write_text(json.dumps(out, indent=1))
        print("saved new parameters")
    else:
        print("new parameters did not beat the current ones on held-out weeks; kept current")


if __name__ == "__main__":
    main()
