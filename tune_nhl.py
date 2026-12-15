"""Tune the NHL sim's settings against ACTUAL outcomes (walk-forward).

    python tune_nhl.py            # coordinate descent from the current settings
    python tune_nhl.py auto       # same, saves only if the held-out days improve

Training days: every 3rd game day of last season from December on, plus this
season up to 3 weeks ago. Validation: the last 3 weeks (never used to fit).
"""
from __future__ import annotations

import json
import logging
import sys
import time
from multiprocessing import Pool

import pandas as pd

from app.sports.nhl import backtest, data, model, parse, xg

log = logging.getLogger("tune_nhl")
GRID = {  # multiplicative steps tried around the current value
    "hl_team": (0.6, 1.6), "prev_w": (0.5, 1.6), "s_ev": (0.5, 2), "s_pp": (0.5, 2), "s_xq": (0.5, 2),
    "s_pen": (0.5, 2), "s_g": (0.5, 2), "hl_player": (0.6, 1.6), "hl_usage": (0.6, 1.6), "s_rate": (0.5, 2),
    "s_q": (0.5, 2), "s_fin": (0.5, 2), "s_sog": (0.5, 2), "s_ast": (0.5, 2), "hfa": (0.985, 1.015),
    "score_eff": (0.5, 1.6), "k_pace": (0.5, 2), "k_use": (0.6, 1.6), "goal_k": (0.97, 1.03),
    "b2b": (0.98, 1.02), "b2b_def": (0.98, 1.02), "rest_k": (0.5, 1.6), "arena_k": (0.5, 1.5), "onag_k": (0.5, 1.5),
}
N = 400
_T = _W = None


def _load():
    today = pd.Timestamp.today().normalize()
    cur = data.season_id(today.date())
    gids = []
    for s in (cur - 10001, cur):
        gids += [g["game_id"] for g in data.schedule(s) if g["state"] in data.DONE]
    T = parse.build_tables(data.load_games(gids))
    W = xg.fit(T["shots"][T["shots"]["season"] == cur // 10000 - 1])
    T["shots"]["xg"] = xg.predict(W, T["shots"])
    return T, W


def _run(args):
    params, d = args
    return backtest.day_results(_T, _W, d, params, N, seed=7)


def evaluate(pool, params, dates):
    rs = pool.map(_run, [(params, d) for d in dates])
    return backtest.score([x for r in rs for x in r[0]], [x for r in rs for x in r[1]])


def main():
    global _T, _W
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    auto = "auto" in sys.argv
    _T, _W = _load()
    days = sorted(_T["games"]["date"].unique())
    cut = days[-1] - pd.Timedelta(days=19)
    cur_start = pd.Timestamp(f"{cut.year if cut.month >= 8 else cut.year - 1}-10-01")
    prev = [d for d in days if d < cur_start and d.month in (12, 1, 2, 3, 4)][::3]
    train = prev + [d for d in days if cur_start + pd.Timedelta(days=21) <= d < cut]
    valid = [d for d in days if d >= cut]
    params = dict(model.P)
    with Pool(4) as pool:
        base = evaluate(pool, params, train)["objective"]
        v0 = evaluate(pool, params, valid)
        log.info("start train %.4f valid %.4f", base, v0["objective"])
        for rnd in range(2):
            improved = False
            for k, steps in GRID.items():
                for m in steps:
                    trial = dict(params, **{k: params[k] * m})
                    o = evaluate(pool, trial, train)["objective"]
                    if o < base - 1e-4:
                        log.info("  %s %.4g -> %.4g: %.4f -> %.4f", k, params[k], trial[k], base, o)
                        params, base, improved = trial, o, True
                        break
            if not improved:
                break
        v1 = evaluate(pool, params, valid)
    log.info("valid before %.4f after %.4f", v0["objective"], v1["objective"])
    keep = {k: v for k, v in v1.items() if k != "by_prop"}
    if auto and v1["objective"] > v0["objective"]:
        log.info("not saving: held-out days did not improve")
        return
    model.PARAMS_FILE.write_text(json.dumps({
        "params": {k: round(v, 5) for k, v in params.items()},
        "train_days": len(train), "valid_from": str(cut.date()), "validate": keep,
        "validate_before": {k: v for k, v in v0.items() if k != "by_prop"},
        "tuned_at": time.strftime("%Y-%m-%d"),
    }, indent=1))
    log.info("saved %s", model.PARAMS_FILE)


if __name__ == "__main__":
    main()
