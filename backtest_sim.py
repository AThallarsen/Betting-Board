"""Walk-forward backtest of the game simulator against ACTUAL results.

For every week W in the range, the simulator is built only from games before W
and then scored against what really happened in week W: final scores, margins,
totals, winners, and every player's stat line. Vegas numbers are printed only
as a benchmark; nothing is fit to them.

    python backtest_sim.py 5 14            # weeks 5..14, 400 sims per game
    python backtest_sim.py 5 14 1000       # more sims (slower, less noise)
    SIM_PARAMS='{"hfa": 0.03}' python backtest_sim.py 5 14   # try a parameter

Prints a summary; `evaluate()` is also used by the tuner.
"""
from __future__ import annotations

import json
import math
import sys
import time

import numpy as np
import pandas as pd

from app.sports.nfl import sim
from app.sports.nfl.players import PROPS
from app.sports.nfl.service import NFLService

PROP_COL = {k: v["col"] for k, v in PROPS.items()}


def _logloss(p, y):
    p = np.clip(p, 0.01, 0.99)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def evaluate(svc: NFLService, weeks, n=400, params=None, verbose=False):
    """Simulate each week from prior data only and compare with actual outcomes."""
    if params is not None:
        sim.set_params(params)
    logs = svc.logs
    games, props = [], []
    for W in weeks:
        ctx = sim.SimContext(svc.raw["pbp"], logs, W)
        if not ctx.ok:
            continue
        out_set = svc._inactive(W)
        hist = logs[logs["week"] < W]
        played = logs[(logs["week"] == W)]
        played = played[(played["offense_snaps"].fillna(0) > 0)
                        | (played[["targets", "carries", "attempts"]].fillna(0).sum(axis=1) > 0)]
        act = played.set_index("player_id")
        hgrp = {pid: g for pid, g in hist.groupby("player_id")}
        for _, g in svc._week_games(W).iterrows():
            if pd.isna(g["home_score"]):
                continue
            wind = g.get("wind") if g.get("roof") not in ("dome", "closed") else None
            H = ctx.team_side(g["home_team"], g["away_team"], svc._starting_qb(g, "home", W), out_set, True, wind, sim.game_extra(g, "home"))
            A = ctx.team_side(g["away_team"], g["home_team"], svc._starting_qb(g, "away", W), out_set, False, wind, sim.game_extra(g, "away"))
            res = sim.simulate_game(ctx, H, A, g["game_id"], n)
            sc = res["score"] * sim.P["pts_k"]
            m = sc[:, 0] - sc[:, 1]
            games.append({
                "week": W, "game_id": g["game_id"],
                "sim_h": sc[:, 0].mean(), "sim_a": sc[:, 1].mean(), "sim_m": m.mean(), "sim_t": sc.sum(1).mean(),
                "sim_hw": (m > 0).mean() + 0.5 * (m == 0).mean(),
                "act_h": g["home_score"], "act_a": g["away_score"],
                "v_m": g.get("spread_line"), "v_t": g.get("total_line"),
            })
            for pid, d in sim.player_samples(res).items():
                if pid not in act.index or pid not in hgrp:
                    continue
                arow = act.loc[pid]
                if isinstance(arow, pd.DataFrame):
                    arow = arow.iloc[0]
                h = hgrp[pid]
                if len(h) < 3:
                    continue
                pos = arow["position"]
                for key, arr in d.items():
                    if pos not in PROPS[key]["pos"]:
                        continue
                    col = PROP_COL[key]
                    vals = h[col].fillna(0).values
                    a = float(arow[col]) if not pd.isna(arow[col]) else 0.0
                    line = 0.5 if key == "anytime_td" else math.floor(vals[-10:].mean()) + 0.5
                    if key != "anytime_td" and vals[-10:].mean() < 1:
                        continue
                    props.append({"week": W, "prop": key, "pos": pos, "pid": pid, "sim_m": float(arr.mean()),
                                  "p": float((arr > line).mean()), "y": float(a > line), "act": a,
                                  "l10": float(vals[-10:].mean())})
    G, R = pd.DataFrame(games), pd.DataFrame(props)
    return summarize(G, R, verbose), G, R


def summarize(G, R, verbose=False):
    out = {}
    if len(G):
        am, at = G["act_h"] - G["act_a"], G["act_h"] + G["act_a"]
        out["games"] = len(G)
        out["margin_mae"] = float((G["sim_m"] - am).abs().mean())
        out["total_mae"] = float((G["sim_t"] - at).abs().mean())
        out["team_pts_mae"] = float(pd.concat([(G["sim_h"] - G["act_h"]).abs(), (G["sim_a"] - G["act_a"]).abs()]).mean())
        out["win_logloss"] = _logloss(G["sim_hw"].values, (am > 0).astype(float).values)
        out["sim_avg_total"] = float(G["sim_t"].mean())
        out["act_avg_total"] = float(at.mean())
        out["margin_slope"] = float(np.polyfit(G["sim_m"], am, 1)[0]) if len(G) > 5 else None
        v = G.dropna(subset=["v_m", "v_t"])
        if len(v):
            vam = v["act_h"] - v["act_a"]
            out["vegas_margin_mae"] = float((v["v_m"] - vam).abs().mean())
            out["vegas_total_mae"] = float((v["v_t"] - (v["act_h"] + v["act_a"])).abs().mean())
    if len(R):
        out["props"] = len(R)
        out["prop_brier"] = float(((R["p"] - R["y"]) ** 2).mean())
        out["prop_logloss"] = _logloss(R["p"].values, R["y"].values)
        # stat error, scaled by each prop's average so props are comparable
        per = {}
        for k, g in R.groupby("prop"):
            sc = max(g["act"].mean(), 0.1)
            per[k] = {"n": len(g), "mae": float((g["sim_m"] - g["act"]).abs().mean()),
                      "l10_mae": float((g["l10"] - g["act"]).abs().mean()),
                      "bias": float((g["sim_m"] - g["act"]).mean()),
                      "brier": float(((g["p"] - g["y"]) ** 2).mean()), "rel": float((g["sim_m"] - g["act"]).abs().mean() / sc)}
        out["prop_rel_mae"] = float(np.mean([v["rel"] for v in per.values()]))
        out["by_prop"] = per
    # one number to minimize: game error (points) + player error, roughly balanced
    if len(G) and len(R):
        out["objective"] = (out["margin_mae"] + out["total_mae"]) / 20 + out["prop_brier"] * 4 + out["prop_rel_mae"]
    if verbose:
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in out.items() if k != "by_prop"}, indent=1))
        for k, v in out.get("by_prop", {}).items():
            print(f"  {k:11s} n={v['n']:5d} mae={v['mae']:.2f} (L10 avg mae {v['l10_mae']:.2f}) bias={v['bias']:+.2f} brier={v['brier']:.4f}")
    return out


def main():
    a, b = int(sys.argv[1]), int(sys.argv[2])
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 400
    svc = NFLService()
    svc.load()
    t0 = time.time()
    evaluate(svc, range(a, b + 1), n, verbose=True)
    print(f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
