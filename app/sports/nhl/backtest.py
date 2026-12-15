"""Walk-forward evaluation of the NHL sim against actual outcomes.

For every game day in the range, the model only sees games before that day,
projects lineups (last game's skaters) and starting goalies the honest way, and
simulates. Scores: team goals / total error, win log loss, puck-line and total
Brier, and prop Brier (shots, goals, assists, points, goalie saves) at
book-style lines.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from . import model

PROPS = ("sog", "goals", "assists", "points", "saves")


def auto_line(key, vals):
    if key in ("goals", "assists", "points"):
        return 0.5
    v = np.asarray(vals[-10:], float)
    return max(math.floor(v.mean()) + 0.5, 0.5) if len(v) else None


def day_results(T, xg_w, date, params, n=1000, seed=0):
    inp = model.Inputs(T, xg_w, date, params)
    g = T["games"][T["games"]["date"] == pd.Timestamp(date)]
    sk = T["skaters"]; gk = T["goalies"]
    games, props = [], []
    for _, r in g.iterrows():
        if r["home"] not in inp.teams or r["away"] not in inp.teams:
            continue
        res = model.simulate(inp, r["home"], r["away"], n=n, seed=seed + int(r["game_id"]) % 100000, date=date)
        h, a = res["home"], res["away"]
        games.append({"game_id": r["game_id"], "date": date, "hg": r["home_goals"], "ag": r["away_goals"],
                      "s_h": h.mean(), "s_a": a.mean(), "p_hw": (h > a).mean(),
                      "p_h15": (h - a >= 2).mean(), "p_a15": (a - h >= -1).mean(),
                      "p_o55": (h + a > 5.5).mean(), "p_o65": (h + a > 6.5).mean()})
        act = sk[sk["game_id"] == r["game_id"]].set_index("player_id")
        for side in ("h", "a"):
            P = res["players"][side]
            team = r["home"] if side == "h" else r["away"]
            for j, pid in enumerate(P["ids"]):
                if pid not in act.index:
                    continue
                hist = inp.sk_all[inp.sk_all["player_id"] == pid].sort_values("date")
                if len(hist) < 5:
                    continue
                a_ = act.loc[pid]
                sim = {"sog": P["sog"][:, j], "goals": P["goals"][:, j], "assists": P["assists"][:, j],
                       "points": P["goals"][:, j] + P["assists"][:, j]}
                for k, arr in sim.items():
                    vals = hist[k].values
                    t = auto_line(k, vals)
                    props.append({"key": k, "p": (arr >= math.ceil(t)).mean(), "y": float(a_[k] >= math.ceil(t)),
                                  "mu": arr.mean(), "act": float(a_[k]), "l10": vals[-10:].mean()})
            # saves for whoever actually started, from the sims where he was in net
            ids_, pick, _ = res["goalie_" + side]
            act_g = gk[(gk["game_id"] == r["game_id"]) & (gk["team"] == team) & gk["starter"]]
            gid = int(act_g["player_id"].iloc[0]) if len(act_g) else None
            hist = inp.gk_log[(inp.gk_log["player_id"] == gid) & inp.gk_log["starter"]].sort_values("date") if gid else []
            m_ = (np.asarray(ids_, dtype=object)[pick] == gid) if gid in ids_ else None
            if len(act_g) and len(hist) >= 5 and m_ is not None and m_.sum() >= 50:
                arr = res["players"]["a" if side == "h" else "h"]["opp_saves"][m_]
                vals = hist["saves"].values
                t = auto_line("saves", vals)
                props.append({"key": "saves", "p": (arr >= math.ceil(t)).mean(), "y": float(act_g["saves"].iloc[0] >= math.ceil(t)),
                              "mu": arr.mean(), "act": float(act_g["saves"].iloc[0]), "l10": vals[-10:].mean()})
    return games, props


def score(games, props):
    G = pd.DataFrame(games); Pr = pd.DataFrame(props)
    out = {"n_games": len(G)}
    if len(G):
        hw = (G["hg"] > G["ag"]).astype(float)
        p = G["p_hw"].clip(0.01, 0.99)
        tot = G["hg"] + G["ag"]
        out.update({
            "goals_mae": float(np.mean(np.abs(np.r_[G["s_h"] - G["hg"], G["s_a"] - G["ag"]]))),
            "total_mae": float(np.mean(np.abs(G["s_h"] + G["s_a"] - tot))),
            "avg_total_sim": float((G["s_h"] + G["s_a"]).mean()), "avg_total": float(tot.mean()),
            "win_ll": float(-np.mean(hw * np.log(p) + (1 - hw) * np.log(1 - p))),
            "win_ll_base": float(-np.mean(hw * np.log(hw.mean()) + (1 - hw) * np.log(1 - hw.mean()))),
            "pl_brier": float(np.mean((G["p_h15"] - (G["hg"] - G["ag"] >= 2)) ** 2)),
            "o55_brier": float(np.mean((G["p_o55"] - (tot > 5.5)) ** 2)),
            "o65_brier": float(np.mean((G["p_o65"] - (tot > 6.5)) ** 2)),
        })
    if len(Pr):
        pc = Pr["p"].clip(0.01, 0.99)
        out["prop_brier"] = float(np.mean((pc - Pr["y"]) ** 2))
        out["prop_n"] = len(Pr)
        out["by_prop"] = {k: {"n": int(len(g)), "brier": round(float(np.mean((g["p"].clip(.01, .99) - g["y"]) ** 2)), 4),
                              "mu": round(float(g["mu"].mean()), 3), "act": round(float(g["act"].mean()), 3),
                              "mae": round(float(np.mean(np.abs(g["mu"] - g["act"]))), 3),
                              "mae_l10": round(float(np.mean(np.abs(g["l10"] - g["act"]))), 3)}
                          for k, g in Pr.groupby("key")}
    out["objective"] = (out.get("win_ll", 1) + out.get("total_mae", 3) / 4 + out.get("o55_brier", .3)
                        + out.get("pl_brier", .3) + 4 * out.get("prop_brier", .3))
    return out


def evaluate(T, xg_w, dates, params, n=1000):
    games, props = [], []
    for d in dates:
        g, p = day_results(T, xg_w, d, params, n)
        games += g; props += p
    return score(games, props), games, props
