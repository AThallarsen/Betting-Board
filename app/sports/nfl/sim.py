"""Play-by-play Monte Carlo game simulator.

Every game is played N_SIMS times, snap by snap, in parallel (numpy arrays
of size N). Each snap:

  situation (down, distance, field position, score, clock)
    -> play call   : run / pass, from a league model of situation + this
                     offense's and defense's tendencies; 4th-down go / FG /
                     punt from a league model + team aggressiveness
    -> who         : target / ball carrier drawn from each player's recent
                     share of his team's targets / designed runs (injured and
                     inactive players removed, their share redistributed)
    -> outcome     : sacks, scrambles, completions, interceptions, yards,
                     fumbles, penalties. Yards are drawn from that player's
                     own season distribution, blended with his position's,
                     and scaled by the opposing defense.
    -> new situation, clock runoff (team pace, hurry-up, kneel-downs),
       scoring, kickoffs, punts, field goals, halftime, overtime.

Every team / player number is shrunk toward the league average according to
how much data backs it, so small samples can't dominate. Only plays BEFORE
the simulated week are used.
"""
from __future__ import annotations

import os
import zlib

import numpy as np
import pandas as pd

N_SIMS = int(os.environ.get("SIM_N", "5000"))
HFA = 0.025                                 # home-field yards/efficiency bump
POS_GROUP = {"QB": "QB", "RB": "RB", "FB": "RB", "WR": "WR", "TE": "TE"}


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def expit(x):
    return 1 / (1 + np.exp(-x))


def shrink(n, m):
    return n / (n + m)


def fit_logistic(X, y, l2=1.0, iters=30):
    w = np.zeros(X.shape[1])
    for _ in range(iters):
        p = expit(X @ w)
        W = p * (1 - p)
        H = X.T @ (X * W[:, None]) + l2 * np.eye(X.shape[1])
        g = X.T @ (y - p) - l2 * w
        step = np.linalg.solve(H, g)
        w += step
        if np.abs(step).max() < 1e-7:
            break
    return w


def pass_feats(down, togo, yl, sd, half_sec, game_sec):
    late_half = np.clip(1 - half_sec / 300, 0, 1)
    late_game = np.clip(1 - game_sec / 600, 0, 1)
    sdc = np.clip(sd, -21, 21) / 7
    one = np.ones_like(yl, dtype=float)
    return np.column_stack([one, down == 2, down >= 3, np.log(np.maximum(togo, 1)), yl / 100,
                            sdc, sdc * late_game, late_half, (sd < 0) * late_half,
                            (sd > 0) * late_game, yl <= 10, togo <= 1, (down >= 3) & (togo <= 2),
                            (down >= 3) * np.log(np.maximum(togo, 1))]).astype(float)


def fourth_feats(togo, yl, sd, game_sec):
    late_game = np.clip(1 - game_sec / 900, 0, 1)
    sdc = np.clip(sd, -21, 21) / 7
    one = np.ones_like(yl, dtype=float)
    return np.column_stack([one, np.log(np.maximum(togo, 1)), yl / 100, (yl / 100) ** 2, sdc,
                            (sd < 0) * late_game, (sd < 0) * late_game * sdc]).astype(float)


# Global calibration knobs, tuned so league-wide simulated plays, yards and
# points match real games (pools are thinned slightly by shrinkage/caps).
GAIN_K = float(os.environ.get("SIM_GAIN_K", 1.04))
CLOCK_K = float(os.environ.get("SIM_CLOCK_K", 0.95))

TOGO_BINS = np.array([1.5, 2.5, 4.5, 7.5, 10.5, 15.5])   # -> bins 0..6


def dd_bin(down, togo):
    """Index into a (4 downs x 7 distance bins) table."""
    return (np.clip(down, 1, 4) - 1) * 7 + np.searchsorted(TOGO_BINS, togo)


# ============================================================================ context
class SimContext:
    """League + team + player parameters from plays before `week`."""

    def __init__(self, pbp: pd.DataFrame, logs: pd.DataFrame, week: int):
        pbp = pbp[pbp["week"] < week]
        self.ok = len(pbp) > 2000
        if not self.ok:
            return
        self.week = week
        P = pbp.copy()
        P["sd"] = P["score_differential"].fillna(0)
        scr = P[P["play_type"].isin(["pass", "run"]) & (P["two_point_attempt"].fillna(0) == 0)
                & P["down"].notna()].copy()
        scr["drop"] = scr["qb_dropback"].fillna(0) == 1
        scr["scramble"] = scr["qb_scramble"].fillna(0) == 1
        scr["is_sack"] = scr["sack"].fillna(0) == 1
        scr["att"] = scr["drop"] & ~scr["scramble"] & ~scr["is_sack"]
        scr["designed"] = (scr["rush"] == 1) & ~scr["drop"]
        self.scr = scr
        self.pos = (logs.sort_values("week").drop_duplicates("player_id", keep="last")
                    .set_index("player_id")["position"].map(POS_GROUP).to_dict())
        self.names = (logs.sort_values("week").drop_duplicates("player_id", keep="last")
                      .set_index("player_id")["player_display_name"].to_dict())
        lg = logs[logs["week"] < week]
        act = lg[(lg["offense_snaps"].fillna(0) > 0) | (lg[["targets", "carries", "attempts"]].fillna(0).sum(axis=1) > 0)] \
            if "offense_snaps" in lg else lg
        self.played = act.groupby("player_id")["week"].apply(set).to_dict()   # weeks each player suited up
        self._league(P, scr)
        self._teams(scr)
        self._players(scr)

    # ------------------------------------------------------------------ league
    def _league(self, P, scr):
        L = {}
        d13 = scr[scr["down"] < 4]
        X = pass_feats(d13["down"].values, d13["ydstogo"].values, d13["yardline_100"].values,
                       d13["sd"].values, d13["half_seconds_remaining"].values,
                       d13["game_seconds_remaining"].values)
        y = d13["drop"].values.astype(float)
        L["pass_w"] = fit_logistic(X, y)
        d13 = d13.assign(p_hat=expit(X @ L["pass_w"]))
        self._d13 = d13

        f4 = P[(P["down"] == 4) & P["play_type"].isin(["pass", "run", "punt", "field_goal"])]
        X4 = fourth_feats(f4["ydstogo"].values, f4["yardline_100"].values, f4["sd"].values,
                          f4["game_seconds_remaining"].values)
        y4 = f4["play_type"].isin(["pass", "run"]).values.astype(float)
        L["go_w"] = fit_logistic(X4, y4)
        self._f4 = f4.assign(p_hat=expit(X4 @ L["go_w"]), go=y4)

        fg = P[P["play_type"] == "field_goal"].dropna(subset=["kick_distance"])
        Xf = np.column_stack([np.ones(len(fg)), fg["kick_distance"].values])
        L["fg_w"] = fit_logistic(Xf, (fg["field_goal_result"] == "made").values.astype(float), l2=0.1)
        xp = P[P["play_type"] == "extra_point"]
        L["xp"] = float((xp["extra_point_result"] == "good").mean()) if len(xp) else 0.94
        pu = P[P["play_type"] == "punt"]["kick_distance"].dropna()
        L["punt_mu"], L["punt_sd"] = (float(pu.mean()), float(pu.std())) if len(pu) else (47.0, 8.0)

        # kickoff: field position of the first snap after a kickoff
        nxt = P[["game_id", "play_type", "yardline_100"]].copy()
        nxt["next_type"] = nxt.groupby("game_id")["play_type"].shift(-1)
        nxt["next_yl"] = nxt.groupby("game_id")["yardline_100"].shift(-1)
        ko = nxt[(nxt["play_type"] == "kickoff") & nxt["next_type"].isin(["pass", "run"])]["next_yl"]
        L["ko_yl"] = float(ko.median()) if len(ko) else 70.0

        drop = scr[scr["drop"]]
        L["sack"] = float(drop["is_sack"].mean())
        L["scramble"] = float(drop[~drop["is_sack"]]["scramble"].mean())
        att = scr[scr["att"]]
        L["no_target"] = float(att["receiver_player_id"].isna().mean())
        L["int"] = float(att["interception"].fillna(0).mean())
        sc_ = P[P["play_type"].isin(["pass", "run"])]
        n_to = (sc_["interception"].fillna(0) + sc_["fumble_lost"].fillna(0)).clip(0, 1).sum()
        n_dtd = ((sc_["touchdown"] == 1) & (sc_["td_team"] != sc_["posteam"])).sum()
        L["def_td"] = float(n_dtd / n_to) if n_to else 0.045   # turnovers returned for a TD
        comp = att[att["complete_pass"] == 1]
        L["comp_yds"] = float(comp["receiving_yards"].fillna(comp["yards_gained"]).mean())
        L["fum_catch"] = float(comp["fumble_lost"].fillna(0).mean())
        des = scr[scr["designed"]]
        L["run_yds"] = float(des["yards_gained"].mean())
        L["fum_run"] = float(des["fumble_lost"].fillna(0).mean())
        L["sack_yds"] = drop[drop["is_sack"]]["yards_gained"].clip(-25, 0).values
        L["scr_yds"] = drop[drop["scramble"]]["yards_gained"].values
        L["cpoe_scale"] = 0.2275  # dp/dlogit at ~65% completion

        np_ = P[(P["play_type"] == "no_play") & (P["penalty"] == 1)]
        snaps = len(scr) + len(np_)
        off = np_[np_["penalty_team"] == np_["posteam"]]
        de = np_[np_["penalty_team"] == np_["defteam"]]
        L["pen_off"], L["pen_def"] = len(off) / snaps, len(de) / snaps
        L["pen_off_yds"] = off["penalty_yards"].clip(5, 15).values if len(off) else np.array([5.0])
        L["pen_def_yds"] = de["penalty_yards"].clip(5, 40).values if len(de) else np.array([5.0])

        # clock: seconds between consecutive snaps on the same drive
        c = scr[["game_id", "posteam", "fixed_drive", "game_seconds_remaining", "half_seconds_remaining",
                 "sd", "att", "complete_pass", "interception"]].copy()
        g = c.groupby(["game_id", "posteam", "fixed_drive"])["game_seconds_remaining"]
        c["dt"] = (c["game_seconds_remaining"] - g.shift(-1)).clip(0, 60)
        c = c.dropna(subset=["dt"])
        inc = c["att"] & (c["complete_pass"] != 1) & (c["interception"] != 1)
        hurry = (c["half_seconds_remaining"] < 120) & (c["sd"] < 0)
        L["t_inc"] = float(c[inc]["dt"].mean())
        L["t_hurry"] = float(c[~inc & hurry]["dt"].mean())
        neutral = ~inc & ~hurry & (c["half_seconds_remaining"] > 300)
        L["t_other"] = float(c[neutral]["dt"].mean())
        self._clock = c[neutral]

        # Situational yardage. Player pools are situation-blind, but real gains
        # depend on down & distance (offenses play to the sticks, defenses give
        # up underneath on 3rd-and-long). Map each draw's league percentile onto
        # that situation's real distribution (quantile mapping), so a player
        # keeps his relative skill while the yardage fits the situation.
        att2 = scr[scr["att"]]
        comp2 = att2[att2["complete_pass"] == 1]
        des2 = scr[scr["designed"]]
        G = np.linspace(0, 1, 101)
        lg_comp = logit(att2["complete_pass"].mean())
        c_shift = np.zeros(28)
        ab = dd_bin(att2["down"].values.astype(int), att2["ydstogo"].values)
        for b in range(28):
            m = ab == b
            if m.sum() >= 15:
                c_shift[b] = (logit(att2["complete_pass"].values[m].mean()) - lg_comp) * shrink(m.sum(), 60)

        def qmap(yards, downs, togos):
            yards = np.asarray(yards, float)
            jit = yards + np.random.default_rng(7).uniform(-.5, .5, len(yards))
            allq = np.quantile(jit, G)
            bins = dd_bin(downs.astype(int), togos)
            tab = np.tile(allq, (28, 1)); wt = np.zeros(28)
            for bb in range(28):
                m = bins == bb
                if m.sum() >= 20:
                    tab[bb] = np.quantile(jit[m], G); wt[bb] = shrink(m.sum(), 50)
            return {"all": allq, "tab": tab, "w": wt}

        L["qm_pass"] = qmap(comp2["receiving_yards"].fillna(comp2["yards_gained"]).values,
                            comp2["down"].values, comp2["ydstogo"].values)
        L["qm_run"] = qmap(des2["yards_gained"].values, des2["down"].values, des2["ydstogo"].values)
        L["comp_dd"] = c_shift
        self.L = L

    # ------------------------------------------------------------------ teams
    def _teams(self, scr):
        L = self.L
        T = {}
        d13 = self._d13
        f4 = self._f4
        drop = scr[scr["drop"]]
        att = scr[scr["att"]]
        comp = att[att["complete_pass"] == 1]
        des = scr[scr["designed"]]
        lg_pace = L["t_other"]
        teams = sorted(set(scr["posteam"].dropna()) | set(scr["defteam"].dropna()))
        for tm in teams:
            o = d13[d13["posteam"] == tm]
            de = d13[d13["defteam"] == tm]
            res_o = (o["drop"] - o["p_hat"]).mean() if len(o) else 0
            res_d = (de["drop"] - de["p_hat"]).mean() if len(de) else 0
            go = f4[f4["posteam"] == tm]
            res_go = (go["go"] - go["p_hat"]).mean() if len(go) else 0
            dd = drop[drop["defteam"] == tm]
            da = att[att["defteam"] == tm]
            dc = comp[comp["defteam"] == tm]
            dr = des[des["defteam"] == tm]
            pace = self._clock[self._clock["posteam"] == tm]["dt"]
            T[tm] = {
                "pass_shift": float(res_o / 0.22 * shrink(len(o), 250)),
                "def_pass_shift": float(res_d / 0.22 * shrink(len(de), 400)),
                "go_shift": float(res_go / 0.2 * shrink(len(go), 40)),
                "def_sack": float((logit(dd["is_sack"].mean()) - logit(L["sack"])) * shrink(len(dd), 300))
                if len(dd) else 0.0,
                "def_int": float((logit(max(da["interception"].fillna(0).mean(), 1e-3)) - logit(L["int"]))
                                 * shrink(len(da), 500)) if len(da) else 0.0,
                "def_cpoe": float(da["cpoe"].mean() / 100 / L["cpoe_scale"] * shrink(len(da), 300))
                if len(da) and da["cpoe"].notna().any() else 0.0,
                "def_comp_scale": float(1 + (dc["receiving_yards"].fillna(dc["yards_gained"]).mean()
                                             / L["comp_yds"] - 1) * shrink(len(dc), 250)) if len(dc) else 1.0,
                "def_run_scale": float(1 + (dr["yards_gained"].mean() / L["run_yds"] - 1) * shrink(len(dr), 250))
                if len(dr) else 1.0,
                "pace": float(1 + (pace.mean() / lg_pace - 1) * shrink(len(pace), 300)) if len(pace) else 1.0,
            }
            for k in ("def_comp_scale", "def_run_scale", "pace"):
                T[tm][k] = float(np.clip(T[tm][k], 0.75, 1.3))
        self.T = T

    # ------------------------------------------------------------------ players
    def _players(self, scr):
        L = self.L
        att = scr[scr["att"]]
        tg = att.dropna(subset=["receiver_player_id"])
        comp = tg[tg["complete_pass"] == 1]
        des = scr[scr["designed"]].dropna(subset=["rusher_player_id"])
        # scrambles carry the QB as rusher, not passer
        drop = scr[scr["drop"]].assign(qb_id=lambda d: d["passer_player_id"].fillna(d["rusher_player_id"]))
        drop = drop.dropna(subset=["qb_id"])
        self.tg, self.des = tg, des

        # per-player pools
        self.comp_pool = {pid: g["receiving_yards"].fillna(g["yards_gained"]).values
                          for pid, g in comp.groupby("receiver_player_id")}
        self.run_pool = {pid: g["yards_gained"].values for pid, g in des.groupby("rusher_player_id")}
        self.scr_pool = {pid: g["yards_gained"].values
                         for pid, g in drop[drop["scramble"]].groupby("qb_id")}
        # position pools
        tg_pos = tg["receiver_player_id"].map(self.pos).fillna("WR")
        comp_pos = comp["receiver_player_id"].map(self.pos).fillna("WR")
        des_pos = des["rusher_player_id"].map(self.pos).fillna("RB")
        cy = comp["receiving_yards"].fillna(comp["yards_gained"])
        self.pos_comp_pool = {p: cy[comp_pos == p].values for p in ["WR", "TE", "RB", "QB"]}
        self.pos_run_pool = {p: des["yards_gained"][des_pos == p].values for p in ["WR", "TE", "RB", "QB"]}
        for p in list(self.pos_comp_pool):
            if len(self.pos_comp_pool[p]) < 20:
                self.pos_comp_pool[p] = cy.values
            if len(self.pos_run_pool[p]) < 20:
                self.pos_run_pool[p] = des["yards_gained"].values
        self.pos_catch = {p: float(tg["complete_pass"][tg_pos == p].mean()) if (tg_pos == p).sum() > 20
                          else float(tg["complete_pass"].mean()) for p in ["WR", "TE", "RB", "QB"]}
        self.rec_n = tg.groupby("receiver_player_id").size()
        self.rec_c = tg.groupby("receiver_player_id")["complete_pass"].sum()

        # quarterbacks
        q = {}
        for pid, g in drop.groupby("qb_id"):
            a = g[g["att"]]
            n = len(g)
            na = len(a)
            q[pid] = {
                "n": n,
                "sack": float((logit(max(g["is_sack"].mean(), 1e-3)) - logit(L["sack"])) * shrink(n, 200)),
                "scramble": float(L["scramble"] + (g[~g["is_sack"]]["scramble"].mean() - L["scramble"])
                                  * shrink(n, 150)),
                "int": float((logit(max(a["interception"].fillna(0).mean(), 1e-3)) - logit(L["int"]))
                             * shrink(na, 400)) if na else 0.0,
                "cpoe": float(a["cpoe"].mean() / 100 / L["cpoe_scale"] * shrink(na, 200))
                if na and a["cpoe"].notna().any() else 0.0,
                "games": set(g["game_id"]),
            }
        self.Q = q

    # ------------------------------------------------------------------ team setup for a game
    def usage(self, team: str, inactive: set, qb: str | None):
        """Target and designed-run shares for active players (recency weighted)."""
        weeks = sorted(set(self.scr[self.scr["posteam"] == team]["week"]))
        if not weeks:
            return {}, {}
        age = {w: len(weeks) - 1 - i for i, w in enumerate(weeks)}
        wt = {w: 0.5 ** (a / 4) for w, a in age.items()}

        recent = set(weeks[-4:])

        def shares(df, col):
            # A player's share is averaged over the games he actually played
            # (so a backup's spot starts don't stick, and an injured starter's
            # zeros don't count against him); then renormalized over actives.
            d = df[df["posteam"] == team]
            per = d.groupby(["week", col]).size().unstack(fill_value=0)
            per = per.div(per.sum(axis=1), axis=0)
            out = {}
            for pid in per.columns:
                pw = self.played.get(pid, set()) & set(per.index)
                pw |= set(per.index[per[pid] > 0])
                if not (pw & recent):
                    continue                       # hasn't played for this team lately
                ws = sorted(pw)
                w = np.array([wt[x] for x in ws])
                # shrink toward zero when he has only a game or two of data
                out[pid] = float((per.loc[ws, pid].values * w).sum() / (w.sum() + 0.5))
            s = pd.Series(out, dtype=float)
            return s[s > 0]

        tgt = shares(self.tg, "receiver_player_id")
        run = shares(self.des, "rusher_player_id")
        tgt = tgt[[p for p in tgt.index if p not in inactive and self.pos.get(p) != "QB"]]
        run = run[[p for p in run.index if p not in inactive and (self.pos.get(p) != "QB" or p == qb)]]
        if qb and qb not in run.index:
            # QB designed-run share from his own starts, else a league-typical share
            g = self.des[(self.des["rusher_player_id"] == qb)]
            q_games = self.Q.get(qb, {}).get("games", set())
            if q_games:
                n_team = self.des[self.des["game_id"].isin(q_games) & (self.des["posteam"].isin([team]) |
                                  True)].groupby("game_id").size()
                share = len(g) / max(n_team.sum(), 1)
            else:
                share = 0.05
            run = pd.concat([run, pd.Series({qb: max(share, 0.02)})])
        tgt = tgt / tgt.sum() if tgt.sum() > 0 else tgt
        run = run / run.sum() if run.sum() > 0 else run
        return tgt.to_dict(), run.to_dict()

    def _qb_goal_line(self, team, qb):
        """Share of designed runs inside the 3 that the QB keeps (sneaks), shrunk to league."""
        gl = self.des[self.des["yardline_100"] <= 3]
        lg = float((gl["rusher_player_id"].map(self.pos) == "QB").mean()) if len(gl) else 0.1
        if not qb:
            return lg
        q_games = self.Q.get(qb, {}).get("games", set())
        mine = gl[gl["game_id"].isin(q_games) & (gl["posteam"] == team)]
        if not len(mine):
            mine = gl[gl["game_id"].isin(q_games)]
        k = (mine["rusher_player_id"] == qb).sum()
        return float((k + lg * 8) / (len(mine) + 8))

    def team_side(self, team: str, opp: str, qb: str | None, inactive: set, home: bool, wind=None):
        """Everything the simulator needs for one offense facing one defense."""
        L, T = self.L, self.T
        tgt, run = self.usage(team, inactive, qb)
        rec_ids = list(tgt.keys())
        rush_ids = list(run.keys())
        if qb and qb not in rush_ids:
            rush_ids.append(qb)
            run[qb] = 0.0
        qb_ix = rush_ids.index(qb) if qb in rush_ids else None

        # receivers: catch logit, completion-yard pools (player + position mix)
        start, length, lam, pstart, plen, catch = [], [], [], [], [], []
        off = 0
        pos_off = {}
        for p in ["WR", "TE", "RB", "QB"]:
            pos_off[p] = None
        chunks = []

        def add(arr):
            nonlocal off
            chunks.append(np.asarray(arr, dtype=float))
            s = off
            off += len(arr)
            return s

        for p in ["WR", "TE", "RB", "QB"]:
            pos_off[p] = (add(self.pos_comp_pool[p]), len(self.pos_comp_pool[p]))
        for pid in rec_ids:
            pp = self.pos.get(pid, "WR")
            own = self.comp_pool.get(pid, np.array([]))
            st = add(own) if len(own) else 0
            start.append(st)
            length.append(len(own))
            lam.append(1.0 if len(own) == 0 else 15 / (len(own) + 15))
            pstart.append(pos_off[pp][0])
            plen.append(pos_off[pp][1])
            n, c = self.rec_n.get(pid, 0), self.rec_c.get(pid, 0)
            catch.append(logit((c + 20 * self.pos_catch[pp]) / (n + 20)))
        rec_pool = np.concatenate(chunks) if chunks else np.zeros(1)

        # rushers
        chunks2 = []
        off2 = 0

        def add2(arr):
            nonlocal off2
            chunks2.append(np.asarray(arr, dtype=float))
            s = off2
            off2 += len(arr)
            return s

        rpos = {p: (add2(self.pos_run_pool[p]), len(self.pos_run_pool[p])) for p in ["WR", "TE", "RB", "QB"]}
        rstart, rlen, rlam, rpstart, rplen = [], [], [], [], []
        for pid in rush_ids:
            pp = self.pos.get(pid, "RB")
            own = self.run_pool.get(pid, np.array([]))
            rstart.append(add2(own) if len(own) else 0)
            rlen.append(len(own))
            rlam.append(1.0 if len(own) == 0 else 25 / (len(own) + 25))
            rpstart.append(rpos[pp][0])
            rplen.append(rpos[pp][1])
        rush_pool = np.concatenate(chunks2)

        q = self.Q.get(qb, None) if qb else None
        backup = q is None or q["n"] < 60
        qp = q or {"sack": 0.0, "scramble": L["scramble"], "int": 0.0, "cpoe": 0.0, "n": 0}
        scr_own = self.scr_pool.get(qb, np.array([])) if qb else np.array([])
        scr_pool = np.concatenate([scr_own, L["scr_yds"]]) if len(scr_own) else L["scr_yds"]
        o, d = T.get(team, {}), T.get(opp, {})
        h = HFA if home else -HFA
        wind_pen = 0.0 if (wind is None or pd.isna(wind) or wind < 15) else min((wind - 12) / 30, 0.4)
        return {
            "team": team,
            "rec_ids": rec_ids, "rec_w": np.array([tgt[p] for p in rec_ids]) if rec_ids else np.array([1.0]),
            "rec_catch": np.array(catch) if catch else np.array([0.5]),
            "rec_pool": rec_pool, "rec_start": np.array(start, int), "rec_len": np.array(length, int),
            "rec_lam": np.array(lam), "rec_pstart": np.array(pstart, int), "rec_plen": np.array(plen, int),
            "rush_ids": rush_ids, "rush_w": np.array([run[p] for p in rush_ids]),
            "rush_pool": rush_pool, "rush_start": np.array(rstart, int), "rush_len": np.array(rlen, int),
            "rush_lam": np.array(rlam), "rush_pstart": np.array(rpstart, int), "rush_plen": np.array(rplen, int),
            "qb": qb, "qb_ix": qb_ix,
            "pass_shift": o.get("pass_shift", 0) + d.get("def_pass_shift", 0) * 0.5,
            "go_shift": o.get("go_shift", 0),
            "sack_logit": logit(L["sack"]) + qp["sack"] + d.get("def_sack", 0) + (0.15 if backup else 0),
            "scramble": qp["scramble"],
            "int_logit": logit(L["int"]) + qp["int"] + d.get("def_int", 0) + (0.2 if backup else 0),
            "cpoe": qp["cpoe"] + d.get("def_cpoe", 0) + h - (0.13 if backup else 0) - wind_pen,
            "comp_scale": d.get("def_comp_scale", 1.0) * (1 + h) * GAIN_K,
            "run_scale": d.get("def_run_scale", 1.0) * (1 + h) * GAIN_K,
            "scr_pool": scr_pool,
            "qb_gl": self._qb_goal_line(team, qb),
            "pace": o.get("pace", 1.0),
            "fg_pen": wind_pen * 2,
        }


# ============================================================================ simulation
def _situate(qm, y, down, togo, rng):
    """Quantile-map situation-blind yardage onto the down & distance distribution."""
    G = np.linspace(0, 1, 101)
    u = np.interp(y + rng.uniform(-.5, .5, len(y)), qm["all"], G)
    b = dd_bin(down, togo)
    tab = qm["tab"][b]                                   # (k, 101)
    pos = u * 100
    lo = np.floor(pos).astype(int).clip(0, 99)
    fr = pos - lo
    mapped = tab[np.arange(len(y)), lo] * (1 - fr) + tab[np.arange(len(y)), lo + 1] * fr
    w = qm["w"][b]
    return np.round(w * mapped + (1 - w) * y)


def _draw(pool, start, length, pstart, plen, lam, r, rng):
    k = len(r)
    use_pos = (rng.random(k) < lam[r]) | (length[r] == 0)
    st = np.where(use_pos, pstart[r], start[r])
    ln = np.maximum(np.where(use_pos, plen[r], length[r]), 1)
    return pool[st + (rng.random(k) * ln).astype(int)]


def _yard_str(team, opp, yl):
    yl = int(round(yl))
    if yl == 50:
        return "50"
    return f"{opp} {yl}" if yl < 50 else f"{team} {100 - yl}"


def simulate_game(ctx: SimContext, home: dict, away: dict, game_id: str, n: int = N_SIMS) -> dict:
    """Simulate one game n times. Returns team scores and per-player stat arrays."""
    L = ctx.L
    rng = np.random.default_rng(zlib.crc32(game_id.encode()))
    sides = [home, away]  # index 0 = home, 1 = away
    names = [home["team"], away["team"]]

    score = np.zeros((n, 2))
    off = rng.integers(0, 2, n)            # opening receiver
    second_half_recv = 1 - off
    yl = np.full(n, L["ko_yl"])
    down = np.ones(n, int)
    togo = np.full(n, 10.0)
    clock = np.full(n, 1800.0)
    half = np.ones(n, int)                 # 1, 2, 3 = OT
    active = np.ones(n, bool)
    ot_poss = np.zeros((n, 2), int)

    st = []
    for s in sides:
        nr, nu = max(len(s["rec_ids"]), 1), max(len(s["rush_ids"]), 1)
        st.append({"tgt": np.zeros((n, nr)), "rec": np.zeros((n, nr)), "rec_yds": np.zeros((n, nr)),
                   "rec_td": np.zeros((n, nr)), "car": np.zeros((n, nu)), "rush_yds": np.zeros((n, nu)),
                   "rush_td": np.zeros((n, nu)), "pass_yds": np.zeros(n), "pass_td": np.zeros(n),
                   "att": np.zeros(n), "comp": np.zeros(n), "ints": np.zeros(n)})
    log = []
    ev = {k: np.zeros(2) for k in ["td", "fg", "fg_miss", "punt", "int", "fum", "tod", "plays", "first",
                                    "d3", "d3c", "yds"]}

    def log0(S, msg):
        hit = np.where(S == 0)[0]
        if len(hit):
            i = 0
            q = (1 if clock[i] > 900 else 2) if half[i] == 1 else ((3 if clock[i] > 900 else 4) if half[i] == 2 else 5)
            c = clock[i] % 900 if half[i] < 3 else clock[i]
            if half[i] < 3 and clock[i] > 0 and c == 0:
                c = 900
            t = names[off[i]]
            log.append({"q": q, "clock": f"{int(c // 60)}:{int(c % 60):02d}",
                        "team": t, "dd": f"{down[i]}&{int(round(togo[i]))}" if down[i] <= 4 else "",
                        "spot": _yard_str(t, names[1 - off[i]], yl[i]),
                        "play": msg, "score": f"{names[1]} {int(score[0, 1])} - {names[0]} {int(score[0, 0])}"})

    def new_poss(S, new_yl):
        off[S] = 1 - off[S]
        yl[S] = np.clip(np.round(new_yl), 1, 99)
        down[S] = 1
        togo[S] = np.minimum(10, yl[S])
        ot = S[half[S] == 3]
        if len(ot):
            ot_poss[ot, off[ot]] += 1

    def scored(S, team_ix, pts):
        score[S, team_ix] += pts

    def kickoff_after_score(S):
        # team that scored kicks; the other team receives
        new_poss(S, np.full(len(S), L["ko_yl"]))

    for _ in range(600):
        if not active.any():
            break
        snap = [np.where(active & (off == 0))[0], np.where(active & (off == 1))[0]]
        for t in (0, 1):
            S = snap[t]
            if len(S) == 0:
                continue
            sd = sides[t]
            o_st = st[t]
            k = len(S)
            diff = score[S, t] - score[S, 1 - t]
            game_sec = np.where(half[S] == 1, clock[S] + 1800, clock[S])
            dt = np.zeros(k)
            done = np.zeros(k, bool)          # play fully handled (possession may have changed)
            u = rng.random(k)

            # ---- kneel-downs to end the game
            kneel = (half[S] == 2) & (diff > 0) & (clock[S] <= 40 * (5 - down[S])) & (down[S] <= 4)
            if kneel.any():
                ki = S[kneel]
                yl[ki] += 1
                down[ki] += 1
                togo[ki] += 1
                dt[kneel] = 40
                done |= kneel
                log0(ki, "QB kneel")
                tod = ki[down[ki] > 4]
                if len(tod):
                    new_poss(tod, 100 - yl[tod])

            # ---- 4th down
            fourth = (down[S] == 4) & ~done
            if fourth.any():
                f = np.where(fourth)[0]
                Si = S[f]
                X4 = fourth_feats(togo[Si], yl[Si], diff[f], game_sec[f])
                p_go = expit(X4 @ L["go_w"] + sd["go_shift"])
                dist = yl[Si] + 18
                desperate = (game_sec[f] < 240) & (diff[f] < 0) & ((diff[f] < -3) | (dist > 55))
                go = (u[f] < p_go) | desperate
                fg_range = dist <= 62
                kick_fg = ~go & fg_range & ((dist <= 58) | (rng.random(len(f)) < 0.15))
                end_half_fg = (clock[Si] < 20) & fg_range & (diff[f] > -4)
                kick_fg |= end_half_fg & ~go
                go &= ~end_half_fg
                punt = ~go & ~kick_fg
                # field goals
                if kick_fg.any():
                    fi = f[kick_fg]
                    Sf = S[fi]
                    d_ = yl[Sf] + 18
                    p_make = expit(L["fg_w"][0] + L["fg_w"][1] * d_ - sd["fg_pen"])
                    made = rng.random(len(Sf)) < p_make
                    ev["fg"][t] += made.sum(); ev["fg_miss"][t] += (~made).sum()
                    if made.any():
                        scored(Sf[made], t, 3)
                        log0(Sf[made], "Field goal is GOOD")
                        kickoff_after_score(Sf[made])
                    miss = ~made
                    if miss.any():
                        log0(Sf[miss], "FG missed")
                        new_poss(Sf[miss], np.minimum(100 - (yl[Sf[miss]] + 7), 80))
                    dt[fi] = 6
                    done[fi] = True
                if punt.any():
                    pi = f[punt]
                    Sp = S[pi]
                    gross = rng.normal(L["punt_mu"], L["punt_sd"], len(Sp))
                    ev["punt"][t] += len(Sp)
                    land = yl[Sp] - gross
                    new = np.where(land <= 0, 80, 100 - land - 7)
                    log0(Sp, "Punt")
                    new_poss(Sp, np.clip(new, 5, 95))
                    dt[pi] = 8
                    done[pi] = True
                # go-for-it falls through to a normal play

            live = np.where(~done)[0]
            if len(live):
                Sl = S[live]
                kl = len(live)
                # ---- penalties (pre-snap / accepted, replayed down)
                pu = rng.random(kl)
                pen_o = pu < L["pen_off"]
                pen_d = (pu >= L["pen_off"]) & (pu < L["pen_off"] + L["pen_def"])
                if pen_o.any():
                    Sx = Sl[pen_o]
                    y = rng.choice(L["pen_off_yds"], len(Sx))
                    yl[Sx] = np.minimum(yl[Sx] + y, 99)
                    togo[Sx] += y
                    dt[live[pen_o]] = 5
                    log0(Sx, "Offensive penalty")
                if pen_d.any():
                    Sx = Sl[pen_d]
                    y = np.minimum(rng.choice(L["pen_def_yds"], len(Sx)), np.ceil(yl[Sx] / 2))
                    yl[Sx] = np.maximum(np.round(yl[Sx] - y), 1)
                    first = (y >= togo[Sx]) | (y >= 15)
                    togo[Sx] = np.where(first, np.minimum(10, yl[Sx]), togo[Sx] - y)
                    down[Sx] = np.where(first, 1, down[Sx])
                    dt[live[pen_d]] = 5
                    log0(Sx, "Defensive penalty")
                play = ~(pen_o | pen_d)
                pidx = live[play]
                if len(pidx):
                    Sp = S[pidx]
                    kp = len(pidx)
                    X = pass_feats(down[Sp], togo[Sp], yl[Sp], diff[pidx], clock[Sp],
                                   game_sec[pidx])
                    p_pass = expit(X @ L["pass_w"] + sd["pass_shift"])
                    is_pass = rng.random(kp) < p_pass
                    gain = np.zeros(kp)
                    turnover = np.zeros(kp, bool)
                    td = np.zeros(kp, bool)
                    clock_stop = np.zeros(kp, bool)
                    touch_kind = np.zeros(kp, int)   # 1 = receiver caught it, 2 = ball carrier
                    touch_ix = np.zeros(kp, int)
                    hurry = (diff[pidx] < 0) & (clock[Sp] < 120)

                    # ---------------- pass plays
                    if is_pass.any():
                        pi = np.where(is_pass)[0]
                        Spp = Sp[pi]
                        r_ = rng.random(len(pi))
                        p_sack = expit(sd["sack_logit"])
                        sack = r_ < p_sack
                        scram = ~sack & (r_ < p_sack + (1 - p_sack) * sd["scramble"])
                        attempt = ~sack & ~scram
                        if sack.any():
                            gain[pi[sack]] = rng.choice(L["sack_yds"], sack.sum())
                            log0(Spp[sack], "Sacked")
                        if scram.any():
                            yv = rng.choice(sd["scr_pool"], scram.sum())
                            yv = np.round(np.minimum(np.where(yv > 0, yv * sd["run_scale"], yv), yl[Spp[scram]]))
                            gain[pi[scram]] = yv
                            qi = sd["qb_ix"]
                            if qi is not None:
                                touch_kind[pi[scram]] = 2
                                touch_ix[pi[scram]] = qi
                                o_st["car"][Spp[scram], qi] += 1
                                o_st["rush_yds"][Spp[scram], qi] += np.round(np.minimum(yv, yl[Spp[scram]]))
                            log0(Spp[scram], "QB scramble")
                        if attempt.any():
                            ai = pi[attempt]
                            Sa = Sp[ai]
                            ka = len(ai)
                            o_st["att"][Sa] += 1
                            no_t = rng.random(ka) < L["no_target"]
                            p_int = expit(sd["int_logit"])
                            intc = ~no_t & (rng.random(ka) < p_int)
                            targeted = ~no_t & ~intc
                            if len(sd["rec_ids"]) == 0:
                                targeted[:] = False
                            r_ix = np.zeros(ka, int)
                            if targeted.any():
                                r_ix[targeted] = rng.choice(len(sd["rec_ids"]), targeted.sum(), p=sd["rec_w"])
                                ti = np.where(targeted)[0]
                                o_st["tgt"][Sa[ti], r_ix[ti]] += 1
                                bins_t = dd_bin(down[Sa[ti]], togo[Sa[ti]])
                                p_c = expit(sd["rec_catch"][r_ix[ti]] + sd["cpoe"] + L["comp_dd"][bins_t])
                                caught = rng.random(len(ti)) < p_c
                                ci = ti[caught]
                                if len(ci):
                                    yv = _draw(sd["rec_pool"], sd["rec_start"], sd["rec_len"], sd["rec_pstart"],
                                               sd["rec_plen"], sd["rec_lam"], r_ix[ci], rng)
                                    yv = _situate(L["qm_pass"], yv, down[Sa[ci]], togo[Sa[ci]], rng)
                                    yv = np.where(yv > 0, yv * sd["comp_scale"], yv)
                                    yv = np.round(np.minimum(yv, yl[Sa[ci]]))
                                    gain[ai[ci]] = yv
                                    touch_kind[ai[ci]] = 1
                                    touch_ix[ai[ci]] = r_ix[ci]
                                    o_st["rec"][Sa[ci], r_ix[ci]] += 1
                                    o_st["rec_yds"][Sa[ci], r_ix[ci]] += yv
                                    o_st["pass_yds"][Sa[ci]] += yv
                                    o_st["comp"][Sa[ci]] += 1
                                    fum = rng.random(len(ci)) < L["fum_catch"]
                                    turnover[ai[ci][fum]] = True
                                    if (Sa[ci] == 0).any():
                                        j = np.where(Sa[ci] == 0)[0][0]
                                        log0(np.array([0]), f"Pass to {ctx.names.get(sd['rec_ids'][r_ix[ci][j]], '?')} for {int(yv[j])}")
                                inc = ti[~caught]
                                clock_stop[ai[inc]] = True
                                if (Sa[inc] == 0).any():
                                    j = np.where(Sa[inc] == 0)[0][0]
                                    log0(np.array([0]), f"Incomplete to {ctx.names.get(sd['rec_ids'][r_ix[inc][j]], '?')}")
                            clock_stop[ai[no_t]] = True
                            log0(Sa[no_t], "Incomplete (thrown away)")
                            if intc.any():
                                ii = ai[intc]
                                turnover[ii] = True
                                o_st["ints"][Sp[ii]] += 1
                                gain[ii] = 10  # approx. spot of the pick
                                log0(Sp[ii], "INTERCEPTED")

                    # ---------------- run plays
                    run = ~is_pass
                    if run.any() and len(sd["rush_ids"]):
                        ri = np.where(run)[0]
                        Sr = Sp[ri]
                        w = sd["rush_w"]
                        r_ix = rng.choice(len(sd["rush_ids"]), len(ri), p=w / w.sum())
                        if sd["qb_ix"] is not None and sd["qb_gl"] > 0:   # QB sneaks near the goal line
                            gl = (yl[Sr] <= 3) & (rng.random(len(ri)) < sd["qb_gl"])
                            r_ix[gl] = sd["qb_ix"]
                        yv = _draw(sd["rush_pool"], sd["rush_start"], sd["rush_len"], sd["rush_pstart"],
                                   sd["rush_plen"], sd["rush_lam"], r_ix, rng)
                        yv = _situate(L["qm_run"], yv, down[Sr], togo[Sr], rng)
                        yv = np.where(yv > 0, yv * sd["run_scale"], yv)
                        yv = np.round(np.minimum(yv, yl[Sr]))
                        gain[ri] = yv
                        touch_kind[ri] = 2
                        touch_ix[ri] = r_ix
                        o_st["car"][Sr, r_ix] += 1
                        o_st["rush_yds"][Sr, r_ix] += yv
                        fum = rng.random(len(ri)) < L["fum_run"]
                        turnover[ri[fum]] = True
                        if (Sr == 0).any():
                            j = np.where(Sr == 0)[0][0]
                            log0(np.array([0]), f"{ctx.names.get(sd['rush_ids'][r_ix[j]], '?')} run for {int(yv[j])}")

                    # ---------------- apply result
                    new_yl = yl[Sp] - gain
                    td = (new_yl <= 0) & ~turnover
                    safety = (new_yl >= 100) & ~turnover
                    turnover_sp = turnover & ~td
                    ev["d3"][t] += (down[Sp] == 3).sum()
                    ev["yds"][t] += gain.sum()
                    ev["plays"][t] += kp; ev["td"][t] += td.sum(); ev["int"][t] += (turnover & is_pass & ~td).sum()
                    ev["fum"][t] += (turnover & ~is_pass & ~td).sum()
                    # possession results
                    if td.any():
                        St = Sp[td]
                        kind, tix = touch_kind[td], touch_ix[td]
                        rc = kind == 1
                        o_st["rec_td"][St[rc], tix[rc]] += 1
                        o_st["pass_td"][St[rc]] += 1
                        ru = kind == 2
                        o_st["rush_td"][St[ru], tix[ru]] += 1
                        scored(St, t, 6)
                        xp = rng.random(len(St)) < L["xp"]
                        scored(St[xp], t, 1)
                        log0(St, "TOUCHDOWN")
                        kickoff_after_score(St)
                    if safety.any():
                        Ss = Sp[safety]
                        scored(Ss, 1 - t, 2)
                        log0(Ss, "SAFETY")
                        new_poss(Ss, np.full(len(Ss), 65.0))
                    if turnover_sp.any():
                        Sx = Sp[turnover_sp]
                        ret = rng.random(len(Sx)) < L["def_td"]
                        if ret.any():                      # returned for a TD; defense then kicks off
                            Sr6 = Sx[ret]
                            scored(Sr6, 1 - t, 6)
                            scored(Sr6[rng.random(len(Sr6)) < L["xp"]], 1 - t, 1)
                            log0(Sr6, "Returned for a TOUCHDOWN")
                            yl[Sr6] = L["ko_yl"]; down[Sr6] = 1; togo[Sr6] = 10
                        Sx = Sx[~ret]
                        new_poss(Sx, 100 - np.clip(new_yl[turnover_sp][~ret], 1, 99))
                    normal = ~td & ~safety & ~turnover_sp
                    if normal.any():
                        Sn = Sp[normal]
                        g = gain[normal]
                        yl[Sn] = new_yl[normal]
                        first = g >= togo[Sn]
                        ev["first"][t] += first.sum()
                        was3 = down[Sn] == 3
                        ev["d3c"][t] += (first & was3).sum()
                        togo[Sn] = np.where(first, np.minimum(10, yl[Sn]), togo[Sn] - g)
                        down[Sn] = np.where(first, 1, down[Sn] + 1)
                        # failed 4th down -> turnover on downs
                        tod = down[Sn] > 4
                        if tod.any():
                            ev["tod"][t] += tod.sum()
                            log0(Sn[tod], "Turnover on downs")
                            new_poss(Sn[tod], 100 - yl[Sn[tod]])
                    base = L["t_other"] * sd["pace"] * CLOCK_K
                    dt[pidx] = np.where(clock_stop, L["t_inc"], np.where(hurry, L["t_hurry"], base))
                    dt[pidx] = np.where(td | turnover, 6, dt[pidx])

            # ---- clock
            clock[S] -= dt
            # possession counted for OT when it starts on a kickoff after regulation (handled in new_poss)

        # ---- end of half / game / overtime
        ended = active & (clock <= 0)
        if ended.any():
            h1 = ended & (half == 1)
            h2 = ended & (half == 2)   # computed before h1 sims move to half 2
            h3 = ended & (half == 3)
            if h1.any():
                i = np.where(h1)[0]
                half[i] = 2
                clock[i] = 1800
                off[i] = second_half_recv[i]
                yl[i] = L["ko_yl"]
                down[i] = 1
                togo[i] = 10
            if h2.any():
                i = np.where(h2)[0]
                tied = score[i, 0] == score[i, 1]
                fin = i[~tied]
                active[fin] = False
                ot = i[tied]
                if len(ot):
                    half[ot] = 3
                    clock[ot] = 600
                    off[ot] = rng.integers(0, 2, len(ot))
                    yl[ot] = L["ko_yl"]
                    down[ot] = 1
                    togo[ot] = 10
                    ot_poss[ot, off[ot]] += 1
            active[h3] = False
        # overtime: end once both teams have had the ball and someone leads
        ot = np.where(active & (half == 3))[0]
        if len(ot):
            lead = score[ot, 0] != score[ot, 1]
            both = (ot_poss[ot, 0] >= 1) & (ot_poss[ot, 1] >= 1)
            trailing = np.where(score[ot, 0] < score[ot, 1], 0, 1)
            fin = lead & both & ((off[ot] != trailing) | (ot_poss[ot].min(axis=1) >= 2))
            active[ot[fin]] = False

    return {"score": score, "stats": st, "sides": sides, "log": log, "ev": {k: v / n for k, v in ev.items()}}


SIM_PROPS = ("pass_yds", "pass_tds", "rush_yds", "rush_att", "rec_yds", "receptions", "anytime_td")


def player_samples(res) -> dict:
    """Per-player simulated stat lines: {player_id: {prop: array(n)}}."""
    out = {}
    for sd, st in zip(res["sides"], res["stats"]):
        n = len(st["att"])
        z = np.zeros(n)
        for j, pid in enumerate(sd["rec_ids"]):
            d = out.setdefault(pid, {})
            d["rec_yds"] = st["rec_yds"][:, j]
            d["receptions"] = st["rec"][:, j]
            d["anytime_td"] = d.get("anytime_td", z) + st["rec_td"][:, j]
        for j, pid in enumerate(sd["rush_ids"]):
            d = out.setdefault(pid, {})
            d["rush_yds"] = st["rush_yds"][:, j]
            d["rush_att"] = st["car"][:, j]
            d["anytime_td"] = d.get("anytime_td", z) + st["rush_td"][:, j]
        if sd["qb"]:
            d = out.setdefault(sd["qb"], {})
            d["pass_yds"] = st["pass_yds"]
            d["pass_tds"] = st["pass_td"]
    return out


YARD_PROPS = ("pass_yds", "rush_yds", "rec_yds")
Q41 = np.linspace(0, 100, 41)


def encode_dist(prop: str, arr: np.ndarray) -> dict:
    """Compact distribution for the front end.
    Yardage: 41 quantiles (every 2.5%). Counts: P(X >= k) for k = 1, 2, ..."""
    arr = np.asarray(arr, float)
    out = {"m": round(float(arr.mean()), 2)}
    if prop in YARD_PROPS:
        out["q"] = [int(v) for v in np.round(np.percentile(arr, Q41))]
    else:
        ge = []
        for k in range(1, 40):
            p = float((arr >= k).mean())
            if p < 0.002:
                break
            ge.append(round(p, 3))
        out["ge"] = ge
    return out
