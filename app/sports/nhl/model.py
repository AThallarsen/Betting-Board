"""NHL game simulator, built from team- and player-specific rates learned from
games before the one being simulated (walk-forward), never from betting lines.

A simulated game runs in 5-second ticks. Each tick, each team may take an
unblocked shot attempt (rate depends on its offence, the opponent's defence,
strength state, score, home ice and a per-sim pace draw) and may take a
penalty (power plays last 2 minutes or until a power-play goal). Late in the
third period a team down by 1-2 pulls its goalie. Ties go to 3-on-3 overtime
and then a shootout (the winner gets +1 goal, as books grade it).

Whether an attempt is a goal depends on the shooting team's shot quality, the
opponent's shot suppression and the opposing goalie (goals saved vs expected).
Afterwards each attempt is credited to a shooter (by his share of the team's
attempts at that strength, scaled by a per-sim ice-time draw), goals to
shooters by their finishing, shots on goal by their on-net rate, and assists to
teammates by their assist rates. Goalie saves = shots on goal faced - goals.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from . import xg as xgm

PARAMS_FILE = Path(__file__).with_name("sim_params.json")
DEFAULT_PARAMS = {
    "hl_team": 30.0,    # team games half-life for team rates
    "prev_w": 0.5,      # weight of last season's games
    "s_ev": 400.0,      # minutes of league-average play mixed into team EV rates
    "s_pp": 150.0,      # ... into power-play / penalty-kill rates
    "s_xq": 800.0,      # attempts of league-average shot quality mixed in
    "s_pen": 15.0,      # games of league-average penalty rates mixed in
    "s_g": 40.0,        # expected goals of league-average goaltending mixed in
    "hl_player": 30.0,  # player games half-life for rates
    "hl_usage": 5.0,    # player games half-life for ice time
    "s_rate": 200.0,    # minutes of position-average shooting rate mixed in
    "s_q": 80.0,        # attempts of position-average shot quality mixed in
    "s_fin": 30.0,      # expected goals of average finishing mixed in
    "s_sog": 60.0,      # attempts of average on-net rate mixed in
    "s_ast": 300.0,     # minutes of position-average assist rate mixed in
    "hfa": 1.03,        # home attempt-rate multiplier (away gets 1/hfa)
    "score_eff": 0.08,  # trailing team attempts x(1+e), leading x(1-e) at even strength
    "k_pace": 40.0,     # gamma shape of per-sim game pace (lower = more variance)
    "k_use": 12.0,      # gamma shape of per-sim player ice-time share
    "goal_k": 1.0,      # overall goal-probability scale
    "pull_1": 150.0,    # seconds left when a team down 1 pulls its goalie
    "pull_2": 210.0,    # ... down 2
    "so_home": 0.5,     # home win chance in a shootout
    "b2b": 0.97,        # attempt-rate multiplier on the second night of a back-to-back
    # context / prop effects (1.0 or 0.0 = off; each one kept only if it tested better)
    "b2b_def": 1.0,     # attempt-rate multiplier for a team whose OPPONENT is on a back-to-back
    "rest_k": 0.0,      # attempt rate x (1 + rest_k * rest-day edge over the opponent, capped at 2)
    "travel_k": 0.0,    # attempt rate x (1 - travel_k * time zones crossed / 3) after a 2+ zone move
    "arena_k": 0.0,     # strength of the home arena scorers' shots-on-goal counting bias
    "onag_k": 0.0,      # strength of the defence's effect on how many attempts reach the net
    "pull_k": 0.0,      # scale on the learned chance a starter is pulled after each goal against
    "blow_k": 0.0,      # in 3+ goal games, ice time tilts away from top players: share x toi^-blow_k
}

# home arena time zone offsets (hours vs Eastern) for travel
TZ = {t: 0 for t in ("BOS", "BUF", "CAR", "CBJ", "DET", "FLA", "MTL", "NJD", "NYI", "NYR", "OTT", "PHI", "PIT", "TBL", "TOR", "WSH")}
TZ.update({t: -1 for t in ("CHI", "DAL", "MIN", "NSH", "STL", "WPG")})
TZ.update({t: -2 for t in ("CGY", "COL", "EDM", "UTA")})
TZ.update({t: -3 for t in ("ANA", "LAK", "SEA", "SJS", "VAN", "VGK")})


def load_params() -> dict:
    p = dict(DEFAULT_PARAMS)
    if PARAMS_FILE.exists():
        p.update(json.loads(PARAMS_FILE.read_text()).get("params", {}))
    if os.environ.get("NHL_SIM_PARAMS"):
        p.update(json.loads(os.environ["NHL_SIM_PARAMS"]))
    return p


P = load_params()
DT = 5
REG = 3600
OT_LEN = 300


def _w(dates: pd.Series, season, ref_rank, hl, prev_w, cur_season):
    w = 0.5 ** (ref_rank / max(hl, 1e-6)) if hl > 0 else np.ones(len(ref_rank))
    return np.where(season == cur_season, w, w * prev_w)


class Inputs:
    """Everything the sim needs for games on `date`, using only earlier games."""

    def __init__(self, T: dict, xg_w, date, params=None):
        p = self.p = dict(P if params is None else params)
        date = pd.Timestamp(date)
        cur = int(date.year if date.month >= 8 else date.year - 1)
        self.date = date
        sh = T["shots"][T["shots"]["date"] < date]
        st = T["states"][T["states"]["date"] < date]
        sk = T["skaters"][T["skaters"]["date"] < date]
        gk = T["goalies"][T["goalies"]["date"] < date]
        if "xg" not in sh:
            sh = sh.assign(xg=xgm.predict(xg_w, sh))
        self.cur = cur
        self._league(sh, st)
        self._teams(sh, st, gk, cur)
        self._players(sh, sk, cur)
        self._goalies(sh, gk, cur)
        self._context(T["games"][T["games"]["date"] < date], sh, gk)
        self.sk_all, self.gk_all = sk, gk

    # ------------------------------------------------------------ league
    def _league(self, sh, st):
        recent = st["date"] >= st["date"].max() - pd.Timedelta(days=400)
        st = st[recent]
        sh = sh[sh["date"] >= st["date"].min()]
        m = {k: st[f"sec_{k}"].sum() / 60 for k in ("EV", "PP", "SH", "EN_FOR", "EN_AGST")}
        ne = sh[~sh["empty_net"] & ~sh["own_empty"]]
        L = {
            "ev_rate": (ne["state"] == "EV").sum() / m["EV"] / 60,         # attempts / sec / team
            "pp_rate": (ne["state"] == "PP").sum() / m["PP"] / 60,
            "sh_rate": (ne["state"] == "SH").sum() / m["SH"] / 60,
            "en_for_rate": sh["empty_net"].sum() / max(m["EN_FOR"], 1) / 60,
            "en_agst_rate": (sh["own_empty"] & ~sh["empty_net"]).sum() / max(m["EN_AGST"], 1) / 60,
            "pen_rate": st["pp_opp"].sum() / (st["sec_EV"] + st["sec_PP"] + st["sec_SH"]).sum(),  # PP chances / sec / team
        }
        for s in ("EV", "PP", "SH"):
            x = ne[ne["state"] == s]
            L[f"xq_{s}"] = x["xg"].mean()
        L["fin"] = ne["goal"].sum() / ne["xg"].sum()
        en = sh[sh["empty_net"]]
        L["en_goal"] = en["goal"].mean() if len(en) > 50 else 0.5
        ot = sh[sh["ot"]]
        g = ot["game_id"].nunique()
        L["ot_mult"] = 1.6  # 3-on-3 is about 1.6x the even-strength attempt pace
        L["ot_xq"] = ot["xg"].mean() if len(ot) > 100 else 0.11
        goals = sh[sh["goal"]]
        na = goals["a1"].notna().astype(int) + goals["a2"].notna().astype(int)
        L["n_ast"] = {s: np.bincount(na[goals["state"] == s], minlength=3)[:3] / max((goals["state"] == s).sum(), 1)
                      for s in ("EV", "PP", "SH")}
        self.L = L

    # ------------------------------------------------------------ teams
    def _teams(self, sh, st, gk, cur):
        p, L = self.p, self.L
        st = st.sort_values("date").copy()
        st["rank"] = st.groupby("team")["date"].rank(ascending=False, method="first") - 1
        st["w"] = _w(st["date"], st["date"].dt.year.where(st["date"].dt.month >= 8, st["date"].dt.year - 1),
                     st["rank"].values, p["hl_team"], p["prev_w"], cur)
        wmap = st.set_index(["game_id", "team"])["w"]
        ne = sh[~sh["empty_net"] & ~sh["own_empty"]].copy()
        ne["w_for"] = wmap.reindex(pd.MultiIndex.from_arrays([ne["game_id"], ne["team"]])).values
        ne["w_ag"] = wmap.reindex(pd.MultiIndex.from_arrays([ne["game_id"], ne["opp"]])).values
        teams = sorted(st["team"].unique())
        out = {}
        for t in teams:
            s = st[st["team"] == t]
            w = s["w"].values
            mins = {k: (w * s[f"sec_{k}"].values).sum() / 60 for k in ("EV", "PP", "SH")}
            games_w = w.sum()
            f = ne[ne["team"] == t]
            a = ne[ne["opp"] == t]
            r = {}
            for state, mk, skey, lr in (("EV", "EV", "s_ev", "ev_rate"), ("PP", "PP", "s_pp", "pp_rate"), ("SH", "SH", "s_pp", "sh_rate")):
                ff = f[f["state"] == state]
                aa = a[a["state"] == {"EV": "EV", "PP": "SH", "SH": "PP"}[state]]
                opp_state_rate = {"EV": "ev_rate", "PP": "sh_rate", "SH": "pp_rate"}[state]
                m_opp = {"EV": mins["EV"], "PP": mins["PP"], "SH": mins["SH"]}[state]
                # attempts for (per sec) while in `state`, attempts against while in `state`
                r[f"for_{state}"] = ((ff["w_for"].sum()) + p[skey] * 60 * L[lr]) / ((mins[mk] + p[skey]) * 60) / L[lr]
                r[f"ag_{state}"] = ((aa["w_ag"].sum()) + p[skey] * 60 * L[opp_state_rate]) / ((m_opp + p[skey]) * 60) / L[opp_state_rate]
                xs = "EV" if state == "EV" else state
                r[f"xq_for_{state}"] = ((ff["w_for"] * ff["xg"]).sum() + p["s_xq"] * L[f"xq_{xs}"]) / (ff["w_for"].sum() + p["s_xq"]) / L[f"xq_{xs}"]
                oxs = {"EV": "EV", "PP": "SH", "SH": "PP"}[state]
                r[f"xq_ag_{state}"] = ((aa["w_ag"] * aa["xg"]).sum() + p["s_xq"] * L[f"xq_{oxs}"]) / (aa["w_ag"].sum() + p["s_xq"]) / L[f"xq_{oxs}"]
            per_game = L["pen_rate"] * 3600
            r["pen_drawn"] = ((w * s["pp_opp"].values).sum() + p["s_pen"] * per_game) / (games_w + p["s_pen"]) / per_game
            r["pen_taken"] = ((w * s["pk_opp"].values).sum() + p["s_pen"] * per_game) / (games_w + p["s_pen"]) / per_game
            r["gp"] = int((s["season"] == cur).sum()) if "season" in s else len(s)
            out[t] = r
        self.teams = out
        self.last_game = st.groupby("team")["date"].max().to_dict()

    # ------------------------------------------------------------ players
    def _players(self, sh, sk, cur):
        p, L = self.p, self.L
        sk = sk.sort_values("date").copy()
        sk["rank"] = sk.groupby("player_id")["date"].rank(ascending=False, method="first") - 1
        season = sk["date"].dt.year.where(sk["date"].dt.month >= 8, sk["date"].dt.year - 1).values
        sk["w"] = _w(sk["date"], season, sk["rank"].values, p["hl_player"], p["prev_w"], cur)
        sk["wu"] = 0.5 ** (sk["rank"].values / max(p["hl_usage"], 1e-6))
        ne = sh[~sh["empty_net"]]
        xs = ne.groupby(["game_id", "shooter"]).agg(xg=("xg", "sum"), g=("goal", "sum")).reset_index()
        sk = sk.merge(xs, left_on=["game_id", "player_id"], right_on=["game_id", "shooter"], how="left")
        sk[["xg", "g"]] = sk[["xg", "g"]].fillna(0)
        # assists by strength
        gl = sh[sh["goal"]]
        ast = pd.concat([gl[["game_id", "a1", "state"]].rename(columns={"a1": "pid"}),
                         gl[["game_id", "a2", "state"]].rename(columns={"a2": "pid"})]).dropna()
        ast = ast.groupby(["game_id", "pid", "state"]).size().unstack(fill_value=0)
        ast.columns = [f"ast_{c}" for c in ast.columns]
        sk = sk.merge(ast, left_on=["game_id", "player_id"], right_index=True, how="left")
        for c in ("ast_EV", "ast_PP", "ast_SH"):
            if c not in sk:
                sk[c] = 0
            sk[c] = sk[c].fillna(0)
        w = sk["w"]
        agg = pd.DataFrame({
            "w": w.groupby(sk["player_id"]).sum(),
            "toi_ev_w": (w * sk["toi_ev"]).groupby(sk["player_id"]).sum(),
            "toi_pp_w": (w * sk["toi_pp"]).groupby(sk["player_id"]).sum(),
            "att_ev": (w * sk["att_EV"]).groupby(sk["player_id"]).sum(),
            "att_pp": (w * sk["att_PP"]).groupby(sk["player_id"]).sum(),
            "att": (w * sk["att"]).groupby(sk["player_id"]).sum(),
            "sog": (w * sk["sog"]).groupby(sk["player_id"]).sum(),
            "xg": (w * sk["xg"]).groupby(sk["player_id"]).sum(),
            "goals": (w * sk["g"]).groupby(sk["player_id"]).sum(),
            "a_ev": (w * sk["ast_EV"]).groupby(sk["player_id"]).sum(),
            "a_pp": (w * sk["ast_PP"]).groupby(sk["player_id"]).sum(),
            "wu": sk["wu"].groupby(sk["player_id"]).sum(),
            "u_ev": (sk["wu"] * sk["toi_ev"]).groupby(sk["player_id"]).sum(),
            "u_pp": (sk["wu"] * sk["toi_pp"]).groupby(sk["player_id"]).sum(),
            "u_sh": (sk["wu"] * sk["toi_sh"]).groupby(sk["player_id"]).sum(),
            "pos": sk.groupby("player_id")["pos"].last(),
            "name": sk.groupby("player_id")["name"].last(),
            "team": sk.groupby("player_id")["team"].last(),
        })
        pos_avg = {}
        for pos, g in agg.groupby("pos"):
            pos_avg[pos] = {
                "r_ev": g["att_ev"].sum() / g["toi_ev_w"].sum(), "r_pp": g["att_pp"].sum() / max(g["toi_pp_w"].sum(), 1),
                "q": g["xg"].sum() / g["att"].sum(), "on": g["sog"].sum() / g["att"].sum(),
                "a_ev": g["a_ev"].sum() / g["toi_ev_w"].sum(), "a_pp": g["a_pp"].sum() / max(g["toi_pp_w"].sum(), 1)}
        rows = {}
        for pid, r in agg.iterrows():
            pa = pos_avg[r["pos"]]
            q = (r["xg"] + p["s_q"] * pa["q"]) / (r["att"] + p["s_q"])
            rows[pid] = {
                "name": r["name"], "pos": r["pos"], "team": r["team"],
                "toi_ev": r["u_ev"] / r["wu"], "toi_pp": r["u_pp"] / r["wu"], "toi_sh": r["u_sh"] / r["wu"],
                "r_ev": (r["att_ev"] + p["s_rate"] * pa["r_ev"]) / (r["toi_ev_w"] + p["s_rate"]),
                "r_pp": (r["att_pp"] + p["s_rate"] * pa["r_pp"]) / (r["toi_pp_w"] + p["s_rate"]),
                "q": q,
                "fin": ((r["goals"] + p["s_fin"] * L["fin"]) / (r["xg"] + p["s_fin"])) / L["fin"],
                "on": (r["sog"] + p["s_sog"] * pa["on"]) / (r["att"] + p["s_sog"]),
                "a_ev": (r["a_ev"] + p["s_ast"] * pa["a_ev"]) / (r["toi_ev_w"] + p["s_ast"]),
                "a_pp": (r["a_pp"] + p["s_ast"] * pa["a_pp"]) / (r["toi_pp_w"] + p["s_ast"]),
            }
        self.players = rows
        self.pos_avg = pos_avg
        last = sk.sort_values("date").groupby("team")["game_id"].max()
        self.lineup = {t: sk.loc[sk["game_id"] == gid].loc[lambda d: d["team"] == t, "player_id"].tolist()
                       for t, gid in last.items()}

    # ------------------------------------------------------------ goalies
    def _goalies(self, sh, gk, cur):
        p, L = self.p, self.L
        ne = sh[~sh["empty_net"] & sh["goalie"].notna()]
        g = ne.groupby(["game_id", "goalie"]).agg(xga=("xg", "sum"), ga=("goal", "sum")).reset_index()
        gk = gk.sort_values("date").copy()
        gk["rank"] = gk.groupby("player_id")["date"].rank(ascending=False, method="first") - 1
        season = gk["date"].dt.year.where(gk["date"].dt.month >= 8, gk["date"].dt.year - 1).values
        gk["w"] = _w(gk["date"], season, gk["rank"].values, p["hl_player"], p["prev_w"], cur)
        gk = gk.merge(g, left_on=["game_id", "player_id"], right_on=["game_id", "goalie"], how="left").fillna({"xga": 0, "ga": 0})
        out = {}
        for pid, d in gk.groupby("player_id"):
            xga, ga = (d["w"] * d["xga"]).sum(), (d["w"] * d["ga"]).sum()
            out[pid] = {"name": d["name"].iloc[-1], "team": d["team"].iloc[-1],
                        "factor": ((ga + p["s_g"] * L["fin"]) / (xga + p["s_g"])) / L["fin"],
                        "gp": int((season[gk["player_id"].values == pid] == cur).sum()),
                        "sv": float(d["saves"].sum() / max(d["shots_against"].sum(), 1))}
        self.goalies = out
        self.gk_log = gk

    # ------------------------------------------------------------ context
    def _context(self, g, sh, gk):
        # where each team played last (home team of that game) for travel
        lg = pd.concat([g[["date", "home"]].assign(team=g["home"]), g[["date", "home"]].assign(team=g["away"])])
        self.last_loc = lg.sort_values("date").groupby("team")["home"].last().to_dict()
        # arena scorers: shots-on-goal share of unblocked attempts at a team's home games
        # vs its road games (both teams' shots), shrunk toward no effect
        ne = sh[~sh["empty_net"] & ~sh["own_empty"]]
        arena = np.where(ne["home"], ne["team"], ne["opp"])
        lg_on = ne["sog"].mean()
        self.arena, self.onag = {}, {}
        for t in set(ne["team"]):
            h = ne[arena == t]
            r = ne[((ne["team"] == t) | (ne["opp"] == t)) & (arena != t)]
            if len(h) and len(r):
                raw = (h["sog"].mean()) / max(r["sog"].mean(), 1e-6)
                self.arena[t] = 1 + (raw - 1) * len(h) / (len(h) + 3000)
            a = ne[ne["opp"] == t]
            self.onag[t] = ((a["sog"].sum() + 2000 * lg_on) / (len(a) + 2000)) / lg_on
        # chance a starter is pulled right after his k-th goal against (pulled = under 55 minutes)
        st = gk[gk["starter"]]
        pulled = st["toi"] < 55
        ga = st["goals_against"]
        self.pull_q = np.zeros(12)
        for k in range(1, 12):
            reached = (ga >= k).sum()
            self.pull_q[k] = ((pulled & (ga == k)).sum() / reached) if reached >= 20 else self.pull_q[k - 1]

    def starter_probs(self, team: str, date) -> dict[int, float]:
        """Chance each goalie starts: recency-weighted share of the team's last 30
        starts; on the second night of a back-to-back, last night's starter
        rarely goes again (7% of the time over the last two seasons)."""
        g = self.gk_log
        t = g[(g["team"] == team) & g["starter"]].sort_values("date").tail(30)
        if t.empty:
            return {}
        w = 0.5 ** (np.arange(len(t))[::-1] / 6.0)
        s = pd.Series(w, index=t["player_id"].astype(int).values).groupby(level=0).sum()
        prev = t.iloc[-1]
        if (pd.Timestamp(date) - prev["date"]).days == 1 and len(s) > 1:
            s[int(prev["player_id"])] *= 0.08
        s = s / s.sum()
        s = s[s >= 0.03]
        return (s / s.sum()).to_dict()

    def starter(self, team: str, date) -> int | None:
        pr = self.starter_probs(team, date)
        return max(pr, key=pr.get) if pr else None


# ---------------------------------------------------------------- simulation
def simulate(inp: Inputs, home: str, away: str, n: int = 2000, seed: int = 0,
             lineups: dict | None = None, goalies: dict | None = None, date=None):
    p, L = inp.p, inp.L
    rng = np.random.default_rng(seed)
    lineups = lineups or {}
    goalies = goalies or {}
    T = {}
    for side, team, opp in (("h", home, away), ("a", away, home)):
        tr, orr = inp.teams.get(team), inp.teams.get(opp)
        # opposing goalie: fixed if given, else drawn per sim from his start chances
        if goalies.get(opp):
            g_ids, g_pr = [goalies[opp]], [1.0]
        else:
            pr = inp.starter_probs(opp, date or inp.date) or {None: 1.0}
            g_ids, g_pr = list(pr), list(pr.values())
        g_pick = rng.choice(len(g_ids), size=n, p=np.asarray(g_pr) / sum(g_pr))
        gf = np.array([inp.goalies.get(i, {}).get("factor", 1.0) if i else 1.0 for i in g_ids])[g_pick]
        mult = p["hfa"] if side == "h" else 1 / p["hfa"]
        d0 = pd.Timestamp(date or inp.date)
        rest = {x: (min((d0 - inp.last_game[x]).days, 4) if inp.last_game.get(x) is not None else 4) for x in (team, opp)}
        if rest[team] == 1:
            mult *= p["b2b"]
        if rest[opp] == 1:
            mult *= p["b2b_def"]
        mult *= 1 + p["rest_k"] * float(np.clip(rest[team] - rest[opp], -2, 2))
        prev_loc = inp.last_loc.get(team)
        if p["travel_k"] and prev_loc and rest[team] <= 2:
            dz = abs(TZ.get(home, 0) - TZ.get(prev_loc, 0))
            if dz >= 2:
                mult *= 1 - p["travel_k"] * dz / 3
        rates, gp = {}, {}
        for s, lr in (("EV", "ev_rate"), ("PP", "pp_rate"), ("SH", "sh_rate")):
            os_ = {"EV": "EV", "PP": "SH", "SH": "PP"}[s]
            rates[s] = L[lr] * tr[f"for_{s}"] * orr[f"ag_{os_}"] * mult
            xs = L[f"xq_{s}"] * tr[f"xq_for_{s}"] * orr[f"xq_ag_{os_}"]
            gp[s] = np.clip(xs * L["fin"] * gf * p["goal_k"], 0.005, 0.6)
        pen = L["pen_rate"] * tr["pen_taken"] * orr["pen_drawn"]
        ids = [pid for pid in (lineups.get(team) or inp.lineup.get(team, [])) if pid in inp.players]
        on_mult = inp.arena.get(home, 1.0) ** p["arena_k"] * inp.onag.get(opp, 1.0) ** p["onag_k"]
        T[side] = {"team": team, "rates": rates, "gp": gp, "pen": pen, "ids": ids, "on_mult": on_mult,
                   "opp_goalies": g_ids, "opp_goalie_pick": g_pick, "opp_goalie_pr": g_pr}

    hs = np.zeros(n, int); as_ = np.zeros(n, int)
    ph = np.zeros(n); pa = np.zeros(n)          # penalty time left (home / away serving)
    pace = rng.gamma(p["k_pace"], 1 / p["k_pace"], n)
    pen0 = []
    went_ot = np.zeros(n, bool)
    ev_log = []  # (sim idx array, side 0 home / 1 away, state code, goal bool array, at empty net)
    t = 0
    alive = np.ones(n, bool)
    while t < REG + OT_LEN:
        ot = t >= REG
        if ot:
            alive = alive & (hs == as_)
            if not alive.any():
                break
        tl = REG - t
        h_pp = (pa > 0) & (ph <= 0); a_pp = (ph > 0) & (pa <= 0)
        diff = hs - as_
        pull_h = (not ot) & (tl <= np.where(diff == -1, p["pull_1"], np.where(diff == -2, p["pull_2"], -1)))
        pull_a = (not ot) & (tl <= np.where(diff == 1, p["pull_1"], np.where(diff == 2, p["pull_2"], -1)))
        for side, my_pp, opp_pp, pull_me, pull_opp, lead in (
                (0, h_pp, a_pp, pull_h, pull_a, diff), (1, a_pp, h_pp, pull_a, pull_h, -diff)):
            S = T["h" if side == 0 else "a"]
            st = np.where(my_pp, 1, np.where(opp_pp, 2, 0))
            base = np.select([st == 1, st == 2], [S["rates"]["PP"], S["rates"]["SH"]], S["rates"]["EV"])
            se = np.where(st == 0, 1 + p["score_eff"] * np.sign(-lead) * (not ot), 1.0)
            r = base * se * pace
            if ot:
                r = S["rates"]["EV"] * L["ot_mult"] * pace
            r = np.where(pull_me, L["en_agst_rate"] * pace, r)
            r = np.where(pull_opp, L["en_for_rate"] * pace, r)
            att = (rng.random(n) < r * DT) & alive
            if not att.any():
                continue
            g = np.select([st == 1, st == 2], [S["gp"]["PP"], S["gp"]["SH"]], S["gp"]["EV"])
            if ot:
                g = np.full(n, S["gp"]["EV"] * L["ot_xq"] / L["xq_EV"])
            g = np.where(pull_opp, L["en_goal"], g)
            goal = att & (rng.random(n) < g)
            idx = np.nonzero(att)[0]
            ev_log.append((idx, side, st[idx], goal[idx], pull_opp[idx], t, lead[idx]))
            if side == 0:
                hs += goal
                pa = np.where(goal & h_pp, 0, pa)
            else:
                as_ += goal
                ph = np.where(goal & a_pp, 0, ph)
        if not ot:
            for S, arr in ((T["h"], "ph"), (T["a"], "pa")):
                pen_now = (rng.random(n) < S["pen"] * DT) & alive
                if pen_now[0]:
                    pen0.append({"t": t, "side": 0 if arr == "ph" else 1})
                if arr == "ph":
                    ph = np.where(pen_now, np.minimum(np.maximum(ph, 0) + 120, 240), ph)
                else:
                    pa = np.where(pen_now, np.minimum(np.maximum(pa, 0) + 120, 240), pa)
        ph -= DT; pa -= DT
        t += DT
        if t == REG:
            ph[:] = 0; pa[:] = 0
            went_ot = hs == as_
    tied = hs == as_
    so_home = rng.random(n) < p["so_home"]
    hs = hs + (tied & so_home)
    as_ = as_ + (tied & ~so_home)

    res = {"home": hs, "away": as_, "n": n,
           # goalie in net for each sim (home goalie faces the away team's attempts)
           "goalie_h": (T["a"]["opp_goalies"], T["a"]["opp_goalie_pick"], T["a"]["opp_goalie_pr"]),
           "goalie_a": (T["h"]["opp_goalies"], T["h"]["opp_goalie_pick"], T["h"]["opp_goalie_pr"])}
    res["players"] = _attribute(inp, T, ev_log, n, rng)
    res["pen0"] = pen0
    res["ot"] = went_ot
    res["so"] = tied
    return res


def _attribute(inp, T, ev_log, n, rng):
    p, L = inp.p, inp.L
    out = {}
    sim0: list = []
    for side, key in ((0, "h"), (1, "a")):
        S = T[key]
        ids = S["ids"]
        k = len(ids)
        sog = np.zeros((n, k), int); goals = np.zeros((n, k), int); ast = np.zeros((n, k), int)
        opp_sog_np = np.zeros(n, int); opp_ga_np = np.zeros(n, int)
        if k == 0:
            out[key] = {"ids": [], "sog": sog, "goals": goals, "assists": ast}
            continue
        pl = [inp.players[i] for i in ids]
        use = rng.gamma(p["k_use"], 1 / p["k_use"], (n, k))
        q = np.array([x["q"] for x in pl])
        qbar = {}
        share = {}
        for s, toi, rate in ((0, "toi_ev", "r_ev"), (1, "toi_pp", "r_pp"), (2, "toi_ev", "r_ev")):
            base = np.array([x[toi] * x[rate] for x in pl]) + 1e-6
            if s == 2:
                base = np.array([x["toi_sh"] for x in pl]) * np.array([x["r_ev"] for x in pl]) + 1e-6
            share[s] = use * base
            share[s] /= share[s].sum(1, keepdims=True)
            qbar[s] = (share[s] * q).sum(1)
        fin = np.array([x["fin"] for x in pl])
        on = np.clip(np.array([x["on"] for x in pl]) * S.get("on_mult", 1.0), 0.3, 0.9)
        toi_all = np.array([x["toi_ev"] + x["toi_pp"] + x["toi_sh"] for x in pl])
        bf = (toi_all / max(toi_all.mean(), 1e-6)) ** (-p["blow_k"]) if p["blow_k"] else None
        ga_cnt = np.zeros(n, int); pulled = np.zeros(n, bool)   # starter pulled mid-game (saves stop)
        aw = {0: use * np.array([x["toi_ev"] * x["a_ev"] for x in pl]) + 1e-6,
              1: use * np.array([x["toi_pp"] * x["a_pp"] for x in pl]) + 1e-6,
              2: use * np.array([x["toi_sh"] * x["a_ev"] for x in pl]) + 1e-6}
        for idx, sd, st, goal, en, tick, ld in ev_log:
            if sd != side or not len(idx):
                continue
            for s in (0, 1, 2):
                m = st == s
                if not m.any():
                    continue
                ii, gg = idx[m], goal[m]
                sh_ = share[s][ii]
                if bf is not None:
                    blow = np.abs(ld[m]) >= 3
                    if blow.any():
                        sb = sh_ * bf[None, :]
                        sh_ = np.where(blow[:, None], sb / sb.sum(1, keepdims=True), sh_)
                # relative goal odds of each shooter given the team-level outcome
                rel = q[None, :] / qbar[s][ii][:, None] * fin[None, :]
                wgt = np.where(gg[:, None], sh_ * rel, sh_ * np.clip(1 - 0.08 * rel, 0.05, None))
                c = np.cumsum(wgt, 1)
                u = rng.random(len(ii)) * c[:, -1]
                who = np.minimum((c < u[:, None]).sum(1), k - 1)
                # shot on goal: goals always; others by the shooter's on-net rate
                pg_mean = 0.07
                p_on = np.clip((on[who] - pg_mean) / (1 - pg_mean), 0.05, 0.95)
                is_sog = gg | (rng.random(len(ii)) < p_on)
                np.add.at(sog, (ii, who), is_sog)
                z = np.nonzero(ii == 0)[0]
                for zi in z:  # remember sim #0's shots for the "watch a sim" log
                    sim0.append({"t": tick, "side": side, "state": s, "who": int(who[zi]), "goal": bool(gg[zi]),
                                 "sog": bool(is_sog[zi]), "en": bool(en[m][zi]), "a": []})
                np.add.at(goals, (ii[gg], who[gg]), 1)
                if gg.any():
                    gi, gw = ii[gg], who[gg]
                    pr = L["n_ast"][("EV", "PP", "SH")[s]]
                    na = (rng.random(len(gi))[:, None] > np.cumsum(pr)[None, :2]).sum(1)
                    w1 = aw[s][gi].copy()
                    w1[np.arange(len(gi)), gw] = 0
                    for j in range(2):
                        c = np.cumsum(w1, 1)
                        u = rng.random(len(gi)) * c[:, -1]
                        a = np.minimum((c < u[:, None]).sum(1), k - 1)
                        has = na > j
                        np.add.at(ast, (gi[has], a[has]), 1)
                        for zi in np.nonzero((gi == 0) & has)[0]:
                            for e in sim0[::-1]:
                                if e["goal"] and e["t"] == tick and e["side"] == side and e["who"] == int(gw[zi]):
                                    e["a"].append(int(a[zi]))
                                    break
                        w1[np.arange(len(gi)), a] = 0
                keep = ~en[m] & ~pulled[ii]
                np.add.at(opp_sog_np, ii[keep], is_sog[keep])
                np.add.at(opp_ga_np, ii[keep & gg], 1)
                if p["pull_k"] and tick < 3300:
                    gi2 = ii[keep & gg]
                    if len(gi2):
                        ga_cnt[gi2] += 1
                        q_pull = inp.pull_q[np.minimum(ga_cnt[gi2], 11)] * p["pull_k"]
                        pulled[gi2] |= rng.random(len(gi2)) < q_pull
        out[key] = {"ids": ids, "sog": sog, "goals": goals, "assists": ast,
                    "opp_saves": opp_sog_np - opp_ga_np}
    out["sim0"] = sorted(sim0, key=lambda e: e["t"])
    return out
