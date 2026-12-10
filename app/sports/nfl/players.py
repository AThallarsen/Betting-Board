"""Player props engine.

* Game logs  - nflverse weekly player stats, plus zero-stat games pulled from
               snap counts (a WR who played 30 snaps and caught nothing must
               count as a MISS, not be skipped).
* DvP        - per-game stats each defense allowed to QB / RB / WR / TE over
               the season, ranked 1-32. Rank 32 = allows the MOST = best
               matchup for an OVER.
* Playstyle  - from season play-by-play. Each target is put in one of six
               zones (short / intermediate / deep  x  outside / middle);
               each designed run in one of three (inside / tackle / outside).
               A player's style = his share of usage in each zone.
* Defense vs playstyle - how many yards (etc.) each defense allows per
               target/carry in each zone (shrunk toward league average so small
               samples don't dominate), weighted by THIS player's zone mix,
               then ranked 1-32 (32 = most favorable).

Public pbp has no pre-snap alignment, so "slot" is approximated by targets
over the middle / short-intermediate - which is where slot usage shows up.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

PROPS = {
    "pass_yds": {"label": "Passing Yards", "col": "passing_yards", "pos": ["QB"],
                 "ladder": [150, 175, 200, 225, 250, 275, 300, 325]},
    "pass_tds": {"label": "Passing TDs", "col": "passing_tds", "pos": ["QB"],
                 "ladder": [1, 2, 3]},
    "rush_yds": {"label": "Rushing Yards", "col": "rushing_yards", "pos": ["QB", "RB"],
                 "ladder": [10, 20, 30, 40, 50, 60, 70, 80, 100]},
    "rush_att": {"label": "Rush Attempts", "col": "carries", "pos": ["QB", "RB"],
                 "ladder": [3, 5, 8, 10, 12, 15, 18, 20]},
    "rec_yds": {"label": "Receiving Yards", "col": "receiving_yards", "pos": ["RB", "WR", "TE"],
                "ladder": [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]},
    "receptions": {"label": "Receptions", "col": "receptions", "pos": ["RB", "WR", "TE"],
                   "ladder": [1, 2, 3, 4, 5, 6, 7, 8]},
    "anytime_td": {"label": "Anytime TD", "col": "scrimmage_tds", "pos": ["QB", "RB", "WR", "TE"],
                   "ladder": [1, 2]},
}
SKILL_POS = ["QB", "RB", "WR", "TE"]

RECV_ZONES = ["short_out", "short_mid", "inter_out", "inter_mid", "deep_out", "deep_mid"]
RUSH_ZONES = ["inside", "tackle", "outside"]
ZONE_LABELS = {
    "short_out": "Short outside (<10 yds)", "short_mid": "Short middle (<10 yds)",
    "inter_out": "Intermediate outside (10-19)", "inter_mid": "Intermediate middle (10-19)",
    "deep_out": "Deep outside (20+)", "deep_mid": "Deep middle (20+)",
    "inside": "Inside (A/B gap)", "tackle": "Off tackle (C gap)", "outside": "Outside (edge)",
}
SHRINK_TARGETS = 25   # pseudo-targets toward league average per zone
SHRINK_CARRIES = 30


# --------------------------------------------------------------------------- logs
def game_logs(player_week: pd.DataFrame, snaps: pd.DataFrame, rosters: pd.DataFrame,
              sched: pd.DataFrame) -> pd.DataFrame:
    pw = player_week.copy()
    pw["position"] = pw["position"].replace({"FB": "RB", "HB": "RB"})
    pw = pw[pw["position"].isin(SKILL_POS)]
    keep = ["player_id", "player_display_name", "position", "headshot_url", "week", "game_id",
            "team", "opponent_team", "completions", "attempts", "passing_yards", "passing_tds",
            "carries", "rushing_yards", "rushing_tds", "receptions", "targets",
            "receiving_yards", "receiving_tds", "receiving_air_yards", "target_share"]
    pw = pw[[c for c in keep if c in pw.columns]]

    # zero-stat games from snap counts
    if not snaps.empty and "pfr_id" in rosters:
        idmap = rosters.dropna(subset=["pfr_id", "gsis_id"]).drop_duplicates("pfr_id")
        idmap = idmap.set_index("pfr_id")["gsis_id"]
        sc = snaps[snaps["offense_snaps"].fillna(0) > 0].copy()
        sc["player_id"] = sc["pfr_player_id"].map(idmap)
        sc = sc.dropna(subset=["player_id"])
        snap_cols = sc[["player_id", "week", "offense_snaps", "offense_pct"]]
        pw = pw.merge(snap_cols, on=["player_id", "week"], how="left")
        info = pw.drop_duplicates("player_id", keep="last").set_index("player_id")
        missing = sc.merge(pw[["player_id", "week"]], on=["player_id", "week"],
                           how="left", indicator=True)
        missing = missing[(missing["_merge"] == "left_only")
                          & missing["player_id"].isin(info.index)]
        if not missing.empty:
            add = pd.DataFrame({
                "player_id": missing["player_id"].values,
                "week": missing["week"].values,
                "game_id": missing["game_id"].values,
                "team": missing["team"].values,
                "opponent_team": missing["opponent"].values,
                "offense_snaps": missing["offense_snaps"].values,
                "offense_pct": missing["offense_pct"].values,
            })
            for c in ["player_display_name", "position", "headshot_url"]:
                add[c] = add["player_id"].map(info[c])
            pw = pd.concat([pw, add], ignore_index=True)
    else:
        pw["offense_snaps"] = np.nan
        pw["offense_pct"] = np.nan

    num = ["completions", "attempts", "passing_yards", "passing_tds", "carries", "rushing_yards",
           "rushing_tds", "receptions", "targets", "receiving_yards", "receiving_tds"]
    pw[num] = pw[num].fillna(0)
    pw["scrimmage_tds"] = pw["rushing_tds"] + pw["receiving_tds"]
    return pw.sort_values(["player_id", "week"]).reset_index(drop=True)


# --------------------------------------------------------------------------- DvP
DVP_STATS = ["passing_yards", "passing_tds", "rushing_yards", "carries", "receiving_yards",
             "receptions", "targets", "scrimmage_tds"]


def defense_vs_position(logs: pd.DataFrame, before_week: int) -> dict:
    """{(def_team, pos): {stat: (per_game, rank)}}  rank 32 = allows most."""
    l = logs[logs["week"] < before_week]
    if l.empty:
        return {}
    g = l.groupby(["opponent_team", "position", "week"])[DVP_STATS].sum().reset_index()
    games = l.groupby("opponent_team")["week"].nunique()
    tot = g.groupby(["opponent_team", "position"])[DVP_STATS].sum()
    per = tot.div(games, axis=0, level="opponent_team")
    out: dict = {}
    for pos in SKILL_POS:
        if pos not in per.index.get_level_values(1):
            continue
        sub = per.xs(pos, level="position")
        ranks = sub.rank(ascending=True, method="min")  # most allowed -> 32
        lg = sub.mean()
        for team in sub.index:
            out[(team, pos)] = {s: (float(sub.loc[team, s]), int(ranks.loc[team, s]),
                                    float(lg[s])) for s in DVP_STATS}
    return out


PROP_DVP_STAT = {"pass_yds": "passing_yards", "pass_tds": "passing_tds",
                 "rush_yds": "rushing_yards", "rush_att": "carries",
                 "rec_yds": "receiving_yards", "receptions": "receptions",
                 "anytime_td": "scrimmage_tds"}


# --------------------------------------------------------------------------- playstyle
def _zone_frames(pbp: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    p = pbp[(pbp["two_point_attempt"].fillna(0) == 0) & (pbp["play_type"].isin(["pass", "run"]))]
    t = p[p["receiver_player_id"].notna() & p["air_yards"].notna()
          & p["pass_location"].notna()].copy()
    depth = np.select([t["air_yards"] >= 20, t["air_yards"] >= 10], ["deep", "inter"], "short")
    loc = np.where(t["pass_location"] == "middle", "mid", "out")
    t["zone"] = pd.Series(depth, index=t.index) + "_" + pd.Series(loc, index=t.index)
    t["yds"] = t["receiving_yards"].fillna(0)
    t["catch"] = t["complete_pass"].fillna(0)
    t["td"] = t["pass_touchdown"].fillna(0)

    r = p[(p["rush"] == 1) & (p["qb_scramble"].fillna(0) == 0)
          & (p["qb_kneel"].fillna(0) == 0) & p["rusher_player_id"].notna()].copy()
    r["zone"] = np.select(
        [r["run_gap"] == "end", r["run_gap"] == "tackle",
         (r["run_gap"] == "guard") | (r["run_location"] == "middle")],
        ["outside", "tackle", "inside"], "")
    r = r[r["zone"] != ""]
    r["yds"] = r["rushing_yards"].fillna(r["yards_gained"]).fillna(0)
    r["td"] = r["rush_touchdown"].fillna(0)
    return t, r


def _shrunk_rates(df: pd.DataFrame, zones: list[str], vals: list[str], k: float) -> dict:
    """defense x zone rates, shrunk toward league zone average."""
    lg = df.groupby("zone")[vals].mean()
    g = df.groupby(["defteam", "zone"])
    s, n = g[vals].sum(), g.size()
    out = {}
    for v in vals:
        tab = s[v].unstack().reindex(columns=zones).fillna(0)
        cnt = n.unstack().reindex(columns=zones).fillna(0)
        prior = lg[v].reindex(zones).fillna(lg[v].mean())
        out[v] = (tab + k * prior) / (cnt + k)
        out[v + "_lg"] = prior
    return out


class StyleModel:
    """Season-to-date playstyle profiles and defense-vs-zone rates."""

    def __init__(self, pbp: pd.DataFrame, before_week: int):
        pbp = pbp[pbp["week"] < before_week]
        self.ok = not pbp.empty
        if not self.ok:
            return
        t, r = _zone_frames(pbp)
        self.recv_def = _shrunk_rates(t, RECV_ZONES, ["yds", "catch", "epa", "td"], SHRINK_TARGETS)
        self.rush_def = _shrunk_rates(r, RUSH_ZONES, ["yds", "epa", "td"], SHRINK_CARRIES)

        def mix(df, key, zones):
            c = df.groupby([key, "zone"]).size().unstack().reindex(columns=zones).fillna(0)
            return c

        self.recv_cnt = mix(t, "receiver_player_id", RECV_ZONES)
        self.pass_cnt = mix(t, "passer_player_id", RECV_ZONES)
        self.rush_cnt = mix(r, "rusher_player_id", RUSH_ZONES)
        self.adot_recv = t.groupby("receiver_player_id")["air_yards"].mean()
        self.adot_pass = t.groupby("passer_player_id")["air_yards"].mean()
        sc = pbp[pbp["qb_dropback"] == 1].groupby("passer_player_id")["qb_scramble"].mean()
        self.scramble = sc

    # ---- labels -------------------------------------------------------------
    @staticmethod
    def _share(cnt: pd.DataFrame, pid: str, min_n: int):
        if pid not in cnt.index:
            return None, 0
        row = cnt.loc[pid]
        n = row.sum()
        if n < min_n:
            return None, int(n)
        return row / n, int(n)

    def recv_profile(self, pid: str, pos: str):
        sh, n = self._share(self.recv_cnt, pid, 8)
        if sh is None:
            return None
        adot = float(self.adot_recv.get(pid, np.nan))
        deep = sh["deep_out"] + sh["deep_mid"]
        mid = sh["short_mid"] + sh["inter_mid"] + sh["deep_mid"]
        short = sh["short_out"] + sh["short_mid"]
        if pos == "RB":
            label = "Receiving back (checkdowns/screens)" if short >= 0.75 else "Route-running back"
        elif deep >= 0.25 or adot >= 13:
            label = "Deep threat"
        elif mid >= 0.40:
            label = "Slot / middle of field" if pos == "WR" else "Seam / middle TE"
        elif short >= 0.65 and adot < 7:
            label = "Underneath / short area"
        else:
            label = "Outside / intermediate" if pos == "WR" else "Outside / flat TE"
        return {"label": label, "n": n, "adot": round(adot, 1),
                "mix": {z: round(float(sh[z]), 3) for z in RECV_ZONES}}

    def pass_profile(self, pid: str):
        sh, n = self._share(self.pass_cnt, pid, 30)
        if sh is None:
            return None
        adot = float(self.adot_pass.get(pid, np.nan))
        deep = sh["deep_out"] + sh["deep_mid"]
        scr = float(self.scramble.get(pid, 0) or 0)
        if deep >= 0.14 or adot >= 8.5:
            label = "Aggressive / deep passer"
        elif adot < 6.5:
            label = "Quick game / short passer"
        else:
            label = "Balanced passer"
        if scr >= 0.07:
            label += " + scrambler"
        return {"label": label, "n": n, "adot": round(adot, 1), "scramble_rate": round(scr, 3),
                "mix": {z: round(float(sh[z]), 3) for z in RECV_ZONES}}

    def rush_profile(self, pid: str):
        sh, n = self._share(self.rush_cnt, pid, 10)
        if sh is None:
            return None
        if sh["inside"] >= 0.55:
            label = "Inside / power runner"
        elif sh["outside"] >= 0.35:
            label = "Outside / perimeter runner"
        else:
            label = "Balanced / zone runner"
        return {"label": label, "n": n, "mix": {z: round(float(sh[z]), 3) for z in RUSH_ZONES}}

    # ---- defense rank vs a profile ----------------------------------------------
    def rank_vs(self, kind: str, mix: dict, metric: str, defense: str):
        tab = self.rush_def if kind == "rush" else self.recv_def  # "pass" uses target zones
        rates = tab[metric]
        lg = tab[metric + "_lg"]
        zones = list(mix.keys())
        w = pd.Series(mix)[zones]
        scores = rates[zones].mul(w, axis=1).sum(axis=1)
        if defense not in scores.index:
            return None
        lg_score = float((lg[zones] * w).sum())
        ranks = scores.rank(ascending=True, method="min")  # most allowed = 32
        # per-zone view for the UI
        zone_rows = []
        zr = rates[zones].rank(ascending=True, method="min")
        for z in zones:
            zone_rows.append({"zone": z, "label": ZONE_LABELS[z], "share": round(float(mix[z]), 3),
                              "def_rate": round(float(rates.loc[defense, z]), 3),
                              "lg_rate": round(float(lg[z]), 3),
                              "rank": int(zr.loc[defense, z])})
        return {"rank": int(ranks[defense]), "value": round(float(scores[defense]), 3),
                "lg": round(lg_score, 3), "n_teams": int(len(scores)), "zones": zone_rows}


# prop -> (profile kind, metric) for defense-vs-playstyle
PROP_STYLE = {
    "rec_yds": ("recv", "yds"), "receptions": ("recv", "catch"),
    "pass_yds": ("pass", "yds"), "pass_tds": ("pass", "td"),
    "rush_yds": ("rush", "yds"), "rush_att": ("rush", "epa"),
}
STYLE_METRIC_LABEL = {"yds": "yards per target/carry allowed", "catch": "catch rate allowed",
                      "td": "TD rate allowed", "epa": "EPA allowed"}
