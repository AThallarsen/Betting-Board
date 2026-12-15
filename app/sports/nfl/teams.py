"""Team-level offense / defense metrics, ranks, betting records and a
simple matchup projection. Everything is computed from nflverse pbp +
schedules, using only games played BEFORE the requested week, so any past
week can be viewed exactly as it looked before kickoff.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# key, label, format, higher_is_better (for the OFFENSE; defense is inverted),
# category. higher_is_better=None means it is a style stat, not good/bad.
METRICS = [
    ("ppg", "Points / game", "1f", True, "Scoring"),
    ("pts_drive", "Points / drive", "2f", True, "Scoring"),
    ("rz_td", "Red zone TD %", "pct", True, "Scoring"),
    ("epa_play", "EPA / play", "3f", True, "Efficiency"),
    ("success", "Success rate", "pct", True, "Efficiency"),
    ("ypp", "Yards / play", "2f", True, "Efficiency"),
    ("third_down", "3rd down conv %", "pct", True, "Efficiency"),
    ("pass_epa", "EPA / dropback", "3f", True, "Passing"),
    ("pass_success", "Pass success rate", "pct", True, "Passing"),
    ("pass_ypg", "Pass yards / game", "1f", True, "Passing"),
    ("y_dropback", "Yards / dropback", "2f", True, "Passing"),
    ("comp_pct", "Completion %", "pct", True, "Passing"),
    ("cpoe", "CPOE", "1f", True, "Passing"),
    ("adot", "Avg depth of target", "1f", None, "Passing"),
    ("explosive_pass", "Explosive pass rate (20+)", "pct", True, "Passing"),
    ("sack_rate", "Sack rate", "pct", False, "Passing"),
    ("qb_hit_rate", "QB hit rate", "pct", False, "Passing"),
    ("rush_epa", "EPA / rush", "3f", True, "Rushing"),
    ("rush_success", "Rush success rate", "pct", True, "Rushing"),
    ("rush_ypg", "Rush yards / game", "1f", True, "Rushing"),
    ("ypc", "Yards / carry", "2f", True, "Rushing"),
    ("explosive_rush", "Explosive run rate (10+)", "pct", True, "Rushing"),
    ("to_pg", "Turnovers / game", "2f", False, "Ball security"),
    ("plays_pg", "Plays / game", "1f", None, "Tendencies"),
    ("pass_rate", "Pass rate", "pct", None, "Tendencies"),
    ("neutral_pass_rate", "Neutral-situation pass rate", "pct", None, "Tendencies"),
    ("proe", "Pass rate over expected", "pct", None, "Tendencies"),
]
METRIC_INFO = {m[0]: {"label": m[1], "fmt": m[2], "hib": m[3], "cat": m[4]} for m in METRICS}


def _scrimmage(pbp: pd.DataFrame) -> pd.DataFrame:
    p = pbp[(pbp["play_type"].isin(["pass", "run"]))
            & (pbp["two_point_attempt"].fillna(0) == 0)
            & ((pbp["pass"] == 1) | (pbp["rush"] == 1))
            & (pbp["qb_kneel"].fillna(0) == 0) & (pbp["qb_spike"].fillna(0) == 0)].copy()
    p["is_pass"] = p["qb_dropback"].fillna(0) == 1
    p["is_rush"] = (p["rush"] == 1) & ~p["is_pass"]
    p["is_att"] = (p["complete_pass"].fillna(0) + p["incomplete_pass"].fillna(0)
                   + p["interception"].fillna(0)) > 0
    p["neutral"] = (p["wp"].between(0.2, 0.8)) & (p["down"].isin([1, 2])) & \
                   (p["half_seconds_remaining"] > 120)
    return p


def _side_stats(p: pd.DataFrame, drives: pd.DataFrame, side: str,
                games: pd.Series, points: pd.Series) -> pd.DataFrame:
    g = p.groupby(side)
    pas = p[p["is_pass"]].groupby(side)
    rus = p[p["is_rush"]].groupby(side)
    att = p[p["is_att"]].groupby(side)
    out = pd.DataFrame({
        "games": games,
        "ppg": points / games,
        "epa_play": g["epa"].mean(),
        "success": g["success"].mean(),
        "ypp": g["yards_gained"].mean(),
        "plays_pg": g.size() / games,
        "pass_rate": g["is_pass"].mean(),
        "neutral_pass_rate": p[p["neutral"]].groupby(side)["is_pass"].mean(),
        "proe": g["pass_oe"].mean() / 100.0,
        "pass_epa": pas["epa"].mean(),
        "pass_success": pas["success"].mean(),
        "y_dropback": pas["yards_gained"].mean(),
        "pass_ypg": p[p["is_pass"]].groupby(side)["passing_yards"].sum() / games,
        "comp_pct": att["complete_pass"].mean(),
        "cpoe": att["cpoe"].mean(),
        "adot": att["air_yards"].mean(),
        "explosive_pass": (p[p["is_pass"]]["yards_gained"] >= 20).groupby(p[p["is_pass"]][side]).mean(),
        "sack_rate": pas["sack"].mean(),
        "qb_hit_rate": pas["qb_hit"].mean(),
        "rush_epa": rus["epa"].mean(),
        "rush_success": rus["success"].mean(),
        "ypc": rus["yards_gained"].mean(),
        "rush_ypg": rus["yards_gained"].sum() / games,
        "explosive_rush": (p[p["is_rush"]]["yards_gained"] >= 10).groupby(p[p["is_rush"]][side]).mean(),
        "to_pg": (g["interception"].sum() + g["fumble_lost"].sum()) / games,
    })
    third = p[p["down"] == 3].groupby(side)
    conv = third["third_down_converted"].sum()
    fail = third["third_down_failed"].sum()
    out["third_down"] = conv / (conv + fail)
    d = drives.groupby(side)
    out["pts_drive"] = d["pts"].mean()
    rz = drives[drives["drive_inside20"] == 1].groupby(side)
    out["rz_td"] = rz["td"].mean()
    return out


def team_table(pbp: pd.DataFrame, sched: pd.DataFrame, before_week: int) -> pd.DataFrame:
    """One row per team: off_<metric>, def_<metric>, plus ranks."""
    pbp = pbp[pbp["week"] < before_week]
    played = sched[(sched["week"] < before_week) & sched["home_score"].notna()]
    if pbp.empty or played.empty:
        return pd.DataFrame()
    p = _scrimmage(pbp)

    # drives: one row per (game, offense, drive)
    dr = pbp.dropna(subset=["posteam", "fixed_drive"]).groupby(
        ["game_id", "posteam", "fixed_drive"], as_index=False).agg(
        defteam=("defteam", "first"), result=("fixed_drive_result", "first"),
        drive_inside20=("drive_inside20", "max"))
    dr["td"] = (dr["result"] == "Touchdown").astype(float)
    dr["pts"] = dr["td"] * 7 + (dr["result"] == "Field goal") * 3.0

    home = played[["home_team", "home_score", "away_score"]].rename(
        columns={"home_team": "team", "home_score": "pf", "away_score": "pa"})
    away = played[["away_team", "away_score", "home_score"]].rename(
        columns={"away_team": "team", "away_score": "pf", "home_score": "pa"})
    tg = pd.concat([home, away]).groupby("team")
    games, pf, pa = tg.size(), tg["pf"].sum(), tg["pa"].sum()

    off = _side_stats(p, dr, "posteam", games, pf).add_prefix("off_")
    de = _side_stats(p, dr, "defteam", games, pa).add_prefix("def_")
    t = off.join(de, how="outer")
    t = t[t.index.notna()]
    for key, info in METRIC_INFO.items():
        hib = info["hib"]
        # Offense rank: 1 = best offense. Defense rank: 1 = best defense (allows least).
        asc_off = False if hib in (True, None) else True
        t[f"off_{key}_rank"] = t[f"off_{key}"].rank(ascending=asc_off, method="min")
        asc_def = True if hib in (True, None) else False
        if hib is None:
            asc_def = False  # style stat: rank 1 = highest value
        t[f"def_{key}_rank"] = t[f"def_{key}"].rank(ascending=asc_def, method="min")
    t["games"] = t["off_games"]
    return t


def _ats_rows(sched: pd.DataFrame, team: str, before_week: int) -> pd.DataFrame:
    s = sched[((sched["home_team"] == team) | (sched["away_team"] == team))
              & (sched["week"] < before_week) & sched["home_score"].notna()].copy()
    if s.empty:
        return s
    s["is_home"] = s["home_team"] == team
    s["opp"] = np.where(s["is_home"], s["away_team"], s["home_team"])
    s["pf"] = np.where(s["is_home"], s["home_score"], s["away_score"])
    s["pa"] = np.where(s["is_home"], s["away_score"], s["home_score"])
    s["margin"] = s["pf"] - s["pa"]
    # nflverse spread_line = expected HOME margin. Team's own spread (book style):
    s["team_spread"] = np.where(s["is_home"], -s["spread_line"], s["spread_line"])
    s["ats_margin"] = s["margin"] + s["team_spread"]
    s["ats"] = np.select([s["ats_margin"] > 0, s["ats_margin"] < 0], ["W", "L"], "P")
    s["ou"] = np.select([s["total"] > s["total_line"], s["total"] < s["total_line"]], ["O", "U"], "P")
    s["su"] = np.select([s["margin"] > 0, s["margin"] < 0], ["W", "L"], "T")
    return s.sort_values("week")


def _rec(series: pd.Series, a: str, b: str) -> str:
    c = series.value_counts()
    push = c.get("P", 0) + c.get("T", 0)
    r = f"{c.get(a, 0)}-{c.get(b, 0)}"
    return r + (f"-{push}" if push else "")


def team_betting_profile(sched: pd.DataFrame, team: str, before_week: int) -> dict:
    s = _ats_rows(sched, team, before_week)
    if s.empty:
        return {"record": "0-0", "ats": "0-0", "ou": "0-0", "last5": []}
    fav = s[s["team_spread"] < 0]
    dog = s[s["team_spread"] > 0]
    out = {
        "record": _rec(s["su"], "W", "L"),
        "ats": _rec(s["ats"], "W", "L"),
        "ou": _rec(s["ou"], "O", "U"),
        "home_ats": _rec(s[s["is_home"]]["ats"], "W", "L"),
        "away_ats": _rec(s[~s["is_home"]]["ats"], "W", "L"),
        "fav_ats": _rec(fav["ats"], "W", "L"),
        "dog_ats": _rec(dog["ats"], "W", "L"),
        "home_su": _rec(s[s["is_home"]]["su"], "W", "L"),
        "away_su": _rec(s[~s["is_home"]]["su"], "W", "L"),
        "avg_margin": round(float(s["margin"].mean()), 1),
        "avg_ats_margin": round(float(s["ats_margin"].mean()), 1),
        "avg_total": round(float(s["total"].mean()), 1),
        "last5_ats": "".join(s["ats"].tail(5)),
        "last5_ou": "".join(s["ou"].tail(5)),
        "games": [],
    }
    for _, r in s.iloc[::-1].iterrows():
        out["games"].append({
            "week": int(r["week"]), "opp": r["opp"], "home": bool(r["is_home"]),
            "score": f"{int(r['pf'])}-{int(r['pa'])}", "su": r["su"],
            "spread": _num(r["team_spread"]), "ats": r["ats"],
            "total_line": _num(r["total_line"]), "total": _num(r["total"]), "ou": r["ou"],
        })
    return out


def _num(x):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return None
    return float(x)


def ml_to_prob(ml):
    if ml is None or pd.isna(ml):
        return None
    ml = float(ml)
    return 100 / (ml + 100) if ml > 0 else -ml / (-ml + 100)


def market(game: pd.Series) -> dict:
    """Vegas numbers from the nflverse schedule, plus derived values."""
    spread, total = _num(game.get("spread_line")), _num(game.get("total_line"))
    out = {
        "home_spread": -spread if spread is not None else None,
        "away_spread": spread,
        "total": total,
        "home_ml": _num(game.get("home_moneyline")),
        "away_ml": _num(game.get("away_moneyline")),
        "home_implied": None, "away_implied": None,
        "home_win_prob": None, "away_win_prob": None,
        "home_spread_odds": _num(game.get("home_spread_odds")), "away_spread_odds": _num(game.get("away_spread_odds")),
        "over_odds": _num(game.get("over_odds")), "under_odds": _num(game.get("under_odds")),
    }
    if spread is not None and total is not None:
        out["home_implied"] = round((total + spread) / 2, 1)
        out["away_implied"] = round((total - spread) / 2, 1)
    hp, ap = ml_to_prob(game.get("home_moneyline")), ml_to_prob(game.get("away_moneyline"))
    if hp and ap:  # remove the vig
        out["home_win_prob"] = round(hp / (hp + ap), 3)
        out["away_win_prob"] = round(ap / (hp + ap), 3)
    return out


HOME_FIELD = 1.5


def projection(t: pd.DataFrame, home: str, away: str) -> dict | None:
    """Simple, transparent model: each team's expected points =
    league avg * (offense pts/drive vs league) * (opp defense pts/drive allowed vs league)
    * expected drives, blended 50/50 with an EPA-based estimate; + home field."""
    if t.empty or home not in t.index or away not in t.index:
        return None
    lg_ppd = t["off_pts_drive"].mean()
    lg_ppg = t["off_ppg"].mean()
    lg_epa_off = t["off_epa_play"].mean()
    plays = (t.loc[home, "off_plays_pg"] + t.loc[away, "off_plays_pg"]
             + t.loc[home, "def_plays_pg"] + t.loc[away, "def_plays_pg"]) / 4

    def pts(o, d):
        ppd = t.loc[o, "off_pts_drive"] * t.loc[d, "def_pts_drive"] / lg_ppd
        a = lg_ppg * ppd / lg_ppd
        # ~1 EPA ~= 1 point: league ppg + (offense edge + defense edge) * plays
        delta = (t.loc[o, "off_epa_play"] - lg_epa_off) + (t.loc[d, "def_epa_play"] - lg_epa_off)
        b = lg_ppg + delta * plays * 0.8
        return (a + b) / 2

    h = pts(home, away) + HOME_FIELD / 2
    a = pts(away, home) - HOME_FIELD / 2
    return {"home_pts": round(h, 1), "away_pts": round(a, 1),
            "home_spread": round(-(h - a), 1), "total": round(h + a, 1)}


def metric_payload(t: pd.DataFrame, team: str, side: str) -> dict:
    row = t.loc[team]
    out = {}
    for key in METRIC_INFO:
        v = row.get(f"{side}_{key}")
        out[key] = {"v": _num(v), "rank": _num(row.get(f"{side}_{key}_rank"))}
    return out


def league_avgs(t: pd.DataFrame) -> dict:
    return {k: _num(t[f"off_{k}"].mean()) for k in METRIC_INFO}
