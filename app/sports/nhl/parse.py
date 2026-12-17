"""Turn cached NHL API games into tables.

games    one row per game: score, shots, how it ended
shots    every unblocked attempt (shot on goal, miss, goal) with location and context
states   seconds each team spent at even strength / power play / shorthanded / net empty
skaters  one row per skater-game (box score + time on ice by strength + attempts + xG)
goalies  one row per goalie-game
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

ATTEMPT = {"shot-on-goal", "missed-shot", "goal"}


def _sec(t: str) -> int:
    m, s = t.split(":")
    return int(m) * 60 + int(s)


def _state(code: str, home: bool) -> tuple[str, bool]:
    """Strength from the shooting / owning team's point of view, and whether the
    opponent's net is empty. situationCode = away goalie, away skaters, home skaters, home goalie."""
    if not code or len(code) != 4:
        return "EV", False
    ag, ask, hsk, hg = (int(c) for c in code)
    mine, theirs = (hsk, ask) if home else (ask, hsk)
    opp_goalie = ag if home else hg
    own_goalie = hg if home else ag
    # an extra attacker for a pulled goalie is not a power play
    mine_adj = mine - (1 if own_goalie == 0 else 0)
    theirs_adj = theirs - (1 if opp_goalie == 0 else 0)
    st = "EV" if mine_adj == theirs_adj else ("PP" if mine_adj > theirs_adj else "SH")
    return st, opp_goalie == 0


def parse_game(gid: int, g: dict):
    pbp, box = g["pbp"], g["box"]
    H, A = pbp["homeTeam"], pbp["awayTeam"]
    hid, aid = H["id"], A["id"]
    tm = {hid: H["abbrev"], aid: A["abbrev"]}
    roster = {r["playerId"]: r for r in pbp.get("rosterSpots", [])}
    date = pbp["gameDate"]
    plays = sorted(pbp["plays"], key=lambda p: p["sortOrder"])

    shots, last_att = [], {}
    st_sec = {(t, k): 0.0 for t in (hid, aid) for k in ("EV", "PP", "SH", "EN_FOR", "EN_AGST")}
    pp_opp = {hid: 0, aid: 0}
    prev_t, prev_code, prev_per, prev_state = None, None, None, {hid: "EV", aid: "EV"}
    for p in plays:
        per = p["periodDescriptor"]["number"]
        ptype = p["periodDescriptor"].get("periodType", "REG")
        if ptype == "SO":
            continue
        t = (per - 1) * 1200 + _sec(p.get("timeInPeriod", "00:00"))
        code = p.get("situationCode")
        if prev_t is not None and prev_code and per == prev_per and t > prev_t:
            dt_ = t - prev_t
            for team, home in ((hid, True), (aid, False)):
                s, opp_empty = _state(prev_code, home)
                _, own_empty = _state(prev_code, not home)
                st_sec[(team, s)] += dt_
                if opp_empty:
                    st_sec[(team, "EN_FOR")] += dt_
                if own_empty:
                    st_sec[(team, "EN_AGST")] += dt_
        if code:
            for team, home in ((hid, True), (aid, False)):
                s, _ = _state(code, home)
                if s == "PP" and prev_state[team] != "PP" and ptype == "REG":
                    pp_opp[team] += 1
                prev_state[team] = s
        prev_t, prev_code, prev_per = t, code or prev_code, per

        k = p["typeDescKey"]
        if k not in ATTEMPT:
            continue
        d = p.get("details", {})
        team = d.get("eventOwnerTeamId")
        if team not in tm or d.get("xCoord") is None:
            continue
        home = team == hid
        st, opp_empty = _state(code, home)
        own_empty = _state(code, not home)[1]
        side = p.get("homeTeamDefendingSide")
        x, y = d["xCoord"], d["yCoord"]
        if side in ("left", "right"):
            # home defends `side`, so it attacks the other end
            net_x = (-89 if side == "right" else 89) if home else (89 if side == "right" else -89)
        else:
            net_x = 89 if x >= 0 else -89
        dist = math.hypot(x - net_x, y)
        ang = math.degrees(math.atan2(abs(y), max(abs(net_x - x), 0.5)))
        if abs(x) > 89 and np.sign(x) == np.sign(net_x):
            ang = 90.0
        prev = last_att.get(per)
        reb = prev is not None and prev[0] == team and 0 <= t - prev[1] <= 3
        last_att[per] = (team, t)
        shooter = d.get("scoringPlayerId") if k == "goal" else d.get("shootingPlayerId")
        shots.append({
            "game_id": gid, "date": date, "team": tm[team], "opp": tm[hid if team == aid else aid], "home": home,
            "period": per, "ot": ptype == "OT", "t": t, "state": st, "empty_net": bool(opp_empty), "own_empty": bool(own_empty),
            "shooter": shooter, "goalie": d.get("goalieInNetId"),
            "goal": k == "goal", "sog": k in ("goal", "shot-on-goal"), "dist": dist, "angle": ang,
            "type": d.get("shotType") or "other", "rebound": reb,
            "a1": d.get("assist1PlayerId"), "a2": d.get("assist2PlayerId"),
        })

    outcome = (pbp.get("gameOutcome") or {}).get("lastPeriodType", "REG")
    game = {"game_id": gid, "date": date, "home": tm[hid], "away": tm[aid],
            "home_goals": H.get("score"), "away_goals": A.get("score"),
            "home_sog": H.get("sog"), "away_sog": A.get("sog"), "outcome": outcome}
    states = []
    for team in (hid, aid):
        o = aid if team == hid else hid
        states.append({"game_id": gid, "date": date, "team": tm[team], "opp": tm[o], "home": team == hid,
                       **{f"sec_{k}": st_sec[(team, k)] for k in ("EV", "PP", "SH", "EN_FOR", "EN_AGST")},
                       "pp_opp": pp_opp[team], "pk_opp": pp_opp[o]})

    toi = {r["playerId"]: r for r in g.get("toi", [])}
    sk, gk = [], []
    pg = box["playerByGameStats"]
    for side, team in (("homeTeam", hid), ("awayTeam", aid)):
        o = aid if team == hid else hid
        for grp in ("forwards", "defense"):
            for r in pg[side].get(grp, []):
                pid = r["playerId"]
                tt = toi.get(pid, {})
                total = _sec(r.get("toi", "0:00"))
                sk.append({"game_id": gid, "date": date, "player_id": pid, "name": _name(roster.get(pid), r),
                           "pos": "D" if grp == "defense" else "F", "pos_code": r.get("position"),
                           "team": tm[team], "opp": tm[o], "home": team == hid,
                           "goals": r.get("goals", 0), "assists": r.get("assists", 0), "points": r.get("points", 0),
                           "sog": r.get("sog", 0), "ppg": r.get("powerPlayGoals", 0), "blocks": r.get("blockedShots", 0),
                           "hits": r.get("hits", 0), "pim": r.get("pim", 0), "toi": total / 60,
                           "toi_ev": tt.get("evTimeOnIce", total) / 60, "toi_pp": tt.get("ppTimeOnIce", 0) / 60,
                           "toi_sh": tt.get("shTimeOnIce", 0) / 60, "split": bool(tt)})
        for r in pg[side].get("goalies", []):
            secs = _sec(r.get("toi", "0:00"))
            if secs == 0:
                continue
            gk.append({"game_id": gid, "date": date, "player_id": r["playerId"], "name": _name(roster.get(r["playerId"]), r),
                       "team": tm[team], "opp": tm[o], "home": team == hid, "starter": bool(r.get("starter")),
                       "toi": secs / 60, "saves": r.get("saves", 0), "shots_against": r.get("shotsAgainst", 0),
                       "goals_against": r.get("goalsAgainst", 0), "decision": r.get("decision")})
    return game, shots, states, sk, gk


def _name(spot, r):
    if spot:
        return f"{spot['firstName']['default']} {spot['lastName']['default']}"
    return r.get("name", {}).get("default", str(r.get("playerId")))


def build_tables(raw: dict[int, dict]) -> dict[str, pd.DataFrame]:
    G, S, ST, SK, GK = [], [], [], [], []
    for gid in sorted(raw):
        g, s, st, sk, gk = parse_game(gid, raw[gid])
        G.append(g); S += s; ST += st; SK += sk; GK += gk
    out = {"games": pd.DataFrame(G), "shots": pd.DataFrame(S), "states": pd.DataFrame(ST),
           "skaters": pd.DataFrame(SK), "goalies": pd.DataFrame(GK)}
    for k, df in out.items():
        if len(df):
            df["date"] = pd.to_datetime(df["date"])
            df["season"] = df["game_id"] // 1000000
    # games where the stats API gave no EV/PP/SH split: use the player's usual share of his ice time
    sk = out["skaters"]
    if len(sk) and "split" in sk and not sk["split"].all():
        ok = sk[sk["split"]]
        tot = ok.groupby("player_id")["toi"].sum().clip(lower=1e-6)
        share = pd.DataFrame({c: ok.groupby("player_id")[c].sum() / tot for c in ("toi_pp", "toi_sh")})
        m = ~sk["split"]
        sh = share.reindex(sk.loc[m, "player_id"]).fillna(0).to_numpy()
        sk.loc[m, "toi_pp"] = sk.loc[m, "toi"].to_numpy() * sh[:, 0]
        sk.loc[m, "toi_sh"] = sk.loc[m, "toi"].to_numpy() * sh[:, 1]
        sk.loc[m, "toi_ev"] = sk.loc[m, "toi"] - sk.loc[m, "toi_pp"] - sk.loc[m, "toi_sh"]
    # per skater-game unblocked attempts and on-ice-independent shot counts by strength
    s = out["shots"]
    if len(s):
        agg = s.groupby(["game_id", "shooter", "state"]).size().unstack(fill_value=0)
        agg.columns = [f"att_{c}" for c in agg.columns]
        sk = out["skaters"].merge(agg, left_on=["game_id", "player_id"], right_index=True, how="left")
        for c in ("att_EV", "att_PP", "att_SH"):
            if c not in sk:
                sk[c] = 0
        sk[["att_EV", "att_PP", "att_SH"]] = sk[["att_EV", "att_PP", "att_SH"]].fillna(0)
        sk["att"] = sk[["att_EV", "att_PP", "att_SH"]].sum(axis=1)
        out["skaters"] = sk
    return out
