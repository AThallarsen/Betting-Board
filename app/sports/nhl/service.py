"""Builds the NHL site payloads (shaped like the NFL ones so the front end works
the same way). Everything for a given day uses only games before that day."""
from __future__ import annotations

import datetime as dt
import logging
import math
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from . import data, model, odds, parse, xg

log = logging.getLogger(__name__)
ET = ZoneInfo("America/New_York")

PROP_TYPES = {
    "sog": {"label": "Shots on Goal", "ladder": [1, 2, 3, 4, 5, 6]},
    "points": {"label": "Points", "ladder": [1, 2, 3]},
    "goals": {"label": "Goals", "ladder": [1, 2]},
    "assists": {"label": "Assists", "ladder": [1, 2]},
    "saves": {"label": "Goalie Saves", "ladder": [18, 20, 22, 24, 26, 28, 30, 32, 35]},
}
METRICS = [  # key, label, category, format, higher-is-better (None = tendency)
    ("gpg", "Goals / game", "Scoring", "2f", True),
    ("sog_pg", "Shots on goal / game", "Shots", "1f", True),
    ("att60", "Unblocked attempts / 60 (5v5-ish)", "Shots", "1f", True),
    ("xg60", "Expected goals / 60 (even strength)", "Shot quality", "2f", True),
    ("xg_att", "xG per attempt", "Shot quality", "3f", True),
    ("hd_pg", "Slot attempts / game (<20 ft)", "Shot quality", "1f", True),
    ("sh_pct", "Shooting % (goals / shots on goal)", "Finishing", "pct", True),
    ("gax", "Goals minus xG / game", "Finishing", "2f", True),
    ("pp_pct", "Power play % / penalty kill goals against %", "Special teams", "pct", True),
    ("pp_pg", "Power plays / game", "Special teams", "2f", True),
    ("ppxg", "Power-play xG / 60", "Special teams", "2f", True),
]


def et_today() -> dt.date:
    return dt.datetime.now(ET).date()


class NHLService:
    def __init__(self, today: dt.date | None = None):
        self.today = today or et_today()
        self.season = data.season_id(self.today)

    # ------------------------------------------------------------ loading
    def load(self):
        prev = self.season - 10001
        self.sched_prev = data.schedule(prev)
        self.sched = data.schedule(self.season)
        done = [g["game_id"] for g in self.sched_prev + self.sched if g["state"] in data.DONE]
        raw = data.load_games(done)
        self.T = parse.build_tables(raw)
        # xG model: fit on last season only (never on the games it judges)
        s = self.T["shots"]
        self.xg_w = xg.fit(s[s["season"] == prev // 10000])
        s["xg"] = xg.predict(self.xg_w, s)
        cur = self.season // 10000
        self.cur = {k: v[v["season"] == cur] for k, v in self.T.items()}
        self.odds_now = data.partner_odds()
        self.shape_pairs = odds.shape_pairs(self.cur["skaters"], self.cur["goalies"])
        log.info("NHL loaded: %d games this season, %d last season", len(self.cur["games"]),
                 (self.T["games"]["season"] == prev // 10000).sum())

    def days(self) -> list[dict]:
        """Every date with games this season up to the next game day after today."""
        by = {}
        for g in self.sched:
            by.setdefault(g["date"], []).append(g)
        dates = sorted(by)
        upcoming = [d for d in dates if d >= self.today.isoformat()]
        last = upcoming[0] if upcoming else dates[-1]
        # include tomorrow too if today has games
        if upcoming and upcoming[0] == self.today.isoformat() and len(upcoming) > 1:
            last = upcoming[1]
        out = []
        for d in dates:
            if d > last:
                break
            if not any(g["state"] in data.DONE for g in by[d]) and d < self.today.isoformat():
                continue
            lab = dt.date.fromisoformat(d).strftime("%a %b %-d")
            out.append({"week": d, "label": f"{lab} · {len(by[d])} games", "games": by[d]})
        return out

    def current_day(self, days) -> str:
        t = self.today.isoformat()
        future = [d["week"] for d in days if d["week"] >= t]
        return future[0] if future else days[-1]["week"]

    # ------------------------------------------------------------ team stats (before date)
    def team_stats(self, date) -> dict:
        d = pd.Timestamp(date)
        g = self.cur["games"][self.cur["games"]["date"] < d]
        st = self.cur["states"][self.cur["states"]["date"] < d]
        sh = self.cur["shots"][self.cur["shots"]["date"] < d]
        out = {}
        for team in sorted(set(g["home"]) | set(g["away"])):
            gh, ga = g[g["home"] == team], g[g["away"] == team]
            gp = len(gh) + len(ga)
            if not gp:
                continue
            gf = gh["home_goals"].sum() + ga["away_goals"].sum()
            gag = gh["away_goals"].sum() + ga["home_goals"].sum()
            sf = gh["home_sog"].sum() + ga["away_sog"].sum()
            sa = gh["away_sog"].sum() + ga["home_sog"].sum()
            s = st[st["team"] == team]
            ev_m, pp_m, sh_m = s["sec_EV"].sum() / 60, s["sec_PP"].sum() / 60, s["sec_SH"].sum() / 60
            f = sh[(sh["team"] == team) & ~sh["empty_net"]]
            a = sh[(sh["opp"] == team) & ~sh["empty_net"]]
            fe, ae = f[f["state"] == "EV"], a[a["state"] == "EV"]
            fp, ap = f[f["state"] == "PP"], a[a["state"] == "PP"]
            off = {
                "gpg": gf / gp, "sog_pg": sf / gp, "att60": len(fe) / max(ev_m, 1) * 60, "xg60": fe["xg"].sum() / max(ev_m, 1) * 60,
                "xg_att": fe["xg"].mean() if len(fe) else None, "hd_pg": (f["dist"] < 20).sum() / gp,
                "sh_pct": f["goal"].sum() / max(f["sog"].sum(), 1), "gax": (f["goal"].sum() - f["xg"].sum()) / gp,
                "pp_pct": fp["goal"].sum() / max(s["pp_opp"].sum(), 1), "pp_pg": s["pp_opp"].sum() / gp,
                "ppxg": fp["xg"].sum() / max(pp_m, 1) * 60,
            }
            de = {
                "gpg": gag / gp, "sog_pg": sa / gp, "att60": len(ae) / max(ev_m, 1) * 60, "xg60": ae["xg"].sum() / max(ev_m, 1) * 60,
                "xg_att": ae["xg"].mean() if len(ae) else None, "hd_pg": (a["dist"] < 20).sum() / gp,
                "sh_pct": a["goal"].sum() / max(a["sog"].sum(), 1), "gax": (a["goal"].sum() - a["xg"].sum()) / gp,
                "pp_pct": ap["goal"].sum() / max(s["pk_opp"].sum(), 1), "pp_pg": s["pk_opp"].sum() / gp,
                "ppxg": ap["xg"].sum() / max(sh_m, 1) * 60,
            }
            out[team] = {"off": off, "def": de, "games": gp}
        # ranks: 1 = best for that unit (offense: highest; defense: allows least)
        for key, _, _, _, hib in METRICS:
            for side in ("off", "def"):
                vals = {t: v[side][key] for t, v in out.items() if v[side][key] is not None}
                desc = (side == "off") == bool(hib) if hib is not None else True
                order = sorted(vals, key=lambda t: -vals[t] if desc else vals[t])
                for r, t in enumerate(order, 1):
                    out[t][side][key] = {"v": vals[t], "rank": r}
                for t in out:
                    if not isinstance(out[t][side][key], dict):
                        out[t][side][key] = {"v": None, "rank": None}
        return out

    def league_avgs(self, ts):
        return {k: float(np.mean([v["off"][k]["v"] for v in ts.values() if v["off"][k]["v"] is not None])) if ts else None
                for k, *_ in METRICS}

    # ------------------------------------------------------------ market
    def market(self, g) -> dict:
        m = self.odds_now.get(g["game_id"]) if g["state"] in ("FUT", "PRE") else None
        m = m or self.archived_odds.get(str(g["game_id"]))
        if not m:
            return {k: None for k in ("home_ml", "away_ml", "home_win_prob", "away_win_prob", "home_spread", "away_spread",
                                      "home_pl_odds", "away_pl_odds", "total", "over", "under", "book")}
        out = dict(m)
        if m.get("home_ml") is not None and m.get("away_ml") is not None:
            ph, pa = _imp(m["home_ml"]), _imp(m["away_ml"])
            out["home_win_prob"], out["away_win_prob"] = ph / (ph + pa), pa / (ph + pa)
        else:
            out["home_win_prob"] = out["away_win_prob"] = None
        out["home_spread"], out["away_spread"] = m.get("home_pl"), m.get("away_pl")
        return out

    # ------------------------------------------------------------ one day
    def build_day(self, day: dict, n: int):
        date = day["week"]
        inp = model.Inputs(self.T, self.xg_w, date)
        ts = self.team_stats(date)
        lg = self.league_avgs(ts)
        games_out, details, players = [], {}, []
        sk_cur = self.cur["skaters"]
        gk_cur = self.cur["goalies"]
        dvp = self._dvp(date)
        zones = self._zones(date)
        sit = self._sit(date)
        for g in day["games"]:
            home, away = g["home"], g["away"]
            if home not in inp.teams or away not in inp.teams:
                continue
            res = model.simulate(inp, home, away, n=n, seed=int(g["game_id"]) % 100000, date=date)
            mk = self.market(g)
            done = self.cur["games"][self.cur["games"]["game_id"] == g["game_id"]]
            hs = int(done["home_goals"].iloc[0]) if len(done) else None
            as_ = int(done["away_goals"].iloc[0]) if len(done) else None
            outcome = done["outcome"].iloc[0] if len(done) else None
            summ = self._summary(res, mk, inp, home, away)
            rec = {"game_id": str(g["game_id"]), "week": date, "start": g["start"], "home": home, "away": away,
                   "home_record": self._record(home, date), "away_record": self._record(away, date),
                   "home_score": hs, "away_score": as_, "outcome": outcome, "venue": g.get("venue"),
                   "market": mk, "sim": {k: v for k, v in summ.items() if k not in ("players", "log", "goalies")},
                   "ctx": self._ctx(home, away, date, summ)}
            games_out.append(rec)
            det = dict(rec)
            det["sim"] = summ
            det["teams"] = {t: {**ts.get(t, {"off": {}, "def": {}, "games": 0}),
                                "weekly": self._trend(t, date), "betting": self._form(t, date)} for t in (away, home)}
            det["metrics"] = [{"key": k, "label": l, "cat": c, "fmt": f, "hib": h} for k, l, c, f, h in METRICS]
            det["league"] = lg
            det["edges"] = self._edges(ts, home, away)
            det["head_to_head"] = self._h2h(home, away, date)
            det["rest"] = {t: self._rest(t, date) for t in (away, home)}
            details[rec["game_id"]] = det
            players += self._players(res, inp, g, date, sk_cur, gk_cur, dvp, zones, ts, summ, sit)
        props = {"week": date, "prop_types": PROP_TYPES, "sim_n": n,
                 "games": [{"game_id": r["game_id"], "label": f"{r['away']} @ {r['home']}"} for r in games_out],
                 "players": players,
                 "rough_shape": odds.shape_tables(self.shape_pairs, date)}
        ranks = {"metrics": [{"key": k, "label": l, "cat": c, "fmt": f, "hib": h} for k, l, c, f, h in METRICS],
                 "teams": [{"team": t, **v} for t, v in sorted(ts.items())]}
        return games_out, props, details, ranks

    # ------------------------------------------------------------ helpers
    def _summary(self, res, mk, inp, home, away):
        h, a = res["home"], res["away"]
        n = len(h)
        margin, tot = h - a, h + a
        hsp = mk.get("home_spread")
        if hsp is None:  # no market: favorite -1.5
            hsp = -1.5 if (h > a).mean() >= 0.5 else 1.5
        home_cover = float((margin + hsp > 0).mean())
        line = mk.get("total")
        if line is None:
            line = 5.5 if np.median(tot) <= 5.5 else 6.5
        out = {
            "n": n, "home_pts": round(float(h.mean()), 2), "away_pts": round(float(a.mean()), 2),
            "home_win": float((h > a).mean()), "away_win": float((a > h).mean()),
            "spread": float(hsp), "home_cover": home_cover, "away_cover": 1 - home_cover,
            "total": round(float(tot.mean()), 2), "total_line": line,
            "over": float((tot > line).mean()), "under": float((tot < line).mean()),
            "ot": float(res["ot"].mean()), "so": float(res["so"].mean()),
            "reg_home": float(((h > a) & ~res["ot"]).mean()), "reg_away": float(((a > h) & ~res["ot"]).mean()),
            "reg_tie": float(res["ot"].mean()),
            "home_team_total": _ladder(h, [2.5, 3.5]), "away_team_total": _ladder(a, [2.5, 3.5]),
            "totals": {str(x): float((tot > x).mean()) for x in (4.5, 5.5, 6.5, 7.5)},
            "hist_margin": [int(((margin == k)).sum()) for k in range(-8, 9)],
            "hist_total": [int((tot == k).sum()) for k in range(0, 16)],
        }
        # goalie scenarios: results by which goalies started
        gh_ids, gh_pick, gh_pr = res["goalie_h"]
        ga_ids, ga_pick, ga_pr = res["goalie_a"]
        scen = []
        for i, gid in enumerate(gh_ids):
            for j, aid in enumerate(ga_ids):
                m = (gh_pick == i) & (ga_pick == j)
                if m.sum() < max(30, n * 0.03):
                    continue
                scen.append({"home_g": _gname(inp, gid), "away_g": _gname(inp, aid), "share": float(m.mean()),
                             "home_win": float((h[m] > a[m]).mean()), "total": round(float(tot[m].mean()), 2)})
        out["goalies"] = {"home": [{"name": _gname(inp, g), "id": g, "prob": float(p_), **_ginfo(inp, g)} for g, p_ in zip(gh_ids, gh_pr)],
                          "away": [{"name": _gname(inp, g), "id": g, "prob": float(p_), **_ginfo(inp, g)} for g, p_ in zip(ga_ids, ga_pr)],
                          "scenarios": sorted(scen, key=lambda s: -s["share"])}
        # player averages
        pl = []
        for side, team in (("h", home), ("a", away)):
            P = res["players"][side]
            for j, pid in enumerate(P["ids"]):
                x = inp.players[pid]
                pl.append({"name": x["name"], "team": team, "pos": x["pos"], "sog": float(P["sog"][:, j].mean()),
                           "goals": float(P["goals"][:, j].mean()), "assists": float(P["assists"][:, j].mean()),
                           "points": float((P["goals"][:, j] + P["assists"][:, j]).mean()),
                           "g_prob": float((P["goals"][:, j] > 0).mean())})
        out["players"] = sorted(pl, key=lambda r: -r["points"])
        out["log"] = self._sim_log(res, inp, home, away)
        return out

    def _sim_log(self, res, inp, home, away):
        P = res["players"]
        ev = []
        for e in P["sim0"]:
            side = "h" if e["side"] == 0 else "a"
            ids = P[side]["ids"]
            ev.append(("shot", e["t"], e, side, ids))
        for e in res.get("pen0", []):
            ev.append(("pen", e["t"], e, "h" if e["side"] == 0 else "a", None))
        ev.sort(key=lambda x: x[1])
        hs = as_ = 0
        out = []
        team = {"h": home, "a": away}
        for kind, t, e, side, ids in ev:
            per = min(t // 1200 + 1, 4)
            clock = 1200 - (t % 1200) if per <= 3 else 300 - (t - 3600)
            clk = f"{int(clock) // 60}:{int(clock) % 60:02d}"
            if kind == "pen":
                out.append({"p": per, "clock": clk, "team": team[side], "text": "Minor penalty — 2:00 power play for the other side", "kind": "pen"})
                continue
            if not e["goal"] and not (e["sog"] and np.random.default_rng(t).random() < 0.25):
                continue
            who = inp.players[ids[e["who"]]]["name"] if ids else "?"
            if e["goal"]:
                if side == "h":
                    hs += 1
                else:
                    as_ += 1
                ast = [inp.players[ids[i]]["name"] for i in e["a"]]
                tag = {1: " (power play)", 2: " (shorthanded)"}.get(e["state"], "") + (" (empty net)" if e["en"] else "")
                txt = f"GOAL! {who}{tag}" + (f" — assists: {', '.join(ast)}" if ast else " — unassisted")
                out.append({"p": per, "clock": clk, "team": team[side], "text": txt, "kind": "goal", "score": f"{away} {as_} – {home} {hs}"})
            else:
                out.append({"p": per, "clock": clk, "team": team[side], "text": f"Shot by {who}, saved", "kind": "shot", "score": f"{away} {as_} – {home} {hs}"})
        fh, fa = int(res["home"][0]), int(res["away"][0])
        if res["so"][0]:
            out.append({"p": 5, "clock": "SO", "team": home if fh > fa else away, "text": "Wins the shootout", "kind": "goal"})
        for o in out:
            o.setdefault("score", None)
        out.append({"p": 5, "clock": "", "team": "", "text": f"Final: {away} {fa} – {home} {fh}" + (" (SO)" if res["so"][0] else " (OT)" if res["ot"][0] else ""), "kind": "final", "score": f"{away} {fa} – {home} {fh}"})
        return out

    def _record(self, team, date):
        g = self.cur["games"][self.cur["games"]["date"] < pd.Timestamp(date)]
        w = l = otl = 0
        for _, r in g[(g["home"] == team) | (g["away"] == team)].iterrows():
            mine = r["home_goals"] if r["home"] == team else r["away_goals"]
            theirs = r["away_goals"] if r["home"] == team else r["home_goals"]
            if mine > theirs:
                w += 1
            elif r["outcome"] in ("OT", "SO"):
                otl += 1
            else:
                l += 1
        return f"{w}-{l}-{otl}"

    def _ctx(self, home, away, date, summ):
        """Small per-game context used by the game-bet filters."""
        gl = summ.get("goalies") or {}
        top = lambda side: (gl.get(side) or [{}])[0]
        return {"rest_home": self._rest(home, date), "rest_away": self._rest(away, date),
                "g_home": top("home").get("name"), "gp_home": top("home").get("prob"),
                "g_away": top("away").get("name"), "gp_away": top("away").get("prob"),
                "form": {t: self._last15(t, date) for t in (home, away)}, "rk": self._ranks(date, (home, away))}

    def _last15(self, team, date):
        """Last 15 results before this date, newest first: [goals for, goals against, 1 if OT/SO]."""
        g = self.cur["games"]
        g = g[((g["home"] == team) | (g["away"] == team)) & (g["date"] < pd.Timestamp(date))].sort_values("date").tail(15)
        out = []
        for _, r in g.iloc[::-1].iterrows():
            h = r["home"] == team
            out.append([int(r["home_goals"] if h else r["away_goals"]), int(r["away_goals"] if h else r["home_goals"]),
                        int(r["outcome"] in ("OT", "SO"))])
        return out

    def _ranks(self, date, teams):
        """Season-to-date league ranks (1 = most goals for / fewest against / best win % and goal diff /
        highest-scoring games) for the given teams."""
        if not hasattr(self, "_rk_cache"):
            self._rk_cache = {}
        if date not in self._rk_cache:
            g = self.cur["games"]
            g = g[(g["date"] < pd.Timestamp(date)) & g["home_goals"].notna()]
            a = pd.DataFrame({"team": pd.concat([g["home"], g["away"]]),
                              "gf": pd.concat([g["home_goals"], g["away_goals"]]),
                              "ga": pd.concat([g["away_goals"], g["home_goals"]])})
            a["w"] = (a["gf"] > a["ga"]).astype(float)
            t = a.groupby("team").agg(gp=("gf", "size"), gf=("gf", "mean"), ga=("ga", "mean"), w=("w", "mean"))
            t["gd"], t["tot"] = t["gf"] - t["ga"], t["gf"] + t["ga"]
            rk = {}
            for team, r in t.iterrows():
                rk[team] = {"gp": int(r["gp"]), "gf": round(r["gf"], 2), "ga": round(r["ga"], 2), "tot": round(r["tot"], 2),
                            "w": round(r["w"], 3), "gd": round(r["gd"], 2)}
            n = len(t)
            for col, asc in (("gf", False), ("ga", True), ("w", False), ("gd", False), ("tot", False)):
                for team, v in t[col].rank(ascending=asc, method="min").items():
                    rk[team][f"{col}_rk"] = int(v)
            self._rk_cache[date] = (rk, n)
        rk, n = self._rk_cache[date]
        return {"n": n, **{t: rk.get(t) for t in teams}}

    def _rest(self, team, date):
        g = self.cur["games"]
        prev = g[((g["home"] == team) | (g["away"] == team)) & (g["date"] < pd.Timestamp(date))]["date"]
        return int((pd.Timestamp(date) - prev.max()).days) if len(prev) else None

    def _form(self, team, date):
        g = self.cur["games"][self.cur["games"]["date"] < pd.Timestamp(date)]
        rows = []
        for _, r in g[(g["home"] == team) | (g["away"] == team)].sort_values("date").iterrows():
            home = r["home"] == team
            mine = r["home_goals"] if home else r["away_goals"]
            theirs = r["away_goals"] if home else r["home_goals"]
            res = "W" if mine > theirs else ("OTL" if r["outcome"] in ("OT", "SO") else "L")
            rows.append({"date": r["date"].strftime("%b %-d"), "opp": r["away"] if home else r["home"], "home": home,
                         "score": f"{mine}-{theirs}", "su": res, "total": int(mine + theirs), "ot": r["outcome"]})
        if not rows:
            return {"record": "0-0-0", "games": []}
        df = pd.DataFrame(rows)
        rec = lambda d: f"{(d.su == 'W').sum()}-{(d.su == 'L').sum()}-{(d.su == 'OTL').sum()}"
        margins = [int(r["score"].split("-")[0]) - int(r["score"].split("-")[1]) for r in rows]
        return {"record": rec(df), "l10": rec(df.tail(10)), "home": rec(df[df.home]), "away": rec(df[~df.home]),
                "one_goal": rec(df[[abs(m) == 1 for m in margins]]), "ot_games": int(df.ot.isin(["OT", "SO"]).sum()),
                "over55": f"{(df.total > 5.5).sum()}-{(df.total < 5.5).sum()}", "over65": f"{(df.total > 6.5).sum()}-{(df.total < 6.5).sum()}",
                "avg_total": round(float(df.total.mean()), 2), "avg_margin": round(float(np.mean(margins)), 2),
                "cover15": f"{sum(m >= 2 for m in margins)}-{sum(m < 2 for m in margins)}",
                "last5": "".join("W" if x == "W" else "L" for x in df.su.tail(5)),
                "games": rows[::-1][:20]}

    def _trend(self, team, date):
        sh = self.cur["shots"][(self.cur["shots"]["date"] < pd.Timestamp(date)) & ~self.cur["shots"]["empty_net"]]
        f = sh[sh["team"] == team].groupby("game_id")["xg"].sum()
        a = sh[sh["opp"] == team].groupby("game_id")["xg"].sum()
        idx = sorted(set(f.index) | set(a.index))
        f, a = f.reindex(idx, fill_value=0), a.reindex(idx, fill_value=0)
        fr, ar = f.rolling(5, min_periods=1).mean(), a.rolling(5, min_periods=1).mean()
        return [{"week": i + 1, "off_epa": round(float(x), 2), "def_epa": round(float(y), 2)} for i, (x, y) in enumerate(zip(fr, ar))]

    def _edges(self, ts, home, away):
        out = []
        for o, d in ((away, home), (home, away)):
            if o not in ts or d not in ts:
                continue
            for k, lab, *_ in METRICS:
                orank, drank = ts[o]["off"][k]["rank"], ts[d]["def"][k]["rank"]
                if orank and drank:
                    out.append({"offense": o, "defense": d, "label": lab, "off_rank": orank, "def_rank": drank, "edge": drank - orank})
        return sorted(out, key=lambda e: -abs(e["edge"]))

    def _h2h(self, home, away, date):
        g = self.cur["games"][self.cur["games"]["date"] < pd.Timestamp(date)]
        m = g[((g["home"] == home) & (g["away"] == away)) | ((g["home"] == away) & (g["away"] == home))]
        return [{"week": r["date"].strftime("%b %-d"), "away": r["away"], "home": r["home"],
                 "score": f"{r['away_goals']}-{r['home_goals']}" + (f" ({r['outcome']})" if r["outcome"] != "REG" else "")}
                for _, r in m.iterrows()]

    def _dvp(self, date):
        """Per opponent and position group: stat allowed per game; ranks (32 = allows most)."""
        sk = self.cur["skaters"][self.cur["skaters"]["date"] < pd.Timestamp(date)]
        gk = self.cur["goalies"][self.cur["goalies"]["date"] < pd.Timestamp(date)]
        out = {}
        if sk.empty:
            return out
        gp = sk.groupby("opp")["game_id"].nunique()
        for pos in ("F", "D"):
            s = sk[sk["pos"] == pos].groupby("opp")[["sog", "goals", "assists", "points"]].sum().div(gp, axis=0)
            for k in ("sog", "goals", "assists", "points"):
                col = s[k].dropna()
                rk = col.rank(method="min")
                lgv = float(col.mean())
                for t in col.index:
                    out[(t, pos, k)] = {"rank": int(rk[t]), "val": round(float(col[t]), 2), "lg": round(lgv, 2), "n": len(col)}
        # saves: shots the goalie's opponent (the team he faces) takes per game
        g = self.cur["games"][self.cur["games"]["date"] < pd.Timestamp(date)]
        sf = pd.concat([g.rename(columns={"home": "t", "home_sog": "s"})[["t", "s"]], g.rename(columns={"away": "t", "away_sog": "s"})[["t", "s"]]])
        col = sf.groupby("t")["s"].mean()
        rk = col.rank(method="min")
        for t in col.index:
            out[(t, "G", "saves")] = {"rank": int(rk[t]), "val": round(float(col[t]), 1), "lg": round(float(col.mean()), 1), "n": len(col)}
        return out

    def _zones(self, date):
        """Opponent attempts allowed per game by shot zone (slot / mid / outside)."""
        sh = self.cur["shots"][(self.cur["shots"]["date"] < pd.Timestamp(date)) & ~self.cur["shots"]["empty_net"]]
        if sh.empty:
            return {}
        z = np.where(sh["dist"] < 20, "slot", np.where(sh["dist"] < 40, "mid", "outside"))
        sh = sh.assign(zone=z)
        gp = sh.groupby("opp")["game_id"].nunique()
        allowed = sh.groupby(["opp", "zone"]).size().unstack(fill_value=0).div(gp, axis=0)
        return {"allowed": allowed, "lg": allowed.mean(), "shots": sh}

    def _sit(self, date):
        """Situational matchup inputs (all from games before `date`): what each team allows at even strength
        and on the penalty kill, each skater's even-strength / power-play split of points and assists, and
        for goalies: save % by shot zone and each team's shots on goal for / against by zone."""
        d = pd.Timestamp(date)
        sh = self.cur["shots"][self.cur["shots"]["date"] < d]
        g = self.cur["games"][self.cur["games"]["date"] < d]
        if sh.empty or g.empty:
            return {}
        gp = pd.concat([g["home"], g["away"]]).value_counts()
        ne = sh[~sh["empty_net"]].assign(st=lambda x: x["state"].replace({"SH": "EV"}))
        xga = ne.groupby(["opp", "st"])["xg"].sum().unstack(fill_value=0).reindex(columns=["EV", "PP"], fill_value=0).div(gp, axis=0).dropna()
        ga = ne[ne["goal"]].groupby(["opp", "st"]).size().unstack(fill_value=0).reindex(columns=["EV", "PP"], fill_value=0).div(gp, axis=0).dropna()
        allowed = 0.5 * xga / xga.mean() + 0.5 * ga.reindex(xga.index).fillna(0) / ga.mean()
        # skater point / assist splits by state (scoring team's state; SH folded into EV)
        gl = sh[sh["goal"]].assign(st=lambda x: np.where(x["state"] == "PP", "PP", "EV"))
        a = pd.concat([gl[["a1", "st"]].rename(columns={"a1": "pid"}), gl[["a2", "st"]].rename(columns={"a2": "pid"})]).dropna()
        p_ = pd.concat([gl[["shooter", "st"]].rename(columns={"shooter": "pid"}), a])
        split = {k: v.groupby(["pid", "st"]).size().unstack(fill_value=0).reindex(columns=["EV", "PP"], fill_value=0)
                 for k, v in (("points", p_), ("assists", a))}
        pos = self.cur["skaters"].drop_duplicates("player_id").set_index("player_id")["pos"]
        prior = {}
        for k, v in split.items():
            vv = v.join(pos.rename("pos"), how="inner")
            prior[k] = (vv.groupby("pos")["PP"].sum() / vv.groupby("pos")[["EV", "PP"]].sum().sum(axis=1)).to_dict()
        # goalies: save % by zone over both seasons (shrunk to league), shots on goal by zone per game
        zf = lambda x: np.where(x["dist"] < 20, "slot", np.where(x["dist"] < 40, "mid", "outside"))
        allsh = self.T["shots"]
        allsh = allsh[(allsh["date"] < d) & allsh["sog"] & ~allsh["empty_net"] & allsh["goalie"].notna()]
        allsh = allsh.assign(zone=zf(allsh))
        gz = allsh.groupby(["goalie", "zone"]).agg(n=("goal", "size"), ga=("goal", "sum")).unstack(fill_value=0)
        lg_sv = 1 - allsh.groupby("zone")["goal"].mean()
        K = 150
        sv = {}
        for z in ("slot", "mid", "outside"):
            n_, ga_ = gz[("n", z)] if ("n", z) in gz else 0, gz[("ga", z)] if ("ga", z) in gz else 0
            sv[z] = (n_ - ga_ + K * lg_sv[z]) / (n_ + K)
        sv = pd.DataFrame(sv)
        cs = ne[ne["sog"]].assign(zone=zf)
        sog_for = cs.groupby(["team", "zone"]).size().unstack(fill_value=0).div(gp, axis=0).dropna()
        sog_ag = cs.groupby(["opp", "zone"]).size().unstack(fill_value=0).div(gp, axis=0).dropna()
        return {"xga": xga, "ga": ga, "allowed": allowed, "split": split, "prior": prior,
                "sv": sv, "lg_sv": lg_sv, "sog_for": sog_for, "sog_ag": sog_ag}

    def _sit_style(self, pid, pos, team, opp, key, sit):
        """'Vs style' for points / assists (even-strength vs power-play mix) and goalie saves (zone mix)."""
        if not sit:
            return None
        if key in ("points", "assists"):
            al = sit["allowed"]
            if opp not in al.index:
                return None
            sp = sit["split"][key]
            ev, pp = (sp.loc[pid, "EV"], sp.loc[pid, "PP"]) if pid in sp.index else (0, 0)
            k = 4
            pp_sh = (pp + k * sit["prior"][key].get(pos, 0.25)) / (ev + pp + k)
            share = pd.Series({"EV": 1 - pp_sh, "PP": pp_sh})
            rel = al[["EV", "PP"]] @ share.values
            rk = rel.rank(method="min")
            label = "Power-play producer" if pp_sh >= 0.4 else "Even-strength producer" if pp_sh <= 0.2 else "Balanced producer"
            src = sit["xga"]
            lab_s = {"EV": "Even strength", "PP": "Power play"}
            return {"rank": int(rk[opp]), "n_teams": len(rel), "label": label, "kind": "situation",
                    "metric": "expected + actual goals allowed per game at even strength and on the penalty kill",
                    "value": round(float(rel[opp]), 2), "lg": 1.0, "share_txt": f"of his {'assists' if key == 'assists' else 'points'}",
                    "rate_txt": "xG allowed / game",
                    "zones": [{"label": lab_s[s], "share": float(share[s]), "def_rate": float(src.loc[opp, s]), "lg_rate": float(src[s].mean()),
                               "rank": int(al[s].rank(method="min")[opp])} for s in ("EV", "PP")]}
        if key == "saves":
            sf, sa, sv = sit["sog_for"], sit["sog_ag"], sit["sv"]
            if opp not in sf.index or team not in sa.index:
                return None
            Z = ["slot", "mid", "outside"]
            gsv = sv.loc[pid, Z] if pid in sv.index else sit["lg_sv"][Z]
            lgf = sf[Z].mean()
            own = sa.loc[team, Z] / sa[Z].mean()                   # his team's defense, by zone
            exp = (sf[Z] * own.values) @ gsv.values                 # expected saves vs each opponent
            base = float((lgf * own) @ gsv.values)
            rk = exp.rank(method="min")
            top = (sf.loc[opp, Z] / lgf).idxmax()
            label = {"slot": "Net-front shooting team", "mid": "Mid-range shooting team", "outside": "Volume / point-shooting team"}[top]
            lab_z = {"slot": "Slot (<20 ft)", "mid": "Mid-range (20–40 ft)", "outside": "Outside (40+ ft)"}
            tot = float(sf.loc[opp, Z].sum())
            return {"rank": int(rk[opp]), "n_teams": len(exp), "label": label, "kind": "goalie",
                    "metric": "expected saves from the opponent's shots on goal by zone, his team's defense and his save % by zone",
                    "value": round(float(exp[opp] / base), 2), "lg": 1.0, "exp_saves": round(float(exp[opp]), 1),
                    "share_txt": f"of {opp}'s shots on goal", "rate_txt": "shots on goal / game",
                    "zones": [{"label": lab_z[z], "share": float(sf.loc[opp, z] / tot), "def_rate": float(sf.loc[opp, z]),
                               "lg_rate": float(lgf[z]), "rank": int(sf[z].rank(method="min")[opp]), "sv": round(float(gsv[z]), 3)} for z in Z]}
        return None

    def _style(self, pid, opp, key, zones, date):
        if not zones or key not in ("sog", "goals"):
            return None
        sh = zones["shots"]
        mine = sh[sh["shooter"] == pid]
        if len(mine) < 15:
            return None
        share = mine["zone"].value_counts(normalize=True).reindex(["slot", "mid", "outside"], fill_value=0)
        al, lg = zones["allowed"], zones["lg"]
        if opp not in al.index:
            return None
        rel = (al[["slot", "mid", "outside"]] / lg[["slot", "mid", "outside"]]) @ share.values
        rk = rel.rank(method="min")
        top = share.idxmax()
        label = {"slot": "Net-front / slot shooter", "mid": "Mid-range shooter", "outside": "Point / perimeter shooter"}[top]
        lab_z = {"slot": "Slot (<20 ft)", "mid": "Mid-range (20–40 ft)", "outside": "Outside (40+ ft)"}
        return {"rank": int(rk[opp]), "n_teams": len(rel), "label": label, "kind": "shots",
                "metric": "unblocked attempts allowed per game by zone", "value": round(float(rel[opp]), 2), "lg": 1.0,
                "zones": [{"label": lab_z[zz], "share": float(share[zz]), "def_rate": float(al.loc[opp, zz]), "lg_rate": float(lg[zz]),
                           "rank": int(al[zz].rank(method="min")[opp])} for zz in ("slot", "mid", "outside")]}

    def _players(self, res, inp, g, date, sk_cur, gk_cur, dvp, zones, ts, summ, sit=None):
        out = []
        d = pd.Timestamp(date)
        hist_sk = sk_cur[sk_cur["date"] < d]
        act = sk_cur[sk_cur["game_id"] == g["game_id"]].set_index("player_id")
        for side, team, opp, home in (("h", g["home"], g["away"], True), ("a", g["away"], g["home"], False)):
            P = res["players"][side]
            team_goals = summ["home_pts"] if home else summ["away_pts"]
            for j, pid in enumerate(P["ids"]):
                h = hist_sk[hist_sk["player_id"] == pid].sort_values("date")
                if len(h) < 1:
                    continue
                x = inp.players[pid]
                played = pid in act.index
                props, sim = {}, {}
                arrs = {"sog": P["sog"][:, j], "goals": P["goals"][:, j], "assists": P["assists"][:, j],
                        "points": P["goals"][:, j] + P["assists"][:, j]}
                for k, arr in arrs.items():
                    props[k] = {"log": [[r["date"].strftime("%-m/%-d"), r["opp"], int(r[k])] for _, r in h.tail(40).iterrows()],
                                "actual": int(act.loc[pid, k]) if played else None,
                                "dvp": dvp.get((opp, x["pos"], k)), "style": (self._style(pid, opp, k, zones, date) if k in ("sog", "goals")
                                          else self._sit_style(pid, x["pos"], team, opp, k, sit))}
                    sim[k] = _encode(arr)
                out.append({"id": int(pid), "name": x["name"], "pos": x["pos"], "team": team, "opp": opp, "home": home,
                            "game_id": str(g["game_id"]), "games": len(h),
                            "snap_l3": round(float(h["toi"].tail(3).mean()), 1), "toi_season": round(float(h["toi"].mean()), 1),
                            "pp_l3": round(float(h["toi_pp"].tail(3).mean()), 1),
                            "team_implied": round(team_goals, 2), "props": props, "sim": sim,
                            "profile": self._profile(pid, h, zones)})
            # goalies: saves for each plausible starter, conditional on him starting
            ids_, pick, pr = res["goalie_" + side]
            saves_all = res["players"]["a" if side == "h" else "h"]["opp_saves"]
            gl = gk_cur[(gk_cur["date"] < d) & gk_cur["starter"]]
            act_g = gk_cur[(gk_cur["game_id"] == g["game_id"]) & (gk_cur["team"] == team) & gk_cur["starter"]]
            for i, gid in enumerate(ids_):
                if gid is None or pr[i] < 0.12:
                    continue
                m = pick == i
                h = gl[gl["player_id"] == gid].sort_values("date")
                if len(h) < 2 or m.sum() < 50:
                    continue
                started = len(act_g) and int(act_g["player_id"].iloc[0]) == gid
                out.append({"id": int(gid), "name": _gname(inp, gid), "pos": "G", "team": team, "opp": opp, "home": home,
                            "game_id": str(g["game_id"]), "games": len(h), "start_prob": round(float(pr[i]), 3),
                            "snap_l3": None, "toi_season": None, "pp_l3": None, "team_implied": round(team_goals, 2),
                            "goalie_sv": round(float(h["saves"].sum() / max(h["shots_against"].sum(), 1)), 3),
                            "props": {"saves": {"log": [[r["date"].strftime("%-m/%-d"), r["opp"], int(r["saves"])] for _, r in h.tail(40).iterrows()],
                                                "actual": int(act_g["saves"].iloc[0]) if started else None,
                                                "dvp": dvp.get((opp, "G", "saves")),
                                                "style": self._sit_style(gid, "G", team, opp, "saves", sit)}},
                            "sim": {"saves": _encode(saves_all[m])}})
        return out

    def _profile(self, pid, h, zones):
        p = {"toi": round(float(h["toi"].mean()), 1), "toi_pp": round(float(h["toi_pp"].mean()), 1),
             "sog_pg": round(float(h["sog"].mean()), 2), "att_pg": round(float(h["att"].mean()), 2)}
        if zones:
            mine = zones["shots"][zones["shots"]["shooter"] == pid]
            if len(mine):
                p["xg_att"] = round(float(mine["xg"].mean()), 3)
                p["sh_pct"] = round(float(mine["goal"].sum() / max(mine["sog"].sum(), 1)), 3)
                p["xg_pg"] = round(float(mine["xg"].sum() / max(len(h), 1)), 3)
        return p

    # ------------------------------------------------------------ track record
    def track_record(self, day_payloads) -> dict:
        rows, games = [], []
        for games_out, P in day_payloads:
            for pl in P["players"]:
                if pl["games"] < 3:
                    continue
                for key, pr in pl["props"].items():
                    if pr["actual"] is None or key not in pl.get("sim", {}):
                        continue
                    vals = [x[2] for x in pr["log"]]
                    t = 0.5 if key in ("goals", "assists", "points") else max(math.floor(np.mean(vals[-10:])) + 0.5, 0.5)
                    ep = odds.rough_prob(P.get("rough_shape"), key, vals, t)
                    raw = min(max(_sim_prob(pl["sim"][key], t), 0.005), 0.995)
                    sp = odds.calibrate(P.get("sim_cal"), key, raw)
                    rows.append((key, ep, sp, float(pr["actual"] >= t), raw))
            for g in games_out:
                if g["home_score"] is None:
                    continue
                games.append(g)
        out = {"weeks": len(day_payloads), "props": {"n": len(rows)}, "games": {}}
        if rows:
            key, ep, sp, y, raw = (np.array(c) for c in zip(*rows))
            ep, sp, y, raw = (a.astype(float) for a in (ep, sp, y, raw))
            br = lambda a, m=slice(None): round(float(((a[m] - y[m]) ** 2).mean()), 4)
            e = sp - ep
            buckets = []
            for lo, hi, lab in [(-1, -0.1, "-10% or worse"), (-0.1, -0.03, "-10% to -3%"), (-0.03, 0.03, "about even"),
                                (0.03, 0.08, "+3% to +8%"), (0.08, 0.15, "+8% to +15%"), (0.15, 1, "+15% or better")]:
                m = (e >= lo) & (e < hi)
                if m.sum():
                    buckets.append({"label": lab, "n": int(m.sum()), "sim": float(sp[m].mean()), "hit": float(y[m].mean())})
            cal = []
            for lo in np.arange(0, 1, 0.1):
                m = (sp >= lo) & (sp < lo + 0.1)
                if m.sum() >= 20:
                    cal.append({"label": f"{lo * 100:.0f}-{lo * 100 + 10:.0f}%", "n": int(m.sum()), "sim": float(sp[m].mean()),
                                "rough": float(ep[m].mean()), "hit": float(y[m].mean())})
            out["props"] = {"n": len(rows), "brier_sim": br(sp), "brier_raw": br(raw), "brier_est": br(ep),
                            "buckets": buckets, "cal": cal,
                            "by_prop": [{"label": PROP_TYPES[k]["label"], "n": int((key == k).sum()),
                                         "brier_sim": br(sp, key == k), "brier_est": br(ep, key == k)}
                                        for k in PROP_TYPES if (key == k).sum()]}
        if games:
            hw = np.array([g["home_score"] > g["away_score"] for g in games], float)
            p = np.clip(np.array([g["sim"]["home_win"] for g in games]), 0.01, 0.99)
            tot = np.array([g["home_score"] + g["away_score"] for g in games], float)
            st = np.array([g["sim"]["total"] for g in games])
            mk = [(g["market"]["home_win_prob"], i) for i, g in enumerate(games) if g["market"].get("home_win_prob") is not None]
            pl = np.array([g["sim"]["home_cover"] for g in games])
            cov = np.array([(g["home_score"] - g["away_score"]) + g["sim"]["spread"] > 0 for g in games], float)
            over = np.array([g["sim"]["over"] for g in games])
            o_y = np.array([(g["home_score"] + g["away_score"]) > g["sim"]["total_line"] for g in games], float)
            calg = []
            fav = np.maximum(p, 1 - p)
            fav_won = np.where(p >= 0.5, hw, 1 - hw)
            for lo, hi in ((0.5, 0.55), (0.55, 0.6), (0.6, 0.65), (0.65, 0.7), (0.7, 1.0)):
                m = (fav >= lo) & (fav < hi)
                if m.sum():
                    calg.append({"label": f"{lo * 100:.0f}-{min(hi, 1) * 100:.0f}%", "n": int(m.sum()), "sim": float(fav[m].mean()), "hit": float(fav_won[m].mean())})
            out["games"] = {
                "n": len(games), "win_ll": round(float(-np.mean(hw * np.log(p) + (1 - hw) * np.log(1 - p))), 4),
                "win_ll_base": round(float(-np.mean(hw * np.log(hw.mean()) + (1 - hw) * np.log(1 - hw.mean()))), 4),
                "su": float(np.mean((p > 0.5) == (hw == 1))), "home_rate": float(hw.mean()),
                "mae_st": round(float(np.mean(np.abs(st - tot))), 2), "avg_total_sim": round(float(st.mean()), 2),
                "avg_total": round(float(tot.mean()), 2),
                "pl_brier": round(float(np.mean((pl - cov) ** 2)), 4), "ou_brier": round(float(np.mean((over - o_y) ** 2)), 4),
                "cal": calg, "n_market": len(mk),
            }
            if len(mk) >= 10:
                mp = np.clip(np.array([x for x, _ in mk]), 0.01, 0.99)
                idx = [i for _, i in mk]
                out["games"]["win_ll_market"] = round(float(-np.mean(hw[idx] * np.log(mp) + (1 - hw[idx]) * np.log(1 - mp))), 4)
                out["games"]["win_ll_sim_same"] = round(float(-np.mean(hw[idx] * np.log(p[idx]) + (1 - hw[idx]) * np.log(1 - p[idx]))), 4)
        return out


def cal_pairs(P):
    out = []
    for pl in P["players"]:
        if pl["games"] < 3:
            continue
        for key, pr in pl["props"].items():
            if pr["actual"] is None or key not in pl.get("sim", {}):
                continue
            vals = [x[2] for x in pr["log"]]
            auto = 0.5 if key in ("goals", "assists", "points") else max(math.floor(np.mean(vals[-10:])) + 0.5, 0.5)
            for t in {auto, *PROP_TYPES[key]["ladder"]}:
                out.append((key, _sim_prob(pl["sim"][key], t), float(pr["actual"] >= t)))
    return out


def _imp(o):
    return -o / (-o + 100) if o < 0 else 100 / (o + 100)


def _ladder(arr, lines):
    return {str(x): float((arr > x).mean()) for x in lines}


def _gname(inp, gid):
    return inp.goalies.get(gid, {}).get("name", "Unknown") if gid else "Unknown"


def _ginfo(inp, gid):
    g = inp.goalies.get(gid, {})
    return {"sv": round(g.get("sv", 0), 3) if g else None, "factor": round(g.get("factor", 1), 3) if g else None, "gp": g.get("gp")}


def _encode(arr):
    """Counts -> ge[k-1] = P(X >= k) (k = 1..max), plus the mean."""
    arr = np.asarray(arr)
    mx = int(min(arr.max(), 60)) if len(arr) else 0
    ge = [round(float((arr >= k).mean()), 4) for k in range(1, mx + 1)]
    while ge and ge[-1] == 0:
        ge.pop()
    return {"m": round(float(arr.mean()), 2), "ge": ge}


def _sim_prob(d, t):
    k = math.ceil(t - 1e-9)
    if k <= 0:
        return 1.0
    return d["ge"][k - 1] if k - 1 < len(d["ge"]) else 0.0


# ------------------------------------------------------------ game bets + correction
def make_bets(s: dict, cal: dict | None = None) -> list:
    """Every game bet the sim prices, from its raw summary: moneyline, puck lines (main + alt),
    totals (all lines), team totals. Each type's correction is used where it has been helping."""
    from app import gamecal as gc
    if not s:
        return []
    raw = s.get("raw") or s
    out = gc.two_way("win", None, raw["home_win"], "home", "away", cal=cal)
    out += gc.two_way("cover", s["spread"], raw["home_cover"], "home", "away", -s["spread"], cal=cal, extra={"main": 1})
    hm = np.asarray(s.get("hist_margin") or [], float)
    if hm.sum() > 0:
        m = np.arange(-8, 9)
        for line in (-2.5, -1.5, 1.5, 2.5):
            if line == s["spread"]:
                continue
            p = float(hm[m + line > 0].sum() / hm.sum())
            out += gc.two_way("alt_pl", line, p, "home", "away", -line, cal=cal)
    for k, p in s.get("totals", {}).items():
        out += gc.two_way("total", float(k), p, "over", "under", cal=cal, extra={"main": 1} if float(k) == s.get("total_line") else None)
    for side in ("home", "away"):
        for k, p in s.get(f"{side}_team_total", {}).items():
            out += gc.two_way("team_total", float(k), p, f"{side}_o", f"{side}_u", cal=cal)
    return out


def game_pairs(games) -> list:
    """(market, raw sim p, result) for finished games, for the walk-forward correction."""
    from app import gamecal as gc
    out = []
    for g in games:
        s = g.get("sim")
        if not s or g.get("home_score") is None:
            continue
        out += gc.bet_pairs(make_bets(s), g["home_score"], g["away_score"], g.get("outcome"))
        out.append(("reg_tie", (s.get("raw") or s)["reg_tie"], float(g.get("outcome") != "REG")))
    return out


def apply_game_cal(s: dict, cal: dict):
    """Correct a sim summary in place (keeps the uncorrected numbers under 'raw')."""
    if not s or not cal or "raw" in s:
        return
    from app import gamecal as gc
    keys = ("home_win", "away_win", "home_cover", "away_cover", "over", "under", "reg_home", "reg_away", "reg_tie")
    s["raw"] = {k: s.get(k) for k in keys}
    if "win" in cal:
        s["home_win"] = gc.apply(cal, "win", s["home_win"])
        s["away_win"] = 1 - s["home_win"]
        for sc in (s.get("goalies") or {}).get("scenarios", []):
            sc["home_win"] = gc.apply(cal, "win", sc["home_win"])
    if "cover" in cal:
        s["home_cover"] = gc.apply(cal, "cover", s["home_cover"])
        s["away_cover"] = 1 - s["home_cover"]
    if "total" in cal:
        s["over"] = gc.apply(cal, "total", s["over"])  # NHL total lines are x.5: no pushes
        s["under"] = 1 - s["over"]
        s["totals"] = {k: gc.apply(cal, "total", p) for k, p in s.get("totals", {}).items()}
    if "team_total" in cal:
        for side in ("home", "away"):
            s[f"{side}_team_total"] = {k: gc.apply(cal, "team_total", p) for k, p in s.get(f"{side}_team_total", {}).items()}
    if "reg_tie" in cal:
        t = gc.apply(cal, "reg_tie", s["reg_tie"])
        rest = s["reg_home"] + s["reg_away"]
        if rest > 0:
            s["reg_home"], s["reg_away"] = (1 - t) * s["reg_home"] / rest, (1 - t) * s["reg_away"] / rest
        s["reg_tie"] = t
    s["cal"] = sorted(cal)
