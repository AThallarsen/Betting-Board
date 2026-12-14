"""NFL service: owns the loaded data and builds API payloads (cached per week)."""
from __future__ import annotations

import logging
import threading
import time
from functools import lru_cache

import numpy as np
import pandas as pd

from . import data, players, sim, teams

log = logging.getLogger("nfl.service")

GAME_TYPE_LABEL = {"REG": "Week", "WC": "Wild Card", "DIV": "Divisional", "CON": "Conference",
                   "SB": "Super Bowl"}


def _f(x, nd=None):
    if x is None:
        return None
    try:
        if pd.isna(x):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        return round(float(x), nd) if nd is not None else float(x)
    return x


class NFLService:
    def __init__(self, season: int | None = None):
        self.season = season or data.current_season()
        self.lock = threading.Lock()
        self.loaded_at = None
        self.raw: dict[str, pd.DataFrame] = {}

    # ------------------------------------------------------------------ loading
    def load(self, force: bool = False):
        try:
            raw = data.load_all(self.season, force=force)
        except Exception:
            log.exception("season %s not available, falling back", self.season)
            self.season -= 1
            raw = data.load_all(self.season, force=force)
        logs = players.game_logs(raw["player_week"], raw["snaps"], raw["rosters"], raw["schedule"])
        raw.pop("player_week")  # ~150 columns; only the logs are needed from here on
        raw.pop("snaps")
        with self.lock:
            self.raw = raw
            self.logs = logs
            self.loaded_at = time.time()
            self._week_ctx.cache_clear()
            self.props.cache_clear()
            self.sim_week.cache_clear()
        log.info("loaded season %s: %d plays, %d player-games",
                 self.season, len(raw["pbp"]), len(logs))

    # ------------------------------------------------------------------ weeks
    @property
    def sched(self) -> pd.DataFrame:
        return self.raw["schedule"]

    def weeks(self) -> dict:
        s = self.sched
        wk = s.groupby("week").agg(gt=("game_type", "first"), left=("home_score", lambda x: x.isna().sum()))
        unplayed = wk[wk["left"] > 0].index
        current = int(unplayed.min()) if len(unplayed) else int(wk.index.max())
        items = []
        for w, r in wk.iterrows():
            lab = f"Week {w}" if r["gt"] == "REG" else GAME_TYPE_LABEL.get(r["gt"], r["gt"])
            items.append({"week": int(w), "label": lab})
        return {"season": self.season, "current": current, "weeks": items,
                "loaded_at": self.loaded_at}

    @lru_cache(maxsize=4)
    def _week_ctx(self, week: int):
        t = teams.team_table(self.raw["pbp"], self.sched, week)
        dvp = players.defense_vs_position(self.logs, week)
        style = players.StyleModel(self.raw["pbp"], week)
        return t, dvp, style

    # ------------------------------------------------------------------ simulation
    def _inactive(self, week: int) -> set:
        """Players expected out: injury report Out/Doubtful + roster IR/inactive."""
        out = set()
        inj = self.raw["injuries"]
        if not inj.empty:
            i = inj[(inj["week"] == week) & inj["report_status"].isin(["Out", "Doubtful"])]
            out |= set(i["gsis_id"].dropna())
        r = self.raw["rosters"]
        rr = r[r["week"] == min(week, int(r["week"].max()))]
        out |= set(rr[rr["status"].isin(["RES", "INA", "CUT", "DEV", "RET", "TRD", "EXE"])]["gsis_id"].dropna())
        return out

    def _starting_qb(self, g, side: str, week: int):
        qb = g.get(f"{side}_qb_id")
        if isinstance(qb, str) and qb:
            return qb
        team = g[f"{side}_team"]          # fall back to his last starter
        h = self.logs[(self.logs["team"] == team) & (self.logs["week"] < week) & (self.logs["position"] == "QB")]
        if h.empty:
            return None
        h = h[h["week"] == h["week"].max()]
        return h.sort_values("attempts", ascending=False)["player_id"].iloc[0]

    @lru_cache(maxsize=2)
    def sim_week(self, week: int) -> dict:
        """Simulate every game of a week. Returns per-game summaries and per-player
        stat distributions (props). Cached; deterministic per game. Past weeks
        (kept as a track record) use fewer sims to keep the build quick."""
        n = sim.N_SIMS if week >= self.weeks()["current"] else min(sim.N_SIMS, 1000)
        ctx = sim.SimContext(self.raw["pbp"], self.logs, week)
        if not ctx.ok:
            return {"games": {}, "players": {}, "n": 0}
        out_set = self._inactive(week)
        t0 = time.time()
        raw = {}
        for _, g in self._week_games(week).iterrows():
            hq, aq = self._starting_qb(g, "home", week), self._starting_qb(g, "away", week)
            wind = g.get("wind") if g.get("roof") not in ("dome", "closed") else None
            H = ctx.team_side(g["home_team"], g["away_team"], hq, out_set, True, wind)
            A = ctx.team_side(g["away_team"], g["home_team"], aq, out_set, False, wind)
            raw[g["game_id"]] = (g, sim.simulate_game(ctx, H, A, g["game_id"], n))

        # Scoring-level normalization: the snap-level sim lands slightly under
        # real scoring (yards/plays match, but drive finishing runs a bit cold).
        # Scale points so this week's slate averages the market's average total
        # (weather/late-season scoring is priced in there); game-to-game
        # differences stay the sim's own. Falls back to the season's real average.
        sim_avg = np.mean([r["score"].sum(1).mean() for _, r in raw.values()]) if raw else 0
        tl = pd.to_numeric(pd.Series([g.get("total_line") for g, _ in raw.values()]), errors="coerce")
        if tl.notna().sum() >= max(3, len(raw) // 2):
            sim_avg = np.mean([r["score"].sum(1).mean() for (g, r), ok in zip(raw.values(), tl.notna()) if ok])
            target = float(tl.mean())
        else:
            done = self.sched[(self.sched["week"] < week) & self.sched["home_score"].notna()]
            target = float((done["home_score"] + done["away_score"]).mean()) if len(done) else 45.0
        k = float(np.clip(target / sim_avg, 0.9, 1.3)) if sim_avg else 1.0

        games, plist = {}, {}
        for gid, (g, res) in raw.items():
            sc = np.round(res["score"] * k)
            hs, as_ = sc[:, 0], sc[:, 1]
            m, tot = hs - as_, hs + as_
            mk = teams.market(g)
            sl_, tl = g.get("spread_line"), g.get("total_line")
            ok_s = sl_ is not None and not pd.isna(sl_)
            ok_t = tl is not None and not pd.isna(tl)
            hwin = float((m > 0).mean() + 0.5 * (m == 0).mean())
            summ = {
                "n": n,
                "home_pts": round(float(hs.mean()), 1), "away_pts": round(float(as_.mean()), 1),
                "home_win": round(hwin, 3), "away_win": round(1 - hwin, 3),
                "spread": round(float(-np.median(m)), 1),  # home line, e.g. -3.5
                "margin": round(float(m.mean()), 1),
                "total": round(float(tot.mean()), 1),
                "home_cover": round(float((m > sl_).mean()), 3) if ok_s else None,
                "away_cover": round(float((m < sl_).mean()), 3) if ok_s else None,
                "push": round(float((m == sl_).mean()), 3) if ok_s else None,
                "over": round(float((tot > tl).mean()), 3) if ok_t else None,
                "under": round(float((tot < tl).mean()), 3) if ok_t else None,
                "market_home_win": mk["home_win_prob"],
                "hist_margin": np.bincount((np.clip(m, -35, 35) + 35).astype(int), minlength=71).tolist(),
                "hist_total": np.bincount((np.clip(tot, 10, 80) - 10).astype(int), minlength=71).tolist(),
                "scale": round(k, 3),
                "log": res["log"],
            }
            samples = sim.player_samples(res)
            team_of = {}
            for sd in res["sides"]:
                for pid in list(sd["rec_ids"]) + list(sd["rush_ids"]):
                    team_of[pid] = sd["team"]
            proj = []
            for pid, d in samples.items():
                plist[pid] = {key: sim.encode_dist(key, arr) for key, arr in d.items()}
                row = {"id": pid, "name": ctx.names.get(pid, pid), "pos": ctx.pos.get(pid), "team": team_of.get(pid)}
                for key, arr in d.items():
                    row[key] = round(float(arr.mean()), 1)
                if "anytime_td" in d:
                    row["td_prob"] = round(float((d["anytime_td"] >= 1).mean()), 3)
                proj.append(row)
            summ["players"] = sorted(proj, key=lambda r: -(r.get("rec_yds", 0) + r.get("rush_yds", 0)
                                                            + r.get("pass_yds", 0) * 0.4))
            games[gid] = summ
        log.info("simulated week %s: %d games x %d in %.1fs (score scale %.3f)",
                 week, len(games), n, time.time() - t0, k)
        return {"games": games, "players": plist, "n": n}

    # ------------------------------------------------------------------ games
    def _week_games(self, week: int) -> pd.DataFrame:
        g = self.sched[self.sched["week"] == week].copy()
        return g.sort_values(["gameday", "gametime", "game_id"])

    def games(self, week: int) -> list[dict]:
        t, _, _ = self._week_ctx(week)
        sims = self.sim_week(week)["games"]
        out = []
        for _, g in self._week_games(week).iterrows():
            h, a = g["home_team"], g["away_team"]
            proj = teams.projection(t, h, a)
            sg = sims.get(g["game_id"])
            out.append({
                "game_id": g["game_id"], "week": int(week), "gameday": g["gameday"],
                "weekday": g["weekday"], "gametime": g["gametime"],
                "home": h, "away": a,
                "home_score": _f(g["home_score"]), "away_score": _f(g["away_score"]),
                "market": teams.market(g),
                "home_record": teams.team_betting_profile(self.sched, h, week)["record"],
                "away_record": teams.team_betting_profile(self.sched, a, week)["record"],
                "proj": proj,
                "div_game": bool(g.get("div_game", 0) == 1),
                "roof": _f(g.get("roof")), "stadium": _f(g.get("stadium")),
                "sim": {k: sg[k] for k in ("home_pts", "away_pts", "home_win", "away_win", "spread",
                                           "total", "home_cover", "away_cover", "over", "under")}
                if sg else None,
            })
        return out

    def game_detail(self, game_id: str) -> dict | None:
        row = self.sched[self.sched["game_id"] == game_id]
        if row.empty:
            return None
        g = row.iloc[0]
        week = int(g["week"])
        t, _, _ = self._week_ctx(week)
        h, a = g["home_team"], g["away_team"]
        has_t = not t.empty and h in t.index and a in t.index
        res = {
            "game_id": game_id, "week": week, "home": h, "away": a,
            "gameday": g["gameday"], "weekday": g["weekday"], "gametime": g["gametime"],
            "home_score": _f(g["home_score"]), "away_score": _f(g["away_score"]),
            "market": teams.market(g),
            "proj": teams.projection(t, h, a),
            "venue": {
                "stadium": _f(g.get("stadium")), "roof": _f(g.get("roof")),
                "surface": _f(g.get("surface")), "temp": _f(g.get("temp")),
                "wind": _f(g.get("wind")), "div_game": bool(g.get("div_game", 0) == 1),
                "referee": _f(g.get("referee")),
                "home_coach": _f(g.get("home_coach")), "away_coach": _f(g.get("away_coach")),
                "home_rest": _f(g.get("home_rest")), "away_rest": _f(g.get("away_rest")),
                "home_qb": _f(g.get("home_qb_name")), "away_qb": _f(g.get("away_qb_name")),
            },
            "metrics": [{"key": k, **v} for k, v in teams.METRIC_INFO.items()],
            "teams": {},
            "league": teams.league_avgs(t) if not t.empty else {},
            "head_to_head": self._h2h(h, a, week),
        }
        for tm in (h, a):
            res["teams"][tm] = {
                "off": teams.metric_payload(t, tm, "off") if has_t else {},
                "def": teams.metric_payload(t, tm, "def") if has_t else {},
                "games": _f(t.loc[tm, "games"]) if has_t else 0,
                "betting": teams.team_betting_profile(self.sched, tm, week),
                "injuries": self._injuries(tm, week),
                "weekly": self._weekly_trend(tm, week),
            }
        res["edges"] = self._edges(t, h, a) if has_t else []
        res["sim"] = self.sim_week(week)["games"].get(game_id)
        return res

    def _h2h(self, h, a, week):
        s = self.sched[(((self.sched["home_team"] == h) & (self.sched["away_team"] == a))
                        | ((self.sched["home_team"] == a) & (self.sched["away_team"] == h)))
                       & (self.sched["week"] < week) & self.sched["home_score"].notna()]
        return [{"week": int(r["week"]), "home": r["home_team"], "away": r["away_team"],
                 "score": f"{int(r['away_score'])}-{int(r['home_score'])}"} for _, r in s.iterrows()]

    def _injuries(self, team: str, week: int) -> list[dict]:
        inj = self.raw["injuries"]
        if inj.empty:
            return []
        w = inj[(inj["team"] == team) & (inj["week"] == week)]
        w = w[w["report_status"].notna() | w["practice_status"].notna()]
        order = {"Out": 0, "Doubtful": 1, "Questionable": 2}
        rows = [{"name": r["full_name"], "pos": r["position"], "status": _f(r["report_status"]),
                 "injury": _f(r["report_primary_injury"]) or _f(r.get("practice_primary_injury")),
                 "practice": _f(r["practice_status"])} for _, r in w.iterrows()]
        return sorted(rows, key=lambda x: order.get(x["status"], 9))

    def _weekly_trend(self, team: str, week: int) -> list[dict]:
        p = self.raw["pbp"]
        p = p[(p["week"] < week)]
        p = teams._scrimmage(p)
        off = p[p["posteam"] == team].groupby("week")["epa"].mean()
        de = p[p["defteam"] == team].groupby("week")["epa"].mean()
        return [{"week": int(w), "off_epa": _f(off.get(w), 3), "def_epa": _f(de.get(w), 3)}
                for w in sorted(set(off.index) | set(de.index))]

    def _edges(self, t, h, a) -> list[dict]:
        out = []
        for off, de in ((h, a), (a, h)):
            for k, info in teams.METRIC_INFO.items():
                if info["hib"] is None:
                    continue
                orank = t.loc[off, f"off_{k}_rank"]
                drank = t.loc[de, f"def_{k}_rank"]
                if pd.isna(orank) or pd.isna(drank):
                    continue
                out.append({"offense": off, "defense": de, "metric": k, "label": info["label"],
                            "off_rank": int(orank), "def_rank": int(drank),
                            "edge": int(drank - orank)})
        out.sort(key=lambda x: -abs(x["edge"]))
        return out

    # ------------------------------------------------------------------ props
    def _player_team_map(self, week: int) -> pd.DataFrame:
        r = self.raw["rosters"]
        rw = min(week, int(r["week"].max()))
        rr = r[r["week"] == rw]
        return rr.drop_duplicates("gsis_id").set_index("gsis_id")

    @lru_cache(maxsize=4)
    def props(self, week: int) -> dict:
        t, dvp, style = self._week_ctx(week)
        games = self._week_games(week)
        team_game = {}
        for _, g in games.iterrows():
            m = teams.market(g)
            team_game[g["home_team"]] = (g, g["away_team"], True, m["home_implied"], m["home_spread"])
            team_game[g["away_team"]] = (g, g["home_team"], False, m["away_implied"], m["away_spread"])

        logs = self.logs
        hist = logs[logs["week"] < week]
        now = logs[logs["week"] == week].set_index("player_id")
        roster = self._player_team_map(week)
        inj = self.raw["injuries"]
        inj = inj[inj["week"] == week].drop_duplicates("gsis_id", keep="last").set_index("gsis_id") \
            if not inj.empty else pd.DataFrame()

        sim_players = self.sim_week(week)["players"]
        sim_on = bool(sim_players)
        rows = []
        for pid, pl in hist.groupby("player_id", sort=False):
            last = pl.iloc[-1]
            pos = last["position"]
            team = last["team"]
            status = None
            if pid in roster.index:
                team = roster.loc[pid, "team"]
                status = roster.loc[pid, "status"]
                if status in ("CUT", "RET", "TRD", "TRT", "TRC", "EXE"):
                    continue
            if team not in team_game:
                continue
            g, opp, is_home, implied, spread = team_game[team]
            l10 = pl.tail(10)
            avg_att = l10["attempts"].mean()
            avg_car = l10["carries"].mean()
            avg_tgt = l10["targets"].mean()

            elig = []
            if pos == "QB" and avg_att >= 12:
                elig += ["pass_yds", "pass_tds"]
            if (pos == "RB" and avg_car >= 3) or (pos == "QB" and avg_att >= 12 and avg_car >= 2):
                elig += ["rush_yds", "rush_att"]
            if pos in ("RB", "WR", "TE") and avg_tgt >= 1.5:
                elig += ["rec_yds", "receptions"]
            if (pos != "QB" and avg_car + avg_tgt >= 2.5) or (pos == "QB" and avg_att >= 12):
                elig += ["anytime_td"]
            if not elig:
                continue

            prof = {}
            if style.ok:
                prof = {"recv": style.recv_profile(pid, pos) if pos != "QB" else None,
                        "rush": style.rush_profile(pid),
                        "pass": style.pass_profile(pid) if pos == "QB" else None}

            props_out = {}
            for key in elig:
                spec = players.PROPS[key]
                col = spec["col"]
                log_rows = [[int(r.week), r.opponent_team, _f(getattr(r, col))]
                            for r in pl.itertuples()]
                d = dvp.get((opp, pos), {}).get(players.PROP_DVP_STAT[key])
                st = None
                if style.ok:
                    kind, metric = players.PROP_STYLE.get(key, (None, None))
                    if key == "anytime_td":
                        kind = "rush" if avg_car >= avg_tgt and prof.get("rush") else "recv"
                        metric = "td"
                    if pos == "QB" and key in ("rush_yds", "rush_att"):
                        kind = "rush"
                    p = prof.get(kind) if kind else None
                    if p:
                        rv = style.rank_vs(kind, p["mix"], metric, opp)
                        if rv:
                            st = {**rv, "label": p["label"], "kind": kind,
                                  "metric": players.STYLE_METRIC_LABEL[metric]}
                actual = None
                if pid in now.index:
                    nrow = now.loc[pid]
                    if isinstance(nrow, pd.DataFrame):
                        nrow = nrow.iloc[0]
                    actual = _f(nrow[col])
                props_out[key] = {
                    "log": log_rows,
                    "dvp": {"val": round(d[0], 2), "rank": d[1], "lg": round(d[2], 2)} if d else None,
                    "style": st,
                    "actual": actual,
                }

            l3 = pl.tail(3)
            ij = inj.loc[pid] if (not inj.empty and pid in inj.index) else None
            rows.append({
                "id": pid, "name": last["player_display_name"], "pos": pos, "team": team,
                "opp": opp, "home": is_home, "game_id": g["game_id"],
                "headshot": _f(last.get("headshot_url")),
                "roster_status": status,
                "injury": None if ij is None else {
                    "status": _f(ij["report_status"]), "injury": _f(ij["report_primary_injury"]),
                    "practice": _f(ij["practice_status"])},
                "snap_l3": _f(l3["offense_pct"].mean(), 3),
                "snap_season": _f(pl["offense_pct"].mean(), 3),
                "tgt_share_l3": _f(l3["target_share"].mean(), 3) if "target_share" in l3 else None,
                "tgt_share_season": _f(pl["target_share"].mean(), 3) if "target_share" in pl else None,
                "games": int(len(pl)),
                "team_implied": implied, "spread": spread,
                "profiles": prof,
                "props": props_out,
                # simulated stat distributions; None = sim expects him not to play
                "sim": ({k: v for k, v in sim_players[pid].items() if k in props_out}
                        if pid in sim_players else None) if sim_on else None,
                "sim_out": sim_on and pid not in sim_players,
            })
        return {
            "week": week,
            "sim_n": self.sim_week(week)["n"],
            "prop_types": {k: {"label": v["label"], "ladder": v["ladder"], "pos": v["pos"]}
                           for k, v in players.PROPS.items()},
            "games": [{"game_id": g["game_id"], "label": f"{g['away_team']} @ {g['home_team']}"}
                      for _, g in games.iterrows()],
            "players": rows,
        }

    def team_rankings(self, week: int) -> dict:
        t, _, _ = self._week_ctx(week)
        if t.empty:
            return {"metrics": [], "teams": []}
        rows = []
        for tm in t.index:
            rows.append({"team": tm, "off": teams.metric_payload(t, tm, "off"),
                         "def": teams.metric_payload(t, tm, "def")})
        return {"metrics": [{"key": k, **v} for k, v in teams.METRIC_INFO.items()], "teams": rows}
