"""NHL data from the league's free public API (no key), cached on disk.

Per completed game we keep the play-by-play, the box score and per-player
time on ice split by strength (even / power play / shorthanded). Finished games
never change, so they are downloaded once; schedules and today's odds are
fetched fresh every build.
"""
from __future__ import annotations

import datetime as dt
import gzip
import json
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

log = logging.getLogger(__name__)

WEB = "https://api-web.nhle.com/v1"
STATS = "https://api.nhle.com/stats/rest/en"
CACHE = Path(os.environ.get("NHL_CACHE", Path(__file__).resolve().parents[3] / ".nhl_cache"))
_S = requests.Session()
_S.headers["User-Agent"] = "edge-board/1.0"
DONE = ("OFF", "FINAL")


def _get(url: str, tries: int = 4):
    for i in range(tries):
        try:
            r = _S.get(url, timeout=30)
            if r.status_code == 200:
                return r.json()
            if r.status_code == 404:
                return None
            if r.status_code == 400 and "Unsupported request" in r.text:
                break  # the stats API's refusal: retrying won't help
        except requests.RequestException as e:  # pragma: no cover - network
            log.warning("GET %s failed: %s", url, e)
        time.sleep(1.5 * (i + 1))
    raise RuntimeError(f"NHL API failed: {url}")


def _cached(path: Path, url: str, tries: int = 4):
    if path.exists():
        with gzip.open(path, "rt") as f:
            return json.load(f)
    d = _get(url, tries)
    if d is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(path, "wt") as f:
            json.dump(d, f, separators=(",", ":"))
    return d


def season_id(today: dt.date) -> int:
    y = today.year if today.month >= 8 else today.year - 1
    return y * 10000 + y + 1


def schedule(season: int) -> list[dict]:
    """All regular-season games of a season (one request per week)."""
    y = season // 10000
    first = _get(f"{WEB}/schedule/{y}-10-01")
    start = dt.date.fromisoformat(first["regularSeasonStartDate"])
    end = dt.date.fromisoformat(first["regularSeasonEndDate"])
    games, d = {}, start
    while d <= end:
        wk = _get(f"{WEB}/schedule/{d.isoformat()}")
        for day in wk["gameWeek"]:
            for g in day["games"]:
                if g["gameType"] == 2 and g["season"] == season:
                    games[g["id"]] = {
                        "game_id": g["id"], "date": day["date"], "start": g["startTimeUTC"],
                        "state": g["gameState"], "home": g["homeTeam"]["abbrev"], "away": g["awayTeam"]["abbrev"],
                        "venue": g.get("venue", {}).get("default"),
                    }
        d += dt.timedelta(days=7)
    return sorted(games.values(), key=lambda g: (g["start"], g["game_id"]))


def game_files(gid: int) -> dict | None:
    s = str(gid)[:8]
    base = CACHE / s / str(gid)
    pbp = _cached(base.with_suffix(".pbp.json.gz"), f"{WEB}/gamecenter/{gid}/play-by-play")
    box = _cached(base.with_suffix(".box.json.gz"), f"{WEB}/gamecenter/{gid}/boxscore")
    try:  # EV/PP/SH split; the stats API sometimes refuses requests, so carry on without it (retried next build)
        toi = _cached(base.with_suffix(".toi.json.gz"),
                      f"{STATS}/skater/timeonice?isAggregate=false&isGame=true&limit=-1&cayenneExp=gameId={gid}", tries=2)
    except RuntimeError:
        log.warning("no time-on-ice split for game %s; using box-score TOI", gid)
        toi = None
    if not pbp or not box or pbp.get("gameState") not in DONE:
        return None
    return {"pbp": pbp, "box": box, "toi": (toi or {}).get("data", [])}


def load_games(gids: list[int], workers: int = 8) -> dict[int, dict]:
    out = {}
    with ThreadPoolExecutor(workers) as ex:
        for gid, d in zip(gids, ex.map(game_files, gids)):
            if d:
                out[gid] = d
    return out


def partner_odds(country: str = "US") -> dict[int, dict]:
    """Today's lines from the NHL's betting partner (pregame only)."""
    try:
        d = _get(f"{WEB}/partner-game/{country}/now")
    except RuntimeError:
        return {}
    out = {}
    for g in (d or {}).get("games", []):
        rec = {"book": d.get("bettingPartner", {}).get("name")}
        for side in ("home", "away"):
            for o in g[f"{side}Team"].get("odds", []):
                k, q, v = o["description"], o.get("qualifier", ""), o["value"]
                if k == "MONEY_LINE_2_WAY":
                    rec[f"{side}_ml"] = v
                elif k == "PUCK_LINE":
                    rec[f"{side}_pl"], rec[f"{side}_pl_odds"] = float(q), v
                elif k == "OVER_UNDER" and q:
                    rec["total"] = float(q[1:])
                    rec["over" if q[0] == "O" else "under"] = v
        out[g["gameId"]] = rec
    return out
