"""Locked pre-game picks.

Every build re-simulates past days with the current settings, so the regular
track record is partly "in sample". This keeps, for every game, the last sim
the site published *before the game started* and never touches it again.
Grading those frozen picks against the final results gives an honest record.

Storage: one JSON file per day/week under site/<sport>/locked/, published with
the site. Each build reads the earlier files from a local cache directory
(kept between GitHub runs by actions/cache), falling back to the live site.
"""
from __future__ import annotations

import datetime as dt
import json
import logging
import os
import urllib.request
from pathlib import Path

log = logging.getLogger("locked")

LIVE = os.environ.get("LOCKED_BASE", "https://athallarsen.github.io/Betting-Board")
CACHE = Path(os.environ.get("LOCKED_CACHE", Path(__file__).resolve().parents[1] / ".locked_cache"))


def now() -> dt.datetime:
    """Current UTC time (LOCKED_NOW=2026-12-14T12:00 overrides it for local tests)."""
    if os.environ.get("LOCKED_NOW"):
        return dt.datetime.fromisoformat(os.environ["LOCKED_NOW"]).replace(tzinfo=dt.timezone.utc)
    return dt.datetime.now(dt.timezone.utc)


def _fetch(url):
    try:
        with urllib.request.urlopen(url, timeout=20) as r:
            return json.loads(r.read())
    except Exception:
        return None


def _pid(p):
    return str(p.get("id") or p.get("player_id"))


class Locker:
    def __init__(self, sport: str, live_prefix: str):
        """sport: cache sub-folder ('nfl' / 'nhl'); live_prefix: path on the site ('' or 'nhl/')."""
        self.dir = CACHE / sport
        self.url = f"{LIVE}/{live_prefix}data/locked"
        self.days: dict[str, dict] = {}
        idx = self._read("index.json") or {"days": []}
        for k in idx["days"]:
            d = self._read(f"{k}.json")
            if d:
                self.days[k] = d
        log.info("locked %s: %d earlier days loaded", sport, len(self.days))

    def _read(self, name):
        p = self.dir / name
        if p.exists():
            try:
                return json.loads(p.read_text())
            except ValueError:
                pass
        return _fetch(f"{self.url}/{name}")

    def update(self, key: str, games: list, props: dict, start_of, now: dt.datetime):
        """Freeze every game that has not started yet (overwriting its earlier snapshot)."""
        day = self.days.get(key) or {"games": {}, "players": {}, "locked_at": {}, "meta": None}
        changed = False
        for g in games:
            st = start_of(g)
            if st is None or st <= now or g.get("home_score") is not None:
                continue
            gid = str(g["game_id"])
            day["games"][gid] = g
            day["players"][gid] = [p for p in props.get("players", []) if str(p.get("game_id")) == gid]
            day["locked_at"][gid] = now.strftime("%Y-%m-%d %H:%M UTC")
            changed = True
        if changed:
            day["meta"] = {k: v for k, v in props.items() if k not in ("players", "games")}
            self.days[key] = day

    def graded(self, key: str, games: list, props: dict):
        """Locked picks of `key` whose games are final, with results filled in from the
        fresh build. Returns (games, props) shaped like the regular payloads, or None."""
        day = self.days.get(key)
        if not day or not day.get("meta"):
            return None
        fin = {str(g["game_id"]): g for g in games if g.get("home_score") is not None}
        act = {}
        for p in props.get("players", []):
            for k, pr in p.get("props", {}).items():
                act[(str(p.get("game_id")), _pid(p), k)] = pr.get("actual")
        G, P = [], []
        for gid, g in day["games"].items():
            if gid not in fin:
                continue
            f = fin[gid]
            G.append({**g, **{k: f.get(k) for k in ("home_score", "away_score", "outcome") if k in f}})
            for p in day["players"].get(gid, []):
                q = json.loads(json.dumps(p))
                for k, pr in q.get("props", {}).items():
                    pr["actual"] = act.get((gid, _pid(p), k))
                P.append(q)
        if not G:
            return None
        return G, {**day["meta"], "players": P}

    def save(self, out_dir: Path, write):
        """Publish every locked day (and refresh the cache)."""
        self.dir.mkdir(parents=True, exist_ok=True)
        keys = sorted(self.days)
        for k in keys:
            write(out_dir / f"{k}.json", self.days[k])
            write(self.dir / f"{k}.json", self.days[k])
        idx = {"days": keys, "games": sum(len(d["games"]) for d in self.days.values())}
        write(out_dir / "index.json", idx)
        write(self.dir / "index.json", idx)
