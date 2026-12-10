"""Build the static site: download nflverse data, compute everything, and
write JSON + front-end files into ./site (served by GitHub Pages).

    python build_static.py            # current season
    NFL_SEASON=2025 python build_static.py
"""
from __future__ import annotations

import json
import logging
import math
import os
import shutil
import time
from pathlib import Path

from app.sports.nfl.service import NFLService

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("build")

ROOT = Path(__file__).parent
OUT = ROOT / "site"


def _clean(o):
    """Make payloads JSON-safe (NaN -> null) and compact (round floats)."""
    if isinstance(o, float):
        if math.isnan(o) or math.isinf(o):
            return None
        return round(o, 4)
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if hasattr(o, "item"):  # numpy scalar
        return _clean(o.item())
    return o


def write(path: Path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_clean(payload), separators=(",", ":"), allow_nan=False))


def main():
    t0 = time.time()
    season = int(os.environ["NFL_SEASON"]) if os.environ.get("NFL_SEASON") else None
    svc = NFLService(season)
    svc.load()

    if OUT.exists():
        shutil.rmtree(OUT)
    shutil.copytree(ROOT / "web", OUT)
    # Version-stamp the CSS/JS links so phones (home-screen apps cache hard)
    # always pick up new code after a rebuild.
    ver = time.strftime("%Y%m%d%H%M", time.gmtime())
    idx = OUT / "index.html"
    html = idx.read_text()
    for f in ("styles.css", "charts.js", "app.js"):
        html = html.replace(f'"{f}"', f'"{f}?v={ver}"')
    idx.write_text(html)
    data = OUT / "data"

    weeks = svc.weeks()
    current = weeks["current"]
    # every week up to and including the upcoming one (past weeks = backtest)
    weeks["weeks"] = [w for w in weeks["weeks"] if w["week"] <= current]
    weeks["built_at"] = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())
    write(data / "weeks.json", weeks)

    for w in weeks["weeks"]:
        wk = w["week"]
        games = svc.games(wk)
        write(data / f"w{wk}" / "games.json", games)
        write(data / f"w{wk}" / "props.json", svc.props(wk))
        write(data / f"w{wk}" / "rankings.json", svc.team_rankings(wk))
        for g in games:
            write(data / "game" / f"{g['game_id']}.json", svc.game_detail(g["game_id"]))
        log.info("week %s done (%d games)", wk, len(games))

    size = sum(f.stat().st_size for f in OUT.rglob("*") if f.is_file()) / 1e6
    log.info("built %s in %.0fs, %.1f MB", OUT, time.time() - t0, size)


if __name__ == "__main__":
    main()
