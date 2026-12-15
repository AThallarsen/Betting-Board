"""Build the NHL part of the site into ./site/nhl (independent of the NFL build:
if this fails, the NFL site still deploys unchanged).

    python build_nhl.py
"""
from __future__ import annotations

import datetime as dt
import json
import logging
import math
import os
import shutil
import time
from multiprocessing import Pool
from pathlib import Path

from app import gamecal
from app.locked import Locker, now as locked_now
from app.sports.nhl import data, odds
from app.sports.nhl.service import NHLService, apply_game_cal, cal_pairs, game_pairs, make_bets

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("build_nhl")

ROOT = Path(__file__).parent
OUT = ROOT / "site" / "nhl"
SVC: NHLService | None = None


def _clean(o):
    if isinstance(o, float):
        if math.isnan(o) or math.isinf(o):
            return None
        return round(o, 4)
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if hasattr(o, "item"):
        return _clean(o.item())
    return o


def write(path: Path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_clean(payload), separators=(",", ":"), allow_nan=False))


def _day(args):
    day, n = args
    t = time.time()
    out = SVC.build_day(day, n)
    log.info("NHL %s: %d games, %d players (%.0fs)", day["week"], len(out[0]), len(out[1]["players"]), time.time() - t)
    return out


def _archive(svc: NHLService) -> dict:
    """Keep each game's last pregame line (the API only serves today's), so the
    track record can compare the sim with the market over time."""
    path = data.CACHE / "odds_archive.json"
    arch = json.loads(path.read_text()) if path.exists() else {}
    for g in svc.sched:
        if g["state"] in ("FUT", "PRE") and g["game_id"] in svc.odds_now:
            arch[str(g["game_id"])] = svc.odds_now[g["game_id"]]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(arch))
    return arch


def main():
    global SVC
    t0 = time.time()
    svc = SVC = NHLService()
    svc.load()
    svc.archived_odds = _archive(svc)

    if OUT.exists():
        shutil.rmtree(OUT)
    shutil.copytree(ROOT / "web_nhl", OUT)
    ver = time.strftime("%Y%m%d%H%M", time.gmtime())
    idx = OUT / "index.html"
    html = idx.read_text()
    for f in ("styles.css", "charts.js", "app.js"):
        html = html.replace(f'"{f}"', f'"{f}?v={ver}"')
    idx.write_text(html)
    out = OUT / "data"

    days = svc.days()
    if os.environ.get("NHL_MAX_DAYS"):  # quick local test builds
        days = days[-int(os.environ["NHL_MAX_DAYS"]):]
    current = svc.current_day(days)
    today = svc.today.isoformat()
    jobs = [(d, 4000 if d["week"] >= today else int(os.environ.get("NHL_PAST_SIMS", 1000))) for d in days]
    with Pool(int(os.environ.get("NHL_WORKERS", 4))) as pool:
        results = pool.map(_day, jobs, chunksize=1)

    locker = Locker("nhl", "nhl/")
    now = locked_now()
    start_of = lambda g: dt.datetime.fromisoformat(g["start"].replace("Z", "+00:00")) if g.get("start") else None
    cpairs, past, locked_past = [], [], []
    gwf = gamecal.WalkForward(lam=10)
    for d, (games, props, details, ranks) in zip(days, results):
        wk = d["week"]
        props["sim_cal"] = odds.fit_calibration(cpairs)  # only earlier days
        # game bets: correction learned from earlier days, only where it has been helping
        gp = game_pairs(games)
        gcal = gwf.current()
        for g in games:
            sm = g.get("sim")
            if not sm:
                continue
            bets = make_bets(sm, gcal)
            apply_game_cal(sm, gcal)
            bets += [{"t": "reg3", "s": k, "l": None, "p": round(float(sm[f"reg_{k}"]), 4)} for k in ("home", "away", "tie")]
            sm["bets"] = bets
            if str(g["game_id"]) in details:
                apply_game_cal(details[str(g["game_id"])].get("sim"), gcal)
        gwf.add(gp)
        locker.update(wk, games, props, start_of, now)
        gr = locker.graded(wk, games, props)
        if gr:
            locked_past.append(gr)
        write(out / f"w{wk}" / "games.json", games)
        write(out / f"w{wk}" / "props.json", props)
        write(out / f"w{wk}" / "rankings.json", ranks)
        for gid, det in details.items():
            write(out / "game" / f"{gid}.json", det)
        if any(g["home_score"] is not None for g in games):
            cpairs += cal_pairs(props)
            past.append((games, props))

    write(out / "weeks.json", {"weeks": [{"week": d["week"], "label": d["label"]} for d in days], "current": current,
                               "built_at": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())})
    tr = svc.track_record(past)
    tr["game_cal"] = {"tested": gwf.summary(), "used": gwf.current()}
    write(out / "track.json", tr)
    locker.save(out / "locked", write)
    write(out / "track_locked.json", svc.track_record(locked_past) if locked_past else {"weeks": 0})
    size = sum(f.stat().st_size for f in OUT.rglob("*") if f.is_file()) / 1e6
    log.info("NHL built %s in %.0fs, %.1f MB", OUT, time.time() - t0, size)


if __name__ == "__main__":
    main()
