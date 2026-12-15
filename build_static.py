"""Build the static site: download nflverse data, compute everything, and
write JSON + front-end files into ./site (served by GitHub Pages).

    python build_static.py            # current season
    NFL_SEASON=2025 python build_static.py
"""
from __future__ import annotations

import datetime as dt
import json
import logging
import math
import os
import shutil
import time
from pathlib import Path

import numpy as np
from zoneinfo import ZoneInfo

from app import gamecal
from app.locked import Locker, now as locked_now

from app.sports.nfl import odds
from app.sports.nfl.players import PROPS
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


# ---------------------------------------------------------------- track record
# Python twins of the front end's estProb / simProb / autoLine (default settings).
def _est_prob(key, vals, t):
    v = np.asarray(vals, float)
    if not len(v):
        return None
    mu = 0.5 * v[-5:].mean() + 0.3 * v[-10:].mean() + 0.2 * v.mean()
    if key in ("anytime_td", "pass_tds"):
        lam, k = max(mu, 0.02), math.ceil(t - 1e-9)
        cdf = sum(math.exp(-lam) * lam ** i / math.factorial(i) for i in range(k))
        p = 1 - cdf
    else:
        sd = max(v[-10:].std(ddof=1) if len(v[-10:]) > 1 else 0, 0.3 * max(mu, 1), 1)
        p = 1 - 0.5 * (1 + math.erf((t - mu) / (sd * math.sqrt(2))))
    return min(max(p, 0.01), 0.99)


def _sim_prob(d, t):
    k = math.ceil(t - 1e-9)
    if "ge" in d:
        return 1.0 if k <= 0 else (d["ge"][k - 1] if k - 1 < len(d["ge"]) else 0.0)
    q = d["q"]
    x, n = k - 0.5, len(q) - 1
    if x < q[0]:
        return 1.0
    if x >= q[n]:
        return 0.0
    i = 1
    while i < n and q[i] <= x:
        i += 1
    return 1 - (i - 1 + (x - q[i - 1]) / max(q[i] - q[i - 1], 1e-9)) / n


def _auto_line(key, vals):
    return 0.5 if key == "anytime_td" else max(math.floor(np.mean(vals[-10:])) + 0.5, 0.5)


def cal_pairs(P):
    """(prop, raw sim p, hit) at the auto line and every ladder rung, for completed props."""
    out = []
    for p in P["players"]:
        if not p.get("sim") or p["games"] < 3 or p.get("roster_status") == "RES":
            continue
        for key, pr in p["props"].items():
            if pr["actual"] is None or key not in p["sim"]:
                continue
            vals = [x[2] or 0 for x in pr["log"]]
            for t in {_auto_line(key, vals), *P["prop_types"][key]["ladder"]}:
                out.append((key, _sim_prob(p["sim"][key], t), float(pr["actual"] >= t)))
    return out


def track_record(past):
    """past = [(games payload, props payload)] for completed weeks (props carry
    the walk-forward rough_shape / sim_cal fit on weeks before them)."""
    rows = []
    for _, P in past:
        for p in P["players"]:
            if not p.get("sim") or p["games"] < 3 or p.get("roster_status") == "RES":
                continue
            for key, pr in p["props"].items():
                if pr["actual"] is None or key not in p["sim"]:
                    continue
                vals = [x[2] or 0 for x in pr["log"]]
                t = _auto_line(key, vals)
                ep = odds.rough_prob(P.get("rough_shape"), key, vals, t)
                op = _est_prob(key, vals, t)
                raw = min(max(_sim_prob(p["sim"][key], t), 0.005), 0.995)
                sp = odds.calibrate(P.get("sim_cal"), key, raw)
                rows.append((key, ep, sp, float(pr["actual"] >= t), op, raw))
    out = {"weeks": len(past), "props": {"n": len(rows)}, "games": {}}
    if rows:
        key, ep, sp, y, op, raw = (np.array(c) for c in zip(*rows))
        ep, sp, y, op, raw = (a.astype(float) for a in (ep, sp, y, op, raw))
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
                cal.append({"label": f"{lo * 100:.0f}-{lo * 100 + 10:.0f}%", "n": int(m.sum()),
                            "sim": float(sp[m].mean()), "rough": float(ep[m].mean()), "hit": float(y[m].mean())})
        out["props"] = {
            "n": len(rows), "brier_sim": br(sp), "brier_raw": br(raw), "brier_est": br(ep), "brier_old": br(op),
            "buckets": buckets, "cal": cal,
            "by_prop": [{"label": PROPS[k]["label"], "n": int((key == k).sum()),
                         "brier_sim": br(sp, key == k), "brier_est": br(ep, key == k)}
                        for k in PROPS if (key == k).sum()],
        }
    ats, ou, su, suv, n = [0, 0], [0, 0], 0, 0, 0
    err = {"sm": [], "st": [], "vm": [], "vt": []}
    for games, _ in past:
        for g in games:
            sm, m = g.get("sim"), g["market"]
            if not sm or g["home_score"] is None:
                continue
            n += 1
            margin = g["home_score"] - g["away_score"]
            tot = g["home_score"] + g["away_score"]
            su += (sm["home_win"] > 0.5) == (margin > 0)
            err["sm"].append(abs(sm["home_pts"] - sm["away_pts"] - margin))
            err["st"].append(abs(sm["home_pts"] + sm["away_pts"] - tot))
            if m["home_spread"] is not None and m["total"] is not None:
                err["vm"].append(abs(-m["home_spread"] - margin))
                err["vt"].append(abs(m["total"] - tot))
            if m["home_win_prob"] is not None:
                suv += (m["home_win_prob"] > 0.5) == (margin > 0)
            if m["home_spread"] is not None:
                vegas_margin = -m["home_spread"]
                sim_margin = -sm["spread"]
                if abs(sim_margin - vegas_margin) >= 2 and margin != vegas_margin:
                    ats[0 if (sim_margin > vegas_margin) == (margin > vegas_margin) else 1] += 1
            if m["total"] is not None and abs(sm["total"] - m["total"]) >= 3 and tot != m["total"]:
                ou[0 if (sm["total"] > m["total"]) == (tot > m["total"]) else 1] += 1
    if n:
        out["games"] = {"n": n, "ats": f"{ats[0]}-{ats[1]}", "ou": f"{ou[0]}-{ou[1]}",
                        "su": su / n, "su_vegas": suv / n,
                        **{f"mae_{k}": round(float(np.mean(v)), 2) for k, v in err.items() if v}}
    return out


def _cond(a, b):
    return None if a is None or b is None or a + b <= 0 else a / (a + b)


def game_pairs(games) -> list:
    """(market, raw sim p, result) for finished games: win, cover and over at the market lines."""
    out = []
    for g in games:
        s, m = g.get("sim"), g["market"]
        if not s or g.get("home_score") is None:
            continue
        mg = g["home_score"] - g["away_score"]
        tot = g["home_score"] + g["away_score"]
        if mg != 0:
            out.append(("win", s["home_win"], float(mg > 0)))
        if m.get("home_spread") is not None and mg + m["home_spread"] != 0:
            out.append(("cover", _cond(s.get("home_cover"), s.get("away_cover")), float(mg + m["home_spread"] > 0)))
        if m.get("total") is not None and tot != m["total"]:
            out.append(("over", _cond(s.get("over"), s.get("under")), float(tot > m["total"])))
    return out


def apply_game_cal(s, cal):
    """Correct a sim summary in place (pushes stay as simulated; uncorrected numbers kept under 'raw')."""
    if not s or not cal or "raw" in s:
        return
    s["raw"] = {k: s.get(k) for k in ("home_win", "away_win", "home_cover", "away_cover", "over", "under")}
    if "win" in cal:
        s["home_win"] = gamecal.apply(cal, "win", s["home_win"])
        s["away_win"] = 1 - s["home_win"]
    for mk, a, b in (("cover", "home_cover", "away_cover"), ("over", "over", "under")):
        pc = _cond(s.get(a), s.get(b))
        if mk in cal and pc is not None:
            rest = s[a] + s[b]
            q = gamecal.apply(cal, mk, pc)
            s[a], s[b] = q * rest, (1 - q) * rest
    s["cal"] = sorted(cal)


def _kickoff(g):
    try:
        t = dt.datetime.fromisoformat(f"{g['gameday']}T{g.get('gametime') or '13:00'}")
    except (TypeError, ValueError, KeyError):
        return None
    return t.replace(tzinfo=ZoneInfo("America/New_York")).astimezone(dt.timezone.utc)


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

    # walk-forward odds models: each week only learns from the weeks before it
    shape_pairs = odds.shape_pairs(svc.logs)
    cpairs: list = []
    past, locked_past = [], []
    locker = Locker("nfl", "")
    gwf = gamecal.WalkForward(lam=4, min_test=60)
    now = locked_now()
    for w in weeks["weeks"]:
        wk = w["week"]
        games = svc.games(wk)
        props = svc.props(wk)
        props["rough_shape"] = odds.shape_tables(shape_pairs, wk)
        props["sim_cal"] = odds.fit_calibration(cpairs)
        # game bets: correction learned from earlier weeks, only where it has been helping
        gp = game_pairs(games)
        gcal = gwf.current()
        for g in games:
            apply_game_cal(g.get("sim"), gcal)
        locker.update(str(wk), games, props, _kickoff, now)
        gr = locker.graded(str(wk), games, props)
        if gr:
            locked_past.append(gr)
        cpairs += cal_pairs(props)
        write(data / f"w{wk}" / "games.json", games)
        write(data / f"w{wk}" / "props.json", props)
        if wk < current:
            past.append((games, props))
        write(data / f"w{wk}" / "rankings.json", svc.team_rankings(wk))
        for g in games:
            det = svc.game_detail(g["game_id"])
            apply_game_cal(det.get("sim"), gcal)
            write(data / "game" / f"{g['game_id']}.json", det)
        gwf.add(gp)
        log.info("week %s done (%d games)", wk, len(games))

    tr = track_record(past)
    tr["game_cal"] = {"tested": gwf.summary(), "used": gwf.current()}
    write(data / "track.json", tr)
    locker.save(data / "locked", write)
    write(data / "track_locked.json", track_record(locked_past) if locked_past else {"weeks": 0})

    size = sum(f.stat().st_size for f in OUT.rglob("*") if f.is_file()) / 1e6
    log.info("built %s in %.0fs, %.1f MB", OUT, time.time() - t0, size)


if __name__ == "__main__":
    main()
