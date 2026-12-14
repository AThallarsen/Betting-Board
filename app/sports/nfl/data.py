"""Download and cache nflverse data files.

All raw data comes from the public nflverse releases on GitHub:
  https://github.com/nflverse/nflverse-data/releases
  https://github.com/nflverse/nfldata (schedules + betting lines)

Files are cached on disk (DATA_DIR) and re-downloaded when older than
REFRESH_HOURS, so the app keeps itself current during the season.
"""
from __future__ import annotations

import datetime as dt
import logging
import os
import time
from pathlib import Path

import pandas as pd
import requests

log = logging.getLogger("nfl.data")

DATA_DIR = Path(os.environ.get("DATA_DIR", "/tmp/nfl_data_cache"))
REFRESH_HOURS = float(os.environ.get("REFRESH_HOURS", "6"))

RELEASE = "https://github.com/nflverse/nflverse-data/releases/download"
SCHEDULE_URL = "https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv"

# Only the play-by-play columns we use. Keeps memory small enough for a
# GitHub Actions runner (the full file has ~370 columns).
PBP_COLUMNS = [
    "game_id", "season_type", "week", "posteam", "defteam", "home_team", "away_team",
    "play_type", "pass", "rush", "qb_dropback", "qb_scramble", "qb_kneel", "qb_spike",
    "sack", "yards_gained", "epa", "success", "complete_pass", "incomplete_pass",
    "interception", "fumble_lost", "air_yards", "pass_location", "run_location",
    "run_gap", "receiver_player_id", "rusher_player_id", "passer_player_id",
    "passing_yards", "receiving_yards", "rushing_yards", "touchdown", "pass_touchdown",
    "rush_touchdown", "td_team", "down", "ydstogo", "yardline_100",
    "third_down_converted", "third_down_failed", "fourth_down_converted",
    "fourth_down_failed", "pass_oe", "cpoe", "wp", "half_seconds_remaining", "qtr",
    "fixed_drive", "fixed_drive_result", "drive_inside20", "qb_hit",
    "two_point_attempt", "special_teams_play", "penalty", "penalty_team", "penalty_yards",
    # used by the game simulator
    "game_seconds_remaining", "score_differential", "game_half", "field_goal_result",
    "kick_distance", "extra_point_result",
]


def current_season(today: dt.date | None = None) -> int:
    """NFL season year: Sept-Dec -> this year, Jan-Aug -> last year."""
    today = today or dt.date.today()
    return today.year if today.month >= 9 else today.year - 1


def _fetch(url: str, dest: Path, force: bool = False) -> Path:
    fresh = dest.exists() and (time.time() - dest.stat().st_mtime) < REFRESH_HOURS * 3600
    if fresh and not force:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    log.info("downloading %s", url)
    try:
        r = requests.get(url, timeout=120)
        r.raise_for_status()
    except Exception:
        if dest.exists():  # keep serving the stale copy rather than failing
            log.warning("download failed, using cached %s", dest.name)
            return dest
        raise
    tmp = dest.with_suffix(dest.suffix + ".part")
    tmp.write_bytes(r.content)
    tmp.replace(dest)
    return dest


def _release(tag: str, name: str, force: bool) -> Path:
    return _fetch(f"{RELEASE}/{tag}/{name}", DATA_DIR / name, force)


def load_all(season: int, force: bool = False) -> dict[str, pd.DataFrame]:
    """Return every raw table the NFL module needs for one season."""
    out: dict[str, pd.DataFrame] = {}
    sched = pd.read_csv(_fetch(SCHEDULE_URL, DATA_DIR / "games.csv", force), low_memory=False)
    out["schedule"] = sched[sched["season"] == season].copy()

    pbp_path = _release("pbp", f"play_by_play_{season}.parquet", force)
    out["pbp"] = pd.read_parquet(pbp_path, columns=PBP_COLUMNS)
    out["player_week"] = pd.read_parquet(
        _release("stats_player", f"stats_player_week_{season}.parquet", force)
    )
    out["rosters"] = pd.read_parquet(
        _release("weekly_rosters", f"roster_weekly_{season}.parquet", force),
        columns=["season", "team", "position", "depth_chart_position", "status", "full_name",
                 "gsis_id", "pfr_id", "headshot_url", "week", "jersey_number"],
    )
    try:
        out["snaps"] = pd.read_parquet(
            _release("snap_counts", f"snap_counts_{season}.parquet", force)
        )
    except Exception:  # snap counts lag a little early in the season
        out["snaps"] = pd.DataFrame(columns=["game_id", "week", "pfr_player_id", "team",
                                             "offense_snaps", "offense_pct"])
    try:
        out["injuries"] = pd.read_parquet(
            _release("injuries", f"injuries_{season}.parquet", force)
        )
    except Exception:
        out["injuries"] = pd.DataFrame(columns=["team", "week", "gsis_id", "full_name",
                                                "position", "report_status",
                                                "report_primary_injury", "practice_status"])
    return out
