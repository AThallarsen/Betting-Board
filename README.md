# Edge Board: NFL betting research tool

A web app built on [nflverse](https://github.com/nflverse) data:

- **Games**: every game for a week with spread, moneyline, total, implied team totals, records, and a simple model line with "lean" flags.
- **Game detail**: one team's offense vs. the other's defense across about 27 metrics with 1-32 ranks (EPA, success rate, explosives, red zone, 3rd down, sacks, pace, PROE…) and a **⇄ switch** button to flip sides. Also: a side-by-side view, biggest mismatches, weekly EPA trend charts, ATS/O-U/fav/dog/home/away betting records, injury reports, earlier meetings, venue/weather/ref/rest, and the game's top props.
- **Player props**: rushing yards, receiving yards, rush attempts, receptions, passing yards, passing TDs, anytime TD.
  - Hit rates over L5 / L10 / season at an auto line, at any custom threshold ("40+ in 8/10"), or with the **alt-line finder** (the highest alt rung that clears your hit rate).
  - **Defense vs. position**: season per-game stats allowed to QB/RB/WR/TE, ranked 1-32 (32 = allows the most).
  - **Defense vs. playstyle**: each player's usage profile from play-by-play (target depth × field zone, run gap), weighted against how each defense allows production in those zones, ranked 1-32.
  - Filters: game, team, position, prop, hit-rate window and minimum, minimum games, DvP rank, playstyle rank, snap %, team implied total, home/away, injury status, name search. Columns are sortable, and each row expands to a game-log chart, an alt-line ladder, and a zone-by-zone breakdown.
  - **Backtest**: pick a past week to see each prop's actual result next to the numbers as they stood before kickoff.
- **Team rankings**: every metric for all 32 offenses and defenses.

## How it runs
There is no server. `build_static.py` downloads nflverse data, computes everything, and writes JSON plus the web files into `site/`.
A GitHub Action (`.github/workflows/deploy.yml`) runs the build every 6 hours and publishes `site/` to GitHub Pages.
To refresh immediately, open **Actions → Build and deploy → Run workflow**.

### iPhone
Open the Pages URL in Safari → Share → **Add to Home Screen**. It opens full-screen like an app.

### Run locally
```bash
pip install -r requirements.txt
python build_static.py
python -m http.server -d site 8000   # open http://localhost:8000
```

## Layout
```
build_static.py              builds site/ (data JSON + web files)
.github/workflows/deploy.yml scheduled build + GitHub Pages deploy
app/sports/nfl/data.py       nflverse downloads + cache
app/sports/nfl/teams.py      team metrics, ranks, ATS/O-U, projection model
app/sports/nfl/players.py    game logs, DvP, playstyle + defense-vs-playstyle
app/sports/nfl/service.py    builds the per-week payloads
web/                         front end (plain HTML/CSS/JS, no build step)
```
To add a sport later, create `app/sports/<sport>/` with its own service and add it to `build_static.py`.

## Game simulator

`app/sports/nfl/sim.py` plays every game 5,000 times snap by snap (vectorized numpy):
play calls from league models plus each team's tendencies, targets/carries from each
player's recent shares (Out/Doubtful/IR removed), yards from each player's own season
results blended with his position and scaled by the opposing defense, plus sacks,
scrambles, turnovers, penalties, 4th-down decisions, kicks, clock and overtime.
Team/player numbers are shrunk toward league average by sample size, and only games
before the simulated week are used.

* Games: sim score, win %, cover %, over % vs. the market, margin/total histograms,
  player averages, and a "watch a simulated game" play log.
* Props: Sim % (share of sims clearing the line), fair Sim odds, and Edge (Sim % minus
  the rough est. odds, or -110 — chosen in Settings), with filters and sorts.
* `data/track.json`: past-week backtest vs actual results (prop accuracy, edge buckets,
  game margin/total misses next to Vegas's).

No Vegas numbers go into the simulation; market lines are only displayed for comparison.

### Tuning against actual results
All knobs (shrinkage toward league average, recency, home field, defense weight,
red-zone, scoring scale, ...) live in `sim.DEFAULT_PARAMS`; the tuned values are in
`app/sports/nfl/sim_params.json`.

    python backtest_sim.py 5 14          # walk-forward error vs actual scores and stat lines
    python tune_sim.py 5 11 12 14        # tune on weeks 5-11, check on held-out 12-14
    python tune_sim.py auto              # what the weekly job runs

`.github/workflows/tune.yml` re-tunes every Tuesday and only saves new settings if they
also do better on the held-out weeks. Env: `SIM_N` (sims per game), `SIM_PARAMS` (JSON override).

## Estimated odds (Settings → "Est. odds come from")

Two sources, both learned walk-forward from actual results (each week only uses earlier weeks), see `app/sports/nfl/odds.py`:

- **Sim (calibrated, default):** the simulator's P(hit), passed through a per-prop logistic correction fit on how earlier weeks' sim percentages actually hit.
- **Rough (stats only):** weighted average (10% last 5, 20% last 10, 70% season, the best of the weightings tested), the spread of actual/expected outcomes for players at a similar level in earlier weeks, blended with the player's L10 hit rate.

Season backtest at auto lines (Brier, lower is better): calibrated sim 0.218, raw sim 0.221, rough 0.229, old normal-curve formula 0.234.

## Notes on the data
- nflverse has game lines (spread/total/moneyline) but **no player-prop lines**, so prop thresholds are set by you or derived from the player's average.
- Public play-by-play has no pre-snap alignment. "Slot / middle of field" is inferred from target location and depth, not from charted alignment.
- Every number on a given week uses only games played before that week.

## NHL (separate section at /nhl/)

Fully independent of the NFL code: its own package (`app/sports/nhl/`), build (`build_nhl.py` → `site/nhl/`),
front end (`web_nhl/`), settings (saved separately on the phone) and tuner (`tune_nhl.py`, weekly workflow).
The deploy workflow builds NHL in a separate step with `continue-on-error`, so an NHL failure never stops the NFL site.
To go back to the NFL-only app at any time: reset `main` to the `nfl-stable` branch (or delete the NFL/NHL tab line in `web/app.js` and the NHL step in `deploy.yml`).

- **Data:** the NHL's free public API (api-web.nhle.com / api.nhle.com): schedules, play-by-play with shot locations,
  box scores, per-game power-play / even-strength ice time, and the league betting partner's lines for today's games
  (saved each build so later days keep their pregame line). Two seasons are cached in `.nhl_cache/`.
- **Expected goals:** logistic model on distance, angle, shot type, rebounds and strength, fit on last season only.
- **Simulator:** 5-second steps; each team's unblocked attempts at even strength / power play / shorthanded from its own
  rates vs this opponent (recency-weighted, regressed to league), home ice, back-to-backs, score effects, penalties,
  pulled goalies, 3-on-3 OT and shootout. Goal chance = xG quality × shooter finishing × opposing goalie (goals saved
  vs expected). The starting goalie is drawn per sim from each goalie's start chance. Attempts are credited to
  shooters by their share at that strength (with per-sim ice-time noise), goals by finishing, shots on goal by on-net
  rate, assists by assist rates. No betting lines are used.
- **Props:** shots on goal, points, goals, assists, goalie saves; same tools as NFL (hit rates, alt lines, opponent vs
  position, opponent vs the player's shot zones, rough estimate and calibrated sim, edge, track record).
- **Tuning:** `python tune_nhl.py` (walk-forward; held-out last ~3 weeks). `python build_nhl.py` to build locally.
