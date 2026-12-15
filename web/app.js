// Edge Board front end. Plain JS, no build step.
const $app = document.getElementById("app");
const $week = document.getElementById("weekSelect");
// User settings (Settings screen), saved on this device.
// v2: rough-estimate weights re-fit on actual results (10/20/70) and the odds-source switch.
const CFG_DEFAULT = { v: 2, oddsSrc: "sim", wL5: 10, wL10: 20, wS: 70, edgeRef: "est", minGames: 3, hideInj: true, defaultSort: "score", edgePill: 5 };
let CFG = { ...CFG_DEFAULT };
try {
  const saved = JSON.parse(localStorage.getItem("eb-settings") || "{}");
  if (!saved.v) { delete saved.wL5; delete saved.wL10; delete saved.wS; } // old 50/30/20 defaults
  CFG = { ...CFG_DEFAULT, ...saved, v: 2 };
} catch (e) { /* ignore */ }
const saveCfg = () => localStorage.setItem("eb-settings", JSON.stringify(CFG));
const S = {
  sport: "nfl", weeks: null, week: null, view: "games", gameId: null,
  props: {}, // week -> payload
  muOffense: null, muMode: "ovd",
  expanded: new Set(), limit: 150,
  sort: { key: CFG.defaultSort, dir: -1 },
  rankSide: "off", rankCat: "All", rankSort: { key: "epa_play", dir: 1 },
  f: { game: "", team: "", pos: "", prop: "", mode: "auto", threshold: "", window: "l10",
       minHit: 0, minGames: CFG.minGames, dvpMin: 0, styleMin: 0, minSnap: 0, hideInj: CFG.hideInj,
       homeAway: "", minImplied: "", search: "", oddsMin: "", oddsMax: "", minSim: 0, minEdge: "" },
};

// ---------------------------------------------------------------- utils
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
// Static JSON built by build_static.py. "no-cache" = revalidate so new data shows up right away.
async function api(path) {
  const r = await fetch(path, { cache: "no-cache" });
  if (!r.ok) throw new Error(`${r.status} ${path}`);
  return r.json();
}
const signed = (v, d = 1) => (v == null ? "–" : (v > 0 ? "+" : "") + Number(v).toFixed(d));
const ml = (v) => (v == null ? "–" : v > 0 ? "+" + v : String(v));
const pct = (v, d = 0) => (v == null ? "–" : (v * 100).toFixed(d) + "%");
function fmtMetric(v, f) {
  if (v == null) return "–";
  if (f === "pct") return (v * 100).toFixed(1) + "%";
  if (f === "3f") return v.toFixed(3);
  if (f === "2f") return v.toFixed(2);
  return v.toFixed(1);
}
// rank -> tint. goodLow=true means rank 1 is good (green).
function rankStyle(rank, n = 32, goodLow = true) {
  if (rank == null) return "";
  let t = (rank - 1) / (n - 1);
  if (!goodLow) t = 1 - t;
  const a = Math.abs(t - 0.5) * 0.7 + 0.04;
  return t < 0.5 ? `background:rgba(10,172,35,${a})` : `background:rgba(220,60,61,${a})`;
}
const rankHtml = (rank, n = 32, goodLow = true) =>
  rank == null ? '<span class="muted">–</span>' : `<span class="rank" style="${rankStyle(rank, n, goodLow)}">${rank}/${n}</span>`;
// team ranks are already direction-adjusted: 1 = best. Tendency stats (hib null) get no color.
const teamRank = (rank, hib) => hib === null
  ? (rank == null ? '<span class="muted">–</span>' : `<span class="rank" style="background:var(--neutral-bg)">${rank}/32</span>`)
  : rankHtml(rank, 32, true);
function hitStyle(r) {
  if (r == null) return "";
  const t = Math.max(0, Math.min(1, r));
  if (t >= 0.5) return `background:rgba(10,172,35,${0.1 + (t - 0.5) * 0.8})`;
  return `background:rgba(220,60,61,${0.1 + (0.5 - t) * 0.6})`;
}
function injBadge(inj, roster) {
  if (roster === "RES") return '<span class="badge ir">IR</span>';
  if (!inj || !inj.status) return "";
  const c = inj.status.toLowerCase();
  const short = { out: "OUT", doubtful: "D", questionable: "Q" }[c] || inj.status;
  return `<span class="badge ${c}" title="${esc(inj.injury || "")} · ${esc(inj.practice || "")}">${short}</span>`;
}
// Rough odds estimate (no simulation), mirrors app/sports/nfl/odds.py rough_prob():
// a weighted average (default 10% last 5, 20% last 10, 70% season) sets his level; the
// spread of outcomes around it comes from every player at a similar level in earlier
// weeks (P.rough_shape, actual/expected quantiles), then it's blended with his own
// last-10 hit rate (20 pseudo-games of the shape estimate).
const stdev = (a) => { const m = mean(a); return Math.sqrt(a.reduce((s, v) => s + (v - m) ** 2, 0) / Math.max(a.length - 1, 1)); };
function normCdf(z) { const t = 1 / (1 + 0.3275911 * Math.abs(z / Math.SQRT2));
  const e = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-(z * z) / 2);
  return z >= 0 ? (1 + e) / 2 : (1 - e) / 2; }
function qTail(q, x) { // P(R >= x) from evenly spaced quantiles
  const n = q.length - 1;
  if (x <= q[0]) return 1;
  if (x > q[n]) return 0;
  let i = 1;
  while (i < n && q[i] < x) i++;
  const lo = q[i - 1], hi = q[i];
  return 1 - (i - 1 + (hi <= lo ? 0 : (x - lo) / (hi - lo))) / n;
}
function roughProb(P, key, vals, t) {
  vals = vals.map((x) => x ?? 0);
  if (!vals.length) return null;
  const wt = CFG.wL5 + CFG.wL10 + CFG.wS || 1;
  const mu = (CFG.wL5 * mean(vals.slice(-5)) + CFG.wL10 * mean(vals.slice(-10)) + CFG.wS * mean(vals)) / wt;
  const k = Math.ceil(t - 1e-9), sh = P && P.rough_shape && P.rough_shape[key];
  let p;
  if (sh) {
    let b = 0;
    while (b < sh.edges.length && sh.edges[b] < mu) b++;
    p = qTail(sh.q[b], (k - 0.5) / Math.max(mu, 0.05));
  } else if (key === "anytime_td" || key === "pass_tds") { // early season fallback: Poisson
    const lam = Math.max(mu, 0.02);
    let term = Math.exp(-lam), cdf = 0;
    for (let i = 0; i < k; i++) { cdf += term; term *= lam / (i + 1); }
    p = 1 - cdf;
  } else {
    const v = vals.slice(-10), sd = Math.max(stdev(v), 0.3 * Math.max(mu, 1), 1);
    p = 1 - normCdf((t - mu) / sd);
  }
  const last = vals.slice(-10);
  p = (last.filter((x) => x >= t - 1e-9).length + 20 * p) / (last.length + 20);
  return Math.min(Math.max(p, 0.01), 0.99);
}
// Sim probability corrected by how earlier weeks' sim % actually hit (P.sim_cal, per prop).
function calibP(P, key, p) {
  if (p == null) return null;
  const c = P && P.sim_cal, ab = c && (c[key] || c._all);
  p = Math.min(Math.max(p, 0.005), 0.995);
  if (!ab) return p;
  return Math.min(Math.max(1 / (1 + Math.exp(-(ab[0] + ab[1] * Math.log(p / (1 - p))))), 0.005), 0.995);
}
const simP = (P, key, d, t) => (d ? calibP(P, key, simProb(d, t)) : null);
// The "Est. odds" probability, from the source picked in Settings (sim falls back to rough).
function estProb(P, key, vals, t, d) {
  if (CFG.oddsSrc === "sim" && d) return Math.min(Math.max(simP(P, key, d, t), 0.01), 0.99);
  return roughProb(P, key, vals, t);
}
// Simulated probability of X >= t from the compact distribution the build stores:
// counts -> ge[k-1] = P(X >= k); yards -> 41 quantiles (every 2.5%).
function simProb(d, t) {
  if (!d) return null;
  const k = Math.ceil(t - 1e-9);
  if (d.ge) return k <= 0 ? 1 : d.ge[k - 1] ?? 0;
  const q = d.q, x = k - 0.5, n = q.length - 1;
  if (x < q[0]) return 1;
  if (x >= q[n]) return 0;
  let i = 1;
  while (i < n && q[i] <= x) i++;
  return 1 - (i - 1 + (x - q[i - 1]) / Math.max(q[i] - q[i - 1], 1e-9)) / n;
}
const clampP = (p) => (p == null ? null : Math.min(Math.max(p, 0.005), 0.995));
const refProb = (rp) => (CFG.edgeRef === "-110" ? 110 / 210 : rp);
const edgeHtml = (e) => e == null ? '<span class="muted">–</span>'
  : `<span class="edge-pill ${e * 100 >= CFG.edgePill ? "good" : e * 100 <= -CFG.edgePill ? "bad" : "neutral"}">${e > 0 ? "+" : ""}${(e * 100).toFixed(0)}%</span>`;
const toAmerican = (p) => (p >= 0.5 ? -Math.round((100 * p) / (1 - p) / 5) * 5 : Math.round((100 * (1 - p)) / p / 5) * 5);
const fmtOdds = (o) => (o == null ? "–" : o > 0 ? "+" + o : String(o));
const oddsProb = (o) => (o < 0 ? -o / (-o + 100) : 100 / (o + 100)); // American -> implied probability
function noVig(o1, o2) { if (o1 == null || o2 == null) return [null, null]; const a = oddsProb(o1), b = oddsProb(o2); return [a / (a + b), b / (a + b)]; }
function oddsOk(odds, f) {
  if (odds == null) return true;
  const p = oddsProb(odds);
  if (f.oddsMin !== "" && !isNaN(Number(f.oddsMin)) && p > oddsProb(Number(f.oddsMin)) + 1e-9) return false; // more favored than allowed
  if (f.oddsMax !== "" && !isNaN(Number(f.oddsMax)) && p < oddsProb(Number(f.oddsMax)) - 1e-9) return false; // longer than allowed
  return true;
}
const isMobile = () => window.matchMedia("(max-width: 760px)").matches;
const median = (a) => { if (!a.length) return null; const s = [...a].sort((x, y) => x - y); const m = s.length >> 1; return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2; };
const mean = (a) => (a.length ? a.reduce((x, y) => x + y, 0) / a.length : null);
function kickoff(g) {
  if (!g.gameday) return "";
  const d = new Date(g.gameday + "T12:00:00");
  const day = d.toLocaleDateString(undefined, { weekday: "short", month: "short", day: "numeric" });
  if (!g.gametime) return day;
  const [h, m] = g.gametime.split(":").map(Number);
  return `${day} · ${((h + 11) % 12) + 1}:${String(m).padStart(2, "0")} ${h >= 12 ? "PM" : "AM"} ET`;
}

// ---------------------------------------------------------------- routing
function setHash() {
  let h = `#/${S.view}?week=${S.week}`;
  if (S.view === "game") h = `#/game/${S.gameId}`;
  if (location.hash !== h) history.pushState(null, "", h);
}
function readHash() {
  const h = location.hash.replace(/^#\/?/, "");
  const [path, q] = h.split("?");
  const params = new URLSearchParams(q || "");
  const parts = path.split("/");
  if (parts[0] === "game" && parts[1]) { S.view = "game"; S.gameId = parts[1]; S.week = Number(parts[1].split("_")[1]) || S.week; }
  else if (["games", "bets", "props", "rankings", "settings"].includes(parts[0])) S.view = parts[0];
  if (params.get("week")) S.week = Number(params.get("week"));
}
function go(view, extra = {}) { Object.assign(S, { view }, extra); setHash(); render(); }
window.addEventListener("popstate", () => { readHash(); $week.value = S.week; render(); });

document.querySelectorAll(".main-tabs .tab, #gear").forEach((b) => b.addEventListener("click", () => go(b.dataset.view)));
$week.addEventListener("change", () => {
  S.week = Number($week.value);
  if (S.view === "game") S.view = "games";
  S.f.game = ""; S.expanded.clear();
  setHash(); render();
});

async function init() {
  const sports = [{ key: "nfl", label: "NFL", enabled: true }, { key: "nhl", label: "NHL", enabled: true, href: "nhl/" }];
  document.getElementById("sportTabs").innerHTML = sports.map((s) => s.href
    ? `<a class="tab" href="${s.href}">${s.label}</a>`
    : `<button class="tab ${s.key === S.sport ? "active" : ""}" ${s.enabled ? "" : "disabled title='Coming soon'"}>${s.label}</button>`).join("");
  S.weeks = await api("data/weeks.json");
  S.week = S.weeks.current;
  readHash();
  $week.innerHTML = S.weeks.weeks.map((w) => `<option value="${w.week}">${w.label}</option>`).join("");
  $week.value = S.week;
  document.getElementById("updated").textContent = S.weeks.built_at ? `Data ${S.weeks.built_at}` : "";
  render();
}

async function render() {
  document.getElementById("gear").classList.toggle("active", S.view === "settings");
  document.querySelectorAll(".main-tabs .tab").forEach((b) =>
    b.classList.toggle("active", b.dataset.view === S.view || (S.view === "game" && b.dataset.view === "games")));
  $app.innerHTML = '<div class="loading">Crunching numbers&hellip;</div>';
  try {
    if (S.view === "games") await renderGames();
    else if (S.view === "game") await renderGame();
    else if (S.view === "props") await renderProps();
    else if (S.view === "bets") await renderBets();
    else if (S.view === "rankings") await renderRankings();
    else if (S.view === "settings") await renderSettings();
  } catch (e) {
    console.error(e);
    $app.innerHTML = `<div class="panel">Something went wrong: ${esc(e.message)}</div>`;
  }
}
async function getProps(week) {
  if (!S.props[week]) S.props[week] = await api(`data/w${week}/props.json`);
  return S.props[week];
}

// ---------------------------------------------------------------- games list
async function renderGames() {
  const games = await api(`data/w${S.week}/games.json`);
  const label = S.weeks.weeks.find((w) => w.week === S.week)?.label || `Week ${S.week}`;
  const cards = games.map((g) => {
    const m = g.market, p = g.proj;
    const played = g.home_score != null;
    const teamRow = (t, rec, spread, mlv, imp, score) => `
      <div class="gc-team"><div class="abbr">${t}<span class="rec">${rec}</span></div>
        <div class="num">${spread == null ? "–" : signed(spread)}</div>
        <div class="num">${ml(mlv)}</div>
        <div class="num ${played ? "score" : ""}">${played ? score : imp ?? "–"}</div></div>`;
    let edge = "";
    if (p && m.home_spread != null) {
      const dS = m.home_spread - p.home_spread; // + means model likes home more than market
      const side = dS > 0 ? g.home : g.away;
      const dT = p.total - m.total;
      edge = `<span>Model: ${g.home} ${signed(p.home_spread)} · O/U ${p.total.toFixed(1)}</span>
              <span>${Math.abs(dS) >= 1.5 ? `<span class="edge-pill good">Lean ${side} ${Math.abs(dS).toFixed(1)}</span>` : ""}
              ${Math.abs(dT) >= 2 ? `<span class="edge-pill ${dT > 0 ? "good" : "bad"}">Lean ${dT > 0 ? "Over" : "Under"} ${Math.abs(dT).toFixed(1)}</span>` : ""}</span>`;
    }
    const sm = g.sim;
    let simRow = "";
    if (sm) {
      const pills = [];
      const thr = CFG.edgePill / 100;
      if (m.home_win_prob != null) {
        const dW = sm.home_win - m.home_win_prob;
        if (Math.abs(dW) >= thr) pills.push(`<span class="edge-pill good">${dW > 0 ? g.home : g.away} ML +${Math.round(Math.abs(dW) * 100)}%</span>`);
      }
      if (sm.home_cover != null) {
        const c = Math.max(sm.home_cover, sm.away_cover);
        if (c >= 0.5 + thr) pills.push(`<span class="edge-pill good">${sm.home_cover > sm.away_cover ? g.home : g.away} ATS ${pct(c)}</span>`);
      }
      if (sm.over != null) {
        const o = Math.max(sm.over, sm.under);
        if (o >= 0.5 + thr) pills.push(`<span class="edge-pill ${sm.over > sm.under ? "good" : "bad"}">${sm.over > sm.under ? "Over" : "Under"} ${pct(o)}</span>`);
      }
      simRow = `<div class="gc-sim"><span>Sim: ${g.away} <b>${sm.away_pts}</b> – ${g.home} <b>${sm.home_pts}</b> · ${g.home} wins ${pct(sm.home_win)}</span><span>${pills.join(" ")}</span></div>`;
    }
    return `<div class="game-card" data-id="${g.game_id}">
      <div class="gc-top"><span>${kickoff(g)}</span><span>${g.div_game ? "Division · " : ""}${esc(g.roof || "")}</span></div>
      <div class="gc-head"><div></div><div>Spread</div><div>ML</div><div>${played ? "Final" : "Implied"}</div></div>
      ${teamRow(g.away, g.away_record, m.away_spread, m.away_ml, m.away_implied, g.away_score)}
      ${teamRow(g.home, g.home_record, m.home_spread, m.home_ml, m.home_implied, g.home_score)}
      <div class="gc-foot"><span>Total <b class="num">${m.total ?? "–"}</b></span>${edge}</div>
      ${simRow}
    </div>`;
  }).join("");
  $app.innerHTML = `<div class="panel-head"><h3>${esc(label)} · ${games.length} games</h3>
    <span class="muted tiny">Lines: nflverse schedule (closing/consensus). Click a game for the full matchup.</span></div>
    <div class="games">${cards || '<div class="muted">No games this week.</div>'}</div>`;
  $app.querySelectorAll(".game-card").forEach((c) => c.addEventListener("click", () => go("game", { gameId: c.dataset.id })));
}

// ---------------------------------------------------------------- game detail
async function renderGame() {
  const d = await api(`data/game/${S.gameId}.json`);
  S.week = d.week; $week.value = d.week;
  const A = d.away, H = d.home, m = d.market, p = d.proj, v = d.venue;
  if (![A, H].includes(S.muOffense)) S.muOffense = A;
  const played = d.home_score != null;

  const chips = [
    v.stadium && `<span class="chip">${esc(v.stadium)}</span>`,
    v.roof && `<span class="chip">Roof <b>${esc(v.roof)}</b></span>`,
    v.surface && `<span class="chip">Surface <b>${esc(v.surface)}</b></span>`,
    v.temp != null && `<span class="chip">Temp <b>${v.temp}°F</b></span>`,
    v.wind != null && `<span class="chip">Wind <b>${v.wind} mph</b></span>`,
    v.div_game && `<span class="chip"><b>Division game</b></span>`,
    v.referee && `<span class="chip">Ref <b>${esc(v.referee)}</b></span>`,
    v.away_rest != null && `<span class="chip">Rest ${A} <b>${v.away_rest}d</b> · ${H} <b>${v.home_rest}d</b></span>`,
    v.away_qb && `<span class="chip">QBs <b>${esc(v.away_qb)}</b> vs <b>${esc(v.home_qb)}</b></span>`,
  ].filter(Boolean).join("");

  const lineRow = (lab, a, h, ma, mh) => `<tr><td>${lab}</td><td class="num">${a}</td><td class="num">${h}</td><td class="num muted">${ma}</td><td class="num muted">${mh}</td></tr>`;
  let edgeNote = "";
  if (p && m.home_spread != null) {
    const dS = m.home_spread - p.home_spread, dT = p.total - m.total;
    edgeNote = `<div class="chips" style="margin-top:10px">
      <span class="edge-pill ${Math.abs(dS) >= 1.5 ? "good" : "neutral"}">Spread: model ${dS > 0 ? H : A} by ${Math.abs(dS).toFixed(1)} pts vs market</span>
      <span class="edge-pill ${Math.abs(dT) >= 2 ? (dT > 0 ? "good" : "bad") : "neutral"}">Total: model ${dT > 0 ? "over" : "under"} by ${Math.abs(dT).toFixed(1)}</span></div>`;
  }
  const linesPanel = `<div class="panel"><h3>Lines, implied totals &amp; model</h3>
    <table class="lines-table"><tr><th></th><th class="team-a">${A}</th><th class="team-b">${H}</th><th>Model ${A}</th><th>Model ${H}</th></tr>
    ${lineRow("Spread", signed(m.away_spread), signed(m.home_spread), p ? signed(-p.home_spread) : "–", p ? signed(p.home_spread) : "–")}
    ${lineRow("Moneyline", ml(m.away_ml), ml(m.home_ml), "", "")}
    ${lineRow("Win prob (no-vig)", pct(m.away_win_prob, 1), pct(m.home_win_prob, 1), "", "")}
    ${lineRow("Implied points", m.away_implied ?? "–", m.home_implied ?? "–", p ? p.away_pts : "–", p ? p.home_pts : "–")}
    ${lineRow("Game total", m.total ?? "–", "", p ? p.total : "–", "")}
    ${played ? lineRow("<b>Final</b>", `<b>${d.away_score}</b>`, `<b>${d.home_score}</b>`, "", "") : ""}
    </table>${edgeNote}
    <div class="note">Model = points-per-drive matchup blended with an EPA/play matchup, +1.5 home field, using games before this week only. It does not know about injuries. Use it as one input, not a pick.</div></div>`;

  $app.innerHTML = `
    <button class="ghost back" id="back">← All games</button>
    <div class="panel"><div class="gd-header">
      <div class="gd-teams"><span class="team-a">${A}</span><span class="muted">@</span><span class="team-b">${H}</span>
      ${played ? `<span class="muted" style="font-size:18px">${d.away_score}–${d.home_score} Final</span>` : ""}</div>
      <div class="muted">${kickoff(d)}</div></div>
      <div class="chips" style="margin-top:12px">${chips}</div></div>
    <div class="grid2">${linesPanel}<div class="panel" id="keyEdges"></div></div>
    ${d.sim ? '<div class="panel" id="simPanel"></div><div class="panel" id="simPlayers"></div>' : ""}
    <div class="panel" id="matchup"></div>
    <div class="grid2"><div class="panel" id="trend-${A}"></div><div class="panel" id="trend-${H}"></div></div>
    <div class="grid2"><div class="panel" id="bet-${A}"></div><div class="panel" id="bet-${H}"></div></div>
    <div class="panel" id="gameProps"><h3>Top props in this game</h3><div class="muted">Loading…</div></div>
    <div class="grid2"><div class="panel" id="inj-${A}"></div><div class="panel" id="inj-${H}"></div></div>
    ${d.head_to_head.length ? `<div class="panel"><h3>Earlier meeting(s) this season</h3>${d.head_to_head.map((g) => `<div>Week ${g.week}: ${g.away} @ ${g.home} — ${g.score}</div>`).join("")}</div>` : ""}`;
  document.getElementById("back").onclick = () => go("games");

  renderKeyEdges(d);
  if (d.sim) renderSim(d);
  renderMatchup(d);
  for (const t of [A, H]) {
    const tm = d.teams[t];
    const color = t === A ? "var(--series-1)" : "var(--series-2)";
    const tp = document.getElementById(`trend-${t}`);
    tp.innerHTML = `<h3><span style="color:${color}">${t}</span> EPA/play by week</h3><div class="c"></div>
      <div class="note">Offense: higher is better. Defense (EPA allowed): lower is better.</div>`;
    Charts.lines(tp.querySelector(".c"), {
      series: [
        { name: "Offense EPA/play", color: "var(--series-1)", points: tm.weekly.map((w) => ({ x: w.week, y: w.off_epa })) },
        { name: "Defense EPA allowed", color: "var(--series-2)", points: tm.weekly.map((w) => ({ x: w.week, y: w.def_epa })) },
      ], fmt: (v) => v.toFixed(2),
    });
    renderBetting(document.getElementById(`bet-${t}`), t, tm.betting, color);
    const inj = document.getElementById(`inj-${t}`);
    const rows = tm.injuries.filter((i) => i.status || /Did Not|Limited/i.test(i.practice || ""));
    inj.innerHTML = `<h3><span style="color:${color}">${t}</span> injury report</h3>` + (rows.length
      ? `<table class="data"><tr><th>Player</th><th>Pos</th><th>Status</th><th>Injury</th><th>Practice</th></tr>${rows.map((i) =>
        `<tr><td>${esc(i.name)}</td><td>${esc(i.pos)}</td><td>${i.status ? injBadge(i) : '<span class="muted">–</span>'}</td><td>${esc(i.injury || "")}</td><td class="muted tiny">${esc(i.practice || "")}</td></tr>`).join("")}</table>`
      : '<div class="muted">No players listed with a game status or limited practice.</div>');
  }
  renderGameProps(d);
}

// ---------------------------------------------------------------- game simulation
function histSvg(counts, start, marks, color) {
  // counts[i] = sims with value start + i; marks = [{x, label}]
  const W = 600, H = 120, n = counts.length, mx = Math.max(...counts, 1), bw = W / n;
  const bars = counts.map((c, i) => `<rect x="${(i * bw).toFixed(1)}" y="${(H - 18 - (c / mx) * (H - 30)).toFixed(1)}" width="${Math.max(bw - 1, 1).toFixed(1)}" height="${((c / mx) * (H - 30)).toFixed(1)}" fill="${color}" rx="1"/>`).join("");
  const ticks = [];
  for (let i = 0; i < n; i++) if ((start + i) % 7 === 0) ticks.push(`<text x="${(i * bw + bw / 2).toFixed(1)}" y="${H - 4}" fill="#888" font-size="10" text-anchor="middle">${start + i}</text>`);
  const ml = marks.filter((k) => k.x != null).map((k) => { const x = (k.x - start + 0.5) * bw;
    return `<line x1="${x}" x2="${x}" y1="6" y2="${H - 18}" stroke="#fff" stroke-dasharray="3 3" opacity=".7"/><text x="${x + 3}" y="14" fill="#ddd" font-size="10">${esc(k.label)}</text>`; }).join("");
  return `<svg viewBox="0 0 ${W} ${H}" class="hist" preserveAspectRatio="none">${bars}${ticks.join("")}${ml}</svg>`;
}

function renderSim(d) {
  const sm = d.sim, m = d.market, A = d.away, H = d.home;
  const box = document.getElementById("simPanel");
  const thr = CFG.edgePill / 100;
  const row = (lab, simA, simH, mkA, mkH, edgeA, edgeH) => `<tr><td>${lab}</td><td class="num">${simA}</td><td class="num">${simH}</td><td class="num muted">${mkA}</td><td class="num muted">${mkH}</td>
    <td>${edgeA == null ? "" : edgeHtml(edgeA)}</td><td>${edgeH == null ? "" : edgeHtml(edgeH)}</td></tr>`;
  const be = 110 / 210;
  const ats = sm.home_cover == null ? "" : row("Covers the spread", pct(sm.away_cover), pct(sm.home_cover), signed(m.away_spread), signed(m.home_spread), sm.away_cover - be, sm.home_cover - be);
  const ou = sm.over == null ? "" : `<tr><td>Total ${m.total}</td><td class="num" colspan="2">Over ${pct(sm.over)} · Under ${pct(sm.under)}</td><td class="num muted" colspan="2">-110 / -110</td>
    <td colspan="2">${edgeHtml(sm.over - be)} <span class="muted tiny">over</span> ${edgeHtml(sm.under - be)} <span class="muted tiny">under</span></td></tr>`;
  const played = d.home_score != null;
  box.innerHTML = `<div class="panel-head"><h3>Game simulation · ${sm.n.toLocaleString()} sims</h3><button class="primary" id="watch">▶ Watch a simulated game</button></div>
    <div class="table-scroll"><table class="lines-table"><tr><th></th><th class="team-a">Sim ${A}</th><th class="team-b">Sim ${H}</th><th>Market ${A}</th><th>Market ${H}</th><th>Edge ${A}</th><th>Edge ${H}</th></tr>
    ${row("Points", sm.away_pts, sm.home_pts, m.away_implied ?? "–", m.home_implied ?? "–")}
    ${row("Win %", pct(sm.away_win, 1), pct(sm.home_win, 1), pct(m.away_win_prob, 1), pct(m.home_win_prob, 1),
      m.away_win_prob == null ? null : sm.away_win - m.away_win_prob, m.home_win_prob == null ? null : sm.home_win - m.home_win_prob)}
    ${row("Fair moneyline", fmtOdds(toAmerican(clampP(sm.away_win))), fmtOdds(toAmerican(clampP(sm.home_win))), ml(m.away_ml), ml(m.home_ml))}
    ${row("Spread (median margin)", signed(-sm.spread), signed(sm.spread), signed(m.away_spread), signed(m.home_spread))}
    ${ats}${ou}
    ${row("Game total (avg)", sm.total, "", m.total ?? "–", "")}
    ${played ? row("<b>Final</b>", `<b>${d.away_score}</b>`, `<b>${d.home_score}</b>`, "", "") : ""}
    </table></div>
    <div class="grid2" style="margin-top:12px">
      <div><div class="muted tiny">${H} margin of victory (negative = ${A} wins). Dashed: market line${played ? " and final" : ""}.</div>
        ${histSvg(sm.hist_margin, -35, [{ x: m.home_spread == null ? null : -m.home_spread, label: "line" }, ...(played ? [{ x: d.home_score - d.away_score, label: "final" }] : [])], "var(--series-2)")}</div>
      <div><div class="muted tiny">Combined points.</div>
        ${histSvg(sm.hist_total, 10, [{ x: m.total, label: "total" }, ...(played ? [{ x: d.home_score + d.away_score, label: "final" }] : [])], "var(--series-1)")}</div>
    </div>
    <div class="note">Each sim plays the game snap by snap: play calls from both teams' tendencies by down, distance, field position, score and clock; targets and carries from each player's recent share (players listed Out/Doubtful or on IR removed); yards from each player's own season results against this defense; plus sacks, scrambles, turnovers, penalties, 4th-down decisions, kicks and overtime.
      No Vegas numbers go into the sim; the market columns are only shown for comparison. Its settings were tuned week by week against actual final scores and player stat lines. Edge = sim % minus the market's no-vig % (moneyline) or the -110 break-even (spread/total).
      How accurate it has been against real results, compared with Vegas, is in Settings → Sim track record.</div>
    <div id="simLog"></div>`;
  document.getElementById("watch").onclick = () => watchSim(d);
  renderSimPlayers(d);
}

function renderSimPlayers(d) {
  const box = document.getElementById("simPlayers");
  const ps = d.sim.players || [];
  const f1 = (v) => (v == null ? '<span class="muted">–</span>' : v.toFixed(1));
  const tbl = (team) => {
    const rows = ps.filter((p) => p.team === team);
    return `<table class="data"><tr><th>Player</th><th>Pass yds</th><th>Pass TD</th><th>Rush att</th><th>Rush yds</th><th>Rec</th><th>Rec yds</th><th>TD %</th></tr>
      ${rows.map((p) => `<tr><td><b>${esc(p.name)}</b> <span class="muted tiny">${p.pos || ""}</span></td><td class="num">${f1(p.pass_yds)}</td><td class="num">${f1(p.pass_tds)}</td>
        <td class="num">${f1(p.rush_att)}</td><td class="num">${f1(p.rush_yds)}</td><td class="num">${f1(p.receptions)}</td><td class="num">${f1(p.rec_yds)}</td>
        <td class="num">${p.td_prob == null ? "–" : pct(p.td_prob)}</td></tr>`).join("")}</table>`;
  };
  box.innerHTML = `<h3>Simulated player averages</h3>
    <div class="grid2"><div class="table-scroll"><h3 class="team-a">${d.away}</h3>${tbl(d.away)}</div><div class="table-scroll"><h3 class="team-b">${d.home}</h3>${tbl(d.home)}</div></div>
    <div class="note">Averages across all simulations (props in the Props tab use the full distribution, not just the average).</div>`;
}

function watchSim(d) {
  const box = document.getElementById("simLog");
  const log = d.sim.log || [];
  let i = 0, timer = null;
  box.innerHTML = `<div class="panel-head" style="margin-top:14px"><h3>One simulated game</h3>
      <div class="chips"><button id="simPause">Pause</button><button id="simEnd">Skip to end</button></div></div>
    <div class="sim-score" id="simScore"></div><div class="sim-log" id="simLines"></div>
    <div class="note">One random game out of the ${d.sim.n.toLocaleString()} (raw sim score, not scaled). Big plays, scores and turnovers are highlighted.</div>`;
  const lines = document.getElementById("simLines"), sc = document.getElementById("simScore");
  const hl = (t) => /TOUCHDOWN|INTERCEPTED|Field goal is GOOD|SAFETY|Turnover|fumble|FUMBLE/i.test(t) ? "big" : /for ([2-9]\d)\b/.test(t) ? "mid" : "";
  const add = () => {
    if (i >= log.length) { clearInterval(timer); timer = null; sc.innerHTML = `Final: ${esc(log.length ? log[log.length - 1].score : "")}`; return; }
    const e = log[i++];
    const qLab = e.q >= 5 ? "OT" : "Q" + e.q;
    lines.insertAdjacentHTML("afterbegin", `<div class="sl ${hl(e.play)}"><span class="muted">${qLab} ${e.clock}</span> <b class="${e.team === d.away ? "team-a" : "team-b"}">${e.team}</b> <span class="muted">${esc(e.dd)} ${esc(e.spot)}</span> ${esc(e.play)}</div>`);
    sc.textContent = `${qLab} ${e.clock} · ${e.score}`;
  };
  timer = setInterval(add, 350);
  document.getElementById("simPause").onclick = (ev) => {
    if (timer) { clearInterval(timer); timer = null; ev.target.textContent = "Resume"; }
    else { timer = setInterval(add, 350); ev.target.textContent = "Pause"; }
  };
  document.getElementById("simEnd").onclick = () => { clearInterval(timer); timer = null; while (i < log.length) add(); add(); };
  box.scrollIntoView({ behavior: "smooth", block: "start" });
}

function renderKeyEdges(d) {
  const box = document.getElementById("keyEdges");
  const big = d.edges.filter((e) => Math.abs(e.edge) >= 12).slice(0, 10);
  box.innerHTML = `<h3>Biggest mismatches</h3>` + (big.length ? big.map((e) => {
    const off = e.edge > 0;
    return `<div style="display:flex;justify-content:space-between;gap:8px;padding:6px 0;border-bottom:1px solid #262626">
      <span><b class="${e.offense === d.away ? "team-a" : "team-b"}">${e.offense}</b> offense vs <b class="${e.defense === d.away ? "team-a" : "team-b"}">${e.defense}</b> defense · ${esc(e.label)}</span>
      <span class="num">${e.off_rank} vs ${e.def_rank} <span class="edge-pill ${off ? "good" : "bad"}">${off ? "▲ Offense" : "▼ Defense"} +${Math.abs(e.edge)}</span></span></div>`;
  }).join("") : '<div class="muted">No large rank gaps in this matchup.</div>') +
  `<div class="note">Offense rank 1 = best offense; defense rank 1 = best defense. Gap = defense rank minus offense rank (+ favors the offense).</div>`;
}

function renderMatchup(d) {
  const box = document.getElementById("matchup");
  const A = d.away, H = d.home;
  const O = S.muOffense, D = O === A ? H : A;
  const cls = (t) => (t === A ? "team-a" : "team-b");
  const cats = [...new Set(d.metrics.map((m) => m.cat))];
  let body = "";
  if (S.muMode === "ovd") {
    body = `<table class="data"><tr><th>Metric</th><th class="${cls(O)}">${O} offense</th><th>Rank</th><th class="hide-sm" style="width:28%">Matchup</th><th>Rank</th><th class="${cls(D)}">${D} defense allows</th><th class="hide-sm">League avg</th><th>Edge</th></tr>`;
    for (const c of cats) {
      body += `<tr class="cat-row"><td colspan="8">${c}</td></tr>`;
      for (const mt of d.metrics.filter((x) => x.cat === c)) {
        const o = d.teams[O].off[mt.key] || {}, df = d.teams[D].def[mt.key] || {};
        let pill = '<span class="edge-pill neutral">Style</span>', bar = "";
        if (mt.hib !== null && o.rank != null && df.rank != null) {
          const e = df.rank - o.rank;
          pill = e >= 8 ? `<span class="edge-pill good">▲ ${O} O +${e}</span>` : e <= -8 ? `<span class="edge-pill bad">▼ ${D} D +${-e}</span>` : '<span class="edge-pill neutral">Even</span>';
          const w = Math.min(Math.abs(e) / 31, 1) * 50;
          bar = `<div class="mu-bar"><div style="position:absolute;left:50%;top:-2px;bottom:-2px;width:1px;background:#777"></div>
            <div class="fill" style="${e >= 0 ? `left:50%;width:${w}%;background:var(--good)` : `right:50%;width:${w}%;background:var(--critical)`}"></div></div>`;
        } else {
          bar = '<div class="muted tiny" style="text-align:center">tendency</div>';
        }
        body += `<tr><td>${esc(mt.label)}</td><td class="num">${fmtMetric(o.v, mt.fmt)}</td><td>${teamRank(o.rank, mt.hib)}</td>
          <td class="hide-sm">${bar}</td><td>${teamRank(df.rank, mt.hib)}</td><td class="num">${fmtMetric(df.v, mt.fmt)}</td>
          <td class="num muted hide-sm">${fmtMetric(d.league[mt.key], mt.fmt)}</td><td>${pill}</td></tr>`;
      }
    }
    body += "</table>";
  } else {
    body = `<table class="data"><tr><th>Metric</th><th class="team-a">${A} off</th><th class="team-b">${H} off</th><th class="team-a">${A} def</th><th class="team-b">${H} def</th><th>League avg</th></tr>`;
    for (const c of cats) {
      body += `<tr class="cat-row"><td colspan="6">${c}</td></tr>`;
      for (const mt of d.metrics.filter((x) => x.cat === c)) {
        const cell = (t, side) => { const x = d.teams[t][side][mt.key] || {}; return `<td class="num">${fmtMetric(x.v, mt.fmt)} ${teamRank(x.rank, mt.hib)}</td>`; };
        body += `<tr><td>${esc(mt.label)}</td>${cell(A, "off")}${cell(H, "off")}${cell(A, "def")}${cell(H, "def")}<td class="num muted">${fmtMetric(d.league[mt.key], mt.fmt)}</td></tr>`;
      }
    }
    body += "</table>";
  }
  box.innerHTML = `<div class="panel-head"><h3>${S.muMode === "ovd" ? `<span class="${cls(O)}">${O}</span> offense vs <span class="${cls(D)}">${D}</span> defense` : "Side-by-side team stats"}</h3>
    <div class="chips">
      ${S.muMode === "ovd" ? `<button class="primary toggle-btn" id="flip">⇄ Switch to ${D} offense vs ${O} defense</button>` : ""}
      <button id="mode">${S.muMode === "ovd" ? "Side-by-side view" : "Offense vs defense view"}</button></div></div>
    <div class="table-scroll">${d.teams[A].games ? body : '<div class="muted">No games played yet this season.</div>'}</div>
    <div class="note">All stats are season-to-date through the previous week (nflverse play-by-play). Scrimmage plays only; kneels/spikes excluded.
    Ranks are colored green (good for that unit) to red (bad). "Tendency" stats (pace, pass rate, PROE, aDOT) are ranked highest = 1 and aren't good/bad.</div>`;
  const flip = document.getElementById("flip");
  if (flip) flip.onclick = () => { S.muOffense = D; renderMatchup(d); };
  document.getElementById("mode").onclick = () => { S.muMode = S.muMode === "ovd" ? "sbs" : "ovd"; renderMatchup(d); };
}

function renderBetting(box, team, b, color) {
  const strip = (s) => [...(s || "")].map((c) => `<span class="badge" style="background:${c === "W" || c === "O" ? "var(--good-bg)" : c === "P" ? "#444" : "var(--bad-bg)"}">${c}</span>`).join(" ");
  box.innerHTML = `<h3><span style="color:${color}">${team}</span> betting profile</h3>
    <div class="chips">
      <span class="chip">Record <b>${b.record}</b></span><span class="chip">ATS <b>${b.ats}</b></span><span class="chip">O/U <b>${b.ou}</b></span>
      <span class="chip">Home ATS <b>${b.home_ats ?? "–"}</b></span><span class="chip">Away ATS <b>${b.away_ats ?? "–"}</b></span>
      <span class="chip">Fav ATS <b>${b.fav_ats ?? "–"}</b></span><span class="chip">Dog ATS <b>${b.dog_ats ?? "–"}</b></span>
      <span class="chip">Avg margin <b>${signed(b.avg_margin)}</b></span><span class="chip">Avg cover margin <b>${signed(b.avg_ats_margin)}</b></span>
      <span class="chip">Avg game total <b>${b.avg_total ?? "–"}</b></span></div>
    <div style="margin:10px 0" class="tiny muted">Last 5 ATS ${strip(b.last5_ats)} &nbsp; Last 5 O/U ${strip(b.last5_ou)}</div>
    <div class="table-scroll"><table class="data"><tr><th>Wk</th><th>Opp</th><th>Score</th><th>Spread</th><th>ATS</th><th>Total</th><th>O/U</th></tr>
    ${(b.games || []).map((g) => `<tr><td>${g.week}</td><td>${g.home ? "vs" : "@"} ${g.opp}</td><td class="num">${g.su} ${g.score}</td>
      <td class="num">${signed(g.spread)}</td><td>${g.ats}</td><td class="num">${g.total ?? "–"} <span class="muted">(${g.total_line ?? "–"})</span></td><td>${g.ou}</td></tr>`).join("")}
    </table></div>`;
}

async function renderGameProps(d) {
  const box = document.getElementById("gameProps");
  const P = await getProps(d.week);
  const rows = buildRows(P, { ...S.f, game: d.game_id, team: "", pos: "", prop: "", mode: "auto", minHit: 0, minGames: 3, dvpMin: 0, styleMin: 0, minSnap: 0, hideInj: true, homeAway: "", minImplied: "", search: "" });
  rows.sort((a, b) => b.score - a.score);
  box.innerHTML = `<div class="panel-head"><h3>Top props in this game (by Edge score)</h3><button class="primary" id="openProps">Open all in Player Props →</button></div>
    ${propTable(rows.slice(0, 12), P, false)}`;
  document.getElementById("openProps").onclick = () => { S.f.game = d.game_id; go("props"); };
  wireTable(box, rows.slice(0, 12), P);
}

// ---------------------------------------------------------------- props engine
function autoLine(key, vals) {
  if (key === "anytime_td") return 0.5;
  // book-style line: last-10 average rounded down to the nearest .5
  const avg = mean(vals.slice(-10));
  if (avg == null) return null;
  return Math.max(Math.floor(avg) + 0.5, 0.5);
}
function hitStats(vals, t) {
  const h = (arr) => ({ h: arr.filter((v) => v >= t).length, n: arr.length });
  const l5 = h(vals.slice(-5)), l10 = h(vals.slice(-10)), szn = h(vals);
  let streak = 0;
  for (let i = vals.length - 1; i >= 0 && vals[i] >= t; i--) streak++;
  const r = (x) => (x.n ? x.h / x.n : null);
  return { l5, l10, szn, r5: r(l5), r10: r(l10), rs: r(szn), streak };
}
const displayLine = (key, t, mode) => key === "anytime_td" ? (t <= 1 ? "Anytime" : `${t}+ TDs`) : mode === "auto" ? `o${t}` : `${t}+`;

function buildRows(P, f) {
  const out = [];
  const winKey = { l5: "r5", l10: "r10", season: "rs" }[f.window];
  const q = f.search.trim().toLowerCase();
  for (const p of P.players) {
    if (f.game && p.game_id !== f.game) continue;
    if (f.team && p.team !== f.team) continue;
    if (f.pos && p.pos !== f.pos) continue;
    if (q && !p.name.toLowerCase().includes(q)) continue;
    if (f.hideInj && (p.roster_status === "RES" || ["Out", "Doubtful"].includes(p.injury?.status))) continue;
    if (f.homeAway === "home" && !p.home) continue;
    if (f.homeAway === "away" && p.home) continue;
    if (f.minImplied !== "" && (p.team_implied == null || p.team_implied < Number(f.minImplied))) continue;
    if (f.minSnap && (p.snap_l3 == null || p.snap_l3 * 100 < f.minSnap)) continue;
    if (p.games < f.minGames) continue;
    for (const [key, pr] of Object.entries(p.props)) {
      if (f.prop && key !== f.prop) continue;
      const vals = pr.log.map((x) => x[2]);
      let t, st;
      if (f.mode === "ladder") {
        const ladder = [...P.prop_types[key].ladder].reverse();
        for (const rung of ladder) {
          const s2 = hitStats(vals, rung);
          const o2 = toAmerican(estProb(P, key, vals, rung, p.sim && p.sim[key]));
          if (s2[winKey] != null && s2[winKey] * 100 >= Math.max(f.minHit, 1) && oddsOk(o2, f)) { t = rung; st = s2; break; }
        }
        if (t == null) continue;
      } else {
        t = f.mode === "custom" && f.prop && f.threshold !== "" ? Number(f.threshold) : autoLine(key, vals);
        if (t == null) continue;
        st = hitStats(vals, t);
        if (f.minHit && (st[winKey] == null || st[winKey] * 100 < f.minHit)) continue;
      }
      const sd = p.sim ? p.sim[key] : null;
      const ep = estProb(P, key, vals, t, sd);
      const odds = ep == null ? null : toAmerican(ep);
      if (!oddsOk(odds, f)) continue;
      const sp = simP(P, key, sd, t);
      const rp = refProb(CFG.oddsSrc === "rough" || !sd ? ep : roughProb(P, key, vals, t));
      const edge = sp == null || rp == null ? null : sp - rp;
      if (f.minSim && (sp == null || sp * 100 < f.minSim)) continue;
      if (f.minEdge !== "" && (edge == null || edge * 100 < Number(f.minEdge))) continue;
      const dvpR = pr.dvp?.rank, stR = pr.style?.rank;
      if (f.dvpMin && (dvpR == null || dvpR < f.dvpMin)) continue;
      if (f.styleMin && (stR == null || stR < f.styleMin)) continue;
      const n5 = (x) => (x == null ? 0.5 : x);
      const score = 100 * (0.35 * n5(st.r10) + 0.2 * n5(st.r5) + 0.2 * n5(st.rs)
        + 0.15 * (dvpR == null ? 0.5 : (dvpR - 1) / 31) + 0.1 * (stR == null ? 0.5 : (stR - 1) / (pr.style.n_teams - 1)));
      out.push({ p, key, pr, t, st, vals, score, line: displayLine(key, t, f.mode === "ladder" ? "ladder" : (f.mode === "custom" && f.prop && f.threshold !== "" ? "custom" : "auto")),
        avg5: mean(vals.slice(-5)), avgS: mean(vals), dvpR, stR, odds, ep, sd, sp, so: sp == null ? null : toAmerican(sp), edge,
        hit: pr.actual == null ? null : pr.actual >= t });
    }
  }
  return out;
}

const SORTS = {
  score: (r) => r.score, name: (r) => r.p.name, odds: (r) => r.ep ?? -1, r5: (r) => r.st.r5 ?? -1, r10: (r) => r.st.r10 ?? -1,
  rs: (r) => r.st.rs ?? -1, avg5: (r) => (r.avg5 ?? 0) - r.t, dvp: (r) => r.dvpR ?? -1, style: (r) => r.stR ?? -1,
  sim: (r) => r.sp ?? -1, edge: (r) => r.edge ?? -9, proj: (r) => (r.sd ? r.sd.m - r.t : -999),
  snap: (r) => r.p.snap_l3 ?? -1, streak: (r) => r.st.streak, line: (r) => r.t, implied: (r) => r.p.team_implied ?? -1,
};

function propCards(rows, P) {
  const hc = (lab, x, r) => `<span class="hit" style="${hitStyle(r)}"><span class="hl">${lab}</span> ${x.h}/${x.n}</span>`;
  return `<div class="table-scroll cards">${rows.map((r, i) => {
    const p = r.p, open = S.expanded.has(`${p.id}|${r.key}`);
    const res = r.pr.actual == null ? "" : `<span class="${r.hit ? "result-hit" : "result-miss"}">Result ${r.pr.actual} ${r.hit ? "✔" : "✖"}</span>`;
    return `<div class="pcard clickable" data-i="${i}">
      <div class="pc-top"><div><div class="pl-name">${esc(p.name)} ${injBadge(p.injury, p.roster_status)}</div>
        <div class="pl-sub">${p.pos} · ${p.team} ${p.home ? "vs" : "@"} ${p.opp}${p.team_implied != null ? ` · TT ${p.team_implied}` : ""}</div></div>
        <div class="pc-score"><b>${r.score.toFixed(0)}</b><span class="pl-sub">score</span></div></div>
      <div class="pc-prop">${P.prop_types[r.key].label} <b>${r.line}</b> <b>${fmtOdds(r.odds)}</b> <span class="muted">avg L5 ${r.avg5 == null ? "–" : r.avg5.toFixed(1)} · szn ${r.avgS == null ? "–" : r.avgS.toFixed(1)}</span></div>
      ${r.sp != null ? `<div class="pc-sim">Sim <b>${pct(r.sp)}</b> <span class="muted">(${fmtOdds(r.so)})</span> · proj <b>${r.sd.m}</b> · Edge ${edgeHtml(r.edge)}</div>`
        : p.sim_out ? '<div class="pc-sim muted">Sim: not expected to play</div>' : ""}
      <div class="pc-hits">${hc("L5", r.st.l5, r.st.r5)}${hc("L10", r.st.l10, r.st.r10)}${hc("Szn", r.st.szn, r.st.rs)}</div>
      <div class="pc-ranks"><span>vs ${p.pos} ${rankHtml(r.dvpR, 32, false)}</span>
        <span>vs style ${r.pr.style ? rankHtml(r.stR, r.pr.style.n_teams, false) : "–"}</span>
        <span>snap ${p.snap_l3 == null ? "–" : pct(p.snap_l3)}</span>${res}</div>
      ${r.pr.style ? `<div class="pl-sub">${esc(r.pr.style.label)}</div>` : ""}
    </div>${open ? `<div class="detail" data-i="${i}"></div>` : ""}`;
  }).join("")}</div>`;
}

function propTable(rows, P, sortable = true) {
  if (isMobile()) return propCards(rows, P);
  const hasResults = rows.some((r) => r.pr.actual != null);
  const th = (k, lab, title = "") => `<th class="${sortable ? "sortable" : ""}" data-sort="${k}" title="${title}">${lab}${sortable && S.sort.key === k ? (S.sort.dir < 0 ? " ▼" : " ▲") : ""}</th>`;
  const hc = (x, r) => `<span class="hit" style="${hitStyle(r)}">${x.h}/${x.n} · ${r == null ? "–" : Math.round(r * 100) + "%"}</span>`;
  return `<div class="table-scroll"><table class="data"><tr>
    ${th("name", "Player")}<th>Prop</th>${th("line", "Line")}${th("odds", "Est. odds", CFG.oddsSrc === "sim" ? "Fair odds from the calibrated sim (Settings: switch to the rough stats-only estimate)" : "Rough stats-only estimate from his weighted average, how similar players' games spread around theirs, and his L10 hit rate (Settings)")}
    ${th("sim", "Sim", "Share of simulated games where he clears the line, with those as fair odds, and his average in the sims")}${th("edge", "Edge", "Calibrated sim probability minus the reference (Settings: rough estimate or -110)")}${th("r5", "L5")}${th("r10", "L10")}${th("rs", "Season")}
    ${th("avg5", "Avg L5 / Szn", "sorted by L5 average minus the line")}${th("streak", "Streak")}
    ${th("dvp", "Opp vs Pos", "Defense rank vs this position for this stat. 32 = allows the most = best for overs")}
    ${th("style", "Opp vs Style", "Defense rank vs this player's play style. 32 = most favorable")}
    ${th("snap", "Snap% L3")}${th("implied", "Team total")}${th("score", "Edge score", "Blend of hit rates (L10 35%, L5 20%, season 20%), DvP 15%, style 10%")}
    ${hasResults ? "<th>Result</th>" : ""}</tr>
    ${rows.map((r, i) => {
      const p = r.p, id = `${p.id}|${r.key}`;
      const open = S.expanded.has(id);
      return `<tr class="clickable" data-i="${i}">
        <td><div class="pl-name">${esc(p.name)} ${injBadge(p.injury, p.roster_status)}</div><div class="pl-sub">${p.pos} · ${p.team} ${p.home ? "vs" : "@"} ${p.opp}</div></td>
        <td>${P.prop_types[r.key].label}</td><td class="num"><b>${r.line}</b></td><td class="num">${fmtOdds(r.odds)}</td>
        <td class="num nowrap">${r.sp == null ? (p.sim_out ? '<span class="muted tiny">out</span>' : "–") : `<b>${pct(r.sp)}</b> <span class="muted">${fmtOdds(r.so)}</span><div class="pl-sub">proj ${r.sd.m}</div>`}</td>
        <td>${edgeHtml(r.edge)}</td>
        <td>${hc(r.st.l5, r.st.r5)}</td><td>${hc(r.st.l10, r.st.r10)}</td><td>${hc(r.st.szn, r.st.rs)}</td>
        <td class="num">${r.avg5 == null ? "–" : r.avg5.toFixed(1)} <span class="muted">/ ${r.avgS == null ? "–" : r.avgS.toFixed(1)}</span></td>
        <td class="num">${r.st.streak}</td>
        <td>${rankHtml(r.dvpR, 32, false)}</td>
        <td>${r.pr.style ? `${rankHtml(r.stR, r.pr.style.n_teams, false)}<div class="pl-sub">${esc(r.pr.style.label)}</div>` : '<span class="muted">–</span>'}</td>
        <td class="num">${p.snap_l3 == null ? "–" : pct(p.snap_l3)}</td>
        <td class="num">${p.team_implied ?? "–"}</td>
        <td class="num"><b>${r.score.toFixed(0)}</b></td>
        ${hasResults ? `<td class="num">${r.pr.actual == null ? "–" : `<span class="${r.hit ? "result-hit" : "result-miss"}">${r.pr.actual} ${r.hit ? "✔" : "✖"}</span>`}</td>` : ""}
      </tr>${open ? `<tr class="prop-detail"><td colspan="${hasResults ? 17 : 16}"><div class="detail" data-i="${i}"></div></td></tr>` : ""}`;
    }).join("")}</table></div>`;
}

function wireTable(box, rows, P, rerender) {
  box.querySelectorAll("th.sortable").forEach((h) => h.addEventListener("click", () => {
    const k = h.dataset.sort;
    S.sort = { key: k, dir: S.sort.key === k ? -S.sort.dir : -1 };
    rerender && rerender();
  }));
  box.querySelectorAll(".clickable").forEach((tr) => tr.addEventListener("click", () => {
    const r = rows[Number(tr.dataset.i)];
    const id = `${r.p.id}|${r.key}`;
    S.expanded.has(id) ? S.expanded.delete(id) : S.expanded.add(id);
    if (rerender) rerender();
    else { // game page: re-render just this table
      box.querySelector(".table-scroll").outerHTML = propTable(rows, P, false);
      wireTable(box, rows, P);
    }
  }));
  box.querySelectorAll(".detail").forEach((el) => renderDetail(el, rows[Number(el.dataset.i)], P));
}

function simRange(r) {
  if (!r.sd) return "";
  const d = r.sd;
  let rng = "";
  if (d.q) rng = `middle 80% of sims: <b>${d.q[4]}–${d.q[36]}</b>, median <b>${d.q[20]}</b>`;
  else if (d.ge.length) rng = d.ge.map((p, i) => `${i + 1}+: ${pct(p)}`).slice(0, 8).join(" · ");
  return `<div style="margin-top:10px"><b>Simulation:</b> averages <b>${d.m}</b> · ${rng}</div>`;
}

function renderDetail(el, r, P) {
  const lab = P.prop_types[r.key].label;
  const ladder = P.prop_types[r.key].ladder;
  const ladRows = ladder.map((t) => {
    const s = hitStats(r.vals, t);
    const c = (x, rr) => `<td><span class="hit" style="${hitStyle(rr)}">${x.h}/${x.n}</span></td>`;
    const sp2 = simP(P, r.key, r.sd, t);
    return `<tr><td class="num"><b>${r.key === "anytime_td" ? t + "+ TD" : t + "+"}</b></td><td class="num">${fmtOdds(toAmerican(estProb(P, r.key, r.vals, t, r.sd)))}</td>
      <td class="num">${sp2 == null ? "–" : `${pct(sp2)} <span class="muted">${fmtOdds(toAmerican(sp2))}</span>`}</td>${c(s.l5, s.r5)}${c(s.l10, s.r10)}${c(s.szn, s.rs)}</tr>`;
  }).join("");
  const dv = r.pr.dvp, sty = r.pr.style;
  const prof = r.p.profiles || {};
  const profLines = ["pass", "recv", "rush"].filter((k) => prof[k]).map((k) => {
    const x = prof[k];
    const extra = k === "rush" ? "" : ` · aDOT ${x.adot}`;
    return `<div><b>${{ pass: "Passing", recv: "Receiving", rush: "Rushing" }[k]}:</b> ${esc(x.label)} <span class="muted">(${x.n} ${k === "rush" ? "carries" : k === "pass" ? "attempts" : "targets"}${extra}${x.scramble_rate != null ? ` · scramble ${pct(x.scramble_rate, 1)}` : ""})</span></div>`;
  }).join("");
  const zones = sty ? `<div class="zone-grid" style="margin-top:8px">${sty.zones.map((z) => `
      <div class="zone"><div class="muted">${esc(z.label)}</div><div class="z-share">${pct(z.share)}</div>
      <div class="muted">of his ${sty.kind === "rush" ? "carries" : "targets"}</div>
      <div style="margin-top:4px">${r.p.opp} allows <b>${z.def_rate.toFixed(2)}</b> <span class="muted">(lg ${z.lg_rate.toFixed(2)})</span></div>
      <div>${rankHtml(z.rank, sty.n_teams, false)}</div></div>`).join("")}</div>` : "";
  el.innerHTML = `<div class="detail-grid">
    <div><h3 style="margin:4px 0 8px">${esc(r.p.name)} — ${lab} game log</h3><div class="chart"></div>
      <div class="note">Green = hit the line (${r.line}). Games with snaps but no stats count as 0. Snap% season ${pct(r.p.snap_season)}, target share L3 ${pct(r.p.tgt_share_l3, 1)} / season ${pct(r.p.tgt_share_season, 1)}.</div>
      ${profLines ? `<div style="margin-top:10px">${profLines}</div>` : ""}
      ${simRange(r)}</div>
    <div><h3 style="margin:4px 0 8px">Alt lines</h3>
      <table class="data"><tr><th>Threshold</th><th>Est. odds</th><th>Sim</th><th>L5</th><th>L10</th><th>Season</th></tr>${ladRows}</table></div>
  </div>
  <div class="detail-grid">
    <div><h3 style="margin:8px 0">Defense vs playstyle ${sty ? rankHtml(sty.rank, sty.n_teams, false) : ""}</h3>
      ${sty ? `<div class="muted tiny">${r.p.opp} vs a <b>${esc(sty.label)}</b>, measured by ${esc(sty.metric)}, weighted by this player's usage mix: <b>${sty.value}</b> vs league ${sty.lg}. Per zone:</div>${zones}`
        : '<div class="muted">Not enough usage yet to profile this player for this prop.</div>'}</div>
    <div><h3 style="margin:8px 0">Defense vs position ${dv ? rankHtml(dv.rank, 32, false) : ""}</h3>
      ${dv ? `<div>${r.p.opp} allows <b>${dv.val}</b> ${lab.toLowerCase()} per game to ${r.p.pos}s (league avg ${dv.lg}).</div>` : '<div class="muted">No data.</div>'}
      <div class="note">Ranks: 32 = allows the most (best for an over), 1 = allows the least.</div></div>
  </div>`;
  Charts.gameLog(el.querySelector(".chart"), {
    games: r.pr.log.map((x) => ({ w: x[0], opp: x[1], v: x[2] })), threshold: r.t, label: lab,
  });
}

// ---------------------------------------------------------------- props view
async function renderProps() {
  const P = await getProps(S.week);
  const f = S.f;
  const teamsList = [...new Set(P.players.map((p) => p.team))].sort();
  const opt = (v, l, cur) => `<option value="${esc(v)}" ${String(cur) === String(v) ? "selected" : ""}>${esc(l)}</option>`;
  const ladderHint = f.prop ? P.prop_types[f.prop].ladder.join(", ") : "";
  $app.innerHTML = `
    <div class="panel"><div class="panel-head"><h3>Player props · ${esc(S.weeks.weeks.find((w) => w.week === S.week)?.label || "")}</h3>
      <span class="chips"><button id="p-save">★ Save filter</button><button id="reset">Reset filters</button></span></div>
    <details class="filter-box" ${(S.filtersOpen ?? !isMobile()) ? "open" : ""}><summary>Filters</summary>
    <div class="filters">
      <label>Search player<input id="f-search" value="${esc(f.search)}" placeholder="Name…"></label>
      <label>Game<select id="f-game">${opt("", "All games", f.game)}${P.games.map((g) => opt(g.game_id, g.label, f.game)).join("")}</select></label>
      <label>Team<select id="f-team">${opt("", "All teams", f.team)}${teamsList.map((t) => opt(t, t, f.team)).join("")}</select></label>
      <label>Position<select id="f-pos">${["", "QB", "RB", "WR", "TE"].map((p) => opt(p, p || "All", f.pos)).join("")}</select></label>
      <label>Prop type<select id="f-prop">${opt("", "All props", f.prop)}${Object.entries(P.prop_types).map(([k, v]) => opt(k, v.label, f.prop)).join("")}</select></label>
      <label>Line mode<select id="f-mode">
        ${opt("auto", "Auto line (L10 average)", f.mode)}${opt("custom", "Custom threshold (X+)", f.mode)}${opt("ladder", "Alt-line finder (best rung)", f.mode)}</select></label>
      <label>Threshold ${f.prop ? "" : "(pick a prop type)"}<input id="f-threshold" type="number" step="0.5" value="${esc(f.threshold)}" ${f.mode === "custom" && f.prop ? "" : "disabled"} placeholder="${ladderHint ? "e.g. " + P.prop_types[f.prop].ladder[3] : ""}"></label>
      <label>Hit-rate window<select id="f-window">${opt("l5", "Last 5", f.window)}${opt("l10", "Last 10", f.window)}${opt("season", "Season", f.window)}</select></label>
      <label>Min hit rate %<input id="f-minHit" type="number" min="0" max="100" step="5" value="${f.minHit}"></label>
      <label>Min games played<input id="f-minGames" type="number" min="0" value="${f.minGames}"></label>
      <label>Opp vs position rank ≥<input id="f-dvpMin" type="number" min="0" max="32" value="${f.dvpMin}"></label>
      <label>Opp vs playstyle rank ≥<input id="f-styleMin" type="number" min="0" max="32" value="${f.styleMin}"></label>
      <label>Min snap % (L3)<input id="f-minSnap" type="number" min="0" max="100" step="5" value="${f.minSnap}"></label>
      <label>Min team implied total<input id="f-minImplied" type="number" step="0.5" value="${esc(f.minImplied)}"></label>
      <label>Est. odds from (most favored)<select id="f-oddsMin">${opt("", "Any", f.oddsMin)}${["-1000", "-500", "-400", "-300", "-250", "-200", "-175", "-150", "-130", "-120", "-110", "+100"].map((o) => opt(o, o, f.oddsMin)).join("")}</select></label>
      <label>Est. odds to (longest)<select id="f-oddsMax">${opt("", "Any", f.oddsMax)}${["-150", "-120", "-110", "+100", "+110", "+120", "+150", "+175", "+200", "+250", "+300", "+400", "+500"].map((o) => opt(o, o, f.oddsMax)).join("")}</select></label>
      ${P.sim_n ? `<label>Min sim hit %<input id="f-minSim" type="number" min="0" max="100" step="5" value="${f.minSim}"></label>
      <label>Min edge vs ${CFG.edgeRef === "-110" ? "-110" : "rough est."}<select id="f-minEdge">${opt("", "Any", f.minEdge)}${["0", "3", "5", "8", "10", "15", "20"].map((o) => opt(o, "+" + o + "%", f.minEdge)).join("")}</select></label>` : ""}
      <label>Home / away<select id="f-homeAway">${opt("", "Both", f.homeAway)}${opt("home", "Home", f.homeAway)}${opt("away", "Away", f.homeAway)}</select></label>
      <label class="check"><input id="f-hideInj" type="checkbox" ${f.hideInj ? "checked" : ""}> Hide Out / Doubtful / IR</label>
    </div></details>
    <div class="note">Line modes: <b>Auto</b> sets a line at each player's last-10 average, rounded to a .5 (≈ where a book would hang it). <b>Custom</b> checks everyone at your number, e.g. Receiving Yards 40 → "40+ in 8/10".
      <b>Alt-line finder</b> shows the highest alt rung (${ladderHint || "per-prop ladder"}) where the player clears your min hit rate in the chosen window.
      nflverse has no sportsbook prop lines, so compare these thresholds to your book's numbers.
      <b>Est. odds</b> come from ${CFG.oddsSrc === "sim" ? "the <b>sim</b> (calibrated; players without a sim use the rough estimate)" : `the <b>rough estimate</b>: his weighted average (${CFG.wL5}% last 5, ${CFG.wL10}% last 10, ${CFG.wS}% season), how games spread around that level for similar players in earlier weeks, blended with his L10 hit rate`}. Change it in Settings. Use the odds range to hide legs like -2000.
      ${P.sim_n ? `<b>Sim</b> = how often he cleared the line across ${P.sim_n.toLocaleString()} play-by-play simulations of his game, corrected by how earlier weeks' sim percentages actually hit (fair odds next to it). <b>Edge</b> = Sim % minus the ${CFG.edgeRef === "-110" ? "-110 break-even (52.4%)" : "rough estimate's probability"}. If your book pays better than the Sim odds, the bet has value by the sim.` : ""}</div>
    </div>
    <div id="savedBox"></div>
    <div class="panel" id="propsOut"></div>`;
  const bind = (id, key, num = false, evt = "input") => {
    const e = document.getElementById(id);
    e.addEventListener(evt, () => {
      f[key] = e.type === "checkbox" ? e.checked : num ? (e.value === "" ? 0 : Number(e.value)) : e.value;
      S.limit = 150;
      if (["prop", "mode"].includes(key)) { if (key === "prop") f.threshold = ""; renderProps(); } else drawProps(P);
    });
  };
  bind("f-search", "search"); bind("f-game", "game", false, "change"); bind("f-team", "team", false, "change");
  bind("f-pos", "pos", false, "change"); bind("f-prop", "prop", false, "change"); bind("f-mode", "mode", false, "change");
  bind("f-threshold", "threshold"); bind("f-window", "window", false, "change"); bind("f-minHit", "minHit", true);
  bind("f-minGames", "minGames", true); bind("f-dvpMin", "dvpMin", true); bind("f-styleMin", "styleMin", true);
  bind("f-minSnap", "minSnap", true); bind("f-minImplied", "minImplied"); bind("f-homeAway", "homeAway", false, "change");
  bind("f-hideInj", "hideInj", false, "change");
  const fb = document.querySelector(".filter-box");
  fb.addEventListener("toggle", () => { S.filtersOpen = fb.open; });
  bind("f-oddsMin", "oddsMin", false, "change"); bind("f-oddsMax", "oddsMax", false, "change");
  if (P.sim_n) { bind("f-minSim", "minSim", true); bind("f-minEdge", "minEdge", false, "change"); }
  document.getElementById("reset").onclick = () => {
    Object.assign(f, { game: "", team: "", pos: "", prop: "", mode: "auto", threshold: "", window: "l10", minHit: 0, minGames: CFG.minGames,
      dvpMin: 0, styleMin: 0, minSnap: 0, hideInj: CFG.hideInj, homeAway: "", minImplied: "", search: "", oddsMin: "", oddsMax: "", minSim: 0, minEdge: "" });
    renderProps();
  };
  document.getElementById("p-save").onclick = () => saveFilter("props", S.f);
  renderSaved("props");
  drawProps(P);
}

function drawProps(P) {
  const box = document.getElementById("propsOut");
  const rows = buildRows(P, S.f);
  const fn = SORTS[S.sort.key] || SORTS.score;
  rows.sort((a, b) => { const x = fn(a), y = fn(b); return (x > y ? 1 : x < y ? -1 : 0) * S.sort.dir; });
  const shown = rows.slice(0, S.limit);
  const withRes = rows.filter((r) => r.hit != null);
  const hits = withRes.filter((r) => r.hit).length;
  const simRes = withRes.filter((r) => r.edge != null && r.edge * 100 >= CFG.edgePill);
  const simHits = simRes.filter((r) => r.hit).length;
  const sortSel = isMobile() ? `<select id="m-sort">${[["score", "Edge score"], ["edge", "Sim edge"], ["sim", "Sim hit %"], ["odds", "Most favored odds"], ["r10", "L10 hit %"], ["r5", "L5 hit %"], ["rs", "Season hit %"], ["dvp", "Opp vs pos"], ["style", "Opp vs style"], ["avg5", "L5 avg − line"], ["streak", "Streak"]]
    .map(([k, l]) => `<option value="${k}" ${S.sort.key === k ? "selected" : ""}>Sort: ${l}</option>`).join("")}</select>` : "";
  box.innerHTML = `<div class="summary-bar">${sortSel}<span><b>${rows.length}</b> props match</span>
    ${withRes.length ? `<span>Backtest for this week: <b>${hits}/${withRes.length}</b> hit (${pct(hits / withRes.length, 1)}). Every number here uses only games before this week.</span>
    ${simRes.length ? `<span>Sim edge ≥ +${CFG.edgePill}%: <b>${simHits}/${simRes.length}</b> (${pct(simHits / simRes.length, 1)}), avg sim ${pct(mean(simRes.map((r) => r.sp)), 1)}</span>` : ""}` : ""}
    <span class="muted">${isMobile() ? "Tap a card" : "Click a row"} for the game log, alt lines, and the playstyle breakdown.</span></div>
    ${propTable(shown, P)}
    ${rows.length > S.limit ? `<div style="text-align:center;margin-top:12px"><button id="more">Show more (${rows.length - S.limit} left)</button></div>` : ""}`;
  wireTable(box, shown, P, () => drawProps(P));
  const ms = document.getElementById("m-sort");
  if (ms) ms.onchange = () => { S.sort = { key: ms.value, dir: -1 }; drawProps(P); };
  const more = document.getElementById("more");
  if (more) more.onclick = () => { S.limit += 150; drawProps(P); };
}

// ---------------------------------------------------------------- game bets
const BET_TYPES = { win: "Moneyline", cover: "Spread", alt_spread: "Alt spreads", over: "Total", alt_total: "Alt totals", team_total: "Team totals" };
const BF_DEFAULT = { types: ["win", "cover", "over"], game: "", team: "", side: "", minSim: 50, maxSim: 100, minEdge: "", priced: false,
  oddsMin: "", oddsMax: "", rest: "", roof: "", minWind: "", div: "", model: "", minTotal: "", maxTotal: "", sort: "p" };
S.bf = { ...BF_DEFAULT, types: [...BF_DEFAULT.types] };
const gameStart = (g) => {
  if (!g.gameday) return null;
  const mo = Number(g.gameday.slice(5, 7)), dst = mo >= 4 && mo <= 10 || (mo === 11 && Number(g.gameday.slice(8, 10)) < 3) || (mo === 3 && Number(g.gameday.slice(8, 10)) > 9);
  return new Date(`${g.gameday}T${g.gametime || "13:00"}:00${dst ? "-04:00" : "-05:00"}`);
};
function gradeBet(b, hs, as, outcome) {
  if (hs == null || as == null) return null;
  const mg = hs - as, tot = hs + as, s = b.s, l = b.l;
  let x;
  if ((s === "home" || s === "away") && l == null) x = s === "home" ? mg : -mg;
  else if (s === "home" || s === "away") x = (s === "home" ? mg : -mg) + l;
  else if (s === "over" || s === "under") x = s === "over" ? tot - l : l - tot;
  else { const sc = s.startsWith("home") ? hs : as; x = s.endsWith("_o") ? sc - l : l - sc; }
  return x === 0 ? null : x > 0;
}
function betRows(G, f) {
  const out = [];
  for (const g of G) {
    const sm = g.sim, m = g.market || {}, c = g.ctx || {};
    if (!sm || !sm.bets) continue;
    if (f.game && String(g.game_id) !== String(f.game)) continue;
    if (f.roof === "dome" && !["dome", "closed"].includes(g.roof)) continue;
    if (f.roof === "outdoors" && ["dome", "closed"].includes(g.roof)) continue;
    if (f.minWind !== "" && !((c.wind ?? 0) >= Number(f.minWind) && !["dome", "closed"].includes(g.roof))) continue;
    if (f.div === "yes" && !g.div_game) continue;
    if (f.div === "no" && g.div_game) continue;
    if (f.minTotal !== "" && sm.total < Number(f.minTotal)) continue;
    if (f.maxTotal !== "" && sm.total > Number(f.maxTotal)) continue;
    for (const b of sm.bets) {
      const key = b.t;
      if (!f.types.includes(key)) continue;
      const side = b.s.startsWith("home") ? "home" : b.s.startsWith("away") ? "away" : null;
      const team = side ? g[side] : null, opp = side ? g[side === "home" ? "away" : "home"] : null;
      const isOver = b.s === "over" || b.s.endsWith("_o"), isUnder = b.s === "under" || b.s.endsWith("_u");
      const fav = side ? (side === "home" ? sm.home_win >= 0.5 : sm.away_win > 0.5) : null;
      if (f.side === "home" && side !== "home") continue;
      if (f.side === "away" && side !== "away") continue;
      if (f.side === "fav" && fav !== true) continue;
      if (f.side === "dog" && fav !== false) continue;
      if (f.side === "over" && !isOver) continue;
      if (f.side === "under" && !isUnder) continue;
      if (f.team && g.home !== f.team && g.away !== f.team) continue;
      if (f.team && side && team !== f.team) continue;
      const rT = side ? c[`${side}_rest`] : null, rO = side ? c[`${side === "home" ? "away" : "home"}_rest`] : null;
      if (f.rest === "short" && !(rT != null && rT <= 5)) continue;
      if (f.rest === "bye" && !(rT != null && rT >= 10)) continue;
      if (f.rest === "rested" && !(rT != null && rO != null && rT > rO)) continue;
      // simple model agrees: its projected margin is on this side of the bet's line
      if (f.model && side && g.proj && b.t !== "team_total") {
        const pm = -g.proj.home_spread, mySide = side === "home" ? pm + (b.l ?? 0) : -pm + (b.l ?? 0);
        if ((f.model === "agree") !== (mySide > 0)) continue;
      }
      if (f.model && (b.s === "over" || b.s === "under") && g.proj) {
        const d = g.proj.total - b.l;
        if ((f.model === "agree") !== (b.s === "over" ? d > 0 : d < 0)) continue;
      }
      let label, price = null, pair = null;
      if (b.t === "win") { label = `${team} ML`; price = m[`${side}_ml`]; pair = [m.home_ml, m.away_ml]; }
      else if (b.t === "cover" || b.t === "alt_spread") {
        label = `${team} ${signed(b.l)}`;
        if (b.t === "cover") { pair = [m.home_spread_odds ?? -110, m.away_spread_odds ?? -110]; price = side === "home" ? pair[0] : pair[1]; }
      } else if (b.t === "over" || b.t === "alt_total") {
        label = `${isOver ? "Over" : "Under"} ${b.l}`;
        if (b.t === "over") { pair = [m.over_odds ?? -110, m.under_odds ?? -110]; price = isOver ? pair[0] : pair[1]; }
      } else label = `${team} ${isOver ? "o" : "u"}${b.l} pts`;
      let mp = null;
      if (pair && pair[0] != null && pair[1] != null) { const nv = noVig(pair[0], pair[1]); mp = b.t === "win" ? (side === "home" ? nv[0] : nv[1]) : (b.s === "home" || b.s === "over" ? nv[0] : nv[1]); }
      const edge = mp == null ? null : b.p - mp;
      if (b.p * 100 < f.minSim || b.p * 100 > f.maxSim) continue;
      if (f.priced && price == null) continue;
      if (f.minEdge !== "" && (edge == null || edge * 100 < Number(f.minEdge))) continue;
      const odds = price ?? toAmerican(clampP(b.p));
      if (!oddsOk(odds, f)) continue;
      out.push({ g, b, key, label, side, team, opp, price, mp, edge, odds, p: b.p, hit: gradeBet(b, g.home_score, g.away_score, g.outcome) });
    }
  }
  return out;
}
const tally = (rows, prob = (r) => r.p) => {
  const R = rows.filter((r) => r.hit != null);
  return { n: R.length, w: R.filter((r) => r.hit).length, exp: R.length ? mean(R.map(prob)) : null };
};
const recHtml = (t) => (t && t.n ? `<b>${t.w}-${t.n - t.w}</b> (${pct(t.w / t.n, 1)}) <span class="muted">sim expected ${pct(t.exp, 1)}</span>` : '<span class="muted">no graded bets yet</span>');

async function renderBets() {
  const G = await api(`data/w${S.week}/games.json`);
  const f = S.bf;
  const teams = [...new Set(G.flatMap((g) => [g.home, g.away]))].sort();
  const opt = (v, l, cur) => `<option value="${esc(v)}" ${String(cur) === String(v) ? "selected" : ""}>${esc(l)}</option>`;
  $app.innerHTML = `
    <div class="panel"><div class="panel-head"><h3>Game bets · ${esc(S.weeks.weeks.find((w) => w.week === S.week)?.label || "")}</h3>
      <span class="chips"><button id="b-save">★ Save filter</button><button id="b-reset">Reset filters</button></span></div>
    <details class="filter-box" ${(S.bfOpen ?? !isMobile()) ? "open" : ""}><summary>Filters</summary>
    <div class="chips" style="margin:6px 0 10px">${Object.entries(BET_TYPES).map(([k, l]) => `<label class="check"><input type="checkbox" data-type="${k}" ${f.types.includes(k) ? "checked" : ""}> ${l}</label>`).join("")}</div>
    <div class="filters">
      <label>Game<select id="b-game">${opt("", "All games", f.game)}${G.map((g) => opt(g.game_id, `${g.away} @ ${g.home}`, f.game)).join("")}</select></label>
      <label>Team<select id="b-team">${opt("", "All teams", f.team)}${teams.map((t) => opt(t, t, f.team)).join("")}</select></label>
      <label>Side<select id="b-side">${[["", "Any"], ["home", "Home team"], ["away", "Away team"], ["fav", "Sim favorite"], ["dog", "Sim underdog"], ["over", "Overs"], ["under", "Unders"]].map(([v, l]) => opt(v, l, f.side)).join("")}</select></label>
      <label>Min sim %<input id="b-minSim" type="number" min="0" max="100" step="5" value="${f.minSim}"></label>
      <label>Max sim %<input id="b-maxSim" type="number" min="0" max="100" step="5" value="${f.maxSim}"></label>
      <label>Min edge vs market<select id="b-minEdge">${[["", "Any"], ["0", "+0%"], ["3", "+3%"], ["5", "+5%"], ["8", "+8%"], ["10", "+10%"]].map(([v, l]) => opt(v, l, f.minEdge)).join("")}</select></label>
      <label>Odds from (most favored)<select id="b-oddsMin">${opt("", "Any", f.oddsMin)}${[-500, -300, -200, -150, -120, -110, 100].map((o) => opt(o, fmtOdds(o), f.oddsMin)).join("")}</select></label>
      <label>Odds to (longest)<select id="b-oddsMax">${opt("", "Any", f.oddsMax)}${[-150, -110, 100, 120, 150, 200, 300, 500].map((o) => opt(o, fmtOdds(o), f.oddsMax)).join("")}</select></label>
      <label>Rest<select id="b-rest">${[["", "Any"], ["short", "Team on a short week"], ["bye", "Team off a bye"], ["rested", "Team more rested"]].map(([v, l]) => opt(v, l, f.rest)).join("")}</select></label>
      <label>Roof<select id="b-roof">${[["", "Any"], ["dome", "Dome / closed"], ["outdoors", "Outdoors"]].map(([v, l]) => opt(v, l, f.roof)).join("")}</select></label>
      <label>Wind at least (mph)<input id="b-minWind" type="number" min="0" step="5" value="${esc(f.minWind)}"></label>
      <label>Division game<select id="b-div">${[["", "Any"], ["yes", "Yes"], ["no", "No"]].map(([v, l]) => opt(v, l, f.div)).join("")}</select></label>
      <label>Simple model<select id="b-model">${[["", "Any"], ["agree", "Agrees with the bet"], ["disagree", "Disagrees"]].map(([v, l]) => opt(v, l, f.model)).join("")}</select></label>
      <label>Sim total points ≥<input id="b-minTotal" type="number" step="0.5" value="${esc(f.minTotal)}"></label>
      <label>Sim total points ≤<input id="b-maxTotal" type="number" step="0.5" value="${esc(f.maxTotal)}"></label>
      <label class="check"><input id="b-priced" type="checkbox" ${f.priced ? "checked" : ""}> Only bets with a real market price</label>
      <label>Sort<select id="b-sort">${[["p", "Sim %"], ["edge", "Edge vs market"], ["odds", "Most favored odds"], ["time", "Start time"]].map(([v, l]) => opt(v, l, f.sort)).join("")}</select></label>
    </div>
    <div class="note">Sim % = how often the bet won across the simulations (with the game-bet correction where it has tested better; pushes excluded). Market lines and prices come from nflverse (closing lines; −110 when no price is listed) for the moneyline, spread and total; alt spreads/totals (market line ± 3 and 7) and team totals (at the market-implied score) are sim-only, shown with fair odds. Edge = sim % minus the market's no-vig chance.</div>
    </details></div>
    <div id="savedBox"></div>
    <div class="panel" id="betsOut"></div>`;
  const val = (id) => document.getElementById(id);
  const upd = (id, key, num = false, evt = "change") => val(id).addEventListener(evt, () => {
    const e = val(id); f[key] = e.type === "checkbox" ? e.checked : num ? (e.value === "" ? 0 : Number(e.value)) : e.value; drawBets(G);
  });
  upd("b-game", "game"); upd("b-team", "team"); upd("b-side", "side"); upd("b-minSim", "minSim", true, "input"); upd("b-maxSim", "maxSim", true, "input");
  upd("b-minEdge", "minEdge"); upd("b-oddsMin", "oddsMin"); upd("b-oddsMax", "oddsMax"); upd("b-rest", "rest"); upd("b-roof", "roof"); upd("b-minWind", "minWind", false, "input"); upd("b-div", "div"); upd("b-model", "model");
  upd("b-minTotal", "minTotal", false, "input"); upd("b-maxTotal", "maxTotal", false, "input"); upd("b-priced", "priced"); upd("b-sort", "sort");
  $app.querySelectorAll("[data-type]").forEach((c) => c.addEventListener("change", () => {
    f.types = [...$app.querySelectorAll("[data-type]:checked")].map((x) => x.dataset.type); drawBets(G);
  }));
  const fb = $app.querySelector(".filter-box");
  fb.addEventListener("toggle", () => { S.bfOpen = fb.open; });
  val("b-reset").onclick = () => { S.bf = { ...BF_DEFAULT, types: [...BF_DEFAULT.types] }; renderBets(); };
  val("b-save").onclick = () => saveFilter("bets", S.bf);
  renderSaved("bets");
  drawBets(G);
}
function drawBets(G) {
  const f = S.bf, rows = betRows(G, f);
  const key = { p: (r) => r.p, edge: (r) => r.edge ?? -9, odds: (r) => oddsProb(r.odds), time: (r) => -(gameStart(r.g)?.getTime() || 0) }[f.sort] || ((r) => r.p);
  rows.sort((a, b) => key(b) - key(a));
  const t = tally(rows);
  const box = document.getElementById("betsOut");
  const res = (r) => (r.g.home_score == null ? "" : r.hit == null ? '<span class="muted">push</span>' : r.hit ? '<span style="color:var(--good)">✔</span>' : '<span style="color:var(--critical)">✖</span>');
  const gl = (g) => `${g.away} @ ${g.home}${g.home_score != null ? ` <span class="muted">${g.away_score}-${g.home_score}</span>` : ` <span class="muted">${kickoff(g)}</span>`}`;
  box.innerHTML = `<div class="summary-bar"><span><b>${rows.length}</b> bets match</span>${t.n ? `<span>Results this day: ${recHtml(t)}</span>` : ""}</div>
    ${isMobile() ? rows.slice(0, 300).map((r) => `<div class="pcard"><div class="pc-top"><div><div class="pl-name">${esc(r.label)} ${res(r)}</div><div class="pl-sub">${gl(r.g)}</div></div>
        <div class="pc-score"><b>${pct(r.p)}</b><span class="pl-sub">sim</span></div></div>
        <div class="pc-sim">Fair ${fmtOdds(toAmerican(clampP(r.p)))}${r.price != null ? ` · market <b>${fmtOdds(r.price)}</b> (${pct(r.mp)}) · Edge ${edgeHtml(r.edge)}` : ' · <span class="muted">sim-only line</span>'}</div></div>`).join("")
    : `<table class="data"><tr><th>Game</th><th>Bet</th><th>Sim %</th><th>Fair odds</th><th>Market</th><th>No-vig</th><th>Edge</th><th>Result</th></tr>
      ${rows.slice(0, 400).map((r) => `<tr><td>${gl(r.g)}</td><td><b>${esc(r.label)}</b></td><td class="num"><b>${pct(r.p, 1)}</b></td><td class="num">${fmtOdds(toAmerican(clampP(r.p)))}</td>
        <td class="num">${r.price != null ? fmtOdds(r.price) : '<span class="muted">–</span>'}</td><td class="num">${r.mp != null ? pct(r.mp, 1) : "–"}</td><td class="num">${edgeHtml(r.edge)}</td><td>${res(r)}</td></tr>`).join("")}</table>`}
    ${rows.length > 400 ? `<div class="muted">Showing the first 400; narrow the filters to see the rest.</div>` : ""}`;
}

// ---------------------------------------------------------------- saved filters
const SAVED_KEY = "eb-nfl-saved";
const loadSaved = () => { try { return JSON.parse(localStorage.getItem(SAVED_KEY) || "[]"); } catch (e) { return []; } };
const storeSaved = (a) => localStorage.setItem(SAVED_KEY, JSON.stringify(a));
const UNIT = "weeks";
const BACKFILL_RANGES = [[3, "Last 3 weeks"], [6, "Last 6 weeks"], [0, "Whole season"]];
function saveFilter(kind, f) {
  const name = prompt("Name this filter:", kind === "bets" ? "My game bets" : "My props");
  if (!name) return;
  const copy = JSON.parse(JSON.stringify(f));
  copy.game = "";  // a single game doesn't carry over to other days
  const all = loadSaved();
  all.push({ id: Date.now().toString(36), name: name.trim(), kind, f: copy, saved: new Date().toISOString() });
  storeSaved(all);
  S.savedOpen = true;
  renderSaved(kind);
}
const finishedPeriods = () => S.weeks.weeks.map((w) => w.week).filter((k) => Number(k) <= Number(S.weeks.current));
async function periodRows(kind, f, key) {
  if (kind === "bets") return betRows(await api(`data/w${key}/games.json`), f);
  const P = await getProps(key);
  return buildRows(P, f);
}
const propProb = (r) => r.sp ?? r.ep;
async function backfill(entry, range) {
  let keys = finishedPeriods();
  if (range) keys = keys.slice(-range - 1);
  const rows = [];
  for (const k of keys) {
    try { rows.push(...(await periodRows(entry.kind, entry.f, k))); } catch (e) { /* missing day */ }
  }
  return tally(rows, entry.kind === "bets" ? (r) => r.p : propProb);
}
async function sinceSaved(entry) {
  let idx;
  try { idx = await api("data/locked/index.json"); } catch (e) { return null; }
  const savedAt = new Date(entry.saved), day0 = entry.saved.slice(0, 10);
  const rows = [];
  for (const k of idx.days) {
    if (String(k) < day0 && !/^\d+$/.test(k)) continue;
    let L, cur;
    try { L = await api(`data/locked/${k}.json`); cur = await api(`data/w${k}/games.json`); } catch (e) { continue; }
    const fin = Object.fromEntries(cur.filter((g) => g.home_score != null).map((g) => [String(g.game_id), g]));
    const gids = Object.keys(L.games).filter((gid) => fin[gid] && gameStart(L.games[gid]) >= savedAt);
    if (!gids.length) continue;
    if (entry.kind === "bets") {
      const G = gids.map((gid) => ({ ...L.games[gid], home_score: fin[gid].home_score, away_score: fin[gid].away_score, outcome: fin[gid].outcome }));
      rows.push(...betRows(G, entry.f));
    } else {
      const P = await getProps(k);
      const act = {};
      for (const p of P.players) for (const [key, pr] of Object.entries(p.props)) act[`${p.game_id}|${p.id}|${key}`] = pr.actual;
      const players = gids.flatMap((gid) => (L.players[gid] || []).map((p) => {
        const q = JSON.parse(JSON.stringify(p));
        for (const [key, pr] of Object.entries(q.props)) pr.actual = act[`${gid}|${q.id}|${key}`] ?? null;
        return q;
      }));
      rows.push(...buildRows({ ...L.meta, games: [], players }, { ...entry.f, game: "" }));
    }
  }
  return tally(rows, entry.kind === "bets" ? (r) => r.p : propProb);
}
function describeFilter(e) {
  const f = e.f, bits = [];
  if (e.kind === "bets") {
    bits.push(f.types.map((t) => BET_TYPES[t] || t).join(", "));
    if (f.side) bits.push(f.side); if (f.team) bits.push(f.team);
    if (f.minSim) bits.push(`sim ≥ ${f.minSim}%`); if (f.maxSim < 100) bits.push(`sim ≤ ${f.maxSim}%`);
    if (f.minEdge !== "") bits.push(`edge ≥ ${f.minEdge}%`); if (f.priced) bits.push("priced only");
    if (f.rest) bits.push(f.rest); if (f.roof) bits.push(f.roof); if (f.minWind !== "") bits.push(`wind ≥ ${f.minWind}`);
    if (f.div) bits.push(`division: ${f.div}`); if (f.model) bits.push(`simple model ${f.model}s`);
  } else {
    bits.push(f.prop || "all props"); if (f.pos) bits.push(f.pos); if (f.team) bits.push(f.team); bits.push(f.mode);
    if (f.minHit) bits.push(`hit ≥ ${f.minHit}% (${f.window})`); if (f.minSim) bits.push(`sim ≥ ${f.minSim}%`);
    if (f.minEdge !== "") bits.push(`edge ≥ ${f.minEdge}%`); if (f.dvpMin) bits.push(`vs pos ≥ ${f.dvpMin}`); if (f.styleMin) bits.push(`vs style ≥ ${f.styleMin}`);
  }
  if (f.oddsMin !== "" || f.oddsMax !== "") bits.push(`odds ${f.oddsMin || "any"} to ${f.oddsMax || "any"}`);
  return bits.join(" · ");
}
function renderSaved(kind) {
  const box = document.getElementById("savedBox");
  if (!box) return;
  const all = loadSaved().filter((e) => e.kind === kind);
  if (!all.length) { box.innerHTML = ""; return; }
  box.innerHTML = `<details class="panel" ${S.savedOpen ? "open" : ""} id="savedDet"><summary><b>Saved ${kind === "bets" ? "game-bet" : "prop"} filters (${all.length})</b></summary>
    <div class="chips" style="margin:8px 0"><label>Backfill over <select id="sv-range">${BACKFILL_RANGES.map(([v, l]) => `<option value="${v}" ${String(S.svRange ?? BACKFILL_RANGES[1][0]) === String(v) ? "selected" : ""}>${l}</option>`).join("")}</select></label>
      <button id="sv-check">Check backfilled records</button></div>
    <table class="data"><tr><th>Filter</th><th>Since saved (locked picks)</th><th>Backfilled</th><th></th></tr>
    ${all.map((e) => `<tr><td><b>${esc(e.name)}</b><div class="pl-sub">${esc(describeFilter(e))}</div><div class="pl-sub">saved ${new Date(e.saved).toLocaleDateString()}</div></td>
      <td id="ss-${e.id}"><span class="muted">…</span></td><td id="bf-${e.id}"><span class="muted">tap Check</span></td>
      <td class="nowrap"><button data-apply="${e.id}">Apply</button> <button data-del="${e.id}">✕</button></td></tr>`).join("")}</table>
    <div class="note"><b>Since saved</b> grades only games that started after you saved the filter, using the sim exactly as it was locked before each game — the honest record. <b>Backfilled</b> applies the filter to earlier ${UNIT} as they're shown now (re-run with today's settings), so it's quicker but a little flattering. Hit rate only; pushes don't count.</div></details>`;
  const det = document.getElementById("savedDet");
  det.addEventListener("toggle", () => { S.savedOpen = det.open; });
  box.querySelectorAll("[data-apply]").forEach((b) => b.onclick = () => {
    const e = all.find((x) => x.id === b.dataset.apply);
    if (kind === "bets") { S.bf = { ...BF_DEFAULT, ...JSON.parse(JSON.stringify(e.f)) }; renderBets(); }
    else { Object.assign(S.f, JSON.parse(JSON.stringify(e.f))); renderProps(); }
  });
  box.querySelectorAll("[data-del]").forEach((b) => b.onclick = () => {
    if (!confirm("Delete this saved filter?")) return;
    storeSaved(loadSaved().filter((x) => x.id !== b.dataset.del)); renderSaved(kind);
  });
  document.getElementById("sv-range").onchange = (ev) => { S.svRange = Number(ev.target.value); };
  document.getElementById("sv-check").onclick = async () => {
    const range = Number(document.getElementById("sv-range").value);
    for (const e of all) {
      const cell = document.getElementById(`bf-${e.id}`);
      if (!cell) continue;
      cell.innerHTML = '<span class="muted">checking…</span>';
      cell.innerHTML = recHtml(await backfill(e, range));
    }
  };
  (async () => { for (const e of all) { const c = document.getElementById(`ss-${e.id}`); if (c) { const t = await sinceSaved(e); c.innerHTML = t ? recHtml(t) : '<span class="muted">no locked picks yet</span>'; } } })();
}

// ---------------------------------------------------------------- settings
async function renderSettings() {
  let T = null;
  try { T = await api("data/track.json"); } catch (e) { /* older build */ }
  const num = (id, v, lab, hint = "") => `<label>${lab}<input id="${id}" type="number" min="0" max="100" step="5" value="${v}">${hint ? `<span class="tiny muted">${hint}</span>` : ""}</label>`;
  const sel = (id, v, opts, lab) => `<label>${lab}<select id="${id}">${opts.map(([k, l]) => `<option value="${k}" ${String(v) === String(k) ? "selected" : ""}>${l}</option>`).join("")}</select></label>`;
  const trackHtml = (T) => {
    let track = '<div class="muted">No track record yet.</div>';
  if (T && T.props && T.props.n) {
    const pr = T.props;
    track = `<div class="chips" style="margin-bottom:10px">
        <span class="chip">Props tested <b>${pr.n.toLocaleString()}</b></span><span class="chip">Weeks <b>${T.weeks}</b></span>
        <span class="chip">Accuracy (Brier, lower = better): sim <b>${pr.brier_sim}</b>${pr.brier_raw != null ? ` · uncalibrated sim ${pr.brier_raw}` : ""} · rough <b>${pr.brier_est}</b>${pr.brier_old != null ? ` · old formula ${pr.brier_old}` : ""}</span></div>
      ${pr.cal ? `<table class="data" style="margin-bottom:10px"><tr><th>Sim said</th><th>Props</th><th>Avg sim %</th><th>Avg rough %</th><th>Actually hit</th></tr>
      ${pr.cal.map((b) => `<tr><td>${esc(b.label)}</td><td class="num">${b.n}</td><td class="num">${pct(b.sim, 1)}</td><td class="num">${pct(b.rough, 1)}</td><td class="num"><b>${pct(b.hit, 1)}</b></td></tr>`).join("")}</table>` : ""}
      <table class="data"><tr><th>Sim edge vs rough est.</th><th>Props</th><th>Avg sim %</th><th>Actually hit</th></tr>
      ${pr.buckets.map((b) => `<tr><td>${esc(b.label)}</td><td class="num">${b.n}</td><td class="num">${pct(b.sim, 1)}</td><td class="num"><b>${pct(b.hit, 1)}</b></td></tr>`).join("")}</table>
      <table class="data" style="margin-top:10px"><tr><th>Prop</th><th>n</th><th>Brier sim</th><th>Brier rough</th></tr>
      ${pr.by_prop.map((b) => `<tr><td>${esc(b.label)}</td><td class="num">${b.n}</td><td class="num"><b>${b.brier_sim}</b></td><td class="num">${b.brier_est}</td></tr>`).join("")}</table>
      ${T.games && T.games.mae_sm != null ? `<table class="data" style="margin-top:10px"><tr><th>Games (${T.games.n}) · avg miss vs actual</th><th>Sim</th><th>Vegas</th></tr>
        <tr><td>Final margin</td><td class="num"><b>${T.games.mae_sm}</b> pts</td><td class="num">${T.games.mae_vm ?? "–"} pts</td></tr>
        <tr><td>Game total</td><td class="num"><b>${T.games.mae_st}</b> pts</td><td class="num">${T.games.mae_vt ?? "–"} pts</td></tr></table>` : ""}
      ${T.games && T.games.n ? `<div style="margin-top:10px">Games (${T.games.n}): sim picks against the spread when it disagrees with Vegas by 2+ pts went <b>${T.games.ats}</b>; totals when 3+ pts apart <b>${T.games.ou}</b>. Straight-up winner right <b>${pct(T.games.su, 1)}</b> (Vegas favorite: ${pct(T.games.su_vegas, 1)}).</div>` : ""}
      <div class="note">Every past week only used games before that week: the sim, its calibration and the rough estimate's player-spread tables. Auto lines (last-10 average rounded to .5), so it's a fair but not perfect stand-in for real book lines.</div>`;
  }
    if (T && T.game_cal && Object.keys(T.game_cal.tested || {}).length) {
      const LAB = { win: "Win %", cover: "Spread / puck line", over: "Total (over/under)", total: "Totals (all lines)", team_total: "Team totals", reg_tie: "Goes to OT (3-way)" };
      track += `<h3 style="margin-top:14px">Game-bet correction</h3><table class="data"><tr><th>Market</th><th>Bets tested</th><th>Raw sim</th><th>Corrected</th><th>In use</th></tr>
        ${Object.entries(T.game_cal.tested).map(([m, v]) => `<tr><td>${LAB[m] || m}</td><td class="num">${v.n}</td><td class="num">${v.ll_raw}</td><td class="num">${v.ll_cal}</td><td>${T.game_cal.used[m] ? "<b>yes</b>" : "no"}</td></tr>`).join("")}</table>
        <div class="note">Log loss on bets the correction had not seen (lower = better). A correction learned from earlier results is switched on only for markets where it has been beating the raw sim.</div>`;
    }
    return track;
  };
  let TL = null;
  try { TL = await api("data/track_locked.json"); } catch (e) { /* older build */ }
  const track = trackHtml(T);
  const trackL = TL && TL.props && TL.props.n ? trackHtml(TL) : '<div class="muted">Nothing graded yet. Every build freezes the last sim published before each game starts; those picks are graded here once the games are final. This record starts with games played after this feature went live.</div>';
  $app.innerHTML = `<div class="panel"><h3>Settings</h3>
    <div class="filters">
      ${sel("c-oddsSrc", CFG.oddsSrc, [["sim", "Sim (calibrated)"], ["rough", "Rough estimate (stats only)"]], "Est. odds come from")}
      ${num("c-wL5", CFG.wL5, "Rough est. weight: last 5 (%)")}${num("c-wL10", CFG.wL10, "Weight: last 10 (%)")}${num("c-wS", CFG.wS, "Weight: season (%)")}
      ${sel("c-edgeRef", CFG.edgeRef, [["est", "Rough estimate"], ["-110", "Standard -110 line"]], "Sim edge measured against")}
      ${sel("c-edgePill", CFG.edgePill, [[3, "3%"], [5, "5%"], [8, "8%"], [10, "10%"]], "Highlight edges of at least")}
      ${sel("c-defaultSort", CFG.defaultSort, [["score", "Edge score"], ["edge", "Sim edge"], ["sim", "Sim hit %"], ["odds", "Most favored odds"], ["r10", "L10 hit %"]], "Default props sort")}
      <label>Default min games<input id="c-minGames" type="number" min="0" max="17" value="${CFG.minGames}"></label>
      <label class="check"><input id="c-hideInj" type="checkbox" ${CFG.hideInj ? "checked" : ""}> Hide Out / Doubtful / IR by default</label>
    </div>
    <div class="chips" style="margin-top:12px"><button class="primary" id="c-save">Save</button><button id="c-reset">Reset to defaults</button><span class="muted tiny" id="c-msg"></span></div>
    <div class="note">Saved on this phone only. <b>Sim</b> odds are the play-by-play simulation, corrected by how its percentages hit in earlier weeks; it has been the more accurate of the two (see track record). <b>Rough</b> uses only his stat lines: the weighted average below (10/20/70 tested best against actual results), how outcomes spread around that level for similar players, and his L10 hit rate. Weights don't need to add to 100.</div></div>
    <div class="panel"><h3>Locked pre-game picks (graded blind)</h3><div class="note" style="margin:0 0 10px">The honest record: the sim exactly as published before each game started, never re-run. The record below re-runs past games with today's settings, so it flatters the sim a little.</div>${trackL}</div>
    <div class="panel"><h3>Sim track record (re-run with current settings)</h3>${track}</div>`;
  const val = (id) => document.getElementById(id);
  val("c-save").onclick = () => {
    const n = (id, d) => (val(id).value === "" ? d : Math.max(0, Number(val(id).value)));
    CFG = { ...CFG, oddsSrc: val("c-oddsSrc").value, wL5: n("c-wL5", 10), wL10: n("c-wL10", 20), wS: n("c-wS", 70), edgeRef: val("c-edgeRef").value,
      edgePill: Number(val("c-edgePill").value), defaultSort: val("c-defaultSort").value, minGames: n("c-minGames", 3), hideInj: val("c-hideInj").checked };
    if (CFG.wL5 + CFG.wL10 + CFG.wS === 0) Object.assign(CFG, { wL5: 10, wL10: 20, wS: 70 });
    saveCfg();
    Object.assign(S.f, { minGames: CFG.minGames, hideInj: CFG.hideInj });
    S.sort = { key: CFG.defaultSort, dir: -1 };
    val("c-msg").textContent = "Saved ✔";
  };
  val("c-reset").onclick = () => { CFG = { ...CFG_DEFAULT }; saveCfg(); renderSettings(); };
}

// ---------------------------------------------------------------- rankings
async function renderRankings() {
  const R = await api(`data/w${S.week}/rankings.json`);
  if (!R.teams.length) { $app.innerHTML = '<div class="panel">No games played yet.</div>'; return; }
  const cats = ["All", ...new Set(R.metrics.map((m) => m.cat))];
  const ms = R.metrics.filter((m) => S.rankCat === "All" || m.cat === S.rankCat);
  const side = S.rankSide;
  const sk = S.rankSort.key;
  const rows = [...R.teams].sort((a, b) => ((a[side][sk]?.rank ?? 99) - (b[side][sk]?.rank ?? 99)) * S.rankSort.dir);
  $app.innerHTML = `<div class="panel"><div class="panel-head"><h3>Team rankings (through week ${S.week - 1})</h3>
    <div class="chips"><select id="rk-side"><option value="off" ${side === "off" ? "selected" : ""}>Offense</option><option value="def" ${side === "def" ? "selected" : ""}>Defense (allowed)</option></select>
    <select id="rk-cat">${cats.map((c) => `<option ${c === S.rankCat ? "selected" : ""}>${c}</option>`).join("")}</select></div></div>
    <div class="table-scroll"><table class="data"><tr><th>Team</th>${ms.map((m) => `<th class="sortable" data-k="${m.key}">${esc(m.label)}${sk === m.key ? (S.rankSort.dir > 0 ? " ▲" : " ▼") : ""}</th>`).join("")}</tr>
    ${rows.map((t) => `<tr><td><b>${t.team}</b></td>${ms.map((m) => { const x = t[side][m.key] || {}; return `<td class="num">${fmtMetric(x.v, m.fmt)} ${teamRank(x.rank, m.hib)}</td>`; }).join("")}</tr>`).join("")}
    </table></div><div class="note">Click a column to sort by its rank. Rank 1 = best for that unit (for defense: allows the least).</div></div>`;
  document.getElementById("rk-side").onchange = (e) => { S.rankSide = e.target.value; renderRankings(); };
  document.getElementById("rk-cat").onchange = (e) => { S.rankCat = e.target.value; renderRankings(); };
  $app.querySelectorAll("th.sortable").forEach((h) => h.onclick = () => {
    S.rankSort = { key: h.dataset.k, dir: S.rankSort.key === h.dataset.k ? -S.rankSort.dir : 1 }; renderRankings();
  });
}

init().catch((e) => { $app.innerHTML = `<div class="panel">Failed to start: ${esc(e.message)}</div>`; });
