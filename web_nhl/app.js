// Edge Board · NHL front end (independent copy of the NFL app, adapted for hockey). Plain JS, no build step.
const $app = document.getElementById("app");
const $week = document.getElementById("weekSelect");
// User settings (Settings screen), saved on this device.
// v2: rough-estimate weights re-fit on actual results (10/20/70) and the odds-source switch.
const CFG_DEFAULT = { v: 2, oddsSrc: "sim", wL5: 10, wL10: 20, wS: 70, edgeRef: "est", minGames: 3, hideInj: true, defaultSort: "score", edgePill: 5 };
let CFG = { ...CFG_DEFAULT };
try {
  const saved = JSON.parse(localStorage.getItem("eb-nhl-settings") || "{}");
  if (!saved.v) { delete saved.wL5; delete saved.wL10; delete saved.wS; } // old 50/30/20 defaults
  CFG = { ...CFG_DEFAULT, ...saved, v: 2 };
} catch (e) { /* ignore */ }
const saveCfg = () => localStorage.setItem("eb-nhl-settings", JSON.stringify(CFG));
const S = {
  sport: "nhl", weeks: null, week: null, view: "games", gameId: null,
  props: {}, // week -> payload
  muOffense: null, muMode: "ovd",
  expanded: new Set(), limit: 150,
  sort: { key: CFG.defaultSort, dir: -1 },
  rankSide: "off", rankCat: "All", rankSort: { key: "gpg", dir: 1 },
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
// the sim's pick and its win chance; a rounded 50/50 shows the home team
const favWin = (g, sm) => {
  const h = Math.round(sm.home_win * 100), a = Math.round(sm.away_win * 100);
  return a > h ? `${g.away} wins ${a}%` : `${g.home} wins ${h}%`;
};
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
  } else if (key === "goals" || key === "assists" || key === "points") { // early season fallback: Poisson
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
  if (!g.start) return "";
  const d = new Date(g.start);
  return d.toLocaleString(undefined, { weekday: "short", month: "short", day: "numeric", hour: "numeric", minute: "2-digit" });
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
  if (parts[0] === "game" && parts[1]) { S.view = "game"; S.gameId = parts[1]; }
  else if (["games", "bets", "props", "rankings", "settings"].includes(parts[0])) S.view = parts[0];
  if (params.get("week")) S.week = params.get("week");
}
function go(view, extra = {}) { Object.assign(S, { view }, extra); setHash(); render(); }
window.addEventListener("popstate", () => { readHash(); $week.value = S.week; render(); });

document.querySelectorAll(".main-tabs .tab, #gear").forEach((b) => b.addEventListener("click", () => go(b.dataset.view)));
$week.addEventListener("change", () => {
  S.week = $week.value;
  if (S.view === "game") S.view = "games";
  S.f.game = ""; S.expanded.clear();
  setHash(); render();
});

async function init() {
  document.getElementById("sportTabs").innerHTML = `<a class="tab" href="../">NFL</a><button class="tab active">NHL</button>`;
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
// market edge helpers: no-vig probability of a two-way price, and sim minus that
function noVig(o1, o2) { if (o1 == null || o2 == null) return [null, null]; const a = oddsProb(o1), b = oddsProb(o2); return [a / (a + b), b / (a + b)]; }
function gamePills(g) {
  const m = g.market, sm = g.sim, thr = CFG.edgePill / 100, pills = [];
  if (!sm) return pills;
  const played = g.home_score != null;
  const mark = (won) => (played ? (won ? " ✔" : " ✖") : "");
  const margin = played ? g.home_score - g.away_score : null, tot = played ? g.home_score + g.away_score : null;
  if (m.home_win_prob != null) {
    const dW = sm.home_win - m.home_win_prob;
    if (Math.abs(dW) >= thr) { const home = dW > 0; pills.push(`<span class="edge-pill good">${home ? g.home : g.away} ML +${Math.round(Math.abs(dW) * 100)}%${mark(home ? margin > 0 : margin < 0)}</span>`); }
  }
  // puck line / total pills only against a real price (no line = nothing to beat)
  const [ph, pa] = noVig(m.home_pl_odds, m.away_pl_odds);
  const hc = ph == null ? -1 : sm.home_cover - ph, ac = pa == null ? -1 : sm.away_cover - pa;
  if (Math.max(hc, ac) >= thr) {
    const home = hc > ac, sp = home ? sm.spread : -sm.spread;
    pills.push(`<span class="edge-pill good">${home ? g.home : g.away} ${signed(sp)} ${pct(home ? sm.home_cover : sm.away_cover)}${mark(home ? margin + sm.spread > 0 : -margin - sm.spread > 0)}</span>`);
  }
  const [po, pu] = noVig(m.over, m.under);
  const oe = po == null || m.total !== sm.total_line ? -1 : sm.over - po, ue = pu == null || m.total !== sm.total_line ? -1 : sm.under - pu;
  if (Math.max(oe, ue) >= thr) {
    const over = oe > ue;
    pills.push(`<span class="edge-pill good">${over ? "Over" : "Under"} ${sm.total_line} ${pct(over ? sm.over : sm.under)}${mark(over ? tot > sm.total_line : tot < sm.total_line)}</span>`);
  }
  return pills;
}
async function renderGames() {
  const games = await api(`data/w${S.week}/games.json`);
  const label = S.weeks.weeks.find((w) => w.week === S.week)?.label || S.week;
  const cards = games.map((g) => {
    const m = g.market, sm = g.sim;
    const played = g.home_score != null;
    const teamRow = (t, rec, spread, mlv, simPts, score) => `
      <div class="gc-team"><div class="abbr">${t}<span class="rec">${rec}</span></div>
        <div class="num">${spread == null ? "–" : signed(spread)}</div>
        <div class="num">${ml(mlv)}</div>
        <div class="num ${played ? "score" : ""}">${played ? score : simPts ?? "–"}</div></div>`;
    const simRow = sm ? `<div class="gc-sim"><span>Sim: ${g.away} <b>${sm.away_pts}</b> – ${g.home} <b>${sm.home_pts}</b> · ${favWin(g, sm)} · OT ${pct(sm.ot)}</span><span>${gamePills(g).join(" ")}</span></div>` : "";
    return `<div class="game-card" data-id="${g.game_id}">
      <div class="gc-top"><span>${kickoff(g)}</span><span>${esc(g.venue || "")}</span></div>
      <div class="gc-head"><div></div><div>Puck line</div><div>ML</div><div>${played ? "Final" + (g.outcome && g.outcome !== "REG" ? " " + g.outcome : "") : "Sim goals"}</div></div>
      ${teamRow(g.away, g.away_record, m.away_spread, m.away_ml, sm?.away_pts, g.away_score)}
      ${teamRow(g.home, g.home_record, m.home_spread, m.home_ml, sm?.home_pts, g.home_score)}
      <div class="gc-foot"><span>Total <b class="num">${m.total ?? "–"}</b>${m.total == null && sm ? ` <span class="muted tiny">(sim line ${sm.total_line})</span>` : ""}</span>${m.book ? `<span class="muted tiny">${esc(m.book)} lines</span>` : played ? "" : '<span class="muted tiny">no lines yet</span>'}</div>
      ${simRow}
    </div>`;
  }).join("");
  $app.innerHTML = `<div class="panel-head"><h3>${esc(label)}</h3>
    <span class="muted tiny">Lines: NHL's betting partner (today only; kept for later days). Click a game for the full matchup.</span></div>
    <div class="games">${cards || '<div class="muted">No games this day.</div>'}</div>`;
  $app.querySelectorAll(".game-card").forEach((c) => c.addEventListener("click", () => go("game", { gameId: c.dataset.id })));
}

// ---------------------------------------------------------------- game detail
async function renderGame() {
  const d = await api(`data/game/${S.gameId}.json`);
  S.week = d.week; $week.value = d.week;
  const A = d.away, H = d.home, m = d.market, sm = d.sim;
  if (![A, H].includes(S.muOffense)) S.muOffense = A;
  const played = d.home_score != null;
  const rest = (t) => d.rest[t] == null ? "–" : d.rest[t] === 1 ? "back-to-back" : `${d.rest[t]}d`;
  const chips = [
    d.venue && `<span class="chip">${esc(d.venue)}</span>`,
    `<span class="chip">Rest ${A} <b>${rest(A)}</b> · ${H} <b>${rest(H)}</b></span>`,
    sm.goalies.away[0] && `<span class="chip">Likely goalies <b>${esc(sm.goalies.away[0].name)}</b> (${pct(sm.goalies.away[0].prob)}) vs <b>${esc(sm.goalies.home[0]?.name || "?")}</b> (${pct(sm.goalies.home[0]?.prob)})</span>`,
    m.book && `<span class="chip">Lines <b>${esc(m.book)}</b></span>`,
  ].filter(Boolean).join("");

  $app.innerHTML = `
    <button class="ghost back" id="back">← All games</button>
    <div class="panel"><div class="gd-header">
      <div class="gd-teams"><span class="team-a">${A}</span><span class="muted">@</span><span class="team-b">${H}</span>
      ${played ? `<span class="muted" style="font-size:18px">${d.away_score}–${d.home_score} Final${d.outcome !== "REG" ? " " + d.outcome : ""}</span>` : ""}</div>
      <div class="muted">${kickoff(d)}</div></div>
      <div class="chips" style="margin-top:12px">${chips}</div></div>
    <div class="panel" id="simPanel"></div>
    <div class="grid2"><div class="panel" id="goaliePanel"></div><div class="panel" id="keyEdges"></div></div>
    <div class="panel" id="simPlayers"></div>
    <div class="panel" id="matchup"></div>
    <div class="grid2"><div class="panel" id="trend-${A}"></div><div class="panel" id="trend-${H}"></div></div>
    <div class="grid2"><div class="panel" id="bet-${A}"></div><div class="panel" id="bet-${H}"></div></div>
    <div class="panel" id="gameProps"><h3>Top props in this game</h3><div class="muted">Loading…</div></div>
    ${d.head_to_head.length ? `<div class="panel"><h3>Earlier meeting(s) this season</h3>${d.head_to_head.map((g) => `<div>${g.week}: ${g.away} @ ${g.home} — ${g.score}</div>`).join("")}</div>` : ""}`;
  document.getElementById("back").onclick = () => go("games");

  renderSim(d);
  renderGoalies(d);
  renderKeyEdges(d);
  renderMatchup(d);
  for (const t of [A, H]) {
    const tm = d.teams[t];
    const color = t === A ? "var(--series-1)" : "var(--series-2)";
    const tp = document.getElementById(`trend-${t}`);
    tp.innerHTML = `<h3><span style="color:${color}">${t}</span> expected goals by game (5-game avg)</h3><div class="c"></div>
      <div class="note">xG for: higher is better. xG against: lower is better. Empty-net shots excluded.</div>`;
    Charts.lines(tp.querySelector(".c"), {
      series: [
        { name: "xG for", color: "var(--series-1)", points: tm.weekly.map((w) => ({ x: w.week, y: w.off_epa })) },
        { name: "xG against", color: "var(--series-2)", points: tm.weekly.map((w) => ({ x: w.week, y: w.def_epa })) },
      ], fmt: (v) => v.toFixed(2), xLabel: "Game",
    });
    renderBetting(document.getElementById(`bet-${t}`), t, tm.betting, color);
  }
  renderGameProps(d);
}

// ---------------------------------------------------------------- game simulation
function histSvg(counts, start, marks, color, every = 1) {
  const W = 600, H = 120, n = counts.length, mx = Math.max(...counts, 1), bw = W / n;
  const bars = counts.map((c, i) => `<rect x="${(i * bw).toFixed(1)}" y="${(H - 18 - (c / mx) * (H - 30)).toFixed(1)}" width="${Math.max(bw - 2, 1).toFixed(1)}" height="${((c / mx) * (H - 30)).toFixed(1)}" fill="${color}" rx="1"/>`).join("");
  const ticks = [];
  for (let i = 0; i < n; i++) if ((start + i) % every === 0) ticks.push(`<text x="${(i * bw + bw / 2).toFixed(1)}" y="${H - 4}" fill="#888" font-size="10" text-anchor="middle">${start + i}</text>`);
  const ml = marks.filter((k) => k.x != null).map((k) => { const x = (k.x - start + 0.5) * bw;
    return `<line x1="${x}" x2="${x}" y1="6" y2="${H - 18}" stroke="#fff" stroke-dasharray="3 3" opacity=".7"/><text x="${x + 3}" y="14" fill="#ddd" font-size="10">${esc(k.label)}</text>`; }).join("");
  return `<svg viewBox="0 0 ${W} ${H}" class="hist" preserveAspectRatio="none">${bars}${ticks.join("")}${ml}</svg>`;
}

function renderSim(d) {
  const sm = d.sim, m = d.market, A = d.away, H = d.home;
  const box = document.getElementById("simPanel");
  const row = (lab, simA, simH, mkA, mkH, edgeA, edgeH) => `<tr><td>${lab}</td><td class="num">${simA}</td><td class="num">${simH}</td><td class="num muted">${mkA}</td><td class="num muted">${mkH}</td>
    <td>${edgeA == null ? "" : edgeHtml(edgeA)}</td><td>${edgeH == null ? "" : edgeHtml(edgeH)}</td></tr>`;
  const be = 110 / 210;
  const [ph, pa] = noVig(m.home_pl_odds, m.away_pl_odds);
  const [po, pu] = noVig(m.over, m.under);
  const plA = -sm.spread, plH = sm.spread;
  const ats = row(`Puck line (${signed(plA)} / ${signed(plH)})`, pct(sm.away_cover), pct(sm.home_cover),
    m.away_pl_odds != null ? ml(m.away_pl_odds) : "–", m.home_pl_odds != null ? ml(m.home_pl_odds) : "–", sm.away_cover - (pa ?? be), sm.home_cover - (ph ?? be));
  const ou = `<tr><td>Total ${sm.total_line}</td><td class="num" colspan="2">Over ${pct(sm.over)} · Under ${pct(sm.under)}</td><td class="num muted" colspan="2">${m.over != null ? `${ml(m.over)} / ${ml(m.under)}` : "no line (−110 assumed)"}</td>
    <td colspan="2">${edgeHtml(sm.over - (po ?? be))} <span class="muted tiny">over</span> ${edgeHtml(sm.under - (pu ?? be))} <span class="muted tiny">under</span></td></tr>`;
  const played = d.home_score != null;
  const tt = (o) => Object.entries(o).map(([k, v]) => `o${k} ${pct(v)}`).join(" · ");
  box.innerHTML = `<div class="panel-head"><h3>Game simulation · ${sm.n.toLocaleString()} sims</h3><button class="primary" id="watch">▶ Watch a simulated game</button></div>
    <div class="table-scroll"><table class="lines-table"><tr><th></th><th class="team-a">Sim ${A}</th><th class="team-b">Sim ${H}</th><th>Market ${A}</th><th>Market ${H}</th><th>Edge ${A}</th><th>Edge ${H}</th></tr>
    ${row("Goals (avg)", sm.away_pts, sm.home_pts, "", "")}
    ${row("Win % (incl. OT/SO)", pct(sm.away_win, 1), pct(sm.home_win, 1), pct(m.away_win_prob, 1), pct(m.home_win_prob, 1),
      m.away_win_prob == null ? null : sm.away_win - m.away_win_prob, m.home_win_prob == null ? null : sm.home_win - m.home_win_prob)}
    ${row("Fair moneyline", fmtOdds(toAmerican(clampP(sm.away_win))), fmtOdds(toAmerican(clampP(sm.home_win))), ml(m.away_ml), ml(m.home_ml))}
    ${row("Win in regulation (3-way)", pct(sm.reg_away, 1), pct(sm.reg_home, 1), "", "")}
    ${ats}${ou}
    ${row("Game total (avg)", sm.total, "", m.total ?? "–", "")}
    ${row("Team total", tt(sm.away_team_total), tt(sm.home_team_total), "", "")}
    ${row("Goes to OT / shootout", pct(sm.ot, 1), pct(sm.so, 1) + " SO", "", "")}
    ${played ? row("<b>Final</b>", `<b>${d.away_score}</b>`, `<b>${d.home_score}</b>`, "", "") : ""}
    </table></div>
    <div class="muted tiny" style="margin-top:6px">Alt totals: ${Object.entries(sm.totals).map(([k, v]) => `o${k} <b>${pct(v)}</b>`).join(" · ")}</div>
    <div class="grid2" style="margin-top:12px">
      <div><div class="muted tiny">${H} goal margin (negative = ${A} wins; shootout winner +1).${played ? " Dashed: final." : ""}</div>
        ${histSvg(sm.hist_margin, -8, played ? [{ x: d.home_score - d.away_score, label: "final" }] : [], "var(--series-2)", 2)}</div>
      <div><div class="muted tiny">Total goals. Dashed: line${played ? " and final" : ""}.</div>
        ${histSvg(sm.hist_total, 0, [{ x: sm.total_line, label: "line" }, ...(played ? [{ x: d.home_score + d.away_score, label: "final" }] : [])], "var(--series-1)", 2)}</div>
    </div>
    <div class="note">Each sim plays the game in 5-second steps: each team's shot attempts at even strength, on the power play and shorthanded come from its own rates against this opponent (home ice, back-to-backs, score effects); penalties from both teams' rates; shot quality from where each team shoots and allows shots (an expected-goals model); each shooter's finishing and the opposing goalie's goals saved vs expected; pulled goalies late; 3-on-3 overtime and a shootout.
      The starting goalie is drawn from each goalie's chance to start, so the results mix the likely matchups (see the goalie table). No betting lines go into the sim; its settings were tuned against actual final scores and player stat lines.
      Edge = sim % minus the market's no-vig % (−110 break-even when there's no line).</div>
    <div id="simLog"></div>`;
  document.getElementById("watch").onclick = () => watchSim(d);
  renderSimPlayers(d);
}

function renderGoalies(d) {
  const box = document.getElementById("goaliePanel");
  const g = d.sim.goalies;
  const tbl = (team, arr) => `<table class="data"><tr><th class="${team === d.away ? "team-a" : "team-b"}">${team} goalie</th><th>Start chance</th><th>Sv%</th><th>vs expected</th></tr>
    ${arr.map((x) => `<tr><td><b>${esc(x.name)}</b></td><td class="num">${pct(x.prob)}</td><td class="num">${x.sv == null ? "–" : x.sv.toFixed(3)}</td>
      <td class="num">${x.factor == null ? "–" : `<span class="${x.factor < 1 ? "result-hit" : "result-miss"}">${x.factor < 1 ? "−" : "+"}${Math.abs((x.factor - 1) * 100).toFixed(0)}% goals</span>`}</td></tr>`).join("")}</table>`;
  box.innerHTML = `<h3>Goalies</h3>${tbl(d.away, g.away)}<div style="height:8px"></div>${tbl(d.home, g.home)}
    ${g.scenarios.length > 1 ? `<h3 style="margin-top:12px">If these two start</h3><table class="data"><tr><th>${d.away} G</th><th>${d.home} G</th><th>Share of sims</th><th>${d.home} win</th><th>Total</th></tr>
    ${g.scenarios.map((x) => `<tr><td>${esc(x.away_g)}</td><td>${esc(x.home_g)}</td><td class="num">${pct(x.share)}</td><td class="num"><b>${pct(x.home_win, 1)}</b></td><td class="num">${x.total}</td></tr>`).join("")}</table>` : ""}
    <div class="note">Start chance = recent share of starts; on the 2nd night of a back-to-back, last night's starter rarely goes again (7% over the last two seasons). Starters are usually confirmed the morning of the game: if you know who's starting, use that row. "vs expected" = goals he allows compared with the shot quality he faces (− is better), regressed toward average.</div>`;
}

function renderSimPlayers(d) {
  const box = document.getElementById("simPlayers");
  const ps = d.sim.players || [];
  const f2 = (v) => (v == null ? '<span class="muted">–</span>' : v.toFixed(2));
  const tbl = (team) => {
    const rows = ps.filter((p) => p.team === team);
    return `<table class="data"><tr><th>Player</th><th>Shots</th><th>Goals</th><th>Assists</th><th>Points</th><th>Scores %</th></tr>
      ${rows.map((p) => `<tr><td><b>${esc(p.name)}</b> <span class="muted tiny">${p.pos || ""}</span></td><td class="num">${f2(p.sog)}</td><td class="num">${f2(p.goals)}</td>
        <td class="num">${f2(p.assists)}</td><td class="num">${f2(p.points)}</td><td class="num">${pct(p.g_prob)}</td></tr>`).join("")}</table>`;
  };
  box.innerHTML = `<h3>Simulated player averages</h3>
    <div class="grid2"><div class="table-scroll"><h3 class="team-a">${d.away}</h3>${tbl(d.away)}</div><div class="table-scroll"><h3 class="team-b">${d.home}</h3>${tbl(d.home)}</div></div>
    <div class="note">Lineup = skaters who played the team's last game. Averages across all simulations (props use the full distribution).</div>`;
}

function watchSim(d) {
  const box = document.getElementById("simLog");
  const log = d.sim.log || [];
  let i = 0, timer = null;
  box.innerHTML = `<div class="panel-head" style="margin-top:14px"><h3>One simulated game</h3>
      <div class="chips"><button id="simPause">Pause</button><button id="simEnd">Skip to end</button></div></div>
    <div class="sim-score" id="simScore"></div><div class="sim-log" id="simLines"></div>
    <div class="note">One random game out of the ${d.sim.n.toLocaleString()}: goals, penalties and some of the saves.</div>`;
  const lines = document.getElementById("simLines"), sc = document.getElementById("simScore");
  const add = () => {
    if (i >= log.length) { clearInterval(timer); timer = null; return; }
    const e = log[i++];
    const pLab = e.p >= 5 ? (e.clock === "SO" ? "SO" : "") : e.p === 4 ? "OT" : "P" + e.p;
    lines.insertAdjacentHTML("afterbegin", `<div class="sl ${e.kind === "goal" || e.kind === "final" ? "big" : e.kind === "pen" ? "mid" : ""}"><span class="muted">${pLab} ${e.clock}</span> <b class="${e.team === d.away ? "team-a" : "team-b"}">${e.team}</b> ${esc(e.text)}</div>`);
    if (e.score) sc.textContent = `${pLab} ${e.clock} · ${e.score}`;
  };
  timer = setInterval(add, 450);
  document.getElementById("simPause").onclick = (ev) => {
    if (timer) { clearInterval(timer); timer = null; ev.target.textContent = "Resume"; }
    else { timer = setInterval(add, 450); ev.target.textContent = "Pause"; }
  };
  document.getElementById("simEnd").onclick = () => { clearInterval(timer); timer = null; while (i < log.length) add(); };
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
    <div class="note">Season-to-date through the day before (NHL play-by-play). "Defense" = what the team allows. Expected goals (xG) rate each unblocked shot by where and how it was taken.
    Ranks are colored green (good for that unit) to red (bad).</div>`;
  const flip = document.getElementById("flip");
  if (flip) flip.onclick = () => { S.muOffense = D; renderMatchup(d); };
  document.getElementById("mode").onclick = () => { S.muMode = S.muMode === "ovd" ? "sbs" : "ovd"; renderMatchup(d); };
}

function renderBetting(box, team, b, color) {
  const strip = (s) => [...(s || "")].map((c) => `<span class="badge" style="background:${c === "W" ? "var(--good-bg)" : "var(--bad-bg)"}">${c}</span>`).join(" ");
  box.innerHTML = `<h3><span style="color:${color}">${team}</span> form &amp; results</h3>
    <div class="chips">
      <span class="chip">Record <b>${b.record}</b></span><span class="chip">L10 <b>${b.l10 ?? "–"}</b></span>
      <span class="chip">Home <b>${b.home ?? "–"}</b></span><span class="chip">Away <b>${b.away ?? "–"}</b></span>
      <span class="chip">1-goal games <b>${b.one_goal ?? "–"}</b></span><span class="chip">OT/SO games <b>${b.ot_games ?? 0}</b></span>
      <span class="chip">Won by 2+ <b>${b.cover15 ?? "–"}</b></span><span class="chip">Avg margin <b>${signed(b.avg_margin, 2)}</b></span>
      <span class="chip">Over/under 5.5 <b>${b.over55 ?? "–"}</b></span><span class="chip">Over/under 6.5 <b>${b.over65 ?? "–"}</b></span>
      <span class="chip">Avg game total <b>${b.avg_total ?? "–"}</b></span></div>
    <div style="margin:10px 0" class="tiny muted">Last 5 ${strip(b.last5)}</div>
    <div class="table-scroll"><table class="data"><tr><th>Date</th><th>Opp</th><th>Score</th><th>Result</th><th>Total</th></tr>
    ${(b.games || []).map((g) => `<tr><td>${g.date}</td><td>${g.home ? "vs" : "@"} ${g.opp}</td><td class="num">${g.score}${g.ot !== "REG" ? ` <span class="muted">${g.ot}</span>` : ""}</td>
      <td>${g.su}</td><td class="num">${g.total}</td></tr>`).join("")}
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
  if (key === "goals" || key === "assists" || key === "points") return 0.5;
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
const displayLine = (key, t, mode) => key === "goals" && t <= 1 ? "Anytime goal" : mode === "auto" ? `o${t}` : `${Math.ceil(t)}+`;

function buildRows(P, f) {
  const out = [];
  const winKey = { l5: "r5", l10: "r10", season: "rs" }[f.window];
  const q = f.search.trim().toLowerCase();
  for (const p of P.players) {
    if (f.game && p.game_id !== f.game) continue;
    if (f.team && p.team !== f.team) continue;
    if (f.pos && p.pos !== f.pos) continue;
    if (q && !p.name.toLowerCase().includes(q)) continue;
    if (f.hideInj && p.pos === "G" && (p.start_prob ?? 1) < 0.5) continue;
    if (f.homeAway === "home" && !p.home) continue;
    if (f.homeAway === "away" && p.home) continue;
    if (f.minImplied !== "" && (p.team_implied == null || p.team_implied < Number(f.minImplied))) continue;
    if (f.minSnap && (p.snap_l3 == null || p.snap_l3 < f.minSnap)) continue;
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
        <div class="pl-sub">${p.pos} · ${p.team} ${p.home ? "vs" : "@"} ${p.opp}${p.team_implied != null ? ` · team ${p.team_implied} G` : ""}${p.start_prob != null ? ` · start ${pct(p.start_prob)}` : ""}</div></div>
        <div class="pc-score"><b>${r.score.toFixed(0)}</b><span class="pl-sub">score</span></div></div>
      <div class="pc-prop">${P.prop_types[r.key].label} <b>${r.line}</b> <b>${fmtOdds(r.odds)}</b> <span class="muted">avg L5 ${r.avg5 == null ? "–" : r.avg5.toFixed(1)} · szn ${r.avgS == null ? "–" : r.avgS.toFixed(1)}</span></div>
      ${r.sp != null ? `<div class="pc-sim">Sim <b>${pct(r.sp)}</b> <span class="muted">(${fmtOdds(r.so)})</span> · proj <b>${r.sd.m}</b> · Edge ${edgeHtml(r.edge)}</div>` : ""}
      <div class="pc-hits">${hc("L5", r.st.l5, r.st.r5)}${hc("L10", r.st.l10, r.st.r10)}${hc("Szn", r.st.szn, r.st.rs)}</div>
      <div class="pc-ranks"><span>vs ${p.pos} ${rankHtml(r.dvpR, 32, false)}</span>
        <span>vs style ${r.pr.style ? rankHtml(r.stR, r.pr.style.n_teams, false) : "–"}</span>
        <span>${p.pos === "G" ? `sv% ${p.goalie_sv?.toFixed(3) ?? "–"}` : `TOI L3 ${p.snap_l3 ?? "–"}${p.pp_l3 ? ` · PP ${p.pp_l3}` : ""}`}</span>${res}</div>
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
    ${th("dvp", "Opp vs Pos", "Opponent rank vs this position (F/D) for this stat; goalies: opponent's shots per game. 32 = most = best for overs")}
    ${th("style", "Opp vs Style", "Shots/goals: opponent vs the zones he shoots from. Points/assists: opponent at even strength vs on the penalty kill, weighted by how he scores. Saves: opponent shots by zone vs his save % by zone. 32 = most favorable")}
    ${th("snap", "TOI L3", "Average ice time (minutes) over his last 3 games; PP = power-play minutes")}${th("implied", "Team goals (sim)")}${th("score", "Edge score", "Blend of hit rates (L10 35%, L5 20%, season 20%), DvP 15%, style 10%")}
    ${hasResults ? "<th>Result</th>" : ""}</tr>
    ${rows.map((r, i) => {
      const p = r.p, id = `${p.id}|${r.key}`;
      const open = S.expanded.has(id);
      return `<tr class="clickable" data-i="${i}">
        <td><div class="pl-name">${esc(p.name)} ${injBadge(p.injury, p.roster_status)}</div><div class="pl-sub">${p.pos} · ${p.team} ${p.home ? "vs" : "@"} ${p.opp}</div></td>
        <td>${P.prop_types[r.key].label}</td><td class="num"><b>${r.line}</b></td><td class="num">${fmtOdds(r.odds)}</td>
        <td class="num nowrap">${r.sp == null ? "–" : `<b>${pct(r.sp)}</b> <span class="muted">${fmtOdds(r.so)}</span><div class="pl-sub">proj ${r.sd.m}</div>`}</td>
        <td>${edgeHtml(r.edge)}</td>
        <td>${hc(r.st.l5, r.st.r5)}</td><td>${hc(r.st.l10, r.st.r10)}</td><td>${hc(r.st.szn, r.st.rs)}</td>
        <td class="num">${r.avg5 == null ? "–" : r.avg5.toFixed(1)} <span class="muted">/ ${r.avgS == null ? "–" : r.avgS.toFixed(1)}</span></td>
        <td class="num">${r.st.streak}</td>
        <td>${rankHtml(r.dvpR, 32, false)}</td>
        <td>${r.pr.style ? `${rankHtml(r.stR, r.pr.style.n_teams, false)}<div class="pl-sub">${esc(r.pr.style.label)}</div>` : '<span class="muted">–</span>'}</td>
        <td class="num">${p.pos === "G" ? `start ${pct(p.start_prob)}` : `${p.snap_l3 ?? "–"}${p.pp_l3 ? `<div class="pl-sub">PP ${p.pp_l3}</div>` : ""}`}</td>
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
    return `<tr><td class="num"><b>${t}+</b></td><td class="num">${fmtOdds(toAmerican(estProb(P, r.key, r.vals, t, r.sd)))}</td>
      <td class="num">${sp2 == null ? "–" : `${pct(sp2)} <span class="muted">${fmtOdds(toAmerican(sp2))}</span>`}</td>${c(s.l5, s.r5)}${c(s.l10, s.r10)}${c(s.szn, s.rs)}</tr>`;
  }).join("");
  const dv = r.pr.dvp, sty = r.pr.style;
  const pf = r.p.profile || {};
  const profLines = r.p.pos === "G" ? `<div><b>Goalie:</b> ${r.p.games} starts · sv% ${r.p.goalie_sv?.toFixed(3) ?? "–"} · start chance today ${pct(r.p.start_prob)} (saves sim assumes he starts)</div>`
    : `<div><b>Usage:</b> ${pf.toi ?? "–"} min TOI · ${pf.toi_pp ?? 0} on the power play · ${pf.sog_pg ?? "–"} shots / ${pf.att_pg ?? "–"} unblocked attempts per game</div>
       ${pf.xg_att != null ? `<div><b>Shooting:</b> ${pf.xg_pg} xG per game · ${pf.xg_att} xG per attempt · shooting % ${pct(pf.sh_pct, 1)}</div>` : ""}`;
  const zones = sty ? `<div class="zone-grid" style="margin-top:8px">${sty.zones.map((z) => `
      <div class="zone"><div class="muted">${esc(z.label)}</div><div class="z-share">${pct(z.share)}</div>
      <div class="muted">${esc(sty.share_txt || "of his attempts")}</div>
      <div style="margin-top:4px">${r.p.opp} ${sty.kind === "goalie" ? "takes" : "allows"} <b>${z.def_rate.toFixed(2)}</b> <span class="muted">(lg ${z.lg_rate.toFixed(2)})</span></div>
      ${sty.rate_txt ? `<div class="muted tiny">${esc(sty.rate_txt)}</div>` : ""}
      ${z.sv != null ? `<div class="tiny">his sv% here <b>${z.sv.toFixed(3)}</b></div>` : ""}
      <div>${rankHtml(z.rank, sty.n_teams, false)}</div></div>`).join("")}</div>` : "";
  const styHead = !sty ? "Opponent vs his style" : sty.kind === "situation" ? "Opponent vs how he scores" : sty.kind === "goalie" ? "Opponent's shots vs this goalie" : "Opponent vs his shot zones";
  const styIntro = !sty ? "" : sty.kind === "situation"
    ? `${r.p.opp} vs an <b>${esc(sty.label).toLowerCase()}</b>: goals allowed at even strength and on the penalty kill (expected + actual, which also counts how often they're short-handed), weighted by where his ${lab.toLowerCase()} come from: <b>${sty.value}</b> vs league ${sty.lg}.`
    : sty.kind === "goalie"
    ? `${r.p.opp} is a <b>${esc(sty.label).toLowerCase()}</b>. Expected saves from their shots on goal by zone, his team's defense and his save % by zone: <b>${sty.exp_saves}</b> (${sty.value}× an average opponent).`
    : `${r.p.opp} vs a <b>${esc(sty.label)}</b>, measured by ${esc(sty.metric)}, weighted by this player's usage mix: <b>${sty.value}</b> vs league ${sty.lg}. Per zone:`;
  el.innerHTML = `<div class="detail-grid">
    <div><h3 style="margin:4px 0 8px">${esc(r.p.name)} — ${lab} game log</h3><div class="chart"></div>
      <div class="note">Green = hit the line (${r.line}). This season's games.</div>
      ${profLines ? `<div style="margin-top:10px">${profLines}</div>` : ""}
      ${simRange(r)}</div>
    <div><h3 style="margin:4px 0 8px">Alt lines</h3>
      <table class="data"><tr><th>Threshold</th><th>Est. odds</th><th>Sim</th><th>L5</th><th>L10</th><th>Season</th></tr>${ladRows}</table></div>
  </div>
  <div class="detail-grid">
    <div><h3 style="margin:8px 0">${styHead} ${sty ? rankHtml(sty.rank, sty.n_teams, false) : ""}</h3>
      ${sty ? `<div class="muted tiny">${styIntro}</div>${zones}`
        : `<div class="muted">${["sog", "goals"].includes(r.key) ? "Not enough shots yet to profile this player." : "No matchup data yet."}</div>`}</div>
    <div><h3 style="margin:8px 0">${r.p.pos === "G" ? "Opponent shot volume" : "Opponent vs position"} ${dv ? rankHtml(dv.rank, dv.n || 32, false) : ""}</h3>
      ${dv ? (r.p.pos === "G" ? `<div>${r.p.opp} takes <b>${dv.val}</b> shots on goal per game (league avg ${dv.lg}).</div>` : `<div>${r.p.opp} allows <b>${dv.val}</b> ${lab.toLowerCase()} per game to ${r.p.pos === "D" ? "defensemen" : "forwards"} (league avg ${dv.lg}).</div>`) : '<div class="muted">No data.</div>'}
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
      <label>Position<select id="f-pos">${[["", "All"], ["F", "Forwards"], ["D", "Defense"], ["G", "Goalies"]].map(([p, l]) => opt(p, l, f.pos)).join("")}</select></label>
      <label>Prop type<select id="f-prop">${opt("", "All props", f.prop)}${Object.entries(P.prop_types).map(([k, v]) => opt(k, v.label, f.prop)).join("")}</select></label>
      <label>Line mode<select id="f-mode">
        ${opt("auto", "Auto line (L10 average)", f.mode)}${opt("custom", "Custom threshold (X+)", f.mode)}${opt("ladder", "Alt-line finder (best rung)", f.mode)}</select></label>
      <label>Threshold ${f.prop ? "" : "(pick a prop type)"}<input id="f-threshold" type="number" step="0.5" value="${esc(f.threshold)}" ${f.mode === "custom" && f.prop ? "" : "disabled"} placeholder="${ladderHint ? "e.g. " + P.prop_types[f.prop].ladder[3] : ""}"></label>
      <label>Hit-rate window<select id="f-window">${opt("l5", "Last 5", f.window)}${opt("l10", "Last 10", f.window)}${opt("season", "Season", f.window)}</select></label>
      <label>Min hit rate %<input id="f-minHit" type="number" min="0" max="100" step="5" value="${f.minHit}"></label>
      <label>Min games played<input id="f-minGames" type="number" min="0" value="${f.minGames}"></label>
      <label>Opp vs position rank ≥<input id="f-dvpMin" type="number" min="0" max="32" value="${f.dvpMin}"></label>
      <label>Opp vs style rank ≥<input id="f-styleMin" type="number" min="0" max="32" value="${f.styleMin}"></label>
      <label>Min TOI L3 (minutes)<input id="f-minSnap" type="number" min="0" max="30" step="1" value="${f.minSnap}"></label>
      <label>Min team goals (sim)<input id="f-minImplied" type="number" step="0.25" value="${esc(f.minImplied)}"></label>
      <label>Est. odds from (most favored)<select id="f-oddsMin">${opt("", "Any", f.oddsMin)}${["-1000", "-500", "-400", "-300", "-250", "-200", "-175", "-150", "-130", "-120", "-110", "+100"].map((o) => opt(o, o, f.oddsMin)).join("")}</select></label>
      <label>Est. odds to (longest)<select id="f-oddsMax">${opt("", "Any", f.oddsMax)}${["-150", "-120", "-110", "+100", "+110", "+120", "+150", "+175", "+200", "+250", "+300", "+400", "+500"].map((o) => opt(o, o, f.oddsMax)).join("")}</select></label>
      ${P.sim_n ? `<label>Min sim hit %<input id="f-minSim" type="number" min="0" max="100" step="5" value="${f.minSim}"></label>
      <label>Min edge vs ${CFG.edgeRef === "-110" ? "-110" : "rough est."}<select id="f-minEdge">${opt("", "Any", f.minEdge)}${["0", "3", "5", "8", "10", "15", "20"].map((o) => opt(o, "+" + o + "%", f.minEdge)).join("")}</select></label>` : ""}
      <label>Home / away<select id="f-homeAway">${opt("", "Both", f.homeAway)}${opt("home", "Home", f.homeAway)}${opt("away", "Away", f.homeAway)}</select></label>
      <label class="check"><input id="f-hideInj" type="checkbox" ${f.hideInj ? "checked" : ""}> Hide goalies under 50% to start</label>
    </div></details>
    <div class="note">Line modes: <b>Auto</b> sets a line at each player's last-10 average rounded to a .5 (shots, saves) or 0.5 (goals, assists, points). <b>Custom</b> checks everyone at your number, e.g. Shots on Goal 3 → "3+ in 7/10".
      <b>Alt-line finder</b> shows the highest alt rung (${ladderHint || "per-prop ladder"}) where the player clears your min hit rate in the chosen window.
      The free NHL feed has no player prop lines, so compare these thresholds to your book's numbers. Players = skaters who played the team's last game; goalies = anyone with a real chance to start (saves assume he starts).
      <b>Est. odds</b> come from ${CFG.oddsSrc === "sim" ? "the <b>sim</b> (calibrated; players without a sim use the rough estimate)" : `the <b>rough estimate</b>: his weighted average (${CFG.wL5}% last 5, ${CFG.wL10}% last 10, ${CFG.wS}% season), how games spread around that level for similar players in earlier weeks, blended with his L10 hit rate`}. Change it in Settings. Use the odds range to hide legs like -2000.
      ${P.sim_n ? `<b>Sim</b> = how often he cleared the line across ${P.sim_n.toLocaleString()} simulations of his game, corrected by how earlier days' sim percentages actually hit (fair odds next to it). <b>Edge</b> = Sim % minus the ${CFG.edgeRef === "-110" ? "-110 break-even (52.4%)" : "rough estimate's probability"}. If your book pays better than the Sim odds, the bet has value by the sim.` : ""}</div>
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
  const sortSel = isMobile() ? `<select id="m-sort">${[["score", "Edge score"], ["edge", "Sim edge"], ["sim", "Sim hit %"], ["odds", "Most favored odds"], ["r10", "L10 hit %"], ["r5", "L5 hit %"], ["rs", "Season hit %"], ["dvp", "Opp vs pos"], ["style", "Opp vs style"], ["avg5", "L5 avg − line"], ["streak", "Streak"], ["snap", "TOI L3"]]
    .map(([k, l]) => `<option value="${k}" ${S.sort.key === k ? "selected" : ""}>Sort: ${l}</option>`).join("")}</select>` : "";
  box.innerHTML = `<div class="summary-bar">${sortSel}<span><b>${rows.length}</b> props match</span>
    ${withRes.length ? `<span>Backtest for this day: <b>${hits}/${withRes.length}</b> hit (${pct(hits / withRes.length, 1)}). Every number here uses only games before this day.</span>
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
const BET_TYPES = { win: "Moneyline", cover: "Puck line", alt_pl: "Alt puck lines", total: "Total (main line)", alt_total: "Alt totals",
  team_total: "Team totals", reg3: "Regulation 3-way" };
const BF_DEFAULT = { types: ["win", "cover", "total"], game: "", team: "", side: "", minSim: 50, maxSim: 100, minEdge: "", priced: false,
  oddsMin: "", oddsMax: "", rest: "", minGoalie: 0, minTotal: "", maxTotal: "", sort: "p",
  fw: "10", hitA: "", hitB: "", rkA1: "", rkA2: "", rkB1: "", rkB2: "" };
const ordn = (n) => { if (n == null) return "–"; const s = ["th", "st", "nd", "rd"], v = n % 100; return n + (s[(v - 20) % 10] || s[v] || s[0]); };
const FW = { 5: 0, 10: 1, 15: 2 };
// Recent form + season rank for both teams, as they apply to this bet. Team A = the bet's team (away team for totals /
// regulation tie), team B = its opponent (home team). Ranks: 1 = most goals for, fewest against, best win % / goal diff,
// highest-scoring games.
function formInfo(b, g, side, isOver) {
  const c = g.ctx || {}, F = c.form, R = c.rk;
  if (!F || !R) return null;
  const l = b.l, won = (r) => r[0] > r[1];
  const A = side ? g[side] : g.away, B = side ? g[side === "home" ? "away" : "home"] : g.home;
  const ou = isOver ? "o" : "u", tot = (r) => r[0] + r[1];
  let pa, pb, ta, tb, ka, kb, la, lb;
  if (b.t === "win") { pa = won; pb = (r) => !won(r); ta = "won"; tb = "opponents beat them"; ka = kb = "w"; la = lb = "win %"; }
  else if (b.t === "reg3" && b.s === "tie") { pa = pb = (r) => r[2] === 1; ta = tb = "went to OT"; ka = kb = "w"; la = lb = "win %"; }
  else if (b.t === "reg3") { pa = (r) => won(r) && !r[2]; pb = (r) => !won(r) && !r[2]; ta = "won in regulation"; tb = "opponents beat them in regulation"; ka = kb = "w"; la = lb = "win %"; }
  else if (b.t === "cover" || b.t === "alt_pl") { pa = (r) => r[0] - r[1] + l > 0; pb = (r) => r[0] - r[1] < l; ta = `covered ${signed(l)}`; tb = `opponents covered ${signed(l)} against them`; ka = kb = "gd"; la = lb = "goal diff"; }
  else if (b.t === "team_total") { pa = (r) => (isOver ? r[0] > l : r[0] < l); pb = (r) => (isOver ? r[1] > l : r[1] < l); ta = `scored ${ou}${l}`; tb = `allowed ${ou}${l} goals`; ka = "gf"; kb = "ga"; la = "goals for"; lb = "goals against"; }
  else { pa = pb = (r) => (isOver ? tot(r) > l : tot(r) < l); ta = tb = `games went ${ou}${l}`; ka = kb = "tot"; la = lb = "total goals per game"; }
  const rate = (T, pred) => [5, 10, 15].map((n) => { const a = (F[T] || []).slice(0, n); return [a.filter(pred).length, a.length]; });
  const both = !side;  // game totals / regulation tie: the bet belongs to both teams, so show both teams' rates
  return { A, B, both, ra: rate(A, pa), rb: rate(B, pb), ta, tb, rkA: R[A]?.[ka + "_rk"], rkB: R[B]?.[kb + "_rk"], la, lb, n: R.n };
}
const hitPct = ([h, n]) => (n ? (100 * h) / n : -1);
function formOk(fi, f) {
  const set = (k) => f[k] != null && f[k] !== "";
  if (!["hitA", "hitB", "rkA1", "rkA2", "rkB1", "rkB2"].some(set)) return true;
  if (!fi) return false;
  const w = FW[f.fw] ?? 1;
  if (set("hitA") && hitPct(fi.ra[w]) < Number(f.hitA)) return false;
  if (set("hitA") && fi.both && hitPct(fi.rb[w]) < Number(f.hitA)) return false;
  if (set("hitB") && !fi.both && hitPct(fi.rb[w]) < Number(f.hitB)) return false;
  if (set("rkA1") && !(fi.rkA >= Number(f.rkA1))) return false;
  if (set("rkA2") && !(fi.rkA <= Number(f.rkA2))) return false;
  if (set("rkB1") && !(fi.rkB >= Number(f.rkB1))) return false;
  if (set("rkB2") && !(fi.rkB <= Number(f.rkB2))) return false;
  return true;
}
const formLines = (fi) => {
  if (!fi) return "";
  const rl = (t, txt, r) => `<div><b>${esc(t)}</b> ${esc(txt)}: ${r.map(([h, n]) => `<b>${h}/${n}</b>`).join(" · ")} <span class="muted">(L5 · L10 · L15)</span></div>`;
  return rl(fi.A, fi.ta, fi.ra) + (fi.rb ? rl(fi.B, fi.tb, fi.rb) : "") +
    `<div>Matchup: <b>${esc(fi.A)}</b> ${ordn(fi.rkA)} in ${esc(fi.la)} · <b>${esc(fi.B)}</b> ${ordn(fi.rkB)} in ${esc(fi.lb)}</div>`;
};
S.bf = { ...BF_DEFAULT, types: [...BF_DEFAULT.types] };
const gameStart = (g) => (g.start ? new Date(g.start) : null);
function gradeBet(b, hs, as, outcome) {
  if (hs == null || as == null) return null;
  const mg = hs - as, tot = hs + as, s = b.s, l = b.l;
  if (b.t === "reg3") { if (!outcome) return null; const reg = outcome === "REG"; return (s === "tie" && !reg) || (reg && ((s === "home" && mg > 0) || (s === "away" && mg < 0))); }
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
    if (f.minGoalie && ((c.gp_home ?? 0) * 100 < f.minGoalie || (c.gp_away ?? 0) * 100 < f.minGoalie)) continue;
    if (f.minTotal !== "" && sm.total < Number(f.minTotal)) continue;
    if (f.maxTotal !== "" && sm.total > Number(f.maxTotal)) continue;
    for (const b of sm.bets) {
      const key = b.t === "total" ? (b.main ? "total" : "alt_total") : b.t;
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
      const rT = side ? c[`rest_${side}`] : null, rO = side ? c[`rest_${side === "home" ? "away" : "home"}`] : null;
      if (f.rest === "b2b" && rT !== 1) continue;
      if (f.rest === "opp_b2b" && rO !== 1) continue;
      if (f.rest === "rested" && !(rT != null && rO != null && rT > rO)) continue;
      const fi = formInfo(b, g, side, isOver);
      if (!formOk(fi, f)) continue;
      let label, price = null, pair = null;
      if (b.t === "win") { label = `${team} ML`; price = m[`${side}_ml`]; pair = [m.home_ml, m.away_ml]; }
      else if (b.t === "cover" || b.t === "alt_pl") {
        label = `${team} ${signed(b.l)}`;
        if (b.t === "cover" && m.home_spread != null && (side === "home" ? m.home_spread : m.away_spread) === b.l) { price = m[`${side}_pl_odds`]; pair = [m.home_pl_odds, m.away_pl_odds]; }
      } else if (b.t === "total") {
        label = `${isOver ? "Over" : "Under"} ${b.l}`;
        if (m.total === b.l) { price = isOver ? m.over : m.under; pair = [m.over, m.under]; }
      } else if (b.t === "team_total") label = `${team} ${isOver ? "o" : "u"}${b.l} goals`;
      else label = b.s === "tie" ? "Regulation tie (OT)" : `${team} in regulation`;
      let mp = null;
      if (pair && pair[0] != null && pair[1] != null) { const nv = noVig(pair[0], pair[1]); mp = b.t === "win" ? (side === "home" ? nv[0] : nv[1]) : (b.s === "home" || b.s === "over" ? nv[0] : nv[1]); }
      const edge = mp == null ? null : b.p - mp;
      if (b.p * 100 < f.minSim || b.p * 100 > f.maxSim) continue;
      if (f.priced && price == null) continue;
      if (f.minEdge !== "" && (edge == null || edge * 100 < Number(f.minEdge))) continue;
      const odds = price ?? toAmerican(clampP(b.p));
      if (!oddsOk(odds, f)) continue;
      out.push({ g, b, key, label, side, team, opp, price, mp, edge, odds, fi, p: b.p, hit: gradeBet(b, g.home_score, g.away_score, g.outcome) });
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
      <label>Rest<select id="b-rest">${[["", "Any"], ["b2b", "Team on a back-to-back"], ["opp_b2b", "Opponent on a back-to-back"], ["rested", "Team more rested"]].map(([v, l]) => opt(v, l, f.rest)).join("")}</select></label>
      <label>Both goalies at least % to start<input id="b-minGoalie" type="number" min="0" max="100" step="10" value="${f.minGoalie}"></label>
      <label>Sim total goals ≥<input id="b-minTotal" type="number" step="0.25" value="${esc(f.minTotal)}"></label>
      <label>Sim total goals ≤<input id="b-maxTotal" type="number" step="0.25" value="${esc(f.maxTotal)}"></label>
      <label class="check"><input id="b-priced" type="checkbox" ${f.priced ? "checked" : ""}> Only bets with a real market price</label>
    </div>
    <div class="filter-sub"><b>Recent form &amp; matchup</b></div>
    <div class="filters">
      <label>Form window<select id="b-fw">${[["5", "Last 5"], ["10", "Last 10"], ["15", "Last 15"]].map(([v, l]) => opt(v, l, f.fw)).join("")}</select></label>
      <label>Bet hit rate ≥<select id="b-hitA">${opt("", "Any", f.hitA)}${[40, 50, 60, 70, 80, 90, 100].map((v) => opt(v, v + "%", f.hitA)).join("")}</select></label>
      <label>Opponent allowed rate ≥<select id="b-hitB">${opt("", "Any", f.hitB)}${[40, 50, 60, 70, 80, 90, 100].map((v) => opt(v, v + "%", f.hitB)).join("")}</select></label>
      <label>Team rank from<input id="b-rkA1" type="number" min="1" max="32" value="${esc(f.rkA1)}"></label>
      <label>Team rank to<input id="b-rkA2" type="number" min="1" max="32" value="${esc(f.rkA2)}"></label>
      <label>Opponent rank from<input id="b-rkB1" type="number" min="1" max="32" value="${esc(f.rkB1)}"></label>
      <label>Opponent rank to<input id="b-rkB2" type="number" min="1" max="32" value="${esc(f.rkB2)}"></label>
      <label>Sort<select id="b-sort">${[["p", "Sim %"], ["edge", "Edge vs market"], ["odds", "Most favored odds"], ["form", "Bet hit rate"], ["time", "Start time"]].map(([v, l]) => opt(v, l, f.sort)).join("")}</select></label>
    </div>
    <div class="note">Sim % = how often the bet won across the simulations (with the game-bet correction where it has tested better; pushes excluded). Market prices come from the free NHL feed (DraftKings) for moneyline, the main puck line and the main total; every other line is sim-only, shown with fair odds. Edge = sim % minus the market's no-vig chance.<br>
      <b>Form &amp; matchup</b> (this season, games before this one): <b>bet hit rate</b> is how often this exact bet would have won in the team's last 5 / 10 / 15 games
      (moneyline = won, puck line = covered the line, team total = scored over/under, regulation = won in regulation). For game totals and the regulation tie it's each team's games, and the filter needs both teams to clear it.
      <b>Opponent allowed rate</b> is how often the same bet hit <i>against</i> the opponent in its last 5 / 10 / 15 games (team total o2.5 = opponent allowed 3+ goals; moneyline = opponent lost; puck line +1.5 = its opponents covered +1.5).
      <b>Matchup ranks</b> show both sides: the team's rank and its opponent's, using the stat that fits the bet (team total: team's goals for vs opponent's goals against). For game totals and the regulation tie, Team = away and Opponent = home.
      Ranks (1–32): goals for (1 = most), goals against (1 = fewest allowed), win % and goal diff (1 = best), total goals per game (1 = highest-scoring games) — the rank shown on each bet is the one that fits it.</div>
    </details></div>
    <div id="savedBox"></div>
    <div class="panel" id="betsOut"></div>`;
  const val = (id) => document.getElementById(id);
  const upd = (id, key, num = false, evt = "change") => val(id).addEventListener(evt, () => {
    const e = val(id); f[key] = e.type === "checkbox" ? e.checked : num ? (e.value === "" ? 0 : Number(e.value)) : e.value; drawBets(G);
  });
  upd("b-game", "game"); upd("b-team", "team"); upd("b-side", "side"); upd("b-minSim", "minSim", true, "input"); upd("b-maxSim", "maxSim", true, "input");
  upd("b-minEdge", "minEdge"); upd("b-oddsMin", "oddsMin"); upd("b-oddsMax", "oddsMax"); upd("b-rest", "rest"); upd("b-minGoalie", "minGoalie", true, "input");
  upd("b-minTotal", "minTotal", false, "input"); upd("b-maxTotal", "maxTotal", false, "input"); upd("b-priced", "priced"); upd("b-sort", "sort");
  upd("b-fw", "fw"); upd("b-hitA", "hitA"); upd("b-hitB", "hitB");
  ["rkA1", "rkA2", "rkB1", "rkB2"].forEach((k) => upd("b-" + k, k, false, "input"));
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
  const key = { p: (r) => r.p, edge: (r) => r.edge ?? -9, odds: (r) => oddsProb(r.odds), time: (r) => -(gameStart(r.g)?.getTime() || 0),
    form: (r) => (r.fi ? Math.min(hitPct(r.fi.ra[FW[f.fw] ?? 1]), r.fi.both ? hitPct(r.fi.rb[FW[f.fw] ?? 1]) : 999) : -9) }[f.sort] || ((r) => r.p);
  rows.sort((a, b) => key(b) - key(a));
  const t = tally(rows);
  const box = document.getElementById("betsOut");
  const res = (r) => (r.g.home_score == null ? "" : r.hit == null ? '<span class="muted">push</span>' : r.hit ? '<span style="color:var(--good)">✔</span>' : '<span style="color:var(--critical)">✖</span>');
  const gl = (g) => `${g.away} @ ${g.home}${g.home_score != null ? ` <span class="muted">${g.away_score}-${g.home_score}${g.outcome && g.outcome !== "REG" ? " " + g.outcome : ""}</span>` : ` <span class="muted">${kickoff(g)}</span>`}`;
  box.innerHTML = `<div class="summary-bar"><span><b>${rows.length}</b> bets match</span>${t.n ? `<span>Results this day: ${recHtml(t)}</span>` : ""}</div>
    ${isMobile() ? rows.slice(0, 300).map((r) => `<div class="pcard"><div class="pc-top"><div><div class="pl-name">${esc(r.label)} ${res(r)}</div><div class="pl-sub">${gl(r.g)}</div></div>
        <div class="pc-score"><b>${pct(r.p)}</b><span class="pl-sub">sim</span></div></div>
        <div class="pc-sim">Fair ${fmtOdds(toAmerican(clampP(r.p)))}${r.price != null ? ` · market <b>${fmtOdds(r.price)}</b> (${pct(r.mp)}) · Edge ${edgeHtml(r.edge)}` : ' · <span class="muted">sim-only line</span>'}</div>
        ${r.fi ? `<div class="pc-form">${formLines(r.fi)}</div>` : ""}</div>`).join("")
    : `<table class="data"><tr><th>Game</th><th>Bet</th><th>Sim %</th><th>Fair odds</th><th>Market</th><th>No-vig</th><th>Edge</th><th>Form &amp; matchup</th><th>Result</th></tr>
      ${rows.slice(0, 400).map((r) => `<tr><td>${gl(r.g)}</td><td><b>${esc(r.label)}</b></td><td class="num"><b>${pct(r.p, 1)}</b></td><td class="num">${fmtOdds(toAmerican(clampP(r.p)))}</td>
        <td class="num">${r.price != null ? fmtOdds(r.price) : '<span class="muted">–</span>'}</td><td class="num">${r.mp != null ? pct(r.mp, 1) : "–"}</td><td class="num">${edgeHtml(r.edge)}</td><td class="pc-form">${formLines(r.fi)}</td><td>${res(r)}</td></tr>`).join("")}</table>`}
    ${rows.length > 400 ? `<div class="muted">Showing the first 400; narrow the filters to see the rest.</div>` : ""}`;
}

// ---------------------------------------------------------------- saved filters
const SAVED_KEY = "eb-nhl-saved";
const loadSaved = () => { try { return JSON.parse(localStorage.getItem(SAVED_KEY) || "[]"); } catch (e) { return []; } };
const storeSaved = (a) => localStorage.setItem(SAVED_KEY, JSON.stringify(a));
const UNIT = "days";
const BACKFILL_RANGES = [[7, "Last 7 days"], [14, "Last 14 days"], [30, "Last 30 days"], [0, "Whole season"]];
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
const finishedPeriods = () => S.weeks.weeks.map((w) => String(w.week)).filter((k) => k <= String(S.weeks.current));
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
    if (f.rest) bits.push(f.rest); if (f.minGoalie) bits.push(`goalies ≥ ${f.minGoalie}%`);
    if (f.hitA) bits.push(`hit L${f.fw} ≥ ${f.hitA}%`); if (f.hitB) bits.push(`opp allowed L${f.fw} ≥ ${f.hitB}%`);
    if (f.rkA1 || f.rkA2) bits.push(`team rank ${f.rkA1 || 1}–${f.rkA2 || 32}`); if (f.rkB1 || f.rkB2) bits.push(`opp rank ${f.rkB1 || 1}–${f.rkB2 || 32}`);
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
        <span class="chip">Props tested <b>${pr.n.toLocaleString()}</b></span><span class="chip">Days <b>${T.weeks}</b></span>
        <span class="chip">Accuracy (Brier, lower = better): sim <b>${pr.brier_sim}</b>${pr.brier_raw != null ? ` · uncalibrated sim ${pr.brier_raw}` : ""} · rough <b>${pr.brier_est}</b>${pr.brier_old != null ? ` · old formula ${pr.brier_old}` : ""}</span></div>
      ${pr.cal ? `<table class="data" style="margin-bottom:10px"><tr><th>Sim said</th><th>Props</th><th>Avg sim %</th><th>Avg rough %</th><th>Actually hit</th></tr>
      ${pr.cal.map((b) => `<tr><td>${esc(b.label)}</td><td class="num">${b.n}</td><td class="num">${pct(b.sim, 1)}</td><td class="num">${pct(b.rough, 1)}</td><td class="num"><b>${pct(b.hit, 1)}</b></td></tr>`).join("")}</table>` : ""}
      <table class="data"><tr><th>Sim edge vs rough est.</th><th>Props</th><th>Avg sim %</th><th>Actually hit</th></tr>
      ${pr.buckets.map((b) => `<tr><td>${esc(b.label)}</td><td class="num">${b.n}</td><td class="num">${pct(b.sim, 1)}</td><td class="num"><b>${pct(b.hit, 1)}</b></td></tr>`).join("")}</table>
      <table class="data" style="margin-top:10px"><tr><th>Prop</th><th>n</th><th>Brier sim</th><th>Brier rough</th></tr>
      ${pr.by_prop.map((b) => `<tr><td>${esc(b.label)}</td><td class="num">${b.n}</td><td class="num"><b>${b.brier_sim}</b></td><td class="num">${b.brier_est}</td></tr>`).join("")}</table>
      ${T.games && T.games.n ? `<h3 style="margin-top:14px">Games (${T.games.n})</h3>
        <div class="chips"><span class="chip">Winner picked right <b>${pct(T.games.su, 1)}</b> <span class="muted">(home team won ${pct(T.games.home_rate, 1)})</span></span>
        <span class="chip">Win log loss <b>${T.games.win_ll}</b> <span class="muted">vs ${T.games.win_ll_base} for a coin flip; lower = better</span></span>
        ${T.games.win_ll_market != null ? `<span class="chip">Same ${T.games.n_market} games: sim <b>${T.games.win_ll_sim_same}</b> vs market <b>${T.games.win_ll_market}</b></span>` : `<span class="chip muted">Market comparison starts once ${T.games.n_market}/10 games with saved lines are final</span>`}
        <span class="chip">Total goals: avg miss <b>${T.games.mae_st}</b> · sim avg ${T.games.avg_total_sim} vs actual ${T.games.avg_total}</span>
        <span class="chip">Puck line Brier <b>${T.games.pl_brier}</b> · Over/under Brier <b>${T.games.ou_brier}</b></span></div>
        <table class="data" style="margin-top:10px"><tr><th>Sim favorite at</th><th>Games</th><th>Avg sim %</th><th>Favorite won</th></tr>
        ${T.games.cal.map((b) => `<tr><td>${esc(b.label)}</td><td class="num">${b.n}</td><td class="num">${pct(b.sim, 1)}</td><td class="num"><b>${pct(b.hit, 1)}</b></td></tr>`).join("")}</table>` : ""}
      <div class="note">Every past day only used games before that day: the sim, its calibration and the rough estimate's player-spread tables. Props are graded at auto lines (last-10 average rounded to .5; 0.5 for goals/assists/points), a fair but not perfect stand-in for real book lines.</div>`;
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
      <label>Default min games<input id="c-minGames" type="number" min="0" max="82" value="${CFG.minGames}"></label>
      <label class="check"><input id="c-hideInj" type="checkbox" ${CFG.hideInj ? "checked" : ""}> Hide goalies under 50% to start by default</label>
    </div>
    <div class="chips" style="margin-top:12px"><button class="primary" id="c-save">Save</button><button id="c-reset">Reset to defaults</button><span class="muted tiny" id="c-msg"></span></div>
    <div class="note">Saved on this phone only. NHL settings are separate from the NFL ones. <b>Sim</b> odds are the game simulation, corrected by how its percentages hit on earlier days (see track record for how it compares). <b>Rough</b> uses only his stat lines: the weighted average below (10/20/70 tested best against actual results), how outcomes spread around that level for similar players, and his L10 hit rate. Weights don't need to add to 100.</div></div>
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
  $app.innerHTML = `<div class="panel"><div class="panel-head"><h3>Team rankings (games before ${esc(S.week)})</h3>
    <div class="chips"><select id="rk-side"><option value="off" ${side === "off" ? "selected" : ""}>Offense</option><option value="def" ${side === "def" ? "selected" : ""}>Defense / goalie (allowed)</option></select>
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
