// Small dependency-free SVG charts with hover tooltips.
const Charts = (() => {
  const NS = "http://www.w3.org/2000/svg";
  const el = (tag, attrs = {}, parent) => {
    const e = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
    if (parent) parent.appendChild(e);
    return e;
  };
  const niceMax = (v) => {
    if (v <= 0) return 1;
    const p = Math.pow(10, Math.floor(Math.log10(v)));
    for (const m of [1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10]) if (m * p >= v) return m * p;
    return 10 * p;
  };
  function makeTip(wrap) {
    const tip = document.createElement("div");
    tip.className = "tooltip";
    wrap.appendChild(tip);
    return {
      show(html, x, y) {
        tip.innerHTML = html; tip.style.display = "block";
        const w = wrap.clientWidth;
        tip.style.left = Math.min(Math.max(x + 12, 0), w - tip.offsetWidth - 4) + "px";
        tip.style.top = Math.max(y - tip.offsetHeight - 8, 0) + "px";
      },
      hide() { tip.style.display = "none"; },
    };
  }

  // Game log: one bar per game, dashed line at the threshold, hits in green.
  function gameLog(container, { games, threshold, label }) {
    container.innerHTML = "";
    const wrap = document.createElement("div");
    wrap.className = "chart-wrap";
    container.appendChild(wrap);
    const W = Math.max(container.clientWidth || 520, 320), H = 200;
    const m = { t: 14, r: 10, b: 34, l: 36 };
    const iw = W - m.l - m.r, ih = H - m.t - m.b;
    const vmax = niceMax(Math.max(threshold || 0, ...games.map((g) => g.v || 0)) * 1.1);
    const svg = el("svg", { width: W, height: H, role: "img", "aria-label": `${label} game log` }, wrap);
    const y = (v) => m.t + ih - (v / vmax) * ih;
    for (let i = 0; i <= 4; i++) {
      const v = (vmax / 4) * i;
      el("line", { x1: m.l, x2: W - m.r, y1: y(v), y2: y(v), stroke: "#2a2a2a" }, svg);
      const t = el("text", { x: m.l - 6, y: y(v) + 4, "text-anchor": "end" }, svg);
      t.textContent = Math.round(v * 10) / 10;
    }
    const n = games.length, slot = iw / Math.max(n, 1), bw = Math.min(28, slot - 4);
    const tip = makeTip(wrap);
    games.forEach((g, i) => {
      const x = m.l + i * slot + (slot - bw) / 2;
      const hit = g.v >= threshold;
      const top = y(Math.max(g.v, 0));
      const h = Math.max(m.t + ih - top, 2);
      // rounded data-end, square at the baseline
      const r = Math.min(4, bw / 2, h);
      const d = `M${x},${m.t + ih} V${top + r} Q${x},${top} ${x + r},${top} H${x + bw - r} Q${x + bw},${top} ${x + bw},${top + r} V${m.t + ih} Z`;
      el("path", { d, fill: hit ? "var(--good)" : "#5a5a5a" }, svg);
      const tight = slot < 30;  // phones: smaller labels, alternate rows so they don't collide
      const lab = el("text", { x: x + bw / 2, y: H - m.b + (tight && i % 2 ? 27 : 14), "text-anchor": "middle", style: tight ? "font-size:9px" : "" }, svg);
      lab.textContent = g.opp;
      if (!tight) {
        const wk = el("text", { x: x + bw / 2, y: H - m.b + 27, "text-anchor": "middle", style: "font-size:10px;fill:#707070" }, svg);
        wk.textContent = "W" + g.w;
      }
      const hitbox = el("rect", { x: m.l + i * slot, y: m.t, width: slot, height: ih, fill: "transparent" }, svg);
      hitbox.addEventListener("mousemove", (ev) => {
        const b = wrap.getBoundingClientRect();
        tip.show(`<b>Week ${g.w} vs ${g.opp}</b><br>${label}: <b>${g.v}</b><br>${hit ? "✔ Hit" : "✖ Miss"} (line ${threshold})`,
          ev.clientX - b.left, ev.clientY - b.top);
      });
      hitbox.addEventListener("mouseleave", () => tip.hide());
    });
    if (threshold != null) {
      el("line", { x1: m.l, x2: W - m.r, y1: y(threshold), y2: y(threshold), stroke: "var(--warning)",
        "stroke-width": 2, "stroke-dasharray": "5 4" }, svg);
      const t = el("text", { x: W - m.r, y: y(threshold) - 5, "text-anchor": "end", style: "fill:var(--warning);font-weight:600" }, svg);
      t.textContent = `Line ${threshold}`;
    }
  }

  // Multi-series line chart with crosshair tooltip (weekly EPA trend).
  function lines(container, { series, xLabel = "Week", fmt = (v) => v }) {
    container.innerHTML = "";
    const wrap = document.createElement("div");
    wrap.className = "chart-wrap";
    container.appendChild(wrap);
    const legend = document.createElement("div");
    legend.className = "legend";
    legend.innerHTML = series.map((s) => `<span><i style="background:${s.color}"></i>${s.name}</span>`).join("");
    wrap.appendChild(legend);
    const W = Math.max(container.clientWidth || 480, 300), H = 190;
    const m = { t: 10, r: 12, b: 26, l: 44 };
    const iw = W - m.l - m.r, ih = H - m.t - m.b;
    const xs = [...new Set(series.flatMap((s) => s.points.map((p) => p.x)))].sort((a, b) => a - b);
    const vals = series.flatMap((s) => s.points.map((p) => p.y)).filter((v) => v != null);
    if (!xs.length || !vals.length) { wrap.insertAdjacentHTML("beforeend", '<div class="muted tiny">No data yet</div>'); return; }
    let lo = Math.min(0, ...vals), hi = Math.max(0, ...vals);
    const pad = (hi - lo) * 0.1 || 0.1; lo -= pad; hi += pad;
    const x = (v) => m.l + (xs.length === 1 ? iw / 2 : ((v - xs[0]) / (xs[xs.length - 1] - xs[0])) * iw);
    const y = (v) => m.t + ih - ((v - lo) / (hi - lo)) * ih;
    const svg = el("svg", { width: W, height: H, role: "img" }, wrap);
    for (let i = 0; i <= 4; i++) {
      const v = lo + ((hi - lo) / 4) * i;
      el("line", { x1: m.l, x2: W - m.r, y1: y(v), y2: y(v), stroke: "#2a2a2a" }, svg);
      const t = el("text", { x: m.l - 6, y: y(v) + 4, "text-anchor": "end" }, svg);
      t.textContent = fmt(v);
    }
    el("line", { x1: m.l, x2: W - m.r, y1: y(0), y2: y(0), stroke: "#555" }, svg);
    xs.forEach((v) => { const t = el("text", { x: x(v), y: H - 8, "text-anchor": "middle" }, svg); t.textContent = v; });
    series.forEach((s) => {
      const pts = s.points.filter((p) => p.y != null);
      el("path", { d: pts.map((p, i) => `${i ? "L" : "M"}${x(p.x)},${y(p.y)}`).join(""), fill: "none",
        stroke: s.color, "stroke-width": 2, "stroke-linejoin": "round" }, svg);
      pts.forEach((p) => el("circle", { cx: x(p.x), cy: y(p.y), r: 4, fill: s.color, stroke: "var(--surface-1)", "stroke-width": 2 }, svg));
    });
    const cross = el("line", { y1: m.t, y2: m.t + ih, stroke: "#777", "stroke-dasharray": "3 3", visibility: "hidden" }, svg);
    const tip = makeTip(wrap);
    const hit = el("rect", { x: m.l, y: m.t, width: iw, height: ih, fill: "transparent" }, svg);
    hit.addEventListener("mousemove", (ev) => {
      const b = svg.getBoundingClientRect();
      const mx = ev.clientX - b.left;
      let best = xs[0];
      xs.forEach((v) => { if (Math.abs(x(v) - mx) < Math.abs(x(best) - mx)) best = v; });
      cross.setAttribute("x1", x(best)); cross.setAttribute("x2", x(best)); cross.setAttribute("visibility", "visible");
      const rows = series.map((s) => {
        const p = s.points.find((q) => q.x === best);
        return `<span style="color:${s.color}">■</span> ${s.name}: <b>${p && p.y != null ? fmt(p.y) : "–"}</b>`;
      }).join("<br>");
      const wb = wrap.getBoundingClientRect();
      tip.show(`<b>${xLabel} ${best}</b><br>${rows}`, ev.clientX - wb.left, ev.clientY - wb.top);
    });
    hit.addEventListener("mouseleave", () => { cross.setAttribute("visibility", "hidden"); tip.hide(); });
  }

  return { gameLog, lines };
})();
