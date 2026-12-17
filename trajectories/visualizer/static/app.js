(() => {
  const $ = (id) => document.getElementById(id);

  const LANE_DEFS = [
    { key: "read", color: "#79a8de" },
    { key: "edit", color: "#e5a97e" },
    { key: "analyze", color: "#7eb896" },
    { key: "verify", color: "#a992d6" },
    { key: "wait", color: "#df8ea1" },
  ];

  const state = {
    meta: null,
    runsById: {},
    lit: new Set(),
    focusId: null,
    summaries: {},
    filter: "all",
    query: "",
    tMin: null,
    tMax: null,
    selectedBin: null,
    offset: 0,
    limit: 40,
    highlightStep: null,
  };

  async function api(url) {
    const res = await fetch(url);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    return res.json();
  }

  function esc(s) {
    return String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  }

  async function ensureSummaries(ids) {
    const missing = ids.filter((id) => !state.summaries[id]);
    if (!missing.length) return;
    $("load-indicator").hidden = false;
    try {
      const data = await api(`/api/curves?ids=${encodeURIComponent(missing.join(","))}`);
      Object.assign(state.summaries, data.curves || {});
    } finally {
      $("load-indicator").hidden = true;
    }
  }

  function renderCapsules() {
    const wrap = $("capsules");
    wrap.innerHTML = "";
    const runs = state.meta.runs;
    $("lit-count").textContent = `${state.lit.size} of ${runs.length}`;
    for (const r of runs) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "capsule" + (state.lit.has(r.id) ? " lit" : "") + (r.id === state.focusId ? " focused" : "");
      btn.style.setProperty("--cap-color", r.color);
      btn.title = `${r.label} · ${r.harness} · ${r.format} (${r.size_human})`;
      btn.innerHTML = `<span class="cap-dot"></span><span>${esc(r.label)}</span>`;
      btn.addEventListener("click", async () => {
        if (state.lit.has(r.id)) {
          if (state.lit.size > 1) {
            state.lit.delete(r.id);
            if (state.focusId === r.id) {
              state.focusId = Array.from(state.lit)[0];
              $("focus-select").value = state.focusId;
            }
          }
        } else {
          state.lit.add(r.id);
          state.focusId = r.id;
          $("focus-select").value = r.id;
        }
        await refreshFocused(false);
      });
      wrap.appendChild(btn);
    }
  }

  function renderFocusSelect() {
    const sel = $("focus-select");
    sel.innerHTML = "";
    const groups = [
      ["local", "Local Files"],
      ["agents", "8h Leaderboard"],
      ["case_study_24h", "24h Case Studies"],
      ["tool_ablation", "Tool Ablation"],
    ];
    for (const [gkey, gtitle] of groups) {
      const members = state.meta.runs.filter((r) => r.group === gkey);
      if (!members.length) continue;
      const og = document.createElement("optgroup");
      og.label = gtitle;
      for (const r of members) {
        const opt = document.createElement("option");
        opt.value = r.id;
        opt.textContent = r.graded_speedup ? `${r.label} (${r.graded_speedup.toFixed(3)}×)` : r.label;
        og.appendChild(opt);
      }
      sel.appendChild(og);
    }
    sel.value = state.focusId;
  }

  function renderKPIs(sum) {
    document.documentElement.style.setProperty("--focus-color", sum.color);
    const meta = state.runsById[sum.id];
    $("kpi-sub").textContent = `${sum.harness || sum.format} · ${meta.group}`;
    if (sum.graded_speedup) {
      $("kpi-speedup").textContent = `${sum.graded_speedup.toFixed(3)}×`;
      $("kpi-graded-ms").textContent = sum.graded_ms ? `${sum.graded_ms.toFixed(3)} ms verified` : "verifier passed";
    } else {
      const est = sum.final_ms > 0 ? sum.starter_ms / sum.final_ms : 1.0;
      $("kpi-speedup").textContent = `~${est.toFixed(2)}×`;
      $("kpi-graded-ms").textContent = "from trajectory log";
    }
    const dropPct = Math.round((1 - sum.final_ms / sum.starter_ms) * 100);
    $("kpi-ms-arrow").innerHTML = `${sum.starter_ms.toFixed(2)} → <span class="kpi-accent">${sum.final_ms.toFixed(2)}</span>`;
    $("kpi-ms-delta").textContent = `${dropPct >= 0 ? "-" + dropPct : "+" + Math.abs(dropPct)}% in ${sum.budget_hours}h`;
    const toolCount = sum.kind_counts.tool || 0;
    const thinkCount = sum.kind_counts.thinking || 0;
    $("kpi-events").textContent = `${sum.event_count.toLocaleString()} · ${toolCount.toLocaleString()}`;
    $("kpi-thinking").textContent = `${thinkCount.toLocaleString()} thinking blocks`;
    $("kpi-verify").textContent = `${(sum.work_counts.verify || 0).toLocaleString()} · ${sum.candidates.length}`;
    $("kpi-cands").textContent = `${sum.milestones.length} key milestones`;
    $("kpi-format").textContent = sum.format;
    $("kpi-size").textContent = sum.size_human;
  }

  function renderChart(focusSum) {
    const svg = $("curve-svg");
    const W = 980, H = 350;
    const x0 = 56, x1 = 785, y0 = 26, y1 = 312;
    const litSums = Array.from(state.lit).map((id) => state.summaries[id]).filter(Boolean);
    const maxH = Math.max(focusSum.budget_hours || 8, ...litSums.map((s) => s.budget_hours || 8));
    const allMs = [state.meta.starter_ms, state.meta.human_ms, focusSum.final_ms];
    for (const s of litSums) {
      allMs.push(s.final_ms);
      for (const pt of s.best_curve) allMs.push(pt.ms);
    }
    const minY = Math.max(2.5, Math.floor((Math.min(...allMs) - 0.15) * 4) / 4);
    const maxY = 6.55;
    const sx = (h) => x0 + (h / maxH) * (x1 - x0);
    const sy = (ms) => y0 + ((maxY - ms) / (maxY - minY)) * (y1 - y0);

    const parts = [];
    // Background plot area + milestone phase bands
    const msList = focusSum.milestones || [];
    if (msList.length >= 1) {
      const cuts = [0, ...msList.map((m) => m.t), maxH];
      for (let i = 0; i < cuts.length - 1; i++) {
        const bx = sx(cuts[i]), bw = sx(cuts[i + 1]) - bx;
        const fill = i % 2 === 1 ? "var(--panel)" : "transparent";
        parts.push(`<rect x="${bx.toFixed(1)}" y="${y0}" width="${Math.max(0, bw).toFixed(1)}" height="${y1 - y0}" fill="${fill}" fill-opacity="0.55"/>`);
        if (i > 0) {
          parts.push(`<line x1="${bx.toFixed(1)}" y1="${y0}" x2="${bx.toFixed(1)}" y2="${y1}" stroke="var(--rule)" stroke-dasharray="3 3"/>`);
        }
      }
    }

    // Y gridlines
    for (let yv = Math.ceil(minY * 4) / 4; yv <= 6.51; yv += 0.5) {
      const gy = sy(yv);
      parts.push(`<line x1="${x0}" y1="${gy.toFixed(1)}" x2="${x1}" y2="${gy.toFixed(1)}" stroke="var(--rule-soft)"/>`);
      parts.push(`<text x="${x0 - 10}" y="${(gy + 3.5).toFixed(1)}" text-anchor="end" font-size="10.5" fill="var(--mut)">${yv.toFixed(1)}</text>`);
    }

    // X ticks
    const tickStep = maxH > 12 ? 4 : 2;
    for (let hv = 0; hv <= maxH + 0.01; hv += tickStep) {
      const gx = sx(hv);
      parts.push(`<text x="${gx.toFixed(1)}" y="${y1 + 20}" text-anchor="middle" font-size="10.5" fill="var(--mut)">${hv}h</text>`);
    }
    parts.push(`<line x1="${x0}" y1="${y1}" x2="${x1}" y2="${y1}" stroke="var(--rule)"/>`);
    parts.push(`<text x="16" y="${(y0 + y1) / 2}" text-anchor="middle" font-size="10.5" fill="var(--mut)" transform="rotate(-90 16 ${(y0 + y1) / 2})">ms / round (context 1,242)</text>`);

    // Starter & Human reference lines
    const yStarter = sy(state.meta.starter_ms);
    parts.push(`<line x1="${x0}" y1="${yStarter.toFixed(1)}" x2="${x1}" y2="${yStarter.toFixed(1)}" stroke="var(--mut)" stroke-dasharray="3 3" stroke-opacity="0.7"/>`);
    parts.push(`<text x="${x1 - 6}" y="${(yStarter + 13).toFixed(1)}" text-anchor="end" font-size="10" fill="var(--mut)">starter ${state.meta.starter_ms.toFixed(2)} ms</text>`);
    if (state.meta.human_ms >= minY) {
      const yHuman = sy(state.meta.human_ms);
      parts.push(`<line x1="${x0}" y1="${yHuman.toFixed(1)}" x2="${x1}" y2="${yHuman.toFixed(1)}" stroke="var(--mut)" stroke-dasharray="3 3" stroke-opacity="0.6"/>`);
      parts.push(`<text x="${x1 - 6}" y="${(yHuman - 6).toFixed(1)}" text-anchor="end" font-size="10" fill="var(--mut)">human-agent hybrid ${state.meta.human_ms.toFixed(2)} ms</text>`);
    }

    function stepPath(curve) {
      if (!curve.length) return "";
      let d = `M ${sx(curve[0].t).toFixed(1)} ${sy(curve[0].ms).toFixed(1)}`;
      for (let i = 1; i < curve.length; i++) {
        const px = sx(curve[i].t).toFixed(1);
        const pyPrev = sy(curve[i - 1].ms).toFixed(1);
        const py = sy(curve[i].ms).toFixed(1);
        d += ` L ${px} ${pyPrev} L ${px} ${py}`;
      }
      return d;
    }

    // Draw non-focused lit curves first
    const endLabels = [];
    for (const s of litSums) {
      if (s.id === focusSum.id) continue;
      parts.push(`<path d="${stepPath(s.best_curve)}" fill="none" stroke="${s.color}" stroke-width="1.6" stroke-opacity="0.45"/>`);
      endLabels.push({ y: sy(s.final_ms), color: s.color, text: `${s.label} ${s.final_ms.toFixed(2)}`, bold: false });
    }

    // Draw focused run candidate dots (clickable!)
    for (const c of focusSum.candidates) {
      if (c.ms < minY || c.ms > maxY) continue;
      const cx = sx(c.t), cy = sy(c.ms);
      parts.push(
        `<circle class="cand-dot" cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${c.verify ? 3.4 : 2.6}" fill="${focusSum.color}" fill-opacity="${c.verify ? 0.55 : 0.28}" data-step="${c.step}" data-t="${c.t}" data-ms="${c.ms}" data-title="${esc(c.title)}" style="cursor:pointer"/>`
      );
    }

    // Draw focused step curve
    parts.push(`<path d="${stepPath(focusSum.best_curve)}" fill="none" stroke="${focusSum.color}" stroke-width="2.8" stroke-linecap="round"/>`);
    const lastPt = focusSum.best_curve[focusSum.best_curve.length - 1];
    parts.push(`<circle cx="${sx(lastPt.t).toFixed(1)}" cy="${sy(lastPt.ms).toFixed(1)}" r="4.8" fill="${focusSum.color}" stroke="var(--paper)" stroke-width="2"/>`);
    endLabels.push({ y: sy(focusSum.final_ms), color: focusSum.color, text: `${focusSum.label} ${focusSum.final_ms.toFixed(2)}`, bold: true });

    // Numbered milestone badges on focused curve (clickable!)
    msList.forEach((m, i) => {
      const mx = sx(m.t), my = sy(m.to_ms);
      parts.push(
        `<g class="ms-badge" data-step="${m.step}" data-t="${m.t}" data-ms="${m.to_ms}" data-title="${esc(m.title)}" style="cursor:pointer">` +
        `<circle cx="${mx.toFixed(1)}" cy="${my.toFixed(1)}" r="9" fill="${focusSum.color}" stroke="var(--paper)" stroke-width="2"/>` +
        `<text x="${mx.toFixed(1)}" y="${(my + 3.5).toFixed(1)}" text-anchor="middle" font-size="10" font-weight="700" fill="#fff">${i + 1}</text></g>`
      );
    });

    // De-overlap right-hand end labels
    endLabels.sort((a, b) => a.y - b.y);
    for (let i = 1; i < endLabels.length; i++) {
      if (endLabels[i].y - endLabels[i - 1].y < 14) endLabels[i].y = endLabels[i - 1].y + 14;
    }
    for (const lb of endLabels) {
      parts.push(`<text x="${x1 + 10}" y="${(lb.y + 3.5).toFixed(1)}" font-size="11" font-weight="${lb.bold ? 700 : 500}" fill="${lb.color}">${esc(lb.text)}</text>`);
    }

    // Legend box inside chart bottom-left
    parts.push(`<rect x="${x0 + 10}" y="${y1 - 56}" width="186" height="46" rx="6" fill="var(--paper)" fill-opacity="0.92" stroke="var(--rule)"/>`);
    parts.push(`<circle cx="${x0 + 24}" cy="${y1 - 40}" r="3.2" fill="${focusSum.color}" fill-opacity="0.45"/>`);
    parts.push(`<text x="${x0 + 34}" y="${y1 - 36.5}" font-size="10" fill="var(--ink-2)">Measured candidate (click)</text>`);
    parts.push(`<circle cx="${x0 + 24}" cy="${y1 - 22}" r="6.5" fill="${focusSum.color}"/>`);
    parts.push(`<text x="${x0 + 24}" y="${y1 - 19}" text-anchor="middle" font-size="8.5" font-weight="700" fill="#fff">1</text>`);
    parts.push(`<text x="${x0 + 34}" y="${y1 - 18.5}" font-size="10" fill="var(--ink-2)">Key improvement (click)</text>`);

    svg.innerHTML = parts.join("");

    // Bind tooltip + click-to-jump
    const tip = $("chart-tooltip");
    svg.querySelectorAll(".cand-dot, .ms-badge").forEach((el) => {
      el.addEventListener("mouseenter", (e) => {
        tip.innerHTML = `<strong>${el.dataset.ms} ms/round</strong> at ${el.dataset.t}h · Step #${el.dataset.step}<br>${esc(el.dataset.title)}`;
        tip.hidden = false;
        const rect = svg.getBoundingClientRect();
        tip.style.left = `${Math.min(rect.width - 240, Math.max(8, e.clientX - rect.left + 12))}px`;
        tip.style.top = `${Math.max(4, e.clientY - rect.top - 48)}px`;
      });
      el.addEventListener("mouseleave", () => { tip.hidden = true; });
      el.addEventListener("click", () => jumpToStep(Number(el.dataset.step)));
    });
  }

  function renderMilestones(sum) {
    const row = $("milestones-row");
    const list = sum.milestones || [];
    if (!list.length) { row.hidden = true; row.innerHTML = ""; return; }
    row.hidden = false;
    row.innerHTML = list.map((m, i) => `
      <button type="button" class="ms-card" data-step="${m.step}">
        <span class="ms-num">${i + 1}</span>
        <div>
          <div class="ms-meta">${m.t.toFixed(2)}h · ${m.from_ms.toFixed(2)} → ${m.to_ms.toFixed(2)} ms · Step #${m.step}</div>
          <div class="ms-title">${esc(m.title)}</div>
        </div>
      </button>
    `).join("");
    row.querySelectorAll(".ms-card").forEach((btn) => {
      btn.addEventListener("click", () => jumpToStep(Number(btn.dataset.step)));
    });
  }

  function renderWorkBreakdown(sum) {
    const wrap = $("work-lanes");
    wrap.innerHTML = "";
    const maxH = sum.budget_hours || 8.0;
    for (const lane of LANE_DEFS) {
      const bins = sum.lanes[lane.key] || [];
      const row = document.createElement("div");
      row.className = "lane-row";
      const pct = sum.work_pct[lane.key] ?? 0;
      row.innerHTML = `<span class="lane-name">${lane.key}</span><div class="lane-track" style="--lane-color:${lane.color}"></div><span class="lane-pct">${Math.round(pct)}%</span>`;
      const track = row.querySelector(".lane-track");
      bins.forEach((on, bIdx) => {
        const cell = document.createElement("div");
        cell.className = "lane-cell" + (on ? " on" : "") + (state.selectedBin === bIdx ? " selected" : "");
        const h0 = ((bIdx / bins.length) * maxH).toFixed(2);
        const h1 = (((bIdx + 1) / bins.length) * maxH).toFixed(2);
        cell.title = `${lane.key} · ${h0}h – ${h1}h (click to filter steps)`;
        cell.addEventListener("click", () => {
          state.selectedBin = bIdx;
          state.tMin = Number(h0);
          state.tMax = Number(h1);
          state.offset = 0;
          $("clear-slice").hidden = false;
          renderWorkBreakdown(sum);
          loadEvents();
          $("inspector").scrollIntoView({ behavior: "smooth", block: "start" });
        });
        track.appendChild(cell);
      });
      wrap.appendChild(row);
    }
  }

  async function jumpToStep(stepIdx) {
    state.filter = "all";
    state.query = "";
    state.tMin = null;
    state.tMax = null;
    state.selectedBin = null;
    state.highlightStep = stepIdx;
    $("search-input").value = "";
    $("clear-slice").hidden = true;
    document.querySelectorAll(".filter-chip").forEach((c) => c.classList.toggle("active", c.dataset.filter === "all"));
    await loadEvents(stepIdx);
    const target = document.querySelector(`.ev-item[data-step="${stepIdx}"]`);
    if (target) {
      target.open = true;
      target.scrollIntoView({ behavior: "smooth", block: "center" });
    }
  }

  async function loadEvents(aroundStep = null) {
    const tid = state.focusId;
    const params = new URLSearchParams({
      offset: String(state.offset),
      limit: String(state.limit),
    });
    if (state.filter.startsWith("cat:")) params.set("category", state.filter.slice(4));
    else if (state.filter.startsWith("kind:")) params.set("kind", state.filter.slice(5));
    else if (state.filter === "has_ms") params.set("has_ms", "1");
    if (state.query) params.set("q", state.query);
    if (state.tMin !== null) params.set("t_min", String(state.tMin));
    if (state.tMax !== null) params.set("t_max", String(state.tMax));
    if (aroundStep !== null) params.set("around_step", String(aroundStep));

    const data = await api(`/api/run/${encodeURIComponent(tid)}/events?${params.toString()}`);
    state.offset = data.offset;
    const runMeta = state.runsById[tid];
    $("inspector-title").textContent = `${runMeta.label} — ${data.total.toLocaleString()} matching steps (of ${data.all_events_count.toLocaleString()})`;

    const startN = data.total ? data.offset + 1 : 0;
    const endN = Math.min(data.total, data.offset + data.events.length);
    const infoTxt = `Showing ${startN}–${endN} of ${data.total.toLocaleString()}`;
    $("pager-info").textContent = infoTxt;
    $("pager-info-bottom").textContent = infoTxt;
    const hasPrev = data.offset > 0;
    const hasNext = data.offset + data.events.length < data.total;
    $("btn-prev").disabled = $("btn-prev-bottom").disabled = !hasPrev;
    $("btn-next").disabled = $("btn-next-bottom").disabled = !hasNext;

    const list = $("events-list");
    if (!data.events.length) {
      list.innerHTML = `<div class="empty-state">No steps match the current filter.</div>`;
      return;
    }
    list.innerHTML = data.events.map((e) => {
      const catCls = `cat-${e.category || "other"}`;
      const msBadges = (e.ms_found || []).slice(0, 3).map((v) => `<span class="ev-ms">${v.toFixed(3)} ms</span>`).join("");
      const hi = state.highlightStep === e.index ? " highlight" : "";
      const blocks = [];
      if (e.text) {
        const lbl = e.kind === "thinking" ? "Thinking" : e.kind.toUpperCase();
        blocks.push(`<div><div class="ev-block-label"><span>${lbl}</span><button class="copy-btn" type="button" data-copy="${esc(e.text)}">Copy</button></div><pre class="ev-pre">${esc(e.text)}</pre></div>`);
      }
      if (e.input) {
        blocks.push(`<div><div class="ev-block-label"><span>Tool Input (${esc(e.tool)})</span><button class="copy-btn" type="button" data-copy="${esc(e.input)}">Copy</button></div><pre class="ev-pre">${esc(e.input)}</pre></div>`);
      }
      if (e.output) {
        blocks.push(`<div><div class="ev-block-label"><span>Tool Output</span><button class="copy-btn" type="button" data-copy="${esc(e.output)}">Copy</button></div><pre class="ev-pre">${esc(e.output)}</pre></div>`);
      }
      return `
        <details class="ev-item${hi}" data-step="${e.index}">
          <summary class="ev-summary">
            <span class="ev-idx">#${e.index}</span>
            <span class="ev-time">${e.hours.toFixed(2)}h</span>
            <span class="ev-cat ${catCls}">${esc(e.kind === "tool" ? e.category : e.kind)}</span>
            <span class="ev-title">${esc(e.title)}</span>
            ${msBadges}
          </summary>
          <div class="ev-body">${blocks.join("") || '<span class="hint-text">(empty record)</span>'}</div>
        </details>
      `;
    }).join("");

    list.querySelectorAll(".copy-btn").forEach((btn) => {
      btn.addEventListener("click", (ev) => {
        ev.stopPropagation();
        navigator.clipboard?.writeText(btn.dataset.copy || "");
        btn.textContent = "Copied";
        setTimeout(() => { btn.textContent = "Copy"; }, 1100);
      });
    });
  }

  async function refreshFocused(resetPage = true) {
    renderCapsules();
    await ensureSummaries(Array.from(state.lit));
    const focusSum = state.summaries[state.focusId];
    if (!focusSum) return;
    renderKPIs(focusSum);
    renderChart(focusSum);
    renderMilestones(focusSum);
    renderWorkBreakdown(focusSum);
    if (resetPage) {
      state.offset = 0;
      state.highlightStep = null;
      state.tMin = null;
      state.tMax = null;
      state.selectedBin = null;
      $("clear-slice").hidden = true;
    }
    await loadEvents();
  }

  async function init() {
    $("theme-btn").addEventListener("click", () => {
      const dark = document.documentElement.getAttribute("data-theme") === "dark";
      const next = dark ? "light" : "dark";
      document.documentElement.setAttribute("data-theme", next);
      try { localStorage.setItem("ufz-vis-theme", next); } catch (e) {}
    });

    const data = await api("/api/runs");
    state.meta = data;
    for (const r of data.runs) state.runsById[r.id] = r;
    for (const id of data.default_lit) state.lit.add(id);
    state.focusId = data.default_lit[0] || data.runs[0].id;
    $("status-pill").textContent = `${data.runs.length} trajectories loaded`;

    renderFocusSelect();
    $("focus-select").addEventListener("change", async (e) => {
      state.focusId = e.target.value;
      state.lit.add(state.focusId);
      await refreshFocused(true);
    });

    $("btn-show-all").addEventListener("click", async () => {
      for (const r of state.meta.runs) state.lit.add(r.id);
      await refreshFocused(false);
    });
    $("btn-clear-all").addEventListener("click", async () => {
      state.lit = new Set([state.focusId]);
      await refreshFocused(false);
    });

    $("clear-slice").addEventListener("click", () => {
      state.tMin = state.tMax = state.selectedBin = null;
      $("clear-slice").hidden = true;
      renderWorkBreakdown(state.summaries[state.focusId]);
      state.offset = 0;
      loadEvents();
    });

    document.querySelectorAll(".filter-chip").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll(".filter-chip").forEach((c) => c.classList.remove("active"));
        btn.classList.add("active");
        state.filter = btn.dataset.filter;
        state.offset = 0;
        loadEvents();
      });
    });

    let searchTimer = null;
    $("search-input").addEventListener("input", (e) => {
      clearTimeout(searchTimer);
      searchTimer = setTimeout(() => {
        state.query = e.target.value;
        state.offset = 0;
        loadEvents();
      }, 220);
    });

    $("btn-jump").addEventListener("click", () => {
      const n = parseInt($("jump-step").value, 10);
      if (!Number.isNaN(n) && n >= 0) jumpToStep(n);
    });

    const goPrev = () => { state.offset = Math.max(0, state.offset - state.limit); loadEvents(); };
    const goNext = () => { state.offset += state.limit; loadEvents(); };
    $("btn-prev").addEventListener("click", goPrev);
    $("btn-prev-bottom").addEventListener("click", goPrev);
    $("btn-next").addEventListener("click", goNext);
    $("btn-next-bottom").addEventListener("click", goNext);

    await refreshFocused(true);
  }

  init().catch((err) => {
    $("status-pill").textContent = `Error: ${err.message}`;
  });
})();
