/* Game Recommendation Predictor - front end (no build step, no external libraries). */
"use strict";

const $ = (s, root = document) => root.querySelector(s);
const $$ = (s, root = document) => [...root.querySelectorAll(s)];
const esc = (v) => String(v ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const pct = (p, d = 0) => (p == null ? "–" : `${(100 * p).toFixed(d)}%`);
const fmtInt = (n) => (n == null ? "–" : Math.round(n).toLocaleString());
const fmtHours = (h) => (h == null ? "–" : h < 10 ? `${(+h).toFixed(1)} h` : `${Math.round(h).toLocaleString()} h`);
const FIG_BASE = window.FIG_BASE ?? "/figures/";
const PALETTE = ["#4e79a7", "#f28e2b", "#e15759", "#76b7b2", "#59a14f", "#edc948", "#b07aa1", "#ff9da7", "#9c755f", "#7f7f7f", "#1b9e77", "#d95f02"];
const clColor = (c) => (c < 0 ? "#9aa29f" : PALETTE[c % PALETTE.length]);

async function api(path, body) {
  if (window.LocalAPI) return window.LocalAPI.handle(path, body);   // static hosting: models run in the browser
  const res = await fetch(path, body ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : {});
  if (!res.ok) {
    let msg = `${res.status} ${res.statusText}`;
    try { const j = await res.json(); msg = typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail); } catch (_) { /* keep status */ }
    throw new Error(msg);
  }
  return res.json();
}
const debounce = (fn, ms) => { let t; return (...a) => { clearTimeout(t); t = setTimeout(() => fn(...a), ms); }; };

const state = { meta: null, mode: "existing", user: null, game: null, hours: null, typical: null, users: [], predicted: false };

/* ------------------------------------------------------------------ tabs */
const loaded = {};
function showTab(name) {
  $$(".tabs button").forEach((b) => b.setAttribute("aria-selected", b.dataset.tab === name));
  $$(".tab-panel").forEach((p) => (p.hidden = p.id !== `tab-${name}`));
  if (!loaded[name]) {
    loaded[name] = true;
    ({ recommend: initRecommend, map: initMap, results: initResults, about: initAbout }[name] || (() => {}))();
  }
  history.replaceState(null, "", `#${name}`);
}
$$(".tabs button").forEach((b) => b.addEventListener("click", () => showTab(b.dataset.tab)));

/* ------------------------------------------------------------------ header */
function renderHeader(m) {
  $("#data-label").textContent = `Trained on ${m.data_label} · test period from ${m.periods.test_from}`;
  $("#demo-banner").hidden = !m.is_demo;
  const p = m.parity;
  const pills = [
    `<span class="pill ${p.passed ? "" : "bad"}" title="Features and scores recomputed by the web app vs. the notebook"><span class="dot"></span>Parity check ${p.passed ? "passed" : "failed"}</span>`,
    `<span class="pill"><span class="dot"></span>${fmtInt(m.counts.core_users)} players · ${fmtInt(m.counts.core_games)} games</span>`,
  ];
  if (m.static) pills.splice(1, 0, `<span class="pill" title="The trained models run in this page with JavaScript; no server is involved"><span class="dot"></span>Runs in your browser</span>`);
  if (m.version_warning) pills.push(`<span class="pill warn" title="${esc(m.version_warning)}"><span class="dot"></span>scikit-learn version differs</span>`);
  $("#status").innerHTML = pills.join("");
}

/* ------------------------------------------------------------------ shared: player chips */
function renderUserChips(container, users, selected, onPick) {
  container.innerHTML = users.map((u) =>
    `<button class="chip" data-id="${u.user_id}" aria-pressed="${u.user_id === selected}" title="${u.reviews} reviews, recommends ${pct(u.recommend_rate)}">#${u.user_id} · ${u.reviews} reviews</button>`).join("");
  $$(".chip", container).forEach((c) => c.addEventListener("click", () => onPick(+c.dataset.id)));
}

function gameMini(g) {
  const tags = (g.tags || "").split(",").map((t) => t.trim()).filter(Boolean).slice(0, 6);
  return `<div class="mini">
    <div class="title">${esc(g.title)}</div>
    <div class="meta">${g.release_year ?? "–"} · ${g.price == null ? "price n/a" : g.price === 0 ? "free" : "$" + g.price.toFixed(2)} ·
      ${fmtInt(g.reviews)} reviews, ${pct(g.recommend_rate)} recommend · typical ${fmtHours(g.typical_hours)}</div>
    <div class="meta"><span class="cl-dot" style="background:${clColor(g.cluster)}"></span>Cluster ${g.cluster}: ${esc(g.cluster_name)}</div>
    <div class="tags">${tags.map((t) => `<span class="tag">${esc(t)}</span>`).join("")}</div>
  </div>`;
}

function userMini(u) {
  const top = (u.top_games || []).slice(0, 5);
  return `<div class="mini">
    <div class="title">Player #${u.user_id}</div>
    <div class="meta">${u.reviews} past reviews · recommends ${pct(u.recommend_rate)} · typical ${fmtHours(u.typical_hours)}</div>
    ${top.length ? `<ul class="mini-list">${top.map((g) => `<li><span>${esc(g.title)}</span><span class="${g.recommended ? "yes" : "no"}">${g.recommended ? "👍" : "👎"} ${fmtHours(g.hours)}</span></li>`).join("")}</ul>` : ""}
  </div>`;
}

/* ------------------------------------------------------------------ predict tab */
const SL_MIN = Math.log10(0.1), SL_MAX = Math.log10(3000);
const sliderToHours = (v) => +(10 ** (SL_MIN + (v / 1000) * (SL_MAX - SL_MIN))).toFixed(1);
const hoursToSlider = (h) => Math.round(1000 * (Math.log10(Math.max(0.1, h)) - SL_MIN) / (SL_MAX - SL_MIN));

function setHours(h, fromSlider = false) {
  state.hours = Math.max(0, +h || 0);
  $("#hours-num").value = state.hours;
  if (!fromSlider) $("#hours-slider").value = hoursToSlider(state.hours);
}

function setMode(mode) {
  state.mode = mode;
  $$(".seg-btn").forEach((b) => b.setAttribute("aria-pressed", b.dataset.mode === mode));
  $("#existing-inputs").hidden = mode !== "existing";
  $("#new-inputs").hidden = mode !== "new";
  $("#mode-hint").textContent = mode === "existing"
    ? "A player from the training data: uses their review history, their taste per game cluster and Pearson collaborative filtering."
    : "A player the model has never seen (cold start): only playtime and a few counts, using the streaming models trained on every review.";
  if (state.predicted) predict();
}

async function pickUser(id, { quiet = false } = {}) {
  $("#user-input").value = id;
  try {
    state.user = await api(`/api/users/${id}`);
    $("#user-card").innerHTML = userMini(state.user);
    renderUserChips($("#user-chips"), state.users, id, (x) => pickUser(x));
    $("#predict-error").hidden = true;
    if (state.predicted && !quiet) predict();
  } catch (e) {
    state.user = null;
    $("#user-card").innerHTML = `<p class="error">${esc(e.message)}</p>`;
  }
}

async function loadUsers() {
  state.users = await api("/api/users/sample?n=8");
  renderUserChips($("#user-chips"), state.users, state.user?.user_id, (x) => pickUser(x));
  return state.users;
}

function pickGame(g, { quiet = false } = {}) {
  state.game = g;
  state.typical = g.typical_hours;
  $("#game-input").value = g.title;
  $("#game-card").innerHTML = gameMini(g);
  $("#typical-note").textContent = `(typical for this game: ${fmtHours(g.typical_hours)})`;
  setHours(g.typical_hours);
  if (state.predicted && !quiet) predict();
}

function setupGameSearch(input, list, onPick) {
  let items = [], active = -1;
  const close = () => { list.hidden = true; input.setAttribute("aria-expanded", "false"); active = -1; };
  const render = () => {
    list.innerHTML = items.map((g, i) => `<li role="option" data-i="${i}" aria-selected="${i === active}">
      <div class="t">${esc(g.title)}</div><div class="m">${g.release_year ?? ""} · ${fmtInt(g.reviews)} reviews · ${esc((g.tags || "").split(",").slice(0, 3).join(","))}</div></li>`).join("")
      || `<li class="m" aria-disabled="true">No game found</li>`;
    list.hidden = false; input.setAttribute("aria-expanded", "true");
    $$("li[data-i]", list).forEach((li) => li.addEventListener("mousedown", (e) => { e.preventDefault(); onPick(items[+li.dataset.i]); close(); }));
  };
  const search = debounce(async () => { items = await api(`/api/games/search?q=${encodeURIComponent(input.value)}&limit=10`); active = -1; render(); }, 140);
  input.addEventListener("input", search);
  input.addEventListener("focus", () => { input.select(); search(); });
  input.addEventListener("blur", () => setTimeout(close, 120));
  input.addEventListener("keydown", (e) => {
    if (list.hidden) return;
    if (e.key === "ArrowDown") { active = Math.min(items.length - 1, active + 1); render(); e.preventDefault(); }
    else if (e.key === "ArrowUp") { active = Math.max(0, active - 1); render(); e.preventDefault(); }
    else if (e.key === "Enter" && items[Math.max(active, 0)]) { onPick(items[Math.max(active, 0)]); close(); e.preventDefault(); }
    else if (e.key === "Escape") close();
  });
}

async function predict() {
  const err = $("#predict-error");
  err.hidden = true;
  if (!state.game) { err.textContent = "Choose a game first."; err.hidden = false; return; }
  let body, path;
  if (state.mode === "existing") {
    if (!state.user) { err.textContent = "Choose a player first."; err.hidden = false; return; }
    path = "/api/predict/existing";
    body = { user_id: state.user.user_id, app_id: state.game.app_id, hours: state.hours };
  } else {
    const n = Math.max(0, +$("#prior-n").value || 0), r = Math.max(0, +$("#prior-rec").value || 0);
    if (r > n) { err.textContent = "'Recommended' cannot be more than 'games reviewed before'."; err.hidden = false; return; }
    path = "/api/predict/new";
    body = { app_id: state.game.app_id, hours: state.hours, prior_reviews: n, prior_recommended: r };
  }
  const out = $("#result");
  out.classList.add("loading");
  $("#predict-btn").disabled = true;
  try {
    const res = await api(path, body);
    state.predicted = true;
    renderResult(res);
  } catch (e) {
    err.textContent = e.message; err.hidden = false;
  } finally {
    out.classList.remove("loading");
    $("#predict-btn").disabled = false;
  }
}

function ring(p) {
  const r = 62, c = 2 * Math.PI * r, col = p >= 0.5 ? "var(--good)" : "var(--bad)";
  return `<div class="ring" role="img" aria-label="${pct(p)} probability of recommending">
    <svg width="148" height="148" viewBox="0 0 148 148"><circle cx="74" cy="74" r="${r}" fill="none" stroke="var(--surface-2)" stroke-width="12"/>
    <circle cx="74" cy="74" r="${r}" fill="none" stroke="${col}" stroke-width="12" stroke-linecap="round" stroke-dasharray="${c * p} ${c}"/></svg>
    <div class="val"><div class="pct">${pct(p)}</div><div class="cap">will recommend</div></div></div>`;
}

function curveSvg(points, hours, typical) {
  const W = 520, H = 190, L = 36, R = 10, T = 10, B = 28;
  const xs = points.map((p) => Math.log10(Math.max(p.hours, 0.1)));
  const x0 = Math.min(...xs), x1 = Math.max(...xs);
  const X = (h) => L + ((Math.log10(Math.max(h, 0.1)) - x0) / (x1 - x0 || 1)) * (W - L - R);
  const Y = (p) => T + (1 - p) * (H - T - B);
  const path = points.map((p, i) => `${i ? "L" : "M"}${X(p.hours).toFixed(1)},${Y(p.probability).toFixed(1)}`).join("");
  const ticks = [0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000].filter((t) => Math.log10(t) >= x0 && Math.log10(t) <= x1);
  const hClamped = Math.min(Math.max(hours, 10 ** x0), 10 ** x1);
  const near = points.reduce((a, b) => (Math.abs(b.hours - hClamped) < Math.abs(a.hours - hClamped) ? b : a));
  return `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Probability of recommending versus hours played">
    ${[0, 0.5, 1].map((p) => `<line x1="${L}" x2="${W - R}" y1="${Y(p)}" y2="${Y(p)}" stroke="var(--line)" ${p === 0.5 ? 'stroke-dasharray="4 4"' : ""}/><text x="${L - 6}" y="${Y(p) + 4}" text-anchor="end">${p * 100}%</text>`).join("")}
    ${ticks.map((t) => `<text x="${X(t)}" y="${H - 8}" text-anchor="middle">${t}h</text>`).join("")}
    ${typical ? `<line x1="${X(typical)}" x2="${X(typical)}" y1="${T}" y2="${H - B}" stroke="var(--muted)" stroke-dasharray="2 3"/><text x="${X(typical) + 4}" y="${H - B - 6}">typical</text>` : ""}
    <path d="${path}" fill="none" stroke="var(--accent)" stroke-width="2.5" stroke-linejoin="round"/>
    <circle cx="${X(hClamped)}" cy="${Y(near.probability)}" r="5.5" fill="var(--accent)" stroke="var(--surface)" stroke-width="2"/>
  </svg>`;
}

const FEATURE_LABELS = {
  log_hours: "hours played", hours_z: "hours vs. typical for game", log_hist_n: "player's # past reviews",
  hist_rec_rate: "player's past recommend rate", hist_log_hours: "player's typical playtime",
  game_prior_rec: "game's past recommend rate", log_game_prior_n: "game's # past reviews", log_price: "price",
  release_year: "release year", user_cluster_share: "share of player's games in this cluster",
  user_cluster_rec: "player's like-rate in this cluster", cf_rec: "similar players' verdicts (CF)",
  cf_hours: "similar players' playtime (CF)", log_cf_support: "# similar players who rated it",
};
const featLabel = (f) => FEATURE_LABELS[f] || f.replace(/^is_cluster_(\d+)$/, "game is in cluster $1");

function renderResult(r) {
  const p = r.probability, yes = p >= 0.5;
  const g = r.game;
  const sub = r.mode === "existing"
    ? `Player #${r.user.user_id} and <strong>${esc(g.title)}</strong> after ${fmtHours(r.hours)} of play. Headline model: ${esc(r.best_model)} (best ROC-AUC on the test period).`
    : `A new player who reviewed ${r.inputs.prior_reviews} games before (${r.inputs.prior_recommended} recommended) and played <strong>${esc(g.title)}</strong> for ${fmtHours(r.hours)}. Headline model: ${esc(r.best_model)}.`;
  const bars = r.models.map((m) => `<div class="bar-row">
      <span class="name ${m.model === r.best_model ? "best" : ""}">${esc(m.model)}${m.model === r.best_model ? " ★" : ""}</span>
      <span class="bar-track"><span class="bar-fill" style="width:${(100 * m.probability).toFixed(1)}%;background:${m.probability >= 0.5 ? "var(--good)" : "var(--bad)"}"></span><span class="mid"></span></span>
      <span class="num" style="text-align:right">${pct(m.probability)}</span></div>`).join("");
  const agree = r.models.filter((m) => m.recommend === yes).length;

  let explain = "";
  if (r.mode === "existing") {
    const nb = r.cf.neighbours;
    const nbHtml = nb.length
      ? `<table class="nb"><thead><tr><th>Similar player</th><th>Similarity</th><th>Verdict</th><th>Hours</th></tr></thead><tbody>
        ${nb.map((n) => `<tr><td>#${n.user_id}</td><td><span class="simbar" style="width:${Math.max(4, 60 * n.similarity)}px"></span>${n.similarity.toFixed(2)}</td>
        <td class="${n.recommended ? "yes" : "no"}">${n.recommended ? "👍 yes" : "👎 no"}</td><td class="num">${fmtHours(n.hours)}</td></tr>`).join("")}</tbody></table>`
      : `<p class="hint">No player with a positive Pearson similarity has reviewed this game, so the CF features fall back to this player's own average.</p>`;
    const a = r.cluster_affinity;
    const maxC = Math.max(...r.contributions.map((c) => Math.abs(c.contribution)), 1e-9);
    explain = `<hr class="section-sep"><div class="explain">
      <div><h3>Similar players (Pearson CF)</h3>${nbHtml}
        <p class="hint">${r.cf.support} similar players rated this game. CF predicts ${r.cf.cf_rec >= 0 ? "a positive" : "a negative"} verdict (${r.cf.cf_rec.toFixed(2)} on a −1…+1 scale).</p>
        <h3>Taste for this kind of game</h3>
        <p class="hint" style="margin-top:0"><span class="cl-dot" style="background:${clColor(a.cluster)}"></span>Cluster ${a.cluster} (${esc(a.name)}):
        ${a.reviews_in_cluster ? `this player reviewed ${a.reviews_in_cluster} games here and recommended ${a.recommended_in_cluster}.` : "this player has not reviewed games from this cluster yet."}</p></div>
      <div><h3>What moved the Perceptron</h3><div class="contrib">
        ${r.contributions.map((c) => `<span title="value ${c.value.toFixed(3)}">${esc(featLabel(c.feature))}</span>
          <span class="track"><span class="${c.contribution >= 0 ? "pos" : "neg"}" style="width:${(50 * Math.abs(c.contribution) / maxC).toFixed(1)}%"></span></span>`).join("")}
      </div><p class="hint">Weight × standardised feature value. Green pushes toward "recommend", red away from it.</p></div></div>`;
  }

  $("#result").innerHTML = `
    <div class="result-top">${ring(p)}
      <div><div class="verdict ${yes ? "yes" : "no"}">${yes ? "Likely to recommend" : "Unlikely to recommend"}</div>
      <div class="verdict-sub">${sub}</div>
      <div class="hint">${agree} of ${r.models.length} models agree.</div>
      ${r.history_review ? `<div class="hint">Note: this player already reviewed this game before the training period (${r.history_review.recommended ? "recommended" : "did not recommend"}, ${fmtHours(r.history_review.hours)}). Pick a game they have not played for a true prediction.</div>` : ""}</div></div>
    <h3>Every model</h3><div class="bars">${bars}</div>
    <h3>What if they played longer or shorter?</h3><div class="curve">${curveSvg(r.curve, r.hours, r.typical_hours)}</div>
    ${explain}`;
}

function initPredict() {
  $$(".seg-btn").forEach((b) => b.addEventListener("click", () => setMode(b.dataset.mode)));
  $("#shuffle-users").addEventListener("click", loadUsers);
  $("#user-input").addEventListener("change", (e) => { const v = parseInt(e.target.value, 10); if (!isNaN(v)) pickUser(v); });
  setupGameSearch($("#game-input"), $("#game-list"), (g) => pickGame(g));
  const live = debounce(() => state.predicted && predict(), 250);
  $("#hours-slider").addEventListener("input", (e) => { setHours(sliderToHours(+e.target.value), true); live(); });
  $("#hours-num").addEventListener("change", (e) => { setHours(e.target.value); live(); });
  $("#hours-reset").addEventListener("click", () => { if (state.typical != null) { setHours(state.typical); live(); } });
  ["#prior-n", "#prior-rec"].forEach((s) => $(s).addEventListener("input", live));
  $("#predict-btn").addEventListener("click", predict);
  setMode("existing");
}

/* ------------------------------------------------------------------ recommend tab */
async function initRecommend() {
  const users = state.users.length ? state.users : await loadUsers();
  const go = async (id) => {
    $("#rec-user-input").value = id;
    renderUserChips($("#rec-user-chips"), users, id, go);
    $("#rec-out").innerHTML = `<div class="card"><div class="empty">Scoring candidate games…</div></div>`;
    try {
      const r = await api(`/api/recommend/${id}?n=10`);
      $("#rec-out").innerHTML = `<div class="card"><h2>Their history</h2>${userMini(r.user)}
        ${r.user.clusters ? `<h3>Clusters they review</h3><ul class="mini-list">${r.user.clusters.slice(0, 6).map((c) => `<li><span><span class="cl-dot" style="background:${clColor(c.cluster)}"></span>${esc(c.name)}</span><span>${c.reviews} · ${pct(c.recommend_rate)} 👍</span></li>`).join("")}</ul>` : ""}</div>
        <div class="card"><h2>Recommended next</h2><p class="hint">${r.candidates ?? 0} candidate games came from similar players; ranked by ${esc(r.model || "")} at typical playtime.</p>
        ${r.items.length ? `<ol class="rec-list">${r.items.map((g, i) => `<li class="rec-item"><span class="rank">${i + 1}</span>
          <div><div style="font-weight:650">${esc(g.title)}</div>
          <div class="hint" style="margin:2px 0"><span class="cl-dot" style="background:${clColor(g.cluster)}"></span>${esc(g.cluster_name)} · ${g.release_year ?? ""} · ${g.similar_players} similar players rated it</div>
          <div class="tags">${(g.tags || "").split(",").slice(0, 5).map((t) => `<span class="tag">${esc(t.trim())}</span>`).join("")}</div></div>
          <div class="p">${pct(g.probability)}<small>chance they recommend</small></div></li>`).join("")}</ol>` : `<p class="empty">${esc(r.note || "No candidates.")}</p>`}</div>`;
    } catch (e) {
      $("#rec-out").innerHTML = `<div class="card"><p class="error">${esc(e.message)}</p></div>`;
    }
  };
  $("#rec-btn").addEventListener("click", () => { const v = parseInt($("#rec-user-input").value, 10); if (!isNaN(v)) go(v); });
  $("#rec-user-input").addEventListener("keydown", (e) => { if (e.key === "Enter") $("#rec-btn").click(); });
  go(state.user?.user_id ?? users[0].user_id);
}

/* ------------------------------------------------------------------ map tab */
async function initMap() {
  const data = await api("/api/clusters");
  const cv = $("#map"), ctx = cv.getContext("2d"), tip = $("#map-tip");
  const dpr = window.devicePixelRatio || 1;
  cv.width = 900 * dpr; cv.height = 560 * dpr; ctx.scale(dpr, dpr);
  const pts = data.points, hidden = new Set();
  const xs = pts.map((p) => p.x), ys = pts.map((p) => p.y);
  const [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
  const pad = 24, X = (x) => pad + ((x - x0) / (x1 - x0 || 1)) * (900 - 2 * pad), Y = (y) => 560 - pad - ((y - y0) / (y1 - y0 || 1)) * (560 - 2 * pad);
  let selected = null;
  const draw = () => {
    ctx.clearRect(0, 0, 900, 560);
    for (const p of pts) {
      if (hidden.has(p.cluster)) continue;
      ctx.globalAlpha = 0.75; ctx.fillStyle = clColor(p.cluster);
      ctx.beginPath(); ctx.arc(X(p.x), Y(p.y), 3.2, 0, 7); ctx.fill();
    }
    if (selected) { ctx.globalAlpha = 1; ctx.strokeStyle = "#111"; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(X(selected.x), Y(selected.y), 7, 0, 7); ctx.stroke(); }
    ctx.globalAlpha = 1;
  };
  const nearest = (ev) => {
    const r = cv.getBoundingClientRect(), mx = (ev.clientX - r.left) * 900 / r.width, my = (ev.clientY - r.top) * 560 / r.height;
    let best = null, bd = 100;
    for (const p of pts) { if (hidden.has(p.cluster)) continue; const d = (X(p.x) - mx) ** 2 + (Y(p.y) - my) ** 2; if (d < bd) { bd = d; best = p; } }
    return best;
  };
  cv.addEventListener("mousemove", (ev) => {
    const p = nearest(ev);
    if (!p) { tip.hidden = true; return; }
    const r = cv.getBoundingClientRect();
    tip.hidden = false; tip.textContent = `${p.title} · cluster ${p.cluster}`;
    tip.style.left = `${ev.clientX - r.left}px`; tip.style.top = `${ev.clientY - r.top}px`;
  });
  cv.addEventListener("mouseleave", () => (tip.hidden = true));
  cv.addEventListener("click", async (ev) => {
    const p = nearest(ev); if (!p) return;
    selected = p; draw();
    const g = await api(`/api/games/${p.app_id}`);
    $("#map-detail").innerHTML = `<h2>${esc(g.title)}</h2>${gameMini(g)}
      <h3>Most similar games</h3><ul class="mini-list">${g.similar.map((s) => `<li><span><span class="cl-dot" style="background:${clColor(s.cluster)}"></span>${esc(s.title)}</span><span class="muted num">${s.distance.toFixed(2)}</span></li>`).join("")}</ul>
      <button class="btn small" id="map-predict" style="margin-top:12px">Predict for this game →</button>`;
    $("#map-predict").addEventListener("click", () => { pickGame(g, { quiet: true }); showTab("predict"); predict(); });
  });
  const profiles = data.profiles;
  $("#map-legend").innerHTML = profiles.map((c) => `<button aria-pressed="true" data-c="${c.cluster}"><span class="cl-dot" style="background:${clColor(+c.cluster)}"></span>${c.cluster}: ${esc(c.name)}</button>`).join("");
  $$("#map-legend button").forEach((b) => b.addEventListener("click", () => {
    const c = +b.dataset.c; hidden.has(c) ? hidden.delete(c) : hidden.add(c);
    b.setAttribute("aria-pressed", !hidden.has(c)); draw();
  }));
  draw();
  const cols = Object.keys(profiles[0] || {}).filter((k) => k !== "name");
  $("#cluster-table").innerHTML = tableHtml({ columns: ["name", ...cols], rows: profiles.map((p) => ["name", ...cols].map((c) => p[c])) });
}

/* ------------------------------------------------------------------ results tab */
const TABLES = [
  ["ablation", "Ablation: 3 classifiers × 4 feature sets", "Same test rows for every model. Highlighted row = best ROC-AUC.", "ROC_AUC"],
  ["ablation_auc_gain", "Does clustering + CF help? (ROC-AUC)", "Gain of the full feature set over the base features."],
  ["streaming", "Streaming models trained on every review", "Online learners, global time split, evaluated on the test period.", "ROC_AUC"],
  ["cf_baselines", "Collaborative filtering vs. simple baselines", "Test period."],
  ["clustering", "Clustering methods compared", "Same sample of games for every method.", "silhouette"],
  ["benchmark", "pandas vs. Polars", "Seconds, faster of two runs."],
  ["funnel", "From all reviews to the dense core", ""],
  ["split", "Global time split", ""],
];
const prettyCol = (c) => c.replace(/_/g, " ").replace(/\bROC AUC\b/, "ROC-AUC");
function cellFmt(v, col = "") {
  if (v == null) return "–";
  if (typeof v === "number" && /year/i.test(col)) return String(Math.round(v));
  if (typeof v === "number") return Number.isInteger(v) ? v.toLocaleString() : Math.abs(v) >= 1000 ? Math.round(v).toLocaleString() : v.toFixed(3);
  return esc(v);
}
function tableHtml(t, hiCol) {
  let hi = -1;
  if (hiCol) {
    const j = t.columns.indexOf(hiCol);
    if (j >= 0) { let best = -Infinity; t.rows.forEach((r, i) => { if (typeof r[j] === "number" && r[j] > best) { best = r[j]; hi = i; } }); }
  }
  const txt = t.columns.map((_, j) => t.rows.every((r) => r[j] == null || typeof r[j] !== "number"));
  return `<div class="table-wrap"><table class="data"><thead><tr>${t.columns.map((c, j) => `<th class="${txt[j] ? "txt" : ""}">${esc(prettyCol(c))}</th>`).join("")}</tr></thead>
    <tbody>${t.rows.map((r, i) => `<tr class="${i === hi ? "hl" : ""}">${r.map((v, j) => `<td class="${txt[j] ? "txt" : ""}">${cellFmt(v, t.columns[j])}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`;
}
const FIG_CAPTIONS = {
  A1_ingestion_memory: "Chunked ingestion keeps memory flat", A2_pandas_vs_polars: "pandas vs. Polars", B1_eda_overview: "Exploratory overview",
  B2_eda_games: "Games: price, ratings, tags", B3_funnel_split: "Filtering funnel and time split", C0_pca_variance: "PCA of game features",
  C1_choose_k: "Choosing k", C2_cluster_scatter: "Clusters, all methods", C3_cure_parameters: "CURE parameters", C4_cluster_scalability: "Clustering run time vs. size",
  C5_cluster_profiles: "Cluster profiles", D1_toy_similarity: "Pearson on the toy data", D2_similarity_distribution: "Similarity distribution",
  D3_cf_k_sweep: "CF: effect of k", E0_feature_correlation: "Feature correlations", E1_ablation: "Ablation", E2_roc_confusion: "ROC and confusion matrices",
  E3_perceptron_weights: "Perceptron weights", E4_hyperparameters: "Hyper-parameters", E5_training_cost: "Training cost vs. size", E6_streaming: "Streaming learning curves",
};

async function initResults() {
  const res = await api("/api/results");
  const m = state.meta;
  const getRow = (t, key, col) => { const j = t.columns.indexOf(col); const r = t.rows.find((x) => x[0] === key); return r ? r[j] : null; };
  const bestCore = getRow(m.core_metrics, m.best_core_model, "ROC_AUC");
  const bestNew = getRow(m.new_metrics, m.best_new_model, "ROC_AUC");
  const gainT = m.auc_gain, gj = gainT.columns.indexOf("gain_all_vs_base");
  const bestGain = Math.max(...gainT.rows.map((r) => r[gj]));
  $("#kpis").innerHTML = [
    [fmtInt(m.counts.reviews), "reviews processed"], [fmtInt(m.counts.users), "players"], [fmtInt(m.counts.games), "games"],
    [bestCore?.toFixed(3), `ROC-AUC, existing players (${m.best_core_model})`], [bestNew?.toFixed(3), `ROC-AUC, new players (${m.best_new_model})`],
    [`${bestGain >= 0 ? "+" : ""}${bestGain.toFixed(3)}`, "best AUC gain from clusters + CF"],
  ].map(([v, k]) => `<div class="kpi"><div class="v">${v ?? "–"}</div><div class="k">${esc(k)}</div></div>`).join("");
  const shown = new Set();
  let html = TABLES.filter(([k]) => res[k]).map(([k, t, d, hi]) => { shown.add(k); return `<div class="card"><h2>${esc(t)}</h2><p class="hint">${esc(d)}</p>${tableHtml(res[k], hi)}</div>`; }).join("");
  const rest = Object.keys(res).filter((k) => !shown.has(k));
  if (rest.length) html += `<div class="card"><details class="more"><summary>More tables (${rest.length})</summary>${rest.map((k) => `<h3>${esc(prettyCol(k))}</h3>${tableHtml(res[k])}`).join("")}</details></div>`;
  $("#result-tables").innerHTML = html;
  $("#gallery").innerHTML = (m.figures || []).map((f) => { const n = f.replace(/\.png$/, ""); return `<figure data-src="${FIG_BASE}${encodeURIComponent(f)}"><img loading="lazy" src="${FIG_BASE}${encodeURIComponent(f)}" alt="${esc(FIG_CAPTIONS[n] || n)}"><figcaption>${esc(FIG_CAPTIONS[n] || n)}</figcaption></figure>`; }).join("") || `<p class="hint">No figures exported.</p>`;
  $$("#gallery figure").forEach((f) => f.addEventListener("click", () => { const d = $("#lightbox"); $("img", d).src = f.dataset.src; d.showModal(); }));
}

/* ------------------------------------------------------------------ about tab */
function initAbout() {
  const m = state.meta, p = m.parity;
  const ep = p.existing_players, np_ = p.new_players;
  $("#about").innerHTML = `
    <h2>What this app does</h2>
    <p>It serves the models trained in <code>Steam_BigData_Project.ipynb</code>. For every request it rebuilds the model inputs from scratch, the same way the notebook does, and runs the trained classifiers. Nothing is precomputed per player or game pair.</p>
    <h2>The pipeline behind it</h2>
    <ol class="steps">
      <li><strong>Big data handling.</strong> ${fmtInt(m.counts.reviews)} reviews read in chunks into Parquet, then queried lazily with Polars.</li>
      <li><strong>Global time split.</strong> Reviews before ${esc(m.periods.train_from)} are history, ${esc(m.periods.train_from)} to ${esc(m.periods.test_from)} trains the classifiers, and everything after ${esc(m.periods.test_from)} is the test period.</li>
      <li><strong>Clustering (Ch7).</strong> Games are grouped by price, release year, platforms and tags into ${m.n_clusters} clusters (${esc(m.bridge_method)}). A player's like-rate per cluster becomes a feature.</li>
      <li><strong>Collaborative filtering (Ch9).</strong> Pearson correlation on co-rated games with significance weighting, then Resnick's formula over the ${m.cf.k} most similar players who rated the game.</li>
      <li><strong>Classifiers (Ch12).</strong> KNN, Perceptron and RBF-kernel SVM for existing players. Perceptron, linear SVM and a random-feature RBF SVM streamed over every review for new players.</li>
    </ol>
    <h2>Leakage rules</h2>
    <p>Model inputs only use information that existed before the review being predicted. The store page's positive ratio, review count and the users' product counts were scraped after the test period, so they are never inputs. They are replaced by statistics from earlier reviews only.</p>
    <h2>Probabilities</h2>
    <p>Perceptron and SVM output a score, not a probability. A one-feature logistic regression (Platt scaling), fitted on training rows the model did not see where possible, turns each score into the percentage shown. KNN's own neighbour vote is used directly.</p>
    <h2>Parity check: does the app match the notebook?</h2>
    <p>On startup the app recomputes the features and scores of ${ep.rows} existing-player and ${np_.rows} new-player test rows that the notebook exported, and compares them with the notebook's values.</p>
    <ul>
      <li>Existing players: ${(100 * ep.rows_exact).toFixed(1)}% of rows identical (largest feature difference ${ep.max_feature_diff.toExponential(1)}).</li>
      <li>New players: largest feature difference ${np_.max_feature_diff.toExponential(1)}.</li>
      <li>Result: <strong class="${p.passed ? "yes" : "no"}">${p.passed ? "passed" : "failed"}</strong>.</li>
    </ul>
    <h2>Build info</h2>
    <p>Artifacts: <code>${esc(m.artifacts)}</code>, exported ${esc(m.created)} · trained with scikit-learn ${esc(m.versions["scikit-learn"])}, running ${esc(m.sklearn_installed)} · data: ${esc(m.data_label)}.</p>
    ${m.static
      ? `<p>This copy runs entirely in your browser: the notebook's trained parameters are downloaded once and the same formulas run in JavaScript. The parity check above compares this page's results with the notebook's (on ${ep.rows} existing-player rows).</p>`
      : `<p>The JSON API is documented at <a href="/docs">/docs</a>.</p>`}`;
}

/* ------------------------------------------------------------------ boot */
(async function boot() {
  try {
    state.meta = await api("/api/meta");
  } catch (e) {
    $("#data-label").textContent = `Could not load the model: ${e.message}`;
    return;
  }
  renderHeader(state.meta);
  initPredict();
  const users = await loadUsers();
  await pickUser(users[0].user_id, { quiet: true });
  // start with the player's top recommendation (a game they have not reviewed), else the most reviewed game
  let first = null;
  try { first = (await api(`/api/recommend/${users[0].user_id}?n=1`)).items[0]; } catch (_) { /* fall back */ }
  if (!first) first = (await api("/api/games/search?q=&limit=1"))[0];
  if (first) pickGame(first, { quiet: true });
  await predict();
  const start = location.hash.slice(1);
  showTab(["predict", "recommend", "map", "results", "about"].includes(start) ? start : "predict");
})();
