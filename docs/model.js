/* In-browser version of webapp/model_service.py.
 *
 * Loads the parameters exported by tools/build_static_site.py and reproduces, step by step,
 * the notebook's feature building, Pearson collaborative filtering (significance weighting +
 * Resnick's formula), KNN, Perceptron, RBF-kernel SVM, the streaming models with random Fourier
 * features, and Platt calibration. Values are rounded to float32 where the Python code does.
 * Works in the browser and in Node (for tests).
 */
"use strict";
(function (root) {
  const TYPED = { float64: Float64Array, float32: Float32Array, int32: Int32Array, int8: Int8Array, uint8: Uint8Array };
  const f32 = Math.fround;
  const sigmoid = (x) => 1 / (1 + Math.exp(-x));

  function mulberry32(seed) {
    let a = seed >>> 0;
    return () => {
      a = (a + 0x6d2b79f5) >>> 0;
      let t = a;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  class SteamModel {
    static async load(base, fetchFn) {
      const get = (p) => fetchFn(base + p);
      const [manifest, mm, texts, meta, results, parity, buf] = await Promise.all([
        get("manifest.json").then((r) => r.json()), get("model_meta.json").then((r) => r.json()),
        get("games_text.json").then((r) => r.json()), get("meta.json").then((r) => r.json()),
        get("results.json").then((r) => r.json()), get("parity.json").then((r) => r.json()),
        get("model.bin").then((r) => r.arrayBuffer()),
      ]);
      const m = new SteamModel();
      m.init(manifest, mm, texts, meta, results, parity, buf);
      return m;
    }

    init(manifest, mm, texts, meta, results, parity, buf) {
      const A = {};
      for (const [name, d] of Object.entries(manifest)) {
        const len = d.shape.reduce((a, b) => a * b, 1);
        A[name] = new TYPED[d.dtype](buf, d.offset, len);
      }
      this.A = A; this.mm = mm; this.meta = meta; this.results = results; this.parityData = parity;
      this.titles = texts.titles; this.tags = texts.tags;
      this.isDemo = /SYNTHETIC/i.test(meta.data_label);
      this.nClusters = meta.n_clusters;
      this.P0 = meta.global_rate_history; this.pStream = meta.global_rate_stream;
      this.mGame = meta.game_prior_strength; this.mUser = meta.user_prior_strength;
      this.cfK = meta.cf.k; this.minOverlap = meta.cf.min_overlap; this.shrink = meta.cf.shrink;
      this.medians = meta.medians;
      this.coreCols = mm.core_features; this.newCols = mm.new_features;
      this.nPc = manifest.g_pcs.shape[1];

      this.gIndex = new Map(); A.g_app.forEach((id, j) => this.gIndex.set(id, j));
      this.uIndex = new Map(); A.cu_ids.forEach((id, j) => this.uIndex.set(id, j));
      this.iIndex = new Map(); A.cf_games.forEach((id, j) => this.iIndex.set(id, j));
      this.U = A.cu_ids.length; this.I = A.cf_games.length;

      // ---- rating matrices (same as notebook §6.2) ----
      const H = A.h_u.length, U = this.U, I = this.I;
      const byUserStart = new Int32Array(U + 1);
      for (let r = 0; r < H; r++) byUserStart[A.h_u[r] + 1]++;
      for (let u = 0; u < U; u++) byUserStart[u + 1] += byUserStart[u];
      const byUser = new Int32Array(H), fillU = byUserStart.slice(0, U);
      for (let r = 0; r < H; r++) byUser[fillU[A.h_u[r]]++] = r;
      const byItemStart = new Int32Array(I + 1);
      for (let r = 0; r < H; r++) byItemStart[A.h_i[r] + 1]++;
      for (let i = 0; i < I; i++) byItemStart[i + 1] += byItemStart[i];
      const byItem = new Int32Array(H), fillI = byItemStart.slice(0, I);
      for (let u = 0; u < U; u++) for (let k = byUserStart[u]; k < byUserStart[u + 1]; k++) {
        const r = byUser[k]; byItem[fillI[A.h_i[r]]++] = r;          // raters of each game, by user index
      }
      Object.assign(this, { H, byUserStart, byUser, byItemStart, byItem });
      this.mats = {};
      for (const type of ["rec", "hours"]) {
        const vals = new Float64Array(H);
        for (let r = 0; r < H; r++) vals[r] = type === "rec" ? 2 * A.h_rec[r] - 1 : A.h_hz[r];
        const mean = new Float64Array(U);
        for (let u = 0; u < U; u++) {
          let s = 0; const a = byUserStart[u], b = byUserStart[u + 1];
          for (let k = a; k < b; k++) s += vals[byUser[k]];
          mean[u] = s / Math.max(b - a, 1);
        }
        const dev = new Float64Array(H);
        for (let r = 0; r < H; r++) dev[r] = vals[r] - mean[A.h_u[r]];
        this.mats[type] = { vals, mean, dev };
      }
      this.ucMap = new Map();
      for (let j = 0; j < A.uc_u.length; j++) this.ucMap.set(A.uc_u[j] * 4096 + A.uc_c[j], [A.uc_n[j], A.uc_r[j]]);
      this.simCache = new Map();
      this.acc = Array.from({ length: 6 }, () => new Float64Array(U));
      this.clusterNames = this._clusterNames();
    }

    // ------------------------------------------------------------------ Pearson CF
    simRow(type, u) {
      const key = type + u;
      if (this.simCache.has(key)) return this.simCache.get(key);
      const { vals } = this.mats[type], A = this.A;
      const [n, Sx, Sy, Sxx, Syy, Sxy] = this.acc;
      const touched = [];
      for (let k = this.byUserStart[u]; k < this.byUserStart[u + 1]; k++) {
        const r = this.byUser[k], x = vals[r], i = A.h_i[r];
        for (let q = this.byItemStart[i]; q < this.byItemStart[i + 1]; q++) {
          const row = this.byItem[q], v = A.h_u[row], y = vals[row];
          if (n[v] === 0) touched.push(v);
          n[v] += 1; Sx[v] += x; Sy[v] += y; Sxx[v] += x * x; Syy[v] += y * y; Sxy[v] += x * y;
        }
      }
      const sim = new Float64Array(this.U);
      for (const v of touched) {
        const nv = n[v];
        if (v !== u && nv >= this.minOverlap) {
          const num = nv * Sxy[v] - Sx[v] * Sy[v];
          const den = Math.sqrt(Math.max(nv * Sxx[v] - Sx[v] * Sx[v], 0) * Math.max(nv * Syy[v] - Sy[v] * Sy[v], 0));
          if (den > 1e-9) sim[v] = (num / den) * Math.min(nv, this.shrink) / this.shrink;
        }
        n[v] = Sx[v] = Sy[v] = Sxx[v] = Syy[v] = Sxy[v] = 0;
      }
      if (this.simCache.size > 256) this.simCache.delete(this.simCache.keys().next().value);
      this.simCache.set(key, sim);
      return sim;
    }

    itemKnn(sim, i, type, k) {
      const { dev } = this.mats[type], A = this.A, cand = [];
      for (let q = this.byItemStart[i]; q < this.byItemStart[i + 1]; q++) {
        const row = this.byItem[q], v = A.h_u[row], s = sim[v];
        if (s > 0) cand.push([s, dev[row], v, row]);
      }
      if (!cand.length) return { off: 0, sup: 0, top: [] };
      cand.sort((a, b) => b[0] - a[0]);
      const kk = Math.min(k, cand.length);
      let num = 0, den = 0;
      for (let j = 0; j < kk; j++) { num += cand[j][0] * cand[j][1]; den += cand[j][0]; }
      return { off: num / den, sup: kk, top: cand.slice(0, kk) };
    }

    cfPredict(u, appId) {
      const i = this.iIndex.has(appId) ? this.iIndex.get(appId) : -1;
      const out = {};
      for (const type of ["rec", "hours"]) {
        let pred = this.mats[type].mean[u], sup = 0;
        if (i >= 0) { const r = this.itemKnn(this.simRow(type, u), i, type, this.cfK); pred += r.off; sup = r.sup; }
        out[type] = [pred, sup];
      }
      return { cfRec: out.rec[0], cfHours: out.hours[0], support: out.hours[1] };
    }

    // ------------------------------------------------------------------ features
    g(appId) { return this.gIndex.has(appId) ? this.gIndex.get(appId) : -1; }
    gval(arr, gi) { return gi < 0 ? NaN : arr[gi]; }
    typicalHours(appId) {
      const v = this.gval(this.A.g_lh_mean, this.g(appId));
      return Number.isNaN(v) ? 10 : Math.expm1(v);
    }

    coreFeatures(userId, appId, hours) {
      const A = this.A, gi = this.g(appId), u = this.uIndex.get(userId);
      const f = {};
      f.log_hours = Math.log1p(hours);
      const mu = this.gval(A.g_lh_mean, gi), sd = this.gval(A.g_lh_std, gi);
      let z = (Math.log1p(hours) - mu) / sd;
      if (Number.isNaN(z)) z = 0;
      f.hours_z = Math.min(3, Math.max(-3, z));
      const histN = A.up_n[u], histRec = A.up_rec[u];
      f.log_hist_n = Math.log1p(histN); f.hist_rec_rate = histRec; f.hist_log_hours = A.up_lh[u];
      let pn = this.gval(A.g_prior_n, gi), ps = this.gval(A.g_prior_rec, gi);
      if (Number.isNaN(pn)) pn = 0; if (Number.isNaN(ps)) ps = 0;
      f.game_prior_rec = (ps + this.mGame * this.P0) / (pn + this.mGame);
      f.log_game_prior_n = Math.log1p(pn);
      const lp = this.gval(A.g_log_price, gi), ry = this.gval(A.g_year, gi);
      f.log_price = Number.isNaN(lp) ? this.medians.log_price : lp;
      f.release_year = Number.isNaN(ry) ? this.medians.release_year : ry;
      const cl = gi < 0 ? -1 : A.g_cluster[gi];
      for (let c = 0; c < this.nClusters; c++) f[`is_cluster_${c}`] = cl === c ? 1 : 0;
      const [nUc, rUc] = (cl >= 0 && this.ucMap.get(u * 4096 + cl)) || [0, 0];
      f.user_cluster_share = nUc / histN;
      f.user_cluster_rec = (rUc + 2 * histRec) / (nUc + 2);
      const cf = this.cfPredict(u, appId);
      f.cf_rec = cf.cfRec; f.cf_hours = cf.cfHours; f.log_cf_support = Math.log1p(cf.support);
      return { x: this.coreCols.map((c) => f32(f[c])), support: cf.support };
    }

    newFeatures(appId, hours, uN, uRec, gN, gRec) {
      const A = this.A, gi = this.g(appId), f = {};
      f.log_hours = Math.log1p(hours);
      f.log_user_prior_n = Math.log1p(uN);
      f.user_prior_rec = (uRec + this.mUser * this.pStream) / (uN + this.mUser);
      f.log_game_prior_n = Math.log1p(gN);
      f.game_prior_rec = (gRec + this.mGame * this.pStream) / (gN + this.mGame);
      const lp = this.gval(A.g_log_price, gi), ry = this.gval(A.g_year, gi);
      f.log_price = Number.isNaN(lp) ? this.medians.log_price : lp;
      f.release_year = Number.isNaN(ry) ? this.medians.release_year : ry;
      const cl = gi < 0 ? -1 : A.g_cluster[gi];
      for (let c = 0; c < this.nClusters; c++) f[`is_cluster_${c}`] = cl === c ? 1 : 0;
      return this.newCols.map((c) => f32(f[c]));
    }

    // ------------------------------------------------------------------ models
    scale(x, mean, sc) { return x.map((v, j) => f32(f32(v - mean[j]) / sc[j])); }

    coreScores(x) {
      const A = this.A, mm = this.mm, d = x.length, xs = this.scale(x, A.core_mean, A.core_scale), out = {};
      for (const name of Object.keys(mm.calibration.core)) {
        let score;
        if (name.startsWith("KNN")) {
          const n = A.knn_y.length, k = mm.knn_k, bestD = new Float64Array(k).fill(Infinity), bestY = new Int8Array(k);
          for (let r = 0; r < n; r++) {
            let s = 0; const o = r * d;
            for (let j = 0; j < d; j++) { const t = xs[j] - A.knn_X[o + j]; s += t * t; }
            if (s < bestD[k - 1]) {
              let p = k - 1;
              while (p > 0 && bestD[p - 1] > s) { bestD[p] = bestD[p - 1]; bestY[p] = bestY[p - 1]; p--; }
              bestD[p] = s; bestY[p] = A.knn_y[r];
            }
          }
          let w1 = 0, wt = 0;
          const exact = bestD[0] === 0;
          for (let j = 0; j < k; j++) {
            const w = exact ? (bestD[j] === 0 ? 1 : 0) : 1 / Math.sqrt(bestD[j]);
            wt += w; if (bestY[j] === 1) w1 += w;
          }
          score = w1 / wt;
        } else if (name.startsWith("Perceptron")) {
          score = mm.perc_b; for (let j = 0; j < d; j++) score += A.perc_w[j] * xs[j];
        } else {
          const nsv = A.svc_dual.length, g = mm.svc_gamma; score = mm.svc_b;
          for (let r = 0; r < nsv; r++) {
            let s = 0; const o = r * d;
            for (let j = 0; j < d; j++) { const t = xs[j] - A.svc_sv[o + j]; s += t * t; }
            score += A.svc_dual[r] * Math.exp(-g * s);
          }
        }
        const cal = mm.calibration.core[name];
        out[name] = [score, cal ? sigmoid(cal[0] * score + cal[1]) : score];
      }
      return { out, xs };
    }

    newScores(x) {
      const A = this.A, mm = this.mm, d = x.length, xs = this.scale(x, A.new_mean, A.new_scale);
      const nc = mm.rbf_components, zf = Math.sqrt(2 / nc), z = new Float64Array(nc);
      for (let c = 0; c < nc; c++) {
        let s = A.rbf_off[c];
        for (let j = 0; j < d; j++) s += xs[j] * A.rbf_W[j * nc + c];
        z[c] = f32(Math.cos(s) * zf);
      }
      const lin = (w, v, b) => { let s = b; for (let j = 0; j < v.length; j++) s += w[j] * v[j]; return s; };
      const raw = {
        "Perceptron": lin(A.new_perc_w, xs, mm.new_b["Perceptron"]),
        "Linear SVM (SGD hinge)": lin(A.new_lsvm_w, xs, mm.new_b["Linear SVM (SGD hinge)"]),
        "RBF SVM (random features)": lin(A.new_rsvm_w, z, mm.new_b["RBF SVM (random features)"]),
      };
      const out = {};
      for (const name of Object.keys(mm.calibration.new)) {
        const cal = mm.calibration.new[name];
        out[name] = [raw[name], sigmoid(cal[0] * raw[name] + cal[1])];
      }
      return out;
    }

    // ------------------------------------------------------------------ parity check
    parityCheck(maxCore = Infinity) {
      const P = this.parityData, rep = {};
      const rowsCore = P.core.inputs.slice(0, maxCore);
      let exact = 0, maxF = 0; const sd = {};
      rowsCore.forEach(([uid, app, h], r) => {
        const { x } = this.coreFeatures(uid, app, h);
        let m = 0; x.forEach((v, j) => { m = Math.max(m, Math.abs(v - P.core.x[r][j])); });
        maxF = Math.max(maxF, m); if (m < 1e-4) exact++;
        const { out } = this.coreScores(x);
        for (const n in out) sd[n] = Math.max(sd[n] || 0, Math.abs(out[n][0] - P.core.scores[n][r]));
      });
      rep.existing_players = { rows: rowsCore.length, max_feature_diff: maxF, rows_exact: exact / rowsCore.length, max_score_diff: sd };
      let maxN = 0; const sdn = {};
      P.new.inputs.forEach(([app, h, un, ur, gn, gr], r) => {
        const x = this.newFeatures(app, h, un, ur, gn, gr);
        x.forEach((v, j) => { maxN = Math.max(maxN, Math.abs(v - P.new.x[r][j])); });
        const out = this.newScores(x);
        for (const n in out) sdn[n] = Math.max(sdn[n] || 0, Math.abs(out[n][0] - P.new.scores[n][r]));
      });
      rep.new_players = { rows: P.new.inputs.length, max_feature_diff: maxN, max_score_diff: sdn };
      rep.passed = rep.existing_players.rows_exact >= 0.95 && maxN < 1e-4 && Math.max(...Object.values(sdn)) < 1e-3;
      return rep;
    }

    // ------------------------------------------------------------------ cards & lookups
    _clusterNames() {
      const prof = this.meta.cluster_profiles, tags = {};
      prof.rows.forEach((row, pos) => {
        const r = Object.fromEntries(prof.columns.map((c, j) => [c, row[j]]));
        const c = r.cluster ?? pos;
        tags[c] = String(r.signature_tags || "").split(",").map((t) => t.trim()).filter(Boolean);
      });
      const names = {};
      for (const c in tags) names[c] = tags[c].length ? tags[c].slice(0, 2).join(" / ") : `Cluster ${c}`;
      for (const c in names) {
        const clash = Object.keys(names).filter((d) => d !== c && names[d] === names[c]);
        if (clash.length && tags[c].length > 1) {
          const others = new Set(clash.flatMap((d) => tags[d]));
          const unique = tags[c].slice(1).find((t) => !others.has(t));
          if (unique) names[c] = `${tags[c][0]} / ${unique}`;
        }
      }
      return names;
    }
    clusterName(c) { return c < 0 ? "unclustered" : this.clusterNames[c] || `Cluster ${c}`; }

    gameCard(appId) {
      const gi = this.g(appId);
      if (gi < 0) return null;
      const A = this.A, n = A.g_latest_n[gi], s = A.g_latest_rec[gi], p = A.g_price[gi], y = A.g_year[gi];
      return {
        app_id: appId, title: this.titles[gi] || `App ${appId}`,
        price: Number.isNaN(p) ? null : p, release_year: Number.isNaN(y) ? null : Math.trunc(y),
        tags: this.tags[gi] || "", cluster: A.g_cluster[gi], cluster_name: this.clusterName(A.g_cluster[gi]),
        reviews: Math.trunc(n), recommend_rate: n ? s / n : null,
        typical_hours: Math.round(this.typicalHours(appId) * 10) / 10, in_cf: A.g_in_cf[gi] === 1,
      };
    }

    searchGames(q, limit = 12) {
      q = (q || "").trim().toLowerCase();
      const A = this.A, idx = [];
      for (let j = 0; j < this.titles.length; j++) {
        if (!this.titles[j]) continue;
        if (!q) { idx.push(j); continue; }
        const t = this._lower ? this._lower[j] : this.titles[j].toLowerCase();
        if (t.includes(q)) idx.push(j);
      }
      if (!this._lower) this._lower = this.titles.map((t) => (t || "").toLowerCase());
      const starts = (j) => (q && this._lower[j].startsWith(q) ? 1 : 0);
      idx.sort((a, b) => starts(b) - starts(a) || A.g_latest_n[b] - A.g_latest_n[a]);
      return idx.slice(0, limit).map((j) => this.gameCard(A.g_app[j]));
    }

    similarGames(appId, n = 8) {
      const A = this.A, gi = this.g(appId), d = this.nPc;
      if (gi < 0 || Number.isNaN(A.g_pcs[gi * d])) return [];
      const dist = [];
      for (let j = 0; j < A.g_app.length; j++) {
        if (j === gi || !this.titles[j] || Number.isNaN(A.g_pcs[j * d])) continue;
        let s = 0; for (let c = 0; c < d; c++) { const t = A.g_pcs[j * d + c] - A.g_pcs[gi * d + c]; s += t * t; }
        dist.push([Math.sqrt(s), j]);
      }
      dist.sort((a, b) => a[0] - b[0]);
      return dist.slice(0, n).map(([s, j]) => ({ ...this.gameCard(A.g_app[j]), distance: s }));
    }

    sampleUsers(n = 12, seed = null) {
      const rand = seed == null ? Math.random : mulberry32(seed);
      let pool = [];
      for (let u = 0; u < this.U; u++) if (this.A.up_n[u] >= 8) pool.push(u);
      if (!pool.length) pool = Array.from({ length: this.U }, (_, u) => u);
      for (let j = pool.length - 1; j > 0; j--) { const k = Math.floor(rand() * (j + 1)); [pool[j], pool[k]] = [pool[k], pool[j]]; }
      return pool.slice(0, n).map((u) => this.userSummary(this.A.cu_ids[u], 0));
    }

    userRows(u) { return Array.from(this.byUser.subarray(this.byUserStart[u], this.byUserStart[u + 1])); }

    userSummary(userId, top = 8) {
      if (!this.uIndex.has(userId)) return null;
      const A = this.A, u = this.uIndex.get(userId);
      const out = { user_id: userId, reviews: Math.trunc(A.up_n[u]), recommend_rate: A.up_rec[u], typical_hours: Math.expm1(A.up_lh[u]) };
      if (top) {
        const rows = this.userRows(u).sort((a, b) => A.h_hours[b] - A.h_hours[a]);
        out.top_games = rows.slice(0, top).map((r) => ({ ...this.gameCard(A.cf_games[A.h_i[r]]), hours: A.h_hours[r], recommended: A.h_rec[r] === 1 }));
        const mix = new Map();
        for (const r of rows) {
          const gi = this.g(A.cf_games[A.h_i[r]]), c = gi < 0 ? -1 : A.g_cluster[gi];
          const e = mix.get(c) || [0, 0]; e[0]++; e[1] += A.h_rec[r]; mix.set(c, e);
        }
        out.clusters = [...mix.entries()].sort((a, b) => b[1][0] - a[1][0])
          .map(([c, [n, s]]) => ({ cluster: c, name: this.clusterName(c), reviews: n, recommend_rate: s / n }));
      }
      return out;
    }

    verdicts(out) {
      return Object.entries(out).map(([model, [score, p]]) => ({ model, probability: p, recommend: p >= 0.5, raw_score: score }));
    }

    predictExisting(userId, appId, hours = null) {
      if (!this.uIndex.has(userId)) throw new Error(`user ${userId} is not in the trained player set`);
      if (this.g(appId) < 0) throw new Error(`game ${appId} is unknown`);
      const A = this.A;
      hours = hours == null ? this.typicalHours(appId) : +hours;
      const { x, support } = this.coreFeatures(userId, appId, hours);
      const { out, xs } = this.coreScores(x);
      const best = this.meta.best_core_model;
      const contrib = this.coreCols.map((feature, j) => ({ feature, value: x[j], contribution: A.perc_w[j] * xs[j] }))
        .sort((a, b) => Math.abs(b.contribution) - Math.abs(a.contribution)).slice(0, 7);
      const u = this.uIndex.get(userId), i = this.iIndex.has(appId) ? this.iIndex.get(appId) : -1;
      let neighbours = [];
      if (i >= 0) {
        neighbours = this.itemKnn(this.simRow("hours", u), i, "hours", this.cfK).top.slice(0, 8)
          .map(([s, , v, row]) => ({ user_id: A.cu_ids[v], similarity: s, recommended: A.h_rec[row] === 1, hours: A.h_hours[row] }));
      }
      const gi = this.g(appId), cl = A.g_cluster[gi];
      const [nUc, rUc] = (cl >= 0 && this.ucMap.get(u * 4096 + cl)) || [0, 0];
      const past = this.userRows(u).find((r) => i >= 0 && A.h_i[r] === i);
      const vs = this.verdicts(out);
      return {
        mode: "existing", best_model: best,
        history_review: past == null ? null : { recommended: A.h_rec[past] === 1, hours: A.h_hours[past] },
        probability: vs.find((v) => v.model === best).probability, models: vs,
        hours, typical_hours: this.typicalHours(appId), game: this.gameCard(appId), user: this.userSummary(userId, 0),
        cluster_affinity: { cluster: cl, name: this.clusterName(cl), reviews_in_cluster: nUc, recommended_in_cluster: rUc },
        cf: { cf_rec: x[this.coreCols.indexOf("cf_rec")], cf_hours: x[this.coreCols.indexOf("cf_hours")], support, neighbours },
        contributions: contrib,
      };
    }

    predictNew(appId, hours = null, priorReviews = 0, priorRecommended = 0) {
      const gi = this.g(appId);
      if (gi < 0) throw new Error(`game ${appId} is unknown`);
      priorRecommended = Math.min(priorRecommended, priorReviews);
      hours = hours == null ? this.typicalHours(appId) : +hours;
      const x = this.newFeatures(appId, hours, priorReviews, priorRecommended, this.A.g_latest_n[gi], this.A.g_latest_rec[gi]);
      const vs = this.verdicts(this.newScores(x)), best = this.meta.best_new_model;
      return { mode: "new", best_model: best, probability: vs.find((v) => v.model === best).probability, models: vs,
        hours, typical_hours: this.typicalHours(appId), game: this.gameCard(appId),
        inputs: { prior_reviews: priorReviews, prior_recommended: priorRecommended } };
    }

    hoursCurve(userId, appId, mode = "existing", priorReviews = 0, priorRecommended = 0) {
      const typical = this.typicalHours(appId), hi = Math.max(typical * 8, 50), grid = [];
      for (let k = 0; k < 24; k++) grid.push(Math.round(0.5 * (hi / 0.5) ** (k / 23) * 10) / 10);
      const uniq = [...new Set(grid)].sort((a, b) => a - b), gi = this.g(appId);
      return uniq.map((h) => {
        let p;
        if (mode === "existing") p = this.coreScores(this.coreFeatures(userId, appId, h).x).out[this.meta.best_core_model][1];
        else p = this.newScores(this.newFeatures(appId, h, priorReviews, Math.min(priorRecommended, priorReviews),
          this.A.g_latest_n[gi], this.A.g_latest_rec[gi]))[this.meta.best_new_model][1];
        return { hours: h, probability: p };
      });
    }

    recommend(userId, n = 10, candidates = 150) {
      if (!this.uIndex.has(userId)) throw new Error(`user ${userId} is not in the trained player set`);
      const A = this.A, u = this.uIndex.get(userId), sim = this.simRow("hours", u), mean = this.mats.hours.mean[u];
      const seen = new Set(this.userRows(u).map((r) => A.h_i[r]));
      let cand = [];
      for (let i = 0; i < this.I; i++) {
        if (seen.has(i)) continue;
        const r = this.itemKnn(sim, i, "hours", this.cfK);
        if (r.sup >= 3) cand.push([A.cf_games[i], mean + r.off, r.sup]);
      }
      if (!cand.length) return { user: this.userSummary(userId), items: [], note: "No similar players rated other games yet." };
      cand.sort((a, b) => b[1] - a[1]);
      cand = cand.slice(0, candidates);
      const best = this.meta.best_core_model;
      const scored = cand.map(([app, cf, sup]) => ({ app, cf, sup,
        p: this.coreScores(this.coreFeatures(userId, app, this.typicalHours(app)).x).out[best][1] }));
      scored.sort((a, b) => b.p - a.p);
      return { user: this.userSummary(userId), candidates: cand.length, model: best,
        items: scored.slice(0, n).map((s) => ({ ...this.gameCard(s.app), probability: s.p, cf_score: s.cf, similar_players: s.sup })) };
    }

    clusterMap(maxPoints = 3000) {
      const A = this.A, idx = [];
      for (let j = 0; j < A.g_app.length; j++) if (A.g_in_cf[j] && this.titles[j]) idx.push(j);
      if (idx.length > maxPoints) {
        const rand = mulberry32(0);
        for (let j = idx.length - 1; j > 0; j--) { const k = Math.floor(rand() * (j + 1)); [idx[j], idx[k]] = [idx[k], idx[j]]; }
        idx.length = maxPoints;
      }
      const d = this.nPc, prof = this.meta.cluster_profiles;
      return {
        points: idx.map((j) => ({ app_id: A.g_app[j], title: this.titles[j], x: A.g_pcs[j * d], y: A.g_pcs[j * d + 1], cluster: A.g_cluster[j] })),
        profiles: prof.rows.map((row, pos) => {
          const r = Object.fromEntries(prof.columns.map((c, j) => [c, row[j]]));
          return { ...r, name: this.clusterName(r.cluster ?? pos) };
        }),
      };
    }

    publicMeta() {
      return { ...this.meta, is_demo: this.isDemo, artifacts: "in-browser", static: true, parity: this.parity,
        version_warning: null, sklearn_installed: "JavaScript port (runs in your browser)", figures: this.mm.figures || [] };
    }
  }

  if (typeof module !== "undefined" && module.exports) module.exports = { SteamModel };
  else root.SteamModel = SteamModel;
})(typeof window !== "undefined" ? window : globalThis);
