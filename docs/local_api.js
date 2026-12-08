/* Answers the page's /api/... requests in the browser (static hosting, e.g. GitHub Pages).
 * Same paths and response shapes as webapp/server.py, backed by SteamModel (model.js). */
"use strict";
(function () {
  const ready = SteamModel.load("data/", (u) => fetch(u).then((r) => {
    if (!r.ok) throw new Error(`could not download ${u} (${r.status})`);
    return r;
  })).then((m) => {
    m.parity = m.parityCheck(60);           // a sample of the notebook's parity rows, to keep the first load quick
    return m;
  });

  function intParam(v, name) {
    const n = Number(v);
    if (!Number.isInteger(n)) throw new Error(`${name} must be a whole number`);
    return n;
  }

  async function handle(path, body) {
    const m = await ready;
    const url = new URL(path, "http://local");
    const p = url.pathname, q = url.searchParams;
    let hit;
    if (p === "/api/meta") return m.publicMeta();
    if (p === "/api/results") return m.results;
    if (p === "/api/games/search") return m.searchGames(q.get("q") || "", Math.min(50, +(q.get("limit") || 12)));
    if ((hit = p.match(/^\/api\/games\/(-?\d+)$/))) {
      const card = m.gameCard(+hit[1]);
      if (!card) throw new Error(`game ${hit[1]} is unknown`);
      return { ...card, similar: m.similarGames(+hit[1]) };
    }
    if (p === "/api/users/sample") return m.sampleUsers(Math.min(50, +(q.get("n") || 12)), q.has("seed") ? +q.get("seed") : null);
    if ((hit = p.match(/^\/api\/users\/(-?\d+)$/))) {
      const s = m.userSummary(+hit[1]);
      if (!s) throw new Error(`user ${hit[1]} is not in the trained player set`);
      return s;
    }
    if (p === "/api/predict/existing") {
      const uid = intParam(body.user_id, "user_id"), app = intParam(body.app_id, "app_id");
      const out = m.predictExisting(uid, app, body.hours);
      out.curve = m.hoursCurve(uid, app, "existing");
      return out;
    }
    if (p === "/api/predict/new") {
      const app = intParam(body.app_id, "app_id"), n = +body.prior_reviews || 0, r = +body.prior_recommended || 0;
      if (r > n) throw new Error("prior_recommended cannot be larger than prior_reviews");
      const out = m.predictNew(app, body.hours, n, r);
      out.curve = m.hoursCurve(null, app, "new", n, r);
      return out;
    }
    if ((hit = p.match(/^\/api\/recommend\/(-?\d+)$/))) return m.recommend(+hit[1], Math.min(30, +(q.get("n") || 10)));
    if (p === "/api/clusters") return m.clusterMap();
    throw new Error(`unknown request ${p}`);
  }

  // yield to the browser first, so "loading" states paint before heavy work
  window.LocalAPI = { handle: (path, body) => new Promise((res) => setTimeout(res, 0)).then(() => handle(path, body)) };
})();
