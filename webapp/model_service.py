"""Loads the artifacts exported by Section 9 of the notebook and serves live predictions.

Every feature is rebuilt here exactly as the notebook builds it (user profile, cluster affinity,
Pearson collaborative filtering with significance weighting and Resnick's formula), and a parity
check on startup confirms that this code reproduces the notebook's features and model scores.
"""
from __future__ import annotations

import json
import os
from collections import OrderedDict
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from scipy import sparse

HERE = Path(__file__).resolve().parent


def find_artifacts() -> Path:
    """STEAM_ARTIFACTS env var, else webapp/artifacts (real run), else webapp/demo_artifacts (synthetic demo)."""
    env = os.environ.get("STEAM_ARTIFACTS")
    candidates = [Path(env)] if env else [HERE / "artifacts", HERE / "demo_artifacts"]
    for p in candidates:
        if (p / "meta.json").exists():
            return p
    raise FileNotFoundError(
        "No model artifacts found. Run the notebook (Section 9 exports webapp_artifacts.zip) and unzip it "
        f"into {HERE / 'artifacts'}, or set STEAM_ARTIFACTS to the folder. Looked in: {[str(c) for c in candidates]}")


# ----------------------------------------------------------------------------- CF maths (same as notebook §6)
def pearson_block(R, M, R2, MT, RT, R2T, start, stop):
    """Exact co-rated Pearson between users start..stop and all users, via sparse matrix products."""
    Rb, Mb, R2b = R[start:stop], M[start:stop], R2[start:stop]
    n = (Mb @ MT).toarray()
    Sx, Sy = (Rb @ MT).toarray(), (Mb @ RT).toarray()
    Sxx, Syy = (R2b @ MT).toarray(), (Mb @ R2T).toarray()
    Sxy = (Rb @ RT).toarray()
    num = n * Sxy - Sx * Sy
    den = np.sqrt(np.clip(n * Sxx - Sx ** 2, 0, None) * np.clip(n * Syy - Sy ** 2, 0, None))
    with np.errstate(divide="ignore", invalid="ignore"):
        sim = np.where(den > 1e-9, num / den, np.nan)
    return sim, n


def item_knn(sim_row, i, m, k, k_select):
    """Resnick offset for game i from the k most similar positive-similarity users who rated it.

    Mirrors the notebook step for step (select the top `k_select`, sort, cumulative sums, read position k)
    so that ties between equal similarities are broken the same way and the result is bit-identical."""
    a, b = m["P"].indptr[i], m["P"].indptr[i + 1]
    raters, dev = m["P"].indices[a:b], m["dev"][m["P"].data[a:b] - 1]
    s = sim_row[raters]
    pos = s > 0
    if not pos.any():
        return 0.0, 0, np.array([], int), np.array([])
    s, dev, raters = s[pos], dev[pos], raters[pos]
    kmax = min(k_select, len(s))
    top = np.argpartition(-s, kmax - 1)[:kmax] if len(s) > kmax else np.arange(len(s))
    top = top[np.argsort(-s[top])]
    num, den = np.cumsum(s[top] * dev[top]), np.cumsum(s[top])
    kk = min(k, kmax)
    return float(num[kk - 1] / den[kk - 1]), kk, raters[top[:kk]], s[top[:kk]]


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


class ModelService:
    def __init__(self, art: Path | None = None):
        self.art = Path(art) if art else find_artifacts()
        self.meta = json.loads((self.art / "meta.json").read_text())
        self.results = json.loads((self.art / "results.json").read_text())
        self.is_demo = self.art.name == "demo_artifacts" or "SYNTHETIC" in self.meta["data_label"].upper()

        trained_with = self.meta["versions"]["scikit-learn"]
        self.version_warning = None
        if trained_with != sklearn.__version__:
            self.version_warning = (f"Models were trained with scikit-learn {trained_with} but {sklearn.__version__} is "
                                    f"installed. Install scikit-learn=={trained_with} if predictions look wrong.")
        bundle = joblib.load(self.art / "models.joblib")
        self.core_models, self.core_scaler, self.core_cols = bundle["core"], bundle["core_scaler"], bundle["core_features"]
        self.new_models, self.new_scaler, self.rbf, self.new_cols = bundle["new"], bundle["new_scaler"], bundle["rbf"], bundle["new_features"]

        self.n_clusters = int(self.meta["n_clusters"])
        self.P0 = float(self.meta["global_rate_history"])
        self.p_stream = float(self.meta["global_rate_stream"])
        self.m_game = float(self.meta["game_prior_strength"])
        self.m_user = float(self.meta["user_prior_strength"])
        self.cf_k = int(self.meta["cf"]["k"])
        self.k_select = int(self.meta["cf"].get("k_select", max(100, self.cf_k)))
        self.min_overlap = int(self.meta["cf"]["min_overlap"])
        self.shrink = float(self.meta["cf"]["shrink"])
        self.medians = self.meta["medians"]

        g = pd.read_parquet(self.art / "games.parquet").set_index("app_id")
        g["title"] = g["title"].astype(object).where(g["title"].notna(), None)
        self.games = g
        self.pc_cols = [c for c in g.columns if c.startswith("pc")]
        named = g[g["title"].notna()]
        self.search_titles = named["title"].str.lower()
        self.search_pop = named["latest_n"]

        self.hist = pd.read_parquet(self.art / "history.parquet")
        self.user_prof = pd.read_parquet(self.art / "user_profile.parquet").set_index("user_id")
        uc = pd.read_parquet(self.art / "user_cluster.parquet")
        self.uc = uc.set_index(["user_id", "cluster"])
        self._build_cf()
        self._sim_cache: OrderedDict = OrderedDict()
        self.parity = self.parity_check()

    # ------------------------------------------------------------------ CF matrices (same as notebook §6.2)
    def _build_cf(self):
        h = self.hist
        self.core_users = np.sort(h["user_id"].unique())
        self.cf_games = np.sort(self.games.index[self.games["in_cf"]].values)
        self.u_index = pd.Series(np.arange(len(self.core_users)), index=self.core_users)
        self.i_index = pd.Series(np.arange(len(self.cf_games)), index=self.cf_games)
        hu = self.u_index.reindex(h["user_id"]).values
        hi = self.i_index.reindex(h["app_id"]).values
        if np.isnan(hu.astype(float)).any() or np.isnan(hi.astype(float)).any():
            raise ValueError("history.parquet does not match the exported user/game indexes")
        hu, hi = hu.astype(int), hi.astype(int)
        U, I = len(self.core_users), len(self.cf_games)
        self.hu, self.hi = hu, hi

        def build(values):
            values = np.asarray(values, np.float64)
            R = sparse.csr_matrix((values, (hu, hi)), shape=(U, I))
            M = sparse.csr_matrix((np.ones(len(hu)), (hu, hi)), shape=(U, I))
            cnt = np.asarray(M.sum(1)).ravel()
            mean = np.asarray(R.sum(1)).ravel() / np.maximum(cnt, 1)
            dev = values - mean[hu]
            P = sparse.csc_matrix((np.arange(1, len(hu) + 1), (hu, hi)), shape=(U, I))
            R2 = R.multiply(R).tocsr()
            return {"R": R, "M": M, "mean": mean, "dev": dev, "P": P, "R2": R2,
                    "MT": M.T.tocsr(), "RT": R.T.tocsr(), "R2T": R2.T.tocsr()}

        self.mats = {"rec": build(2 * h["is_recommended"].values - 1), "hours": build(h["hours_z"].values)}

    def sim_row(self, name, u):
        key = (name, int(u))
        if key in self._sim_cache:
            self._sim_cache.move_to_end(key)
            return self._sim_cache[key]
        m = self.mats[name]
        sim, n = pearson_block(m["R"], m["M"], m["R2"], m["MT"], m["RT"], m["R2T"], u, u + 1)
        sim, n = sim[0], n[0]
        sim[n < self.min_overlap] = np.nan
        sim[u] = np.nan
        row = np.where(~np.isnan(sim), sim * np.minimum(n, self.shrink) / self.shrink, 0.0)
        self._sim_cache[key] = row
        if len(self._sim_cache) > 512:
            self._sim_cache.popitem(last=False)
        return row

    def cf_predict(self, user_id, app_id):
        """(cf_rec, cf_hours, support) exactly as the notebook's cf_run for k = CF_K."""
        u = int(self.u_index[user_id])
        i = self.i_index.get(app_id, -1)
        out = []
        for name in ("rec", "hours"):
            m = self.mats[name]
            pred, sup = float(m["mean"][u]), 0
            if i >= 0:
                off, sup, _, _ = item_knn(self.sim_row(name, u), int(i), m, self.cf_k, self.k_select)
                pred += off
            out.append((pred, sup))
        return out[0][0], out[1][0], out[1][1]

    # ------------------------------------------------------------------ features (same as notebook assemble)
    def _game_cols(self, app_ids):
        return self.games.reindex(app_ids)

    def hours_z(self, app_ids, hours):
        g = self._game_cols(app_ids)
        z = (np.log1p(np.asarray(hours, float)) - g["loghours_mean"].values) / g["loghours_std"].values
        return np.clip(np.nan_to_num(z, nan=0.0), -3, 3)

    def typical_hours(self, app_id):
        g = self.games.loc[app_id] if app_id in self.games.index else None
        if g is None or pd.isna(g["loghours_mean"]):
            return 10.0
        return float(np.expm1(g["loghours_mean"]))

    def core_features(self, user_ids, app_ids, hours):
        user_ids, app_ids, hours = np.asarray(user_ids), np.asarray(app_ids), np.asarray(hours, float)
        g = self._game_cols(app_ids)
        X = pd.DataFrame(index=np.arange(len(user_ids)))
        X["log_hours"] = np.log1p(hours)
        X["hours_z"] = self.hours_z(app_ids, hours)
        up = self.user_prof.reindex(user_ids)
        X["log_hist_n"] = np.log1p(up["hist_n"].values)
        X["hist_rec_rate"] = up["hist_rec_rate"].values
        X["hist_log_hours"] = up["hist_log_hours"].values
        n = g["prior_n"].fillna(0).to_numpy(float)
        s = g["prior_rec"].fillna(0).to_numpy(float)
        X["game_prior_rec"] = (s + self.m_game * self.P0) / (n + self.m_game)
        X["log_game_prior_n"] = np.log1p(n)
        X["log_price"] = g["log_price"].fillna(self.medians["log_price"]).values
        X["release_year"] = g["release_year"].fillna(self.medians["release_year"]).values
        cl = g["cluster"].fillna(-1).astype(int).values
        for c in range(self.n_clusters):
            X[f"is_cluster_{c}"] = (cl == c).astype(np.int8)
        aff = self.uc.reindex(pd.MultiIndex.from_arrays([user_ids, cl]))
        n_uc = aff["n_uc"].fillna(0).values
        X["user_cluster_share"] = n_uc / up["hist_n"].values
        X["user_cluster_rec"] = (aff["rec_uc"].fillna(0).values + 2 * X["hist_rec_rate"].values) / (n_uc + 2)
        cf = np.array([self.cf_predict(u, a) for u, a in zip(user_ids, app_ids)], float).reshape(-1, 3)
        X["cf_rec"], X["cf_hours"], X["log_cf_support"] = cf[:, 0], cf[:, 1], np.log1p(cf[:, 2])
        return X[self.core_cols].astype(np.float32)

    def new_features(self, app_ids, hours, u_n, u_rec, g_n, g_rec):
        app_ids = np.asarray(app_ids)
        g = self._game_cols(app_ids)
        cl = g["cluster"].fillna(-1).astype(int).values
        onehot = (cl[:, None] == np.arange(self.n_clusters)[None, :]).astype(np.float32)
        u_n, u_rec, g_n, g_rec = (np.asarray(v, np.float64) for v in (u_n, u_rec, g_n, g_rec))
        X = np.column_stack([
            np.log1p(np.asarray(hours, np.float64)),
            np.log1p(u_n), (u_rec + self.m_user * self.p_stream) / (u_n + self.m_user),
            np.log1p(g_n), (g_rec + self.m_game * self.p_stream) / (g_n + self.m_game),
            g["log_price"].fillna(self.medians["log_price"]).values,
            g["release_year"].fillna(self.medians["release_year"]).values,
            onehot]).astype(np.float32)
        return pd.DataFrame(X, columns=self.new_cols)

    # ------------------------------------------------------------------ scoring
    def _core_scores(self, X):
        Xs = self.core_scaler.transform(X)
        out = {}
        for name, e in self.core_models.items():
            m, cal = e["model"], e["calibration"]
            if cal is None:
                score = m.predict_proba(Xs)[:, 1]
                prob = score
            else:
                score = m.decision_function(Xs)
                prob = sigmoid(cal[0] * score + cal[1])
            out[name] = (score, prob)
        return out, Xs

    def _new_scores(self, X):
        Xs = self.new_scaler.transform(X.values).astype(np.float32)
        Xr = self.rbf.transform(Xs).astype(np.float32)
        out = {}
        for name, e in self.new_models.items():
            score = e["model"].decision_function(Xr if name.startswith("RBF") else Xs)
            out[name] = (score, sigmoid(e["calibration"][0] * score + e["calibration"][1]))
        return out

    # ------------------------------------------------------------------ parity check
    def parity_check(self):
        report = {}
        p = pd.read_parquet(self.art / "parity_core.parquet")
        X = self.core_features(p["user_id"].values, p["app_id"].values, p["hours"].values)
        exp = p[[f"x::{c}" for c in self.core_cols]].values
        fdiff = np.abs(X.values - exp)
        scores, _ = self._core_scores(X)
        sdiff = {n: float(np.max(np.abs(scores[n][0] - p[f"score::{n}"].values))) for n in scores}
        report["existing_players"] = {"rows": len(p), "max_feature_diff": float(fdiff.max()),
                                      "rows_exact": float((fdiff.max(1) < 1e-4).mean()), "max_score_diff": sdiff}

        q = pd.read_parquet(self.art / "parity_new.parquet")
        Xn = self.new_features(q["app_id"].values, q["hours"].values, q["u_n"].values, q["u_rec"].values,
                               q["g_n"].values, q["g_rec"].values)
        expn = q[[f"x::{c}" for c in self.new_cols]].values
        ns = self._new_scores(Xn)
        report["new_players"] = {"rows": len(q), "max_feature_diff": float(np.abs(Xn.values - expn).max()),
                                 "max_score_diff": {n: float(np.max(np.abs(ns[n][0] - q[f"score::{n}"].values))) for n in ns}}
        ok = (report["existing_players"]["rows_exact"] >= 0.99
              and report["new_players"]["max_feature_diff"] < 1e-4
              and max(report["new_players"]["max_score_diff"].values()) < 1e-3)
        report["passed"] = bool(ok)
        return report

    # ------------------------------------------------------------------ public API helpers
    def game_card(self, app_id):
        if app_id not in self.games.index:
            return None
        g = self.games.loc[app_id]
        n, s = float(g["latest_n"]), float(g["latest_rec"])
        return {
            "app_id": int(app_id), "title": g["title"] or f"App {app_id}",
            "price": None if pd.isna(g["price"]) else float(g["price"]),
            "release_year": None if pd.isna(g["release_year"]) else int(g["release_year"]),
            "tags": g["tags"] or "", "cluster": int(g["cluster"]),
            "cluster_name": self.cluster_name(int(g["cluster"])),
            "reviews": int(n), "recommend_rate": s / n if n else None,
            "typical_hours": round(self.typical_hours(app_id), 1),
            "in_cf": bool(g["in_cf"]),
        }

    def _cluster_names(self):
        """Short, unique cluster names from each cluster's signature tags."""
        prof = self.meta["cluster_profiles"]
        tags = {}
        for pos, row in enumerate(prof["rows"]):
            r = dict(zip(prof["columns"], row))
            tags[int(r.get("cluster", pos))] = [t.strip() for t in (r.get("signature_tags") or "").split(",") if t.strip()]
        names = {c: " / ".join(t[:2]) if t else f"Cluster {c}" for c, t in tags.items()}
        for c, name in names.items():
            clash = [d for d, n in names.items() if n == name and d != c]
            if clash and len(tags[c]) > 1:
                others = {t for d in clash for t in tags[d]}
                unique = next((t for t in tags[c][1:] if t not in others), None)
                if unique:
                    names[c] = f"{tags[c][0]} / {unique}"
        return names

    def cluster_name(self, c):
        if c < 0:
            return "unclustered"
        if not hasattr(self, "_names"):
            self._names = self._cluster_names()
        return self._names.get(c, f"Cluster {c}")

    def search_games(self, q, limit=12):
        q = (q or "").strip().lower()
        if not q:
            ids = self.search_pop.sort_values(ascending=False).index[:limit]
        else:
            hit = self.search_titles.str.contains(q, regex=False)
            cand = self.search_titles[hit]
            starts = cand.str.startswith(q)
            order = pd.DataFrame({"s": starts, "pop": self.search_pop.reindex(cand.index)}).sort_values(
                ["s", "pop"], ascending=False)
            ids = order.index[:limit]
        return [self.game_card(int(a)) for a in ids]

    def similar_games(self, app_id, n=8):
        if app_id not in self.games.index or pd.isna(self.games.loc[app_id, self.pc_cols[0]]):
            return []
        pool = self.games[self.games["title"].notna() & self.games[self.pc_cols[0]].notna()]
        d = np.sqrt(((pool[self.pc_cols].values - self.games.loc[app_id, self.pc_cols].values.astype(float)) ** 2).sum(1))
        order = np.argsort(d)
        res = []
        for j in order:
            a = int(pool.index[j])
            if a != app_id:
                card = self.game_card(a)
                card["distance"] = float(d[j])
                res.append(card)
            if len(res) >= n:
                break
        return res

    def sample_users(self, n=12, seed=None):
        rng = np.random.default_rng(seed)
        prof = self.user_prof[self.user_prof["hist_n"] >= 8]
        if len(prof) == 0:
            prof = self.user_prof
        ids = rng.choice(prof.index.values, min(n, len(prof)), replace=False)
        return [self.user_summary(int(u), top=0) for u in ids]

    def user_summary(self, user_id, top=8):
        if user_id not in self.u_index.index:
            return None
        p = self.user_prof.loc[user_id]
        h = self.hist[self.hist["user_id"] == user_id]
        out = {"user_id": int(user_id), "reviews": int(p["hist_n"]), "recommend_rate": float(p["hist_rec_rate"]),
               "typical_hours": float(np.expm1(p["hist_log_hours"]))}
        if top:
            h = h.sort_values("hours", ascending=False)
            out["top_games"] = [{**self.game_card(int(a)), "hours": float(hr), "recommended": bool(r)}
                                for a, hr, r in zip(h["app_id"].values[:top], h["hours"].values[:top], h["is_recommended"].values[:top])]
            cl = self.games["cluster"].reindex(h["app_id"]).fillna(-1).astype(int)
            mix = (pd.DataFrame({"cluster": cl.values, "rec": h["is_recommended"].values})
                   .groupby("cluster").agg(n=("rec", "size"), rec=("rec", "mean")).sort_values("n", ascending=False))
            out["clusters"] = [{"cluster": int(c), "name": self.cluster_name(int(c)), "reviews": int(r.n), "recommend_rate": float(r.rec)}
                               for c, r in mix.iterrows()]
        return out

    def _verdicts(self, scores):
        return [{"model": n, "probability": float(pr[0]), "recommend": bool(pr[0] >= 0.5),
                 "raw_score": float(sc[0])} for n, (sc, pr) in scores.items()]

    def predict_existing(self, user_id, app_id, hours=None):
        if user_id not in self.u_index.index:
            raise KeyError(f"user {user_id} is not in the trained player set")
        if app_id not in self.games.index:
            raise KeyError(f"game {app_id} is unknown")
        hours = self.typical_hours(app_id) if hours is None else float(hours)
        X = self.core_features([user_id], [app_id], [hours])
        scores, Xs = self._core_scores(X)
        best = self.meta["best_core_model"]
        # explanation 1: Perceptron weight x standardised value
        contrib = []
        if "Perceptron" in self.core_models:
            w = self.core_models["Perceptron"]["model"].coef_.ravel()
            c = w * Xs[0]
            for j in np.argsort(-np.abs(c))[:7]:
                contrib.append({"feature": self.core_cols[j], "value": float(X.iloc[0, j]), "contribution": float(c[j])})
        # explanation 2: the similar players behind the CF prediction
        u = int(self.u_index[user_id])
        i = self.i_index.get(app_id, -1)
        neighbours = []
        if i >= 0:
            m = self.mats["hours"]
            _, _, raters, sims = item_knn(self.sim_row("hours", u), int(i), m, self.cf_k, self.k_select)
            for r, s in list(zip(raters, sims))[:8]:
                row = self.hist.iloc[int(self.mats["hours"]["P"][r, i]) - 1]
                neighbours.append({"user_id": int(self.core_users[r]), "similarity": float(s),
                                   "recommended": bool(row["is_recommended"]), "hours": float(row["hours"])})
        cl = int(self.games.loc[app_id, "cluster"])
        aff = self.uc.reindex([(user_id, cl)])
        n_uc = 0 if aff["n_uc"].isna().iloc[0] else int(aff["n_uc"].iloc[0])
        rec_uc = 0 if aff["rec_uc"].isna().iloc[0] else int(aff["rec_uc"].iloc[0])
        verdicts = self._verdicts(scores)
        past = self.hist[(self.hist["user_id"] == user_id) & (self.hist["app_id"] == app_id)]
        history_review = None if past.empty else {"recommended": bool(past["is_recommended"].iloc[0]),
                                                  "hours": float(past["hours"].iloc[0])}
        return {
            "mode": "existing", "best_model": best, "history_review": history_review,
            "probability": next(v["probability"] for v in verdicts if v["model"] == best),
            "models": verdicts, "hours": hours, "typical_hours": self.typical_hours(app_id),
            "game": self.game_card(app_id), "user": self.user_summary(user_id, top=0),
            "cluster_affinity": {"cluster": cl, "name": self.cluster_name(cl), "reviews_in_cluster": n_uc,
                                 "recommended_in_cluster": rec_uc},
            "cf": {"cf_rec": float(X["cf_rec"].iloc[0]), "cf_hours": float(X["cf_hours"].iloc[0]),
                   "support": int(round(np.expm1(X["log_cf_support"].iloc[0]))), "neighbours": neighbours},
            "contributions": contrib,
        }

    def predict_new(self, app_id, hours=None, prior_reviews=0, prior_recommended=0):
        if app_id not in self.games.index:
            raise KeyError(f"game {app_id} is unknown")
        prior_recommended = min(prior_recommended, prior_reviews)
        hours = self.typical_hours(app_id) if hours is None else float(hours)
        g = self.games.loc[app_id]
        X = self.new_features([app_id], [hours], [prior_reviews], [prior_recommended], [g["latest_n"]], [g["latest_rec"]])
        scores = self._new_scores(X)
        best = self.meta["best_new_model"]
        verdicts = self._verdicts(scores)
        return {"mode": "new", "best_model": best,
                "probability": next(v["probability"] for v in verdicts if v["model"] == best),
                "models": verdicts, "hours": hours, "typical_hours": self.typical_hours(app_id),
                "game": self.game_card(app_id),
                "inputs": {"prior_reviews": prior_reviews, "prior_recommended": prior_recommended}}

    def hours_curve(self, user_id, app_id, mode="existing", prior_reviews=0, prior_recommended=0):
        """Probability of the headline model across playtimes (what-if curve)."""
        typical = self.typical_hours(app_id)
        grid = np.unique(np.round(np.geomspace(0.5, max(typical * 8, 50), 24), 1))
        if mode == "existing":
            X = self.core_features(np.full(len(grid), user_id), np.full(len(grid), app_id), grid)
            scores, _ = self._core_scores(X)
            prob = scores[self.meta["best_core_model"]][1]
        else:
            g = self.games.loc[app_id]
            n = len(grid)
            X = self.new_features(np.full(n, app_id), grid, np.full(n, prior_reviews), np.full(n, min(prior_recommended, prior_reviews)),
                                  np.full(n, g["latest_n"]), np.full(n, g["latest_rec"]))
            prob = self._new_scores(X)[self.meta["best_new_model"]][1]
        return [{"hours": float(h), "probability": float(p)} for h, p in zip(grid, prob)]

    def recommend(self, user_id, n=10, candidates=150):
        """Two stages: Pearson CF proposes games that similar players rated, the best classifier ranks them."""
        if user_id not in self.u_index.index:
            raise KeyError(f"user {user_id} is not in the trained player set")
        u = int(self.u_index[user_id])
        m = self.mats["hours"]
        sim = self.sim_row("hours", u)
        seen = set(m["M"][u].indices)
        cand = []
        for i in range(len(self.cf_games)):
            if i in seen:
                continue
            off, sup, _, _ = item_knn(sim, i, m, self.cf_k, self.k_select)
            if sup >= 3:
                cand.append((int(self.cf_games[i]), m["mean"][u] + off, sup))
        if not cand:
            return {"user": self.user_summary(user_id), "items": [], "note": "No similar players rated other games yet."}
        cand.sort(key=lambda t: -t[1])
        cand = cand[:candidates]
        apps = np.array([c[0] for c in cand])
        hours = np.array([self.typical_hours(a) for a in apps])
        X = self.core_features(np.full(len(apps), user_id), apps, hours)
        scores, _ = self._core_scores(X)
        prob = scores[self.meta["best_core_model"]][1]
        order = np.argsort(-prob)[:n]
        items = [{**self.game_card(int(apps[j])), "probability": float(prob[j]), "cf_score": float(cand[j][1]),
                  "similar_players": int(cand[j][2])} for j in order]
        return {"user": self.user_summary(user_id), "items": items, "candidates": len(cand),
                "model": self.meta["best_core_model"]}

    def cluster_map(self, max_points=3000, seed=0):
        g = self.games[self.games["in_cf"] & self.games["title"].notna()]
        if len(g) > max_points:
            g = g.sample(max_points, random_state=seed)
        pts = [{"app_id": int(a), "title": t, "x": float(x), "y": float(y), "cluster": int(c)}
               for a, t, x, y, c in zip(g.index, g["title"], g["pc0"], g["pc1"], g["cluster"])]
        prof = self.meta["cluster_profiles"]
        profiles = []
        for row in prof["rows"]:
            r = dict(zip(prof["columns"], row))
            r["name"] = self.cluster_name(int(r["cluster"]))
            profiles.append(r)
        return {"points": pts, "profiles": profiles}

    def public_meta(self):
        return {**self.meta, "is_demo": self.is_demo, "artifacts": self.art.name, "parity": self.parity,
                "version_warning": self.version_warning, "sklearn_installed": sklearn.__version__,
                "figures": sorted(p.name for p in (self.art / "figures").glob("*.png"))}
