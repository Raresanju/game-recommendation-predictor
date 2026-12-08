"""Build the static (GitHub Pages) version of the web app into docs/.

The models run in the visitor's browser: this script exports every learned parameter
(scalers, KNN training points, SVM support vectors, linear weights, random Fourier
features) plus the lookup tables, and copies the web page. No Python runs at view time.

    .venv/bin/python tools/build_static_site.py            # reads webapp/artifacts, writes docs/

Before writing, it checks with numpy that the formulas the browser uses reproduce
scikit-learn's own outputs on the notebook's parity rows.
"""
import argparse
import json
import re
import shutil
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


class Pack:
    """Many arrays in one little-endian binary file + a manifest of offsets."""

    def __init__(self):
        self.parts, self.manifest, self.offset = [], {}, 0

    def add(self, name, arr, dtype):
        a = np.ascontiguousarray(np.asarray(arr), dtype=dtype)
        pad = (-self.offset) % 8
        if pad:
            self.parts.append(b"\0" * pad)
            self.offset += pad
        self.manifest[name] = {"dtype": np.dtype(dtype).name, "shape": list(a.shape), "offset": self.offset}
        b = a.astype(a.dtype.newbyteorder("<"), copy=False).tobytes()
        self.parts.append(b)
        self.offset += len(b)

    def write(self, path):
        path.write_bytes(b"".join(self.parts))
        return self.offset


def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, np.ndarray)):
        return [clean(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", default=str(ROOT / "webapp" / "artifacts"))
    ap.add_argument("--out", default=str(ROOT / "docs"))
    a = ap.parse_args()
    art, out = Path(a.artifacts), Path(a.out)

    meta = json.loads((art / "meta.json").read_text())
    bundle = joblib.load(art / "models.joblib")
    games = pd.read_parquet(art / "games.parquet")
    hist = pd.read_parquet(art / "history.parquet")
    prof = pd.read_parquet(art / "user_profile.parquet").set_index("user_id")
    uc = pd.read_parquet(art / "user_cluster.parquet")
    pc_cols = [c for c in games.columns if c.startswith("pc")]

    core_users = np.sort(hist["user_id"].unique())
    cf_games = np.sort(games.loc[games["in_cf"], "app_id"].values)
    u_idx = pd.Series(np.arange(len(core_users)), index=core_users)
    i_idx = pd.Series(np.arange(len(cf_games)), index=cf_games)
    if hist["app_id"].isin(cf_games).mean() < 1:
        raise SystemExit("history contains games outside the CF game set")

    knn = bundle["core"]["KNN (k=25)"]["model"]
    perc = bundle["core"]["Perceptron"]["model"]
    svc = bundle["core"]["SVM (RBF)"]["model"]
    sc, cols = bundle["core_scaler"], bundle["core_features"]
    rbf, nsc, ncols = bundle["rbf"], bundle["new_scaler"], bundle["new_features"]
    nm = bundle["new"]

    # ---------------------------------------------------------------- verify the browser formulas
    par = pd.read_parquet(art / "parity_core.parquet")
    X = par[[f"x::{c}" for c in cols]].values.astype(np.float32)
    Xs = sc.transform(pd.DataFrame(X, columns=cols)).astype(np.float64)
    def sqdist(A, B):
        return np.maximum((A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :] - 2 * A @ B.T, 0)

    K = np.exp(-svc._gamma * sqdist(Xs, svc.support_vectors_))
    raw = K @ svc.dual_coef_[0] + svc.intercept_[0]
    sk = svc.decision_function(Xs)
    svc_sign = 1.0 if np.allclose(raw, sk, atol=1e-6) else -1.0
    assert np.allclose(svc_sign * raw, sk, atol=1e-6), "SVC formula mismatch"
    d = np.sqrt(sqdist(Xs, knn._fit_X))
    nn = np.argsort(d, axis=1, kind="stable")[:, :knn.n_neighbors]
    w = 1.0 / np.take_along_axis(d, nn, 1)
    p1 = (w * (knn._y[nn] == 1)).sum(1) / w.sum(1)
    assert np.allclose(p1, knn.predict_proba(Xs)[:, 1], atol=1e-9), "KNN formula mismatch"
    assert list(knn.classes_) == [0, 1] and list(svc.classes_) == [0, 1]
    qn = pd.read_parquet(art / "parity_new.parquet")
    Xn = nsc.transform(qn[[f"x::{c}" for c in ncols]].values.astype(np.float32)).astype(np.float32)
    Z = (np.cos(Xn.astype(np.float64) @ rbf.random_weights_ + rbf.random_offset_) * np.sqrt(2.0 / rbf.n_components)).astype(np.float32)
    assert np.allclose(Z, rbf.transform(Xn).astype(np.float32), atol=1e-6), "RBF sampler mismatch"
    print(f"formulas verified (SVC sign {svc_sign:+.0f}, {len(par)} core rows, {len(qn)} new-player rows)")

    # ---------------------------------------------------------------- binary payload
    p = Pack()
    p.add("g_app", games["app_id"], np.int32)
    p.add("g_cluster", games["cluster"], np.int32)
    p.add("g_in_cf", games["in_cf"].astype(np.uint8), np.uint8)
    for src, dst in [("price", "g_price"), ("log_price", "g_log_price"), ("release_year", "g_year"),
                     ("store_positive_ratio", "g_store_pos"), ("prior_n", "g_prior_n"), ("prior_rec", "g_prior_rec"),
                     ("loghours_mean", "g_lh_mean"), ("loghours_std", "g_lh_std"),
                     ("latest_n", "g_latest_n"), ("latest_rec", "g_latest_rec")]:
        p.add(dst, games[src].astype(np.float64), np.float64)
    p.add("g_pcs", games[pc_cols].values, np.float32)
    p.add("cu_ids", core_users, np.int32)
    p.add("cf_games", cf_games, np.int32)
    pr = prof.reindex(core_users)
    p.add("up_n", pr["hist_n"], np.float64)
    p.add("up_rec", pr["hist_rec_rate"], np.float64)
    p.add("up_lh", pr["hist_log_hours"], np.float64)
    p.add("h_u", u_idx[hist["user_id"]].values, np.int32)
    p.add("h_i", i_idx[hist["app_id"]].values, np.int32)
    p.add("h_rec", hist["is_recommended"], np.int8)
    p.add("h_hours", hist["hours"], np.float32)
    p.add("h_hz", hist["hours_z"], np.float32)
    keep = uc["user_id"].isin(core_users)
    p.add("uc_u", u_idx[uc.loc[keep, "user_id"]].values, np.int32)
    p.add("uc_c", uc.loc[keep, "cluster"], np.int32)
    p.add("uc_n", uc.loc[keep, "n_uc"], np.float64)
    p.add("uc_r", uc.loc[keep, "rec_uc"], np.float64)
    p.add("core_mean", sc.mean_, np.float64)
    p.add("core_scale", sc.scale_, np.float64)
    p.add("knn_X", knn._fit_X, np.float64)
    p.add("knn_y", knn._y, np.int8)
    p.add("perc_w", perc.coef_[0], np.float64)
    p.add("svc_sv", svc.support_vectors_, np.float64)
    p.add("svc_dual", svc_sign * svc.dual_coef_[0], np.float64)
    p.add("new_mean", nsc.mean_, np.float64)
    p.add("new_scale", nsc.scale_, np.float64)
    p.add("rbf_W", rbf.random_weights_, np.float64)
    p.add("rbf_off", rbf.random_offset_, np.float64)
    for key, name in [("new_perc_w", "Perceptron"), ("new_lsvm_w", "Linear SVM (SGD hinge)"), ("new_rsvm_w", "RBF SVM (random features)")]:
        p.add(key, nm[name]["model"].coef_[0], np.float64)

    model_meta = {
        "core_features": cols, "new_features": ncols,
        "knn_k": int(knn.n_neighbors),
        "perc_b": float(perc.intercept_[0]), "svc_b": float(svc_sign * svc.intercept_[0]), "svc_gamma": float(svc._gamma),
        "rbf_components": int(rbf.n_components),
        "new_b": {name: float(nm[name]["model"].intercept_[0]) for name in nm},
        "figures": sorted(f.name for f in (art / "figures").glob("*.png")),
        "calibration": {"core": {n: e["calibration"] for n, e in bundle["core"].items()},
                        "new": {n: e["calibration"] for n, e in nm.items()}},
    }
    texts = {"titles": games["title"].fillna("").tolist(), "tags": games["tags"].fillna("").tolist()}
    parity = {
        "core": {"inputs": par[["user_id", "app_id", "hours"]].values.tolist(),
                 "x": par[[f"x::{c}" for c in cols]].values.tolist(),
                 "scores": {n: par[f"score::{n}"].tolist() for n in bundle["core"]}},
        "new": {"inputs": qn[["app_id", "hours", "u_n", "u_rec", "g_n", "g_rec"]].values.tolist(),
                "x": qn[[f"x::{c}" for c in ncols]].values.tolist(),
                "scores": {n: qn[f"score::{n}"].tolist() for n in nm}},
    }

    # ---------------------------------------------------------------- write the site
    data = out / "data"
    if data.exists():
        shutil.rmtree(data)
    data.mkdir(parents=True)
    size = p.write(data / "model.bin")
    (data / "manifest.json").write_text(json.dumps(p.manifest))
    (data / "model_meta.json").write_text(json.dumps(clean(model_meta)))
    (data / "games_text.json").write_text(json.dumps(texts, ensure_ascii=False))
    (data / "parity.json").write_text(json.dumps(clean(parity)))
    shutil.copy(art / "meta.json", data / "meta.json")
    shutil.copy(art / "results.json", data / "results.json")
    figs = out / "figures"
    if figs.exists():
        shutil.rmtree(figs)
    shutil.copytree(art / "figures", figs)

    static = ROOT / "webapp" / "static"
    for f in ["style.css", "app.js", "model.js", "local_api.js"]:
        shutil.copy(static / f, out / f)
    html = (static / "index.html").read_text()
    html = html.replace('href="/static/style.css"', 'href="style.css"')
    html = html.replace('<script src="/static/app.js"></script>',
                        '<script>window.FIG_BASE = "figures/";</script>\n'
                        '<script src="model.js"></script>\n<script src="local_api.js"></script>\n'
                        '<script src="app.js"></script>')
    html = html.replace('<p class="sub" id="data-label">Loading model…</p>',
                        '<p class="sub" id="data-label">Loading the model into your browser (about 25 MB, first visit only)…</p>')
    assert "model.js" in html and 'href="style.css"' in html
    (out / "index.html").write_text(html)
    (out / ".nojekyll").write_text("")
    total = sum(f.stat().st_size for f in out.rglob("*") if f.is_file() and "screenshots" not in f.parts)
    print(f"model.bin {size / 1e6:.1f} MB | site {total / 1e6:.1f} MB -> {out}")


if __name__ == "__main__":
    main()
