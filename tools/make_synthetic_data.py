"""Generate a SMALL synthetic dataset with the exact file layout of the Kaggle
"Game Recommendations on Steam" dataset, for smoke-testing the notebook and web app.

The numbers it produces are NOT real findings. Use the real Kaggle data for the project.

    python tools/make_synthetic_data.py OUT_DIR [--users 25000] [--games 2500]

Writes: games.csv, users.csv, recommendations.csv, games_metadata.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

GENRES = {
    "Action":     ["Action", "Shooter", "FPS", "Fast-Paced", "Gore"],
    "RPG":        ["RPG", "Open World", "Story Rich", "Fantasy", "Character Customization"],
    "Strategy":   ["Strategy", "Turn-Based", "Grand Strategy", "Historical", "Tactical"],
    "Puzzle":     ["Puzzle", "Casual", "Relaxing", "Logic", "Minimalist"],
    "Horror":     ["Horror", "Survival Horror", "Psychological Horror", "Dark", "Atmospheric"],
    "Simulation": ["Simulation", "Building", "Management", "Sandbox", "Crafting"],
    "Racing":     ["Racing", "Sports", "Driving", "Arcade", "Competitive"],
    "Platformer": ["Platformer", "2D", "Pixel Graphics", "Retro", "Difficult"],
}
COMMON = ["Singleplayer", "Indie", "Multiplayer", "Co-op", "Great Soundtrack", "Adventure",
          "Early Access", "Free to Play", "Funny", "Colorful", "Anime", "Sci-fi"]
WORDS = ["Shadow", "Star", "Iron", "Last", "Lost", "Crystal", "Neon", "Deep", "Wild", "Silent",
         "Realm", "Legends", "Tactics", "Odyssey", "Protocol", "Frontier", "Echo", "Drift", "Forge", "Hollow"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--users", type=int, default=25_000)
    ap.add_argument("--games", type=int, default=2_500)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    genre_names = list(GENRES)
    n_g, n_u, n_gen = a.games, a.users, len(GENRES)

    # ---------------- games ----------------
    app_id = np.sort(rng.choice(np.arange(10, 2_000_000), n_g, replace=False)).astype(np.int32)
    genre = rng.integers(0, n_gen, n_g)
    quality = rng.normal(0, 1, n_g)
    popularity = rng.pareto(1.3, n_g) + 0.05
    base_price = np.array([30, 25, 25, 8, 15, 20, 20, 10])[genre]
    price = np.round(np.clip(rng.normal(base_price, base_price * 0.5), 0, 70), 2)
    price[rng.random(n_g) < 0.12] = 0.0
    release = pd.to_datetime("2008-01-01") + pd.to_timedelta(rng.integers(0, 15 * 365, n_g), unit="D")
    titles = [f"{rng.choice(WORDS)} {rng.choice(WORDS)} {i}" for i in range(n_g)]
    tags = []
    for i in range(n_g):
        own = list(rng.choice(GENRES[genre_names[genre[i]]], 3, replace=False))
        other = list(rng.choice(COMMON, 3, replace=False))
        tags.append(own + other)

    # ---------------- users ----------------
    user_id = rng.permutation(np.arange(n_u)).astype(np.int32)
    pref = rng.dirichlet(np.full(n_gen, 0.4), n_u)          # taste over genres
    bias = rng.normal(1.0, 0.8, n_u)                        # some users like almost everything
    n_rev = np.clip(np.round(rng.lognormal(1.7, 1.0, n_u)), 1, 400).astype(int)
    start = pd.to_datetime("2013-01-01").value // 86_400_000_000_000 + rng.integers(0, 9 * 365, n_u)
    span = rng.integers(200, 3000, n_u)
    products = n_rev * rng.integers(3, 30, n_u) + rng.integers(0, 50, n_u)

    # ---------------- reviews ----------------
    rows_u, rows_g = [], []
    gw = popularity / popularity.sum()
    for u in range(n_u):
        w = gw * (0.15 + pref[u][genre])
        w /= w.sum()
        k = min(n_rev[u], n_g)
        rows_g.append(rng.choice(n_g, k, replace=False, p=w))
        rows_u.append(np.full(k, u))
    ru, rg = np.concatenate(rows_u), np.concatenate(rows_g)
    n = len(ru)
    day = start[ru] + (rng.random(n) * span[ru]).astype(int)
    end = pd.to_datetime("2023-03-01").value // 86_400_000_000_000
    late = day > end                                         # past the end: redraw inside the user's window
    day[late] = start[ru][late] + (rng.random(late.sum()) * (end - start[ru][late])).astype(int)
    match = pref[ru, genre[rg]] * n_gen                      # >1 = user favours this genre
    logit = 0.9 * bias[ru] + 1.1 * (match - 1) + 0.9 * quality[rg] + rng.normal(0, 0.8, n)
    p_like = 1 / (1 + np.exp(-logit))
    liked = rng.random(n) < p_like
    hours = np.round(np.exp(rng.normal(1.8 + 1.0 * liked + 0.25 * quality[rg], 1.1)), 1)
    recs = pd.DataFrame({
        "app_id": app_id[rg],
        "helpful": rng.poisson(0.5, n),
        "funny": rng.poisson(0.2, n),
        "date": pd.to_datetime(day, unit="D").strftime("%Y-%m-%d"),
        "is_recommended": np.where(liked, "true", "false"),
        "hours": hours,
        "user_id": user_id[ru],
    }).sample(frac=1, random_state=a.seed).reset_index(drop=True)
    recs["review_id"] = np.arange(len(recs), dtype=np.int32)
    recs.to_csv(out / "recommendations.csv", index=False)

    # store-page facts (computed over the whole timeline, like the real file)
    g_stats = recs.assign(r=recs.is_recommended.eq("true")).groupby("app_id").agg(n=("r", "size"), pos=("r", "mean"))
    pos_ratio = (100 * g_stats["pos"].reindex(app_id).fillna(0.75)).round().astype(int).values
    n_reviews = g_stats["n"].reindex(app_id).fillna(0).astype(int).values * 13
    discount = np.where(rng.random(n_g) < 0.2, rng.choice([10, 25, 50, 75], n_g), 0)
    flag = lambda p: np.where(rng.random(n_g) < p, "true", "false")
    pd.DataFrame({
        "app_id": app_id, "title": titles, "date_release": release.strftime("%Y-%m-%d"),
        "win": "true", "mac": flag(0.3), "linux": flag(0.2),
        "rating": np.select([pos_ratio >= 80, pos_ratio >= 70, pos_ratio >= 40], ["Very Positive", "Mostly Positive", "Mixed"], "Mostly Negative"),
        "positive_ratio": pos_ratio, "user_reviews": n_reviews,
        "price_final": price, "price_original": np.round(price / (1 - discount / 100), 2),
        "discount": discount.astype(float), "steam_deck": flag(0.8),
    }).to_csv(out / "games.csv", index=False)

    u_counts = recs.groupby("user_id").size()
    pd.DataFrame({"user_id": user_id, "products": products,
                  "reviews": u_counts.reindex(user_id).fillna(0).astype(int).values}).to_csv(out / "users.csv", index=False)

    with open(out / "games_metadata.json", "w") as f:
        for i in range(n_g):
            f.write(json.dumps({"app_id": int(app_id[i]), "description": "Synthetic test game.", "tags": tags[i]}) + "\n")

    print(f"wrote {len(recs):,} reviews, {n_u:,} users, {n_g:,} games to {out}")


if __name__ == "__main__":
    main()
