# Steam Big Data Project: Predicting Game Recommendations

**Live demo: https://raresanju.github.io/game-recommendation-predictor/** (runs entirely in your browser; the first visit downloads about 35 MB of model data)

Can we predict whether a Steam player will recommend a game, and do *similar games* (clustering) and *similar players* (collaborative filtering) improve that prediction? This project answers that on **41,154,794 reviews** from the Kaggle dataset [Game Recommendations on Steam](https://www.kaggle.com/datasets/antonkozyriev/game-recommendations-on-steam), then serves the trained models in a live web app.

| Part | What it is |
|---|---|
| [`Steam_BigData_Project.ipynb`](Steam_BigData_Project.ipynb) | The full analysis: Parquet + Polars, clustering, Pearson collaborative filtering, KNN / Perceptron / SVM, streaming training on every review. Section 9 exports the trained models. |
| [`webapp/`](webapp) | A FastAPI web app that loads those models and makes **live predictions**, with an explanation for each one and a list of recommended games. |

## Headline results

All numbers come from the test period (reviews from 2022-08-13 to 2022-12-31), which no model saw during training.

| Question | Answer |
|---|---|
| How well can we predict a player's verdict? | **ROC-AUC 0.841** for active players (RBF-kernel SVM, all features), against 0.500 for always guessing "recommend". Balanced accuracy 0.766. |
| Does clustering help? | **Yes, most for the linear model.** The Perceptron goes from 0.615 to 0.744 ROC-AUC with cluster features; the SVM from 0.838 to 0.843. |
| Does Pearson collaborative filtering help? | **A little at most.** On its own, CF (ROC-AUC 0.716) does not beat simple baselines such as the player's own average (0.725). As extra features it adds +0.059 to the Perceptron and nothing to the SVM. |
| Can we train on all 41M reviews? | **Yes.** Online learners streamed 37,036,827 training reviews from disk without memory growing. A random-feature RBF SVM reached **ROC-AUC 0.823** for any player, including new ones. |
| Is big-data handling worth it? | Parquet is **3.4× smaller** than the CSV (596 MB vs. 2,023 MB). Chunked ingestion peaked at **0.60 GB** of RAM, against an estimated 4.44 GB to load the CSV naively. Polars was **1.2× to 4.6× faster** than pandas on every task. |

## The web app

Live predictions from the trained models. On every request, the app rebuilds the player's profile, their taste per game cluster and their Pearson CF neighbours from scratch.

### Predict
Pick a player and a game to get the probability that they recommend it, each model's verdict, and a what-if curve over hours played. Two panels explain the prediction: the similar players who rated the game, and the features that pushed the Perceptron's decision. A **New player** mode serves people the model has never seen, using the streaming models.

![Predict page](docs/screenshots/predict.png)

### Recommend
Two stages: Pearson collaborative filtering proposes games that similar players rated, then the best classifier ranks them at typical playtime.

![Recommend page](docs/screenshots/recommend.png)

### Game map
Every game placed by the first two principal components of its features and coloured by its K-Means cluster. Click a game to see the most similar games.

![Game map page](docs/screenshots/map.png)

### Results and How it works
All result tables and figures from the notebook, plus an explanation of the pipeline, the leakage rules and the **parity check**. On startup, the app recomputes 600 test rows exported by the notebook and confirms it reproduces the notebook's features and model scores.

![Results page](docs/screenshots/results.png)

![How it works page](docs/screenshots/about.png)

## Results in detail

### 1. Data and exploratory analysis

The dataset holds **41,154,794 reviews** by **13,781,059 players** on **37,610 games**, from 2010-10-15 to 2022-12-31. **85.8%** of reviews recommend the game and the median playtime is 27.3 hours. Because most reviews are positive, accuracy alone is misleading (always guessing "recommend" is right 82% to 85% of the time), so the project reports ROC-AUC and balanced accuracy.

![Exploratory overview](webapp/artifacts/figures/B1_eda_overview.png)

- *Top left:* activity is heavy-tailed. Almost 7 million players wrote a single review, and only a few thousand wrote more than 100 (log-log scale; the red line marks the 10-review threshold for the dense core).
- *Top right:* negative reviews pile up at very short playtimes, while recommended games were played longer.
- *Bottom left:* review volume grew to about 9.6 million in 2022. The recommend rate fell from about 97% in 2010 to about 81% in 2018, then recovered to 85% to 88%.
- *Bottom right:* the most reviewed games are Team Fortress 2, Rust and Cyberpunk 2077.

![Games: price, ratings and tags](webapp/artifacts/figures/B2_eda_games.png)

Price distribution, the store's positive-review ratio, and the 20 most common user tags. The store ratio is shown here as a description only: it was scraped after the test period, so it is never a model input.

### 2. Big data handling (Advanced skills)

`recommendations.csv` (2,023 MB) is read in 2-million-row chunks with compact column types and written as Parquet (596 MB). Only one chunk is in memory at a time.

![Ingestion memory](webapp/artifacts/figures/A1_ingestion_memory.png)

RAM stays flat (peak **0.60 GB**) while all 41M rows are processed. Loading the CSV naively with pandas would need about **4.44 GB**.

![pandas vs Polars](webapp/artifacts/figures/A2_pandas_vs_polars.png)

The same tasks on the same 41M rows, fastest of two runs:

| Task | pandas (s) | Polars (s) | Speed-up |
|---|---:|---:|---:|
| Load 5 columns from Parquet | 1.53 | 0.42 | 3.6× |
| Per-user aggregation | 13.77 | 11.08 | 1.2× |
| Per-game aggregation | 2.51 | 1.65 | 1.5× |
| Filter active players | 8.64 | 6.99 | 1.2× |
| Join with the games table | 4.73 | 1.02 | 4.6× |
| Sort by player and date | 31.05 | 13.52 | 2.3× |

### 3. Time split and dense core

Two calendar cutoffs, the same for every player, separate learning from evaluation, so no feature ever uses a review written after the one being predicted.

| Period | Dates | Rows in the core | Recommend rate |
|---|---|---:|---:|
| History (learn clusters, profiles, CF) | 2010-10-16 to 2022-02-15 | 549,331 | 84.3% |
| Train (fit the classifiers) | 2022-02-16 to 2022-08-12 | 41,777 | 82.2% |
| Test (evaluate everything) | 2022-08-13 to 2022-12-31 | 27,506 | 82.4% |

![Funnel and split](webapp/artifacts/figures/B3_funnel_split.png)

Pearson CF needs active players. Of 13.8M players, 459,024 qualify (at least 10 reviews, 5 of them in the history period, and 1 later). A sample of 40,000 is reduced by a k-core (games with at least 20 history reviews) to **28,998 players and 3,992 games**.

### 4. Clustering games (Ch7)

Games are described by what they *are*: log price, release year, platform support (Mac, Linux, Steam Deck) and their 40 most common tags. PCA reduces these to 15 dimensions.

![PCA variance](webapp/artifacts/figures/C0_pca_variance.png)
![Choosing k](webapp/artifacts/figures/C1_choose_k.png)

K-Means was scanned for k = 2 to 12 using the elbow, silhouette and Davies-Bouldin index; k = 8 is used throughout.

![Clusters, all methods](webapp/artifacts/figures/C2_cluster_scatter.png)

Seven methods on the same 3,000 games:

| Method | Clusters | Silhouette ↑ | Davies-Bouldin ↓ | Calinski-Harabasz ↑ | Largest cluster | Notes |
|---|---:|---:|---:|---:|---:|---|
| **K-Means** | 8 | 0.160 | 1.63 | **520** | 23% | Balanced and fast (0.08 s); used for the classifiers |
| AHC, average linkage | 8 | 0.163 | 1.56 | 387 | 44% | Good silhouette but unbalanced |
| AHC, Ward | 8 | 0.108 | 1.84 | 457 | 30% | |
| AHC, complete | 8 | 0.091 | 2.04 | 355 | 41% | |
| CURE | 8 | −0.059 | 0.65 | 80 | **99.8%** | Collapsed into one cluster |
| GMM | 8 | 0.108 | 2.24 | 416 | 23% | |
| HDBSCAN | 3 (+17% noise) | **0.178** | 1.78 | 547 | 65% | Finds only 3 dense groups |

All silhouettes are low (at most 0.18), so games form overlapping groups rather than crisp clusters. K-Means gives the best balance of separation, cluster size and speed.

![CURE parameters](webapp/artifacts/figures/C3_cure_parameters.png)

CURE parameter grid (1 to 10 representative points × compression 0.1 to 0.8): almost every setting puts more than 70% of the games in one cluster. The best silhouette was only 0.027, so CURE does not suit this high-dimensional, overlapping data.

![Clustering run time](webapp/artifacts/figures/C4_cluster_scalability.png)

Run time against the number of games (log-log, 500 to 2,000 games). K-Means and GMM stay almost flat. CURE is the slowest and AHC Ward the steepest, consistent with their roughly quadratic cost, which is why both run only on samples. Every method takes under a second at this size.

![Cluster profiles](webapp/artifacts/figures/C5_cluster_profiles.png)

| Cluster | Games | Signature tags | Avg price | Recommend rate | Median hours |
|---:|---:|---|---:|---:|---:|
| 0 | 527 | Shooter, Sci-fi, Open World, Multiplayer, Action | $11.88 | 86.4% | 14.1 |
| 1 | 467 | Simulation, Strategy, Multiplayer, Singleplayer | $26.44 | 83.6% | **39.6** |
| 2 | 893 | Pixel Graphics, 2D, Puzzle, Difficult, Indie | $14.72 | **88.5%** | 17.8 |
| 3 | 274 | Free to Play, Casual, Funny, 2D, Indie | $0.18 | 82.4% | 12.8 |
| 4 | 1 | 3D (a single outlier game) | $34.99 | 91.2% | 14.5 |
| 5 | 833 | Violent, Anime, Female Protagonist, Story Rich | $21.87 | 82.2% | 15.9 |
| 6 | 402 | Puzzle, 2D, Casual, Indie, Atmospheric | $14.14 | 86.7% | 15.8 |
| 7 | 595 | Free to Play, Shooter, First-Person, Multiplayer | $0.71 | **75.4%** | 9.0 |

Players react differently per cluster: indie pixel-art games are recommended most (88.5%), free-to-play multiplayer shooters least (75.4%), and simulation/strategy games are played longest (median 39.6 h). K-Means also gave one outlier game a cluster of its own (cluster 4).

### 5. Collaborative filtering with Pearson correlation (Ch9)

Pearson similarity is computed on co-rated games only, with significance weighting (similarities from fewer than 10 co-rated games are shrunk). Predictions use Resnick's formula over the k most similar players who rated the game.

![Pearson on the toy data](webapp/artifacts/figures/D1_toy_similarity.png)

**Validation.** On a hand-made 10 × 10 example, three independent implementations agree to within 4.4 × 10⁻¹⁶: a direct loop, pandas `.corr()`, and our sparse vectorised version. In leave-one-out tests, CF predicts hidden ratings with MAE 0.89 stars, against 1.59 for player and game averages.

![Similarity distribution](webapp/artifacts/figures/D2_similarity_distribution.png)

**Scaling up.** Similarities were computed between all 28,998 players in blocks of 256 (about 2 minutes per rating type). Steam has no star ratings, so two "ratings" were tried. With **±1 recommend votes**, many players recommend everything, so their votes never vary: only **14.8%** of overlapping player pairs have a defined Pearson similarity. With **relative playtime** (hours as a z-score per game), 100% are defined, and each player has 349 positive neighbours on average, against 59.

![CF: effect of k](webapp/artifacts/figures/D3_cf_k_sweep.png)

| Model (test period) | ROC-AUC | RMSE, relative hours |
|---|---:|---:|
| Player's past recommend rate | 0.725 | |
| Game's past recommend rate | **0.728** | |
| Pearson CF, ±1 rating, k = 50 | 0.716 | |
| Pearson CF, hours rating, k = 50 | 0.531 | 1.085 |
| Player's mean relative hours | | **0.996** |
| Game's typical hours | | 1.013 |

On its own, CF does not beat these simple baselines. Results level off from k = 25, and the ±1 rating covers only 43% of test pairs, against 89% for the hours rating. CF is more useful as extra input to the classifiers (next section) than as a predictor by itself.

### 6. Classification with KNN, Perceptron and SVM (Ch12)

Each model was trained on the train period with four feature sets and evaluated on the same 27,506 test rows.

![Feature correlations](webapp/artifacts/figures/E0_feature_correlation.png)

![Ablation](webapp/artifacts/figures/E1_ablation.png)

| ROC-AUC | base | +clusters | +CF | all | all − base |
|---|---:|---:|---:|---:|---:|
| KNN (k = 25) | 0.824 | 0.823 | 0.824 | 0.821 | −0.003 |
| Perceptron | 0.615 | **0.744** | 0.674 | 0.713 | **+0.098** |
| SVM (RBF) | 0.838 | **0.843** | 0.836 | 0.841 | +0.003 |
| Majority class | 0.500 | | | | |

- **SVM (RBF) is the best model** (ROC-AUC 0.84, balanced accuracy 0.77), even though it trains on only 15,000 rows.
- **Clusters help the linear model most** (+0.129 for the Perceptron). The non-linear SVM and KNN can already find those groupings in the raw features.
- **KNN's accuracy (0.855) looks best but is misleading.** It recommends almost everything (recall 0.97), so its balanced accuracy is only 0.64.

![ROC and confusion matrices](webapp/artifacts/figures/E2_roc_confusion.png)

ROC curves and row-normalised confusion matrices for the three models with all features show the same pattern.

![Perceptron weights](webapp/artifacts/figures/E3_perceptron_weights.png)

The Perceptron's largest weight is on cluster 4, the one-game outlier cluster, which is a sign the linear model latches onto a tiny group. After that, the game's past recommend rate, playtime relative to the game's norm, the pixel-art cluster, release year and the player's own past recommend rate push toward "recommend". The share of the player's history in the game's cluster pushes away from it.

![Hyper-parameters](webapp/artifacts/figures/E4_hyperparameters.png)

**KNN:** ROC-AUC rises with k (0.642 at k = 1 to 0.833 at k = 101), but balanced accuracy falls as larger neighbourhoods lean toward the majority class. **SVM:** the best setting is C = 1, gamma = 0.0136 (ROC-AUC 0.846). Large C with large gamma overfits (0.772).

![Training cost](webapp/artifacts/figures/E5_training_cost.png)

Exact SVM training time grows roughly with the square of the training size, from 0.03 s at 1,000 rows to about 45 s at 32,000. The Perceptron stays under 0.1 s, and KNN's prediction time grows with the number of stored rows. Exact SVM cannot be trained on millions of reviews, which motivates the streaming experiment.

### 7. Streaming on all 41M reviews

All **37,036,827** reviews before the test cutoff were streamed from Parquet in batches of 500,000 into online learners (`partial_fit`). Features are playtime, what was known at the time about the player and the game (computed for every review with Polars window functions), price, release year and the game's cluster.

![Streaming learning curves](webapp/artifacts/figures/E6_streaming.png)

| Model | ROC-AUC | Balanced accuracy |
|---|---:|---:|
| **RBF SVM (200 random Fourier features)** | **0.823** | **0.760** |
| Linear SVM (SGD, hinge loss) | 0.821 | 0.743 |
| Perceptron | 0.759 | 0.699 |
| Majority class | 0.500 | 0.500 |

Both SVMs improve over the first 15 million rows and then settle around 0.82 ROC-AUC. The Perceptron swings widely from batch to batch (between 0.46 and 0.80), as expected from its unregularised updates. Process memory stays level at about 8.5 GB for the whole run, with no growth as more rows are streamed. Without any collaborative filtering, and for every player rather than only active ones, the streaming RBF SVM comes within 0.02 ROC-AUC of the best dense-core model. This model serves new players in the web app.

## How to run

### 1. Train the models (Google Colab)

The full dataset needs about 3 GB of disk and a few GB of RAM, so Colab is the easiest place to run it.

1. Open `Steam_BigData_Project.ipynb` in Colab and add your Kaggle API key as Colab secrets `KAGGLE_USERNAME` and `KAGGLE_KEY` (see Section 1 of the notebook).
2. `Runtime > Run all`. The last cell downloads **`webapp_artifacts.zip`** (models, lookup tables, result tables and figures).
3. Unzip it into `webapp/artifacts/`, so that `webapp/artifacts/meta.json` exists.

If the run is too slow, lower `MAX_CORE_USERS` or set `STREAM_MAX_ROWS` (for example `10_000_000`) in the `CONFIG` cell.

### 2. Run the web app

```bash
./run_webapp.sh
```

Then open **http://127.0.0.1:8000**. The script creates `.venv` the first time it runs. The API is documented at `/docs`. If `webapp/artifacts/` is empty, the app starts in **demo mode** with synthetic data, and a banner says so.

### 3. Let other people use it

| Who should reach it | How |
| --- | --- |
| Only you | `./run_webapp.sh`, then open http://127.0.0.1:8000 |
| Anyone on the same Wi-Fi | `HOST=0.0.0.0 ./run_webapp.sh`; the script prints `http://<your IP>:8000` to share |
| Anyone on the internet, temporarily | Keep the app running and run `cloudflared tunnel --url http://localhost:8000` (`brew install cloudflared`) |
| Anyone on the internet, permanently, free | **GitHub Pages** (the live demo above): `.venv/bin/python tools/build_static_site.py` exports the models to `docs/`, where the same page runs them in JavaScript. Commit and push `docs/` to update the site. |
| A server version online | [Deploy to Render](https://render.com/deploy?repo=https://github.com/Raresanju/game-recommendation-predictor) (free plan; uses `render.yaml` and the `Dockerfile`) |

### 4. Smoke-test the whole pipeline without the real data (optional)

```bash
uv pip install --python .venv/bin/python pip polars matplotlib seaborn psutil pyclustering nbconvert ipykernel
.venv/bin/python tools/make_synthetic_data.py /tmp/synth --users 40000
STEAM_DATA_DIR=/tmp/synth WORK_DIR=/tmp/steam_work \
CONFIG_OVERRIDES='{"MAX_CORE_USERS":3000,"MIN_GAME_REVIEWS":10,"CLUSTER_SAMPLE":800,"CURE_GRID_SAMPLE":300,"STREAM_BATCH":50000,"DATA_LABEL":"SYNTHETIC test data (not real results)"}' \
  .venv/bin/jupyter nbconvert --to notebook --execute Steam_BigData_Project.ipynb --output /tmp/executed.ipynb
STEAM_ARTIFACTS=/tmp/steam_work/webapp_artifacts ./run_webapp.sh
```

## Design decisions that keep the evaluation honest

1. **No future information in the inputs.** The store-page `positive_ratio` and `user_reviews` (games.csv) and `products` (users.csv) were scraped after the test period, so they are never model or clustering inputs. They are replaced by each game's recommend rate and review count computed from reviews **before** the training period. The streaming experiment uses per-review "known at the time" counts instead.
2. **One global time split.** The same two date cutoffs apply to every player, so CF and player profiles never see reviews from another player's future. The streaming experiment uses the same test cutoff.
3. **Robust to missing data.** Players whose whole history is on games without store data are dropped explicitly, rather than crashing the CF index.
4. **Memory-aware.** The pandas vs. Polars benchmark never holds both 41M-row tables at once. Streaming evaluation runs every few batches on a sample.
5. **Reproducible serving.** scikit-learn is pinned to the same version in the notebook and the web app, and the app's parity check confirms it reproduces the notebook's features and scores.

## Repository layout

```
Steam_BigData_Project.ipynb   the analysis (Sections 1-9)
webapp/
  server.py                   FastAPI routes
  model_service.py            loads the models, rebuilds features, Pearson CF, parity check
  static/                     the web page (HTML, CSS, JS; no build step)
  artifacts/                  the trained models + result tables + figures (from the notebook)
  demo_artifacts/             a small synthetic model used when artifacts/ is empty
docs/                         the GitHub Pages site (built by tools/build_static_site.py) + screenshots
tools/build_static_site.py    exports the models for the in-browser version (webapp/static/model.js)
tools/make_synthetic_data.py  synthetic data in the Kaggle layout, for testing
run_webapp.sh                 start the app locally
Dockerfile, render.yaml       hosting
```
