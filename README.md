# Steam Big Data Project: Predicting Game Recommendations

[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/Raresanju/game-recommendation-predictor)

Can we predict whether a Steam player will recommend a game, and do *similar games* (clustering) and *similar players* (collaborative filtering) improve the prediction?

The project has two parts:

| Part | What it is |
|---|---|
| `Steam_BigData_Project.ipynb` | The full analysis on the Kaggle dataset (~41M reviews): Parquet + Polars, clustering, Pearson CF, KNN / Perceptron / SVM, streaming training. Section 9 exports the trained models. |
| `webapp/` | A web app that loads those models and makes **live predictions**: pick a player and a game, get the probability they recommend it, an explanation, and a list of recommended games. |

## 1. Train the models (Google Colab)

The full dataset needs roughly 3 GB of disk and a few GB of RAM, so Colab is the easiest place to run it.

1. Open `Steam_BigData_Project.ipynb` in Colab and add your Kaggle API key as Colab secrets `KAGGLE_USERNAME` and `KAGGLE_KEY` (see Section 1 of the notebook).
2. `Runtime > Run all`. The last cell downloads **`webapp_artifacts.zip`** (models, lookup tables, result tables and figures; usually a few tens of MB).
3. Unzip it into `webapp/artifacts/`, so that `webapp/artifacts/meta.json` exists.

If the run is too slow, lower `MAX_CORE_USERS` or set `STREAM_MAX_ROWS` (for example `10_000_000`) in the `CONFIG` cell.

## 2. Run the web app

```bash
./run_webapp.sh
```

Then open **http://127.0.0.1:8000**. The script creates `.venv` the first time it runs (it uses `uv` if available, otherwise `pip`).

If `webapp/artifacts/` is empty, the app starts in **demo mode**. That mode uses models trained on a small synthetic dataset (`webapp/demo_artifacts/`), and a yellow banner says so. Demo numbers are not results.

### What the app shows

* **Predict.** For an *existing player*, the KNN, Perceptron and SVM use the player's review history, their taste per game cluster, and Pearson CF over similar players, all computed live. For a *new player* (cold start), the streaming models need only playtime and a few counts. The result shows each model's probability, a what-if curve over hours played, the similar players behind the CF signal, and the features that pushed the Perceptron.
* **Recommend.** Pearson CF proposes games that similar players rated, then the best classifier ranks them.
* **Game map.** Every game placed by PCA of its features and coloured by cluster. Click a game to see the most similar games.
* **Results.** Every result table and figure from the notebook.
* **How it works.** The pipeline, the leakage rules and the **parity check**.

**Parity check.** On startup the app recomputes the features and model scores of 600 test rows exported by the notebook and compares them. "Parity check passed" in the header means the web app reproduces the notebook exactly.

The JSON API is documented automatically at http://127.0.0.1:8000/docs.

## 3. Let other people use it

| Who should reach it | How |
| --- | --- |
| Only you | `./run_webapp.sh`, then open http://127.0.0.1:8000 |
| Anyone on the same Wi-Fi (classroom, team) | `HOST=0.0.0.0 ./run_webapp.sh`; the script prints `http://<your IP>:8000` to share. Allow incoming connections if macOS asks. |
| Anyone on the internet, temporarily | Keep the app running and run `cloudflared tunnel --url http://localhost:8000` (`brew install cloudflared`), which prints a public https link that works while your laptop is on. |
| Anyone on the internet, permanently | Deploy the `Dockerfile` (it includes `webapp/artifacts/`, about 18 MB) to a free Docker host such as Hugging Face Spaces: create a Space with SDK "Docker", upload `Dockerfile`, `.dockerignore` and the `webapp/` folder, and put `app_port: 8000` in the Space's README header. Render and Railway also deploy a Dockerfile directly. |

## 4. Smoke-test the whole pipeline locally (optional)

`tools/make_synthetic_data.py` writes a small fake dataset in the exact Kaggle layout, so the notebook and the app can be tested without the real data:

```bash
uv pip install --python .venv/bin/python pip polars matplotlib seaborn psutil pyclustering nbconvert ipykernel
.venv/bin/python tools/make_synthetic_data.py /tmp/synth --users 40000
STEAM_DATA_DIR=/tmp/synth WORK_DIR=/tmp/steam_work \
CONFIG_OVERRIDES='{"MAX_CORE_USERS":3000,"MIN_GAME_REVIEWS":10,"CLUSTER_SAMPLE":800,"CURE_GRID_SAMPLE":300,"STREAM_BATCH":50000,"DATA_LABEL":"SYNTHETIC test data (not real results)"}' \
  .venv/bin/jupyter nbconvert --to notebook --execute Steam_BigData_Project.ipynb --output /tmp/executed.ipynb
STEAM_ARTIFACTS=/tmp/steam_work/webapp_artifacts ./run_webapp.sh
```

## What was fixed in the notebook

The original notebook is kept in `backup/Steam_BigData_Project_before_fixes.ipynb`.

1. **Leakage from store-page fields.** `positive_ratio` and `user_reviews` (games.csv) and `products` (users.csv) were scraped after the test period, so they summarise the future. They are no longer model or clustering inputs. They are replaced by each game's recommend rate and review count computed from reviews **before** the training period (all 41M reviews, all users). In the streaming experiment they are replaced by "what was known at the time" counts built for every review with Polars window functions.
2. **Cross-user time leakage.** The per-user date split let one user's "history" come after another user's "test" reviews, and CF and the user profiles mix users. Section 4 now uses **two global date cutoffs** (history / train / test periods), and the streaming experiment uses the same test cutoff, so both experiments predict the same future.
3. **Crash in Section 6.** Users whose whole history was on games without store features caused a `KeyError` in the CF index lookup. Their rows are now dropped explicitly, with a printed count.
4. **Memory and runtime.** The pandas vs. Polars benchmark no longer keeps both 41M-row tables in RAM at once. The streaming learning curve is evaluated every few batches on a smaller sample. Scaling and random features are fitted on a sample spread over the whole training period, not on the oldest batch.
5. **Portability.** Runs locally as well as on Colab (`WORK_DIR` defaults to `./steam_work`), and pins scikit-learn so the exported models load in the web app.
6. **New Section 9** exports the models for the web app.
