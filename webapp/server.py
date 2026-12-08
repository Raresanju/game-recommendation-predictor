"""Web server for the Steam game-recommendation models.

    cd webapp && ../.venv/bin/uvicorn server:app --port 8000      (then open http://127.0.0.1:8000)

API docs are generated automatically at /docs.
"""
from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from model_service import HERE, ModelService, find_artifacts

ART = find_artifacts()

svc: ModelService | None = None


@asynccontextmanager
async def lifespan(_app):
    global svc
    svc = ModelService(ART)
    p = svc.parity
    print(f"[models] loaded from {svc.art} | data: {svc.meta['data_label']} | "
          f"parity check {'PASSED' if p['passed'] else 'FAILED'} "
          f"(existing players: {p['existing_players']['rows_exact']:.0%} rows exact, "
          f"new players: max feature diff {p['new_players']['max_feature_diff']:.1e})")
    if svc.version_warning:
        print("[models] WARNING:", svc.version_warning)
    yield


app = FastAPI(title="Game Recommendation Predictor",
              description="Live predictions from the KNN, Perceptron and SVM models trained in Steam_BigData_Project.ipynb.",
              version="1.0", lifespan=lifespan)


class ExistingRequest(BaseModel):
    user_id: int
    app_id: int
    hours: Optional[float] = Field(None, ge=0, le=100_000, description="hours played; empty = the game's typical playtime")


class NewRequest(BaseModel):
    app_id: int
    hours: Optional[float] = Field(None, ge=0, le=100_000)
    prior_reviews: int = Field(0, ge=0, le=100_000, description="games this player reviewed before")
    prior_recommended: int = Field(0, ge=0, le=100_000, description="how many of those they recommended")


def _not_found(e: KeyError):
    raise HTTPException(status_code=404, detail=str(e.args[0]) if e.args else "not found")


@app.get("/api/meta")
def meta():
    return svc.public_meta()


@app.get("/api/results")
def results():
    return svc.results


@app.get("/api/games/search")
def search(q: str = "", limit: int = Query(12, ge=1, le=50)):
    return svc.search_games(q, limit)


@app.get("/api/games/{app_id}")
def game(app_id: int):
    card = svc.game_card(app_id)
    if card is None:
        raise HTTPException(404, f"game {app_id} is unknown")
    return {**card, "similar": svc.similar_games(app_id)}


@app.get("/api/users/sample")
def users_sample(n: int = Query(12, ge=1, le=50), seed: Optional[int] = None):
    return svc.sample_users(n, seed)


@app.get("/api/users/{user_id}")
def user(user_id: int):
    s = svc.user_summary(user_id)
    if s is None:
        raise HTTPException(404, f"user {user_id} is not in the trained player set")
    return s


@app.post("/api/predict/existing")
def predict_existing(req: ExistingRequest):
    try:
        out = svc.predict_existing(req.user_id, req.app_id, req.hours)
        out["curve"] = svc.hours_curve(req.user_id, req.app_id, "existing")
        return out
    except KeyError as e:
        _not_found(e)


@app.post("/api/predict/new")
def predict_new(req: NewRequest):
    if req.prior_recommended > req.prior_reviews:
        raise HTTPException(422, "prior_recommended cannot be larger than prior_reviews")
    try:
        out = svc.predict_new(req.app_id, req.hours, req.prior_reviews, req.prior_recommended)
        out["curve"] = svc.hours_curve(None, req.app_id, "new", req.prior_reviews, req.prior_recommended)
        return out
    except KeyError as e:
        _not_found(e)


@app.get("/api/recommend/{user_id}")
def recommend(user_id: int, n: int = Query(10, ge=1, le=30)):
    try:
        return svc.recommend(user_id, n)
    except KeyError as e:
        _not_found(e)


@app.get("/api/clusters")
def clusters():
    return svc.cluster_map()


@app.get("/api/health")
def health():
    return {"status": "ok", "parity_passed": svc.parity["passed"], "data": svc.meta["data_label"], "demo": svc.is_demo}


@app.get("/")
def index():
    return FileResponse(HERE / "static" / "index.html")


app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")
app.mount("/figures", StaticFiles(directory=ART / "figures"), name="figures")
