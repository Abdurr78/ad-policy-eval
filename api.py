"""FastAPI service that serves the deployed policy.

Run with::

    uvicorn api:app --reload
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Annotated, AsyncIterator

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

import config
from policies import Policy, load_policy

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("api")

Feature = Annotated[float, Field(strict=True, allow_inf_nan=False)]


class RecommendRequest(BaseModel):
    """A user context and how many ads to return."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [
                {"context": [0.5, -1.0, 0.2, 0.0, 1.1, -0.3, 0.4, 1.5], "top_k": 3}
            ]
        },
    )

    context: list[Feature] = Field(
        min_length=config.CONTEXT_DIM, max_length=config.CONTEXT_DIM
    )
    top_k: int = Field(default=5, ge=1, le=config.N_ITEMS, strict=True)


class RankedItem(BaseModel):
    """One ranked ad."""

    rank: int
    item_id: int
    score: float
    serve_probability: float


class RecommendResponse(BaseModel):
    """Ranked ads and the policy that produced them."""

    policy_name: str
    policy_version: str
    items: list[RankedItem]


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load the deployed policy once at start-up."""
    path = config.OUTPUT_DIR / config.BEST_POLICY_FILE
    app.state.policy = None
    try:
        app.state.policy = load_policy(path)
        logger.info("Loaded policy %s from %s", app.state.policy.name, path)
    except Exception:  # keep serving /health so the problem is visible
        logger.exception("Could not load %s. Run: python run_pipeline.py", path)
    yield


app = FastAPI(title="Ad recommendation policy", version="1.0.0", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
    """Return readable errors without echoing input (NaN is not valid JSON)."""
    errors = [
        {"field": ".".join(str(part) for part in e["loc"]), "message": e["msg"]}
        for e in exc.errors()
    ]
    return JSONResponse(status_code=422, content={"detail": errors})


def get_policy() -> Policy:
    """Return the loaded policy or fail with 503."""
    policy = getattr(app.state, "policy", None)
    if policy is None:
        raise HTTPException(
            503, "No model loaded. Run `python run_pipeline.py`, then restart."
        )
    return policy


@app.get("/health")
def health() -> dict[str, object]:
    """Liveness and model status."""
    policy = getattr(app.state, "policy", None)
    return {
        "status": "ok" if policy else "degraded",
        "model_loaded": policy is not None,
        "policy_name": policy.name if policy else None,
        "policy_version": policy.version if policy else None,
    }


@app.post("/recommend", response_model=RecommendResponse)
def recommend(request: RecommendRequest) -> RecommendResponse:
    """Rank ads for one user context."""
    policy = get_policy()
    try:
        context = np.array([request.context])
        scores = policy.scores(context)[0]
        probs = policy.action_probs(context)[0]
    except Exception as exc:
        logger.exception("Scoring failed")
        raise HTTPException(500, "Scoring failed; see server logs.") from exc
    if not np.isfinite(scores).all():
        raise HTTPException(422, "Context values are too extreme to score.")
    order = np.argsort(-scores, kind="stable")[: request.top_k]
    return RecommendResponse(
        policy_name=policy.name,
        policy_version=policy.version,
        items=[
            RankedItem(
                rank=rank,
                item_id=int(item),
                score=float(scores[item]),
                serve_probability=float(probs[item]),
            )
            for rank, item in enumerate(order, start=1)
        ],
    )
