from __future__ import annotations

import hashlib

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

MODEL_VERSION = "v0.1-stub"

app = FastAPI(title="ABC Credit dummy model service")


class ScoreRequest(BaseModel):
    features: dict
    session_id: str


class ScoreResponse(BaseModel):
    probability: float
    model_version: str


@app.post("/score", response_model=ScoreResponse)
def score(request: ScoreRequest) -> ScoreResponse:
    """Deterministic pseudo-random probability seeded on session_id.

    Hashing session_id (rather than random.seed) keeps the result stable across
    Python versions/processes with no shared random state to manage.
    """
    if not request.session_id:
        raise HTTPException(status_code=422, detail="session_id is required")

    digest = hashlib.sha256(request.session_id.encode()).hexdigest()
    probability = int(digest[:8], 16) / 0xFFFFFFFF
    return ScoreResponse(probability=round(probability, 4), model_version=MODEL_VERSION)
