"""HTTP scoring service: ``uvicorn fraud_screening.api:app``.

Loads the scorer written by ``fraud-screening export`` (path in ``FRAUD_SCORER``, default
``models/scorer.joblib``) once at startup and scores postings sent as JSON.
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .scorer import Scorer


class Posting(BaseModel):
    title: str | None = None
    location: str | None = Field(None, examples=["US, NY, New York"])
    department: str | None = None
    salary_range: str | None = None
    company_profile: str | None = None
    description: str | None = None
    requirements: str | None = None
    benefits: str | None = None
    telecommuting: bool = False
    has_company_logo: bool = False
    has_questions: bool = False
    employment_type: str | None = None
    required_experience: str | None = None
    required_education: str | None = None
    industry: str | None = None
    function: str | None = None


class Score(BaseModel):
    fraud_probability: float
    risk_score: float
    send_to_review: bool
    reasons: list[str]
    rules_fired: list[str]


def create_app(scorer: Scorer | None = None) -> FastAPI:
    state: dict = {"scorer": scorer}

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        if state["scorer"] is None:
            state["scorer"] = Scorer.load(os.environ.get("FRAUD_SCORER", "models/scorer.joblib"))
        yield

    app = FastAPI(title="Fake job posting screener", version="1.0", lifespan=lifespan)

    def get() -> Scorer:
        if state["scorer"] is None:
            raise HTTPException(503, "scorer not loaded")
        return state["scorer"]

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "model": get().meta}

    @app.post("/score", response_model=Score)
    def score(posting: Posting) -> dict:
        return get().score([posting.model_dump()])[0]

    @app.post("/score/batch", response_model=list[Score])
    def score_batch(postings: list[Posting]) -> list[dict]:
        if len(postings) > 1000:
            raise HTTPException(413, "send at most 1000 postings per request")
        return get().score([p.model_dump() for p in postings]) if postings else []

    return app


app = create_app()
