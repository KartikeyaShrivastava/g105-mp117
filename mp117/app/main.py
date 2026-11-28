"""FastAPI service: POST /predict and GET /health."""
import os
import time
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field, field_validator

from mp117.cleaning import normalize_level
from mp117.logging_utils import get_logger

FLUSH_LEVELS = ["first", "second", "monsoon"]
SECTIONS = ["Upper Garden", "Lower Garden", "River Side"]
FEATURES = ["worker_exp_yr", "rain_mm_week", "slope_deg", "temp_c",
            "bush_age_yr", "hours_worked", "flush", "section"]
MODEL_PATH = Path(os.environ.get("MODEL_PATH", Path(__file__).resolve().parents[1] / "models" / "model.joblib"))

logger = get_logger()
MODEL = None          # loaded once, on first use (tests can set it directly)


def get_model():
    global MODEL
    if MODEL is None:
        MODEL = joblib.load(MODEL_PATH)
    return MODEL


class PredictRequest(BaseModel):
    worker_exp_yr: float = Field(..., ge=0, le=60)
    rain_mm_week: float = Field(..., ge=0, le=1000)
    slope_deg: float = Field(..., ge=0, le=90)
    temp_c: float = Field(..., le=55)            # client rule 1: above 55 is impossible
    bush_age_yr: float = Field(..., ge=0, le=150)
    hours_worked: float = Field(..., ge=2, le=24)  # client rule 2: below 2 is a typing mistake
    flush: str
    section: Literal["Upper Garden", "Lower Garden", "River Side"]

    @field_validator("flush")
    @classmethod
    def clean_flush(cls, v):
        level = normalize_level(v, FLUSH_LEVELS)
        if level is None:
            raise ValueError("flush must be first, second or monsoon")
        return level


class PredictResponse(BaseModel):
    prediction: float


app = FastAPI(title="MP117 Tea Leaf Plucking API", version="1.0")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    start = time.perf_counter()
    row = pd.DataFrame([req.model_dump()])[FEATURES]
    pred = float(get_model().predict(row)[0])
    logger.info("prediction served", extra={"fields": {
        "event": "predict", "prediction": round(pred, 3), "section": req.section,
        "flush": req.flush, "latency_ms": round((time.perf_counter() - start) * 1000, 2)}})
    return PredictResponse(prediction=round(pred, 3))
