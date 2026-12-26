"""Project 09 (Part 2) - FastAPI model serving
===========================================
Endpoints:
  GET  /health   -> service + model status
  GET  /sample   -> a sample input row from metadata
  GET  /metrics  -> model metrics + request/prediction counters + uptime
  POST /predict  -> {"features": [30 floats]} -> {"prediction", "label", "probability_malignant"}

Run:
  python train.py
  uvicorn app:app --reload --port 8000
  open http://127.0.0.1:8000/docs
"""

import json
import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List

import joblib
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "model.joblib"
META_PATH = ROOT / "models" / "metadata.json"

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("ml-api")

# global in-memory state (simple demo; use a DB/Redis in production)
state = {
    "model": None,
    "metadata": None,
    "request_count": 0,
    "prediction_count": 0,
    "start_time": time.time(),
}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup: load the model once. Shutdown: nothing to clean up here."""
    if not MODEL_PATH.exists() or not META_PATH.exists():
        raise RuntimeError("Model files not found. Run 'python train.py' first.")
    state["model"] = joblib.load(MODEL_PATH)
    state["metadata"] = json.loads(META_PATH.read_text(encoding="utf-8"))
    state["start_time"] = time.time()
    logger.info("Model loaded | metrics=%s", state["metadata"].get("metrics"))
    yield
    logger.info("API shutting down")


app = FastAPI(
    title="Breast Cancer Classifier API",
    version="1.0.0",
    description="RandomForest model served with FastAPI (Project 09 - MLOps).",
    lifespan=lifespan,
)


# ------------------------------------------------------------
# REQUEST / RESPONSE SCHEMAS (Pydantic validation)
# ------------------------------------------------------------
class PredictRequest(BaseModel):
    features: List[float] = Field(..., description="30 numeric features in the training order")


class PredictResponse(BaseModel):
    prediction: int
    label: str
    probability_malignant: float


# ------------------------------------------------------------
# LOGGING MIDDLEWARE (counts requests + latency)
# ------------------------------------------------------------
@app.middleware("http")
async def log_requests(request: Request, call_next):
    state["request_count"] += 1
    start = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - start) * 1000
    logger.info("%s %s -> %s (%.1f ms)", request.method, request.url.path,
                response.status_code, elapsed_ms)
    return response


# ------------------------------------------------------------
# ENDPOINTS
# ------------------------------------------------------------
@app.get("/")
def root():
    return {"message": "Breast Cancer Classifier API", "docs": "/docs", "health": "/health"}


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": state["model"] is not None}


@app.get("/sample")
def sample():
    meta = state["metadata"]
    if meta is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return {
        "features": meta["sample_input"],
        "feature_names": meta["feature_names"],
        "expected_label": meta["target_names"][meta["sample_expected"]],
    }


@app.get("/metrics")
def metrics():
    meta = state["metadata"] or {}
    return {
        "model_metrics": meta.get("metrics", {}),
        "request_count": state["request_count"],
        "prediction_count": state["prediction_count"],
        "uptime_seconds": round(time.time() - state["start_time"], 1),
    }


@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest):
    meta = state["metadata"]
    model = state["model"]
    if meta is None or model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    expected = len(meta["feature_names"])
    if len(payload.features) != expected:
        raise HTTPException(
            status_code=422,
            detail=f"Expected {expected} features, got {len(payload.features)}",
        )

    try:
        pred = int(model.predict([payload.features])[0])
        proba = model.predict_proba([payload.features])[0]
    except Exception as exc:  # never leak raw internals to the client
        logger.exception("Prediction failed")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}")

    state["prediction_count"] += 1
    label = meta["target_names"][pred]
    # probability of class 0 (malignant) regardless of class ordering
    classes = list(model.classes_)
    malignant_index = classes.index(0) if 0 in classes else 0
    return PredictResponse(
        prediction=pred,
        label=label,
        probability_malignant=round(float(proba[malignant_index]), 4),
    )
