"""FastAPI service.  Run from the repo root:

    uvicorn serving.app:app --port 8000
"""
import logging
import threading
import time
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from serving.inference import Scorer, ScoringError
from serving.schemas import HealthResponse, PredictionResponse, Transaction
from src.config import FEATURES

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("fraud-api")

counters = {"requests": 0, "errors": 0, "fallbacks": 0}
lock = threading.Lock()


@asynccontextmanager
async def lifespan(app):
    # Models are loaded once at start-up, not on every request
    app.state.scorer = Scorer()
    logger.info("Models loaded (version %s)", app.state.scorer.model_version)
    yield


app = FastAPI(title="Fraud Detection API", version="1.0.0", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def validation_error_handler(request: Request, exc: RequestValidationError):
    """Return a short 422 error. The default handler echoes the bad input back,
    which crashes when the input is NaN or Infinity."""
    errors = []
    for e in exc.errors():
        field = ".".join(str(part) for part in e["loc"] if part != "body")
        errors.append({"field": field or "body", "message": e["msg"]})
    with lock:
        counters["errors"] += 1
    return JSONResponse(status_code=422, content={"detail": errors})


@app.get("/health", response_model=HealthResponse)
def health():
    scorer = app.state.scorer
    return HealthResponse(
        status="ok",
        model_version=scorer.model_version,
        models_loaded=["lightgbm", "logistic_regression_fallback"],
        **counters,
    )


@app.post("/predict", response_model=PredictionResponse)
def predict(transaction: Transaction):
    # Malformed payloads never reach this function: FastAPI returns HTTP 422
    start = time.perf_counter()
    scorer = app.state.scorer
    with lock:
        counters["requests"] += 1

    payload = transaction.model_dump()
    row = pd.DataFrame([{name: payload[name] for name in FEATURES}])

    try:
        result = scorer.score(row).iloc[0]
    except ScoringError as error:
        with lock:
            counters["errors"] += 1
        logger.error("Scoring failed: %s", error)
        raise HTTPException(status_code=503, detail="Scoring is temporarily unavailable.")

    warnings = []
    n_outside = int(scorer.count_out_of_range(row).iloc[0])
    if n_outside > 0:
        warnings.append(str(n_outside) + " feature(s) outside the training range")

    if result["fallback_used"]:
        with lock:
            counters["fallbacks"] += 1

    logger.debug("scored in %.2f ms", (time.perf_counter() - start) * 1000)
    return PredictionResponse(
        transaction_id=payload["transaction_id"],
        fraud_probability=float(result["fraud_probability"]),
        is_fraud=bool(result["is_fraud"]),
        threshold=float(result["threshold"]),
        model_version=scorer.model_version,
        model_used=result["model_used"],
        fallback_used=bool(result["fallback_used"]),
        warnings=warnings,
    )
