"""FastAPI service for lead conversion prediction and explanation."""

import logging
from contextlib import asynccontextmanager
from typing import Literal, Optional

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

from config import (
    API_HOST,
    API_PORT,
    CONFIDENCE_HIGH_THRESHOLD,
    CONFIDENCE_MEDIUM_THRESHOLD,
    EXPLANATION_HIGH_THRESHOLD,
    EXPLANATION_MEDIUM_THRESHOLD,
    EXPLANATION_SIGNAL_THRESHOLDS,
    MODEL_PATH,
    RISK_LOW_THRESHOLD,
    RISK_MEDIUM_THRESHOLD,
    TOP_K_FEATURES,
)

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

artifact: dict | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model artifact on startup and validate required keys."""
    global artifact
    try:
        artifact = joblib.load(MODEL_PATH)
        required_keys = {"model", "model_name", "feature_columns", "scaler"}
        missing = required_keys - set(artifact.keys())
        if missing:
            raise ValueError(f"Model artifact missing keys: {missing}")
        logger.info(
            "Loaded model: %s (%d features: %s)",
            artifact.get("model_name"),
            len(artifact.get("feature_columns", [])),
            artifact.get("feature_columns"),
        )
    except FileNotFoundError as exc:
        logger.error("model.pkl not found — run train.py first")
        raise RuntimeError("Model artifact missing. Run: python train.py") from exc
    except (ValueError, KeyError) as exc:
        logger.error("Invalid model artifact: %s", exc)
        raise RuntimeError("Model artifact is invalid. Retrain with: python train.py") from exc
    yield


app = FastAPI(
    title="Lead Conversion Prediction API",
    description=f"Predicts conversion using top {TOP_K_FEATURES} engineered features.",
    version="1.2.0",
    lifespan=lifespan,
)


class PredictionInput(BaseModel):
    """Request body for /predict — exactly the top 8 features by importance."""

    evaluation_events: int = Field(..., ge=0, description="Evaluation funnel stage events")
    time_spent_minutes: float = Field(..., ge=0, description="Total time on site (minutes)")
    return_visits: int = Field(..., ge=0, description="Return visitor interactions")
    max_session_duration: float = Field(..., ge=0, description="Longest session (seconds)")
    total_interactions: int = Field(..., ge=0, description="Total interaction count")
    avg_session_duration: float = Field(..., ge=0, description="Mean session duration (seconds)")
    session_count: int = Field(..., ge=0, description="Number of sessions")
    contact_form_submits: int = Field(..., ge=0, description="Contact form submissions")
    lead_id: Optional[str] = Field(None, max_length=50, description="Optional lead identifier")

    @field_validator("time_spent_minutes", "max_session_duration", "avg_session_duration")
    @classmethod
    def validate_non_negative_float(cls, value: float) -> float:
        """Ensure duration fields are finite and non-negative."""
        if value != value:  # NaN check
            raise ValueError("Duration must be a valid number")
        return value


class PredictionOutput(BaseModel):
    """Response body for /predict."""

    lead_id: Optional[str] = None
    conversion_probability: float
    confidence: Literal["high", "medium", "low"]
    risk_level: Literal["low", "medium", "high"]


class ExplanationInput(BaseModel):
    """Request body for /explain."""

    conversion_probability: float = Field(..., ge=0, le=1)
    evaluation_events: int = Field(0, ge=0)
    session_count: int = Field(0, ge=0)
    total_interactions: int = Field(0, ge=0)
    contact_form_submits: int = Field(0, ge=0)
    return_visits: int = Field(0, ge=0)
    time_spent_minutes: float = Field(0, ge=0)


class ExplanationOutput(BaseModel):
    """Response body for /explain."""

    summary: str


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    """Return clear validation errors for malformed API requests."""
    logger.warning("Validation error on %s: %s", request.url.path, exc.errors())
    return JSONResponse(status_code=422, content={"detail": exc.errors()})


def get_confidence(probability: float) -> Literal["high", "medium", "low"]:
    """Map probability to confidence tier using configured thresholds."""
    if probability >= CONFIDENCE_HIGH_THRESHOLD:
        return "high"
    if probability >= CONFIDENCE_MEDIUM_THRESHOLD:
        return "medium"
    return "low"


def get_risk_level(probability: float) -> Literal["low", "medium", "high"]:
    """Map probability to sales risk tier using configured thresholds."""
    if probability >= RISK_LOW_THRESHOLD:
        return "low"
    if probability >= RISK_MEDIUM_THRESHOLD:
        return "medium"
    return "high"


def run_prediction(input_data: PredictionInput) -> float:
    """Transform validated input and return conversion probability."""
    if artifact is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    feature_columns = artifact["feature_columns"]
    row = {col: getattr(input_data, col) for col in feature_columns}
    features = pd.DataFrame([row])[feature_columns].values

    if artifact.get("uses_scaling"):
        features = artifact["scaler"].transform(features)

    try:
        probability = float(artifact["model"].predict_proba(features)[0][1])
    except (IndexError, AttributeError) as exc:
        logger.exception("Model inference failed")
        raise HTTPException(status_code=500, detail="Model inference failed") from exc

    return probability


def generate_explanation(data: ExplanationInput) -> str:
    """Build a rule-based explanation from top engagement signals."""
    thresholds = EXPLANATION_SIGNAL_THRESHOLDS
    signals: list[str] = []

    if data.contact_form_submits > 0:
        signals.append("submitted a contact form")
    if data.evaluation_events >= thresholds["evaluation_events"]:
        signals.append("reached evaluation-stage funnel steps")
    if data.session_count >= thresholds["session_count"]:
        signals.append("returned for multiple sessions")
    if data.return_visits >= thresholds["return_visits"]:
        signals.append("showed repeat visit behavior")
    if data.total_interactions >= thresholds["total_interactions"]:
        signals.append("explored extensively across the site")
    if data.time_spent_minutes >= thresholds["time_spent_minutes"]:
        signals.append("spent significant time on site")

    prob = data.conversion_probability
    if prob >= EXPLANATION_HIGH_THRESHOLD:
        tone = "high purchase intent"
    elif prob >= EXPLANATION_MEDIUM_THRESHOLD:
        tone = "moderate conversion potential"
    else:
        tone = "early-stage engagement"

    if signals:
        engagement = "strong" if prob >= CONFIDENCE_HIGH_THRESHOLD else "developing"
        return (
            f"This lead demonstrates {tone}. Key signals include: {', '.join(signals)}. "
            f"Engagement metrics indicate {engagement} product interest."
        )

    return (
        f"This lead shows {tone} with limited high-intent actions so far. "
        "Recommend nurturing with case studies and targeted outreach before sales contact."
    )


@app.get("/")
async def health_check() -> dict:
    """Return service health status and loaded model metadata."""
    return {
        "status": "healthy",
        "model_loaded": artifact is not None,
        "model_name": artifact.get("model_name") if artifact else None,
        "features": artifact.get("feature_columns") if artifact else [],
        "endpoints": ["/predict", "/explain", "/docs"],
    }


@app.post("/predict", response_model=PredictionOutput)
async def predict(input_data: PredictionInput) -> PredictionOutput:
    """Predict lead conversion probability using top 8 features."""
    try:
        probability = run_prediction(input_data)
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Prediction failed")
        raise HTTPException(status_code=500, detail="Prediction failed") from exc

    return PredictionOutput(
        lead_id=input_data.lead_id,
        conversion_probability=round(probability, 2),
        confidence=get_confidence(probability),
        risk_level=get_risk_level(probability),
    )


@app.post("/explain", response_model=ExplanationOutput)
async def explain(input_data: ExplanationInput) -> ExplanationOutput:
    """Generate a human-readable explanation for a conversion prediction."""
    try:
        summary = generate_explanation(input_data)
    except Exception as exc:
        logger.exception("Explanation failed")
        raise HTTPException(status_code=500, detail="Explanation failed") from exc

    return ExplanationOutput(summary=summary)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host=API_HOST, port=API_PORT, reload=True)
