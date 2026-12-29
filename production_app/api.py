import logging

import pandas as pd
from fastapi import FastAPI, HTTPException

from production_app.config import get_settings
from production_app.model_service import (
    get_model,
    load_selected_features,
    predict,
)
from production_app.schemas import (
    FEATURE_NAMES,
    HealthResponse,
    PredictionRequest,
    PredictionResponse,
)

logger = logging.getLogger(__name__)
app = FastAPI(
    title="Breast Cancer Prediction API",
    description="Prediction API using a saved, reduced-feature ML pipeline.",
    version="2.0.0",
)


def validate_model_features(model, selected_features: list[str]) -> None:
    if tuple(selected_features) != FEATURE_NAMES:
        raise ValueError("Saved feature list does not match the API schema")
    model_features = getattr(model, "feature_names_in_", None)
    if model_features is None or tuple(model_features) != tuple(selected_features):
        raise ValueError("Saved model input features do not match the feature list")


@app.get("/health", response_model=HealthResponse)
def health_check():
    try:
        model = get_model()
        selected_features = load_selected_features(
            get_settings().selected_features_path
        )
        validate_model_features(model, selected_features)
        return HealthResponse(status="healthy", model_loaded=True)
    except Exception:
        logger.exception("Health check failed")
        raise HTTPException(
            status_code=503,
            detail="Service is unhealthy. Model is unavailable.",
        ) from None


@app.post("/predict", response_model=PredictionResponse)
def predict_endpoint(request: PredictionRequest):
    try:
        selected_features = load_selected_features(
            get_settings().selected_features_path
        )
        model = get_model()
        validate_model_features(model, selected_features)

        features = pd.DataFrame(
            [request.model_dump(by_alias=True)],
            columns=FEATURE_NAMES,
        )
        prediction = predict(model, features)
        predicted_class = int(prediction[0])
        labels = {0: "malignant", 1: "benign"}
        return PredictionResponse(
            predicted_class=predicted_class,
            predicted_label=labels[predicted_class],
        )
    except FileNotFoundError:
        logger.exception("Model artifact or feature list is unavailable")
        raise HTTPException(
            status_code=503,
            detail="Prediction service is unavailable.",
        ) from None
    except Exception:
        logger.exception("Prediction failed")
        raise HTTPException(
            status_code=500,
            detail="An internal prediction error occurred.",
        ) from None
