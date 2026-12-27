import logging

import pandas as pd
from fastapi import FastAPI, HTTPException

from production_app.model_service import get_model, predict
from production_app.schemas import (
    FEATURE_NAMES,
    HealthResponse,
    PredictionRequest,
    PredictionResponse,
)

logger = logging.getLogger(__name__)

app = FastAPI(
    title="Breast Cancer Prediction API",
    description="API for predicting breast cancer classes using a saved ML pipeline.",
    version="1.0.0",
)


@app.get(
    "/health",
    response_model=HealthResponse,
)
def health_check():
    try:
        get_model()

        return HealthResponse(
            status="healthy",
            model_loaded=True,
        )

    except Exception:
        logger.exception("Health check failed")

        raise HTTPException(
            status_code=503,
            detail="Service is unhealthy. Model is unavailable.",
        )


@app.post(
    "/predict",
    response_model=PredictionResponse,
)
def predict_endpoint(request: PredictionRequest):
    try:
        features = pd.DataFrame(
            [request.model_dump(by_alias=True)],
            columns=FEATURE_NAMES,
        )

        model = get_model()

        prediction = predict(model, features)

        predicted_class = int(prediction[0])

        labels = {
            0: "malignant",
            1: "benign",
        }

        predicted_label = labels[predicted_class]

        return PredictionResponse(
            predicted_class=predicted_class,
            predicted_label=predicted_label,
        )

    except FileNotFoundError:
        logger.exception("Model artifact is unavailable")

        raise HTTPException(
            status_code=503,
            detail="Prediction service is unavailable.",
        )

    except Exception:
        logger.exception("Prediction failed")

        raise HTTPException(
            status_code=500,
            detail="An internal prediction error occurred.",
        )
