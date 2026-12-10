import logging
from pathlib import Path

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

logger = logging.getLogger(__name__)


def save_model(
    pipeline: Pipeline,
    model_path: Path,
) -> None:
    model_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    joblib.dump(pipeline, model_path)

    logger.info("Model saved to %s", model_path)


def load_model(model_path: Path) -> Pipeline:
    if not model_path.exists():
        logger.error("Model file not found: %s", model_path)
        raise FileNotFoundError(f"Saved model not found: {model_path}")

    pipeline = joblib.load(model_path)

    logger.info("Model loaded from %s", model_path)

    return pipeline


def predict(
    pipeline: Pipeline,
    X: pd.DataFrame,
):
    if X.empty:
        raise ValueError("Prediction input cannot be empty")

    predictions = pipeline.predict(X)

    logger.info("Prediction completed")

    return predictions
