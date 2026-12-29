import json
import logging
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

from production_app.config import get_settings

logger = logging.getLogger(__name__)


def save_model(pipeline: Pipeline, model_path: Path) -> None:
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_path)
    logger.info("Model saved to %s", model_path)


def load_model(model_path: Path) -> Pipeline:
    if not model_path.exists():
        logger.error("Model file not found: %s", model_path)
        raise FileNotFoundError("Saved model artifact is missing")
    pipeline = joblib.load(model_path)
    logger.info("Model loaded from %s", model_path)
    return pipeline


def save_selected_features(features: list[str], features_path: Path) -> None:
    features_path.parent.mkdir(parents=True, exist_ok=True)
    features_path.write_text(json.dumps(features, indent=4), encoding="utf-8")
    logger.info("Selected feature list saved to %s", features_path)


def load_selected_features(features_path: Path) -> list[str]:
    if not features_path.exists():
        logger.error("Selected feature list not found: %s", features_path)
        raise FileNotFoundError("Selected feature list is missing")
    return json.loads(features_path.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def get_model() -> Pipeline:
    return load_model(get_settings().model_path)


def predict(pipeline: Pipeline, X: pd.DataFrame):
    if X.empty:
        raise ValueError("Prediction input cannot be empty")
    predictions = pipeline.predict(X)
    logger.info("Prediction completed")
    return predictions
