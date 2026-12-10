import logging

import pandas as pd

from production_app.config import get_settings
from production_app.data import load_data, split_data
from production_app.evaluation import evaluate_model
from production_app.model_service import (
    load_model,
    predict,
    save_model,
)
from production_app.training import train_model

logger = logging.getLogger(__name__)


def train_workflow() -> dict:
    logger.info("Training workflow started")

    X, y = load_data()

    X_train, X_test, y_train, y_test = split_data(X, y)

    pipeline = train_model(X_train, y_train)

    predictions = predict(pipeline, X_test)

    results = evaluate_model(y_test, predictions)

    for metric, value in results.items():
        logger.info("%s: %s", metric, value)

    settings = get_settings()

    save_model(pipeline, settings.model_path)

    logger.info("Training workflow completed")

    return results


def predict_workflow(X: pd.DataFrame):
    settings = get_settings()

    logger.info("Prediction workflow started")

    pipeline = load_model(settings.model_path)

    predictions = predict(pipeline, X)

    logger.info("Prediction workflow completed")

    return predictions
