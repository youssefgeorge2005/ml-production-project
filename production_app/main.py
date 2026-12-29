import logging

import pandas as pd

from production_app.config import get_settings
from production_app.data import load_data, split_data
from production_app.evaluation import evaluate_model
from production_app.feature_selection import select_features
from production_app.model_service import (
    load_model,
    load_selected_features,
    predict,
    save_model,
    save_selected_features,
)
from production_app.training import train_model

logger = logging.getLogger(__name__)


def train_workflow() -> dict:
    logger.info("Training workflow started")
    X, y = load_data()
    X_train, X_test, y_train, y_test = split_data(X, y)

    # Baseline: train and evaluate using all original features.
    baseline_pipeline = train_model(X_train, y_train)
    baseline_predictions = predict(baseline_pipeline, X_test)
    baseline_results = evaluate_model(y_test, baseline_predictions)

    # Feature selection is fitted on training data only (no test-data leakage).
    selected_features = select_features(X_train, y_train, k=10)
    logger.info("Selected %s of %s features", len(selected_features), X.shape[1])
    logger.info("Selected features: %s", selected_features)

    selected_pipeline = train_model(X_train[selected_features], y_train)
    selected_predictions = predict(selected_pipeline, X_test[selected_features])
    selected_results = evaluate_model(y_test, selected_predictions)

    results = {
        "baseline": baseline_results,
        "selected": selected_results,
        "original_feature_count": int(X.shape[1]),
        "selected_feature_count": len(selected_features),
        "selected_features": selected_features,
    }
    for model_name in ("baseline", "selected"):
        for metric, value in results[model_name].items():
            if metric != "classification_report":
                logger.info("%s %s: %s", model_name, metric, value)

    settings = get_settings()
    save_model(selected_pipeline, settings.model_path)
    save_selected_features(selected_features, settings.selected_features_path)
    logger.info("Training workflow completed")
    return results


def predict_workflow(X: pd.DataFrame):
    settings = get_settings()
    logger.info("Prediction workflow started")
    pipeline = load_model(settings.model_path)
    selected_features = load_selected_features(settings.selected_features_path)
    missing_features = set(selected_features) - set(X.columns)
    if missing_features:
        raise ValueError(f"Missing selected features: {sorted(missing_features)}")
    predictions = predict(pipeline, X[selected_features])
    logger.info("Prediction workflow completed")
    return predictions
