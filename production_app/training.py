import logging

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from production_app.config import get_settings
from production_app.preprocessing import create_preprocessor

logger = logging.getLogger(__name__)


def create_pipeline() -> Pipeline:
    settings = get_settings()

    return Pipeline(
        steps=[
            ("preprocessing", create_preprocessor()),
            (
                "model",
                LogisticRegression(
                    max_iter=1000,
                    random_state=settings.random_state,
                ),
            ),
        ]
    )


def train_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> Pipeline:
    logger.info("Starting model training")

    pipeline = create_pipeline()

    pipeline.fit(X_train, y_train)

    logger.info("Model training completed")

    return pipeline
