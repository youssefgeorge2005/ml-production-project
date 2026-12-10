import logging

import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

from production_app.config import get_settings

logger = logging.getLogger(__name__)


def load_data() -> tuple[pd.DataFrame, pd.Series]:
    logger.info("Loading Breast Cancer dataset")

    dataset = load_breast_cancer(as_frame=True)

    X = dataset.data
    y = dataset.target

    logger.info("Dataset loaded: %s samples", len(X))

    return X, y


def split_data(
    X: pd.DataFrame,
    y: pd.Series,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    settings = get_settings()

    logger.info("Splitting dataset")

    return train_test_split(
        X,
        y,
        test_size=settings.test_size,
        random_state=settings.random_state,
        stratify=y,
    )
