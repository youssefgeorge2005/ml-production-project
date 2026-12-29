import pytest
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from production_app.schemas import FEATURE_NAMES


@pytest.fixture
def trained_test_model():
    dataset = load_breast_cancer(as_frame=True)
    X = dataset.data.loc[:, list(FEATURE_NAMES)]
    y = dataset.target
    model = Pipeline(
        [
            ("preprocessing", StandardScaler()),
            ("model", LogisticRegression(max_iter=1000, random_state=42)),
        ]
    )
    model.fit(X, y)
    return model


@pytest.fixture
def valid_payload():
    return {
        "mean radius": 17.99,
        "mean perimeter": 122.8,
        "mean area": 1001.0,
        "mean concavity": 0.3001,
        "mean concave points": 0.1471,
        "worst radius": 25.38,
        "worst perimeter": 184.6,
        "worst area": 2019.0,
        "worst concavity": 0.7119,
        "worst concave points": 0.2654,
    }
