import json

from sklearn.datasets import load_breast_cancer

from production_app.feature_selection import select_features
from production_app.model_service import (
    load_model,
    load_selected_features,
    predict,
    save_model,
    save_selected_features,
)
from production_app.schemas import FEATURE_NAMES
from production_app.training import train_model


def test_selected_model_artifact_loads_and_predicts_without_retraining(tmp_path):
    dataset = load_breast_cancer(as_frame=True)
    X, y = dataset.data, dataset.target
    selected = list(FEATURE_NAMES)
    pipeline = train_model(X[selected].iloc[:450], y.iloc[:450])

    model_path = tmp_path / "model.joblib"
    features_path = tmp_path / "selected_features.json"
    save_model(pipeline, model_path)
    save_selected_features(selected, features_path)

    loaded_pipeline = load_model(model_path)
    loaded_features = load_selected_features(features_path)
    predictions = predict(loaded_pipeline, X[selected].iloc[450:455])

    assert len(loaded_features) == 10
    assert list(loaded_pipeline.feature_names_in_) == loaded_features
    assert len(predictions) == 5


def test_feature_selection_uses_training_data_columns():
    dataset = load_breast_cancer(as_frame=True)
    X, y = dataset.data, dataset.target
    selected = select_features(X.iloc[:450], y.iloc[:450], k=10)
    assert len(selected) == 10
    assert set(selected).issubset(X.columns)


def test_selected_features_json_is_readable(tmp_path):
    path = tmp_path / "selected_features.json"
    save_selected_features(list(FEATURE_NAMES), path)
    assert json.loads(path.read_text(encoding="utf-8")) == list(FEATURE_NAMES)


def test_cli_prediction_workflow_loads_saved_artifacts(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from production_app import main

    dataset = load_breast_cancer(as_frame=True)
    X, y = dataset.data, dataset.target
    selected = list(FEATURE_NAMES)
    pipeline = train_model(X[selected].iloc[:450], y.iloc[:450])
    model_path = tmp_path / "model.joblib"
    features_path = tmp_path / "selected_features.json"
    save_model(pipeline, model_path)
    save_selected_features(selected, features_path)

    monkeypatch.setattr(
        main,
        "get_settings",
        lambda: SimpleNamespace(
            model_path=model_path,
            selected_features_path=features_path,
        ),
    )
    predictions = main.predict_workflow(X.iloc[[450]])

    assert len(predictions) == 1
    assert int(predictions[0]) in (0, 1)
