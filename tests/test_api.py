from fastapi.testclient import TestClient

from production_app import api
from production_app.schemas import FEATURE_NAMES

client = TestClient(api.app)


def test_health_returns_healthy_when_model_is_available(
    monkeypatch, tmp_path, trained_test_model
):
    feature_path = tmp_path / "selected_features.json"
    feature_path.write_text(
        __import__("json").dumps(list(FEATURE_NAMES)), encoding="utf-8"
    )
    monkeypatch.setattr(api, "get_model", lambda: trained_test_model)
    monkeypatch.setattr(
        api,
        "get_settings",
        lambda: type("Settings", (), {"selected_features_path": feature_path})(),
    )
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "healthy", "model_loaded": True}


def test_predict_accepts_valid_selected_features(
    monkeypatch, tmp_path, trained_test_model, valid_payload
):
    feature_path = tmp_path / "selected_features.json"
    feature_path.write_text(
        __import__("json").dumps(list(FEATURE_NAMES)), encoding="utf-8"
    )
    monkeypatch.setattr(api, "get_model", lambda: trained_test_model)
    monkeypatch.setattr(
        api,
        "get_settings",
        lambda: type("Settings", (), {"selected_features_path": feature_path})(),
    )
    response = client.post("/predict", json=valid_payload)
    assert response.status_code == 200
    assert response.json()["predicted_class"] in (0, 1)
    assert response.json()["predicted_label"] in ("malignant", "benign")


def test_predict_rejects_missing_feature(valid_payload):
    payload = valid_payload.copy()
    payload.pop("mean radius")
    assert client.post("/predict", json=payload).status_code == 422


def test_predict_rejects_extra_feature(valid_payload):
    payload = valid_payload | {"mean texture": 20.0}
    assert client.post("/predict", json=payload).status_code == 422


def test_predict_rejects_malformed_feature(valid_payload):
    payload = valid_payload | {"mean radius": "not-a-number"}
    assert client.post("/predict", json=payload).status_code == 422


def test_health_returns_503_when_model_is_missing(monkeypatch):
    def missing_model():
        raise FileNotFoundError("missing")

    monkeypatch.setattr(api, "get_model", missing_model)
    response = client.get("/health")
    assert response.status_code == 503


def test_predict_returns_503_when_model_is_missing(
    monkeypatch, tmp_path, valid_payload
):
    feature_path = tmp_path / "selected_features.json"
    feature_path.write_text(
        __import__("json").dumps(list(FEATURE_NAMES)), encoding="utf-8"
    )
    monkeypatch.setattr(
        api,
        "get_settings",
        lambda: type("Settings", (), {"selected_features_path": feature_path})(),
    )

    def missing_model():
        raise FileNotFoundError("missing")

    monkeypatch.setattr(api, "get_model", missing_model)
    response = client.post("/predict", json=valid_payload)
    assert response.status_code == 503
