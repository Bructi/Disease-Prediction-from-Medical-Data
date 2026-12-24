"""Integration tests for the versioned FastAPI disease prediction API."""

import pytest
from fastapi.testclient import TestClient

from backend.app.main import create_app
from ml.train import ALGORITHMS


@pytest.fixture(scope="module")
def client():
    app = create_app()
    with TestClient(app) as test_client:
        yield test_client


def test_health_endpoint(client):
    res = client.get("/api/v1/health")
    assert res.status_code == 200
    body = res.json()
    assert body["data"]["status"] == "ok"
    assert set(body["data"]["diseases_loaded"]) == {
        "heart",
        "diabetes",
        "breast_cancer",
    }


def test_list_diseases(client):
    res = client.get("/api/v1/diseases")
    assert res.status_code == 200
    diseases = res.json()["data"]
    assert len(diseases) == 3
    ids = {d["id"] for d in diseases}
    assert ids == {"heart", "diabetes", "breast_cancer"}
    for d in diseases:
        assert "feature_specs" in d
        assert "normal" in d["presets"]
        assert "high_risk" in d["presets"]


def test_get_benchmarks_filtered_and_not_found(client):
    res = client.get("/api/v1/benchmarks?disease=heart")
    assert res.status_code == 200
    data = res.json()["data"]
    assert data["id"] == "heart"
    assert set(data["models"].keys()) == set(ALGORITHMS)

    bad = client.get("/api/v1/benchmarks?disease=unknown")
    assert bad.status_code == 404
    assert bad.json()["error"]["code"] == "not_found"


def test_predict_all_models_consensus(client):
    diseases_res = client.get("/api/v1/diseases").json()["data"]
    heart = next(d for d in diseases_res if d["id"] == "heart")

    res = client.post(
        "/api/v1/predictions",
        json={
            "disease": "heart",
            "algorithm": "all",
            "features": heart["presets"]["high_risk"],
        },
    )
    assert res.status_code == 200
    data = res.json()["data"]
    assert data["disease"] == "heart"
    assert len(data["predictions"]) == 4
    assert 0.0 <= data["consensus"]["probability"] <= 1.0
    assert data["consensus"]["risk_tier"] in {"low", "moderate", "high"}
    assert len(data["notable_features"]) > 0


def test_predict_single_model_and_validation_errors(client):
    diseases_res = client.get("/api/v1/diseases").json()["data"]
    diabetes = next(d for d in diseases_res if d["id"] == "diabetes")

    res = client.post(
        "/api/v1/predictions",
        json={
            "disease": "diabetes",
            "algorithm": "xgboost",
            "features": diabetes["presets"]["normal"],
        },
    )
    assert res.status_code == 200
    assert len(res.json()["data"]["predictions"]) == 1

    # Missing required feature -> 422 validation_error
    incomplete = dict(diabetes["presets"]["normal"])
    incomplete.pop("glucose")
    bad_features = client.post(
        "/api/v1/predictions",
        json={"disease": "diabetes", "algorithm": "xgboost", "features": incomplete},
    )
    assert bad_features.status_code == 422
    assert bad_features.json()["error"]["code"] == "validation_error"

    # Unknown disease -> 404 not_found
    bad_disease = client.post(
        "/api/v1/predictions",
        json={"disease": "unknown", "algorithm": "xgboost", "features": {}},
    )
    assert bad_disease.status_code == 404
    assert bad_disease.json()["error"]["code"] == "not_found"


def test_sensitivity_endpoint(client):
    diseases_res = client.get("/api/v1/diseases").json()["data"]
    heart = next(d for d in diseases_res if d["id"] == "heart")

    res = client.post(
        "/api/v1/sensitivity",
        json={
            "disease": "heart",
            "feature": "age",
            "base_features": heart["presets"]["normal"],
            "steps": 11,
        },
    )
    assert res.status_code == 200
    data = res.json()["data"]
    assert data["feature"] == "age"
    assert len(data["points"]) == 11
    for pt in data["points"]:
        assert 0.0 <= pt["consensus"] <= 1.0


def test_analytics_endpoint(client):
    res = client.get("/api/v1/analytics?disease=heart&feature=age&y_feature=chol")
    assert res.status_code == 200
    data = res.json()["data"]
    assert data["disease"] == "heart"
    assert data["feature"] == "age"
    assert data["y_feature"] == "chol"
    assert len(data["kde_series"]) == 24
    assert "healthy" in data["summary_stats"]
    assert "risk" in data["summary_stats"]
    assert len(data["scatter"]["healthy"]) > 0
    assert len(data["correlations"]) == 8

    # Regression: x_feature == y_feature must not fail with duplicate column selection
    same_col = client.get("/api/v1/analytics?disease=heart&feature=age&y_feature=age")
    assert same_col.status_code == 200
    assert len(same_col.json()["data"]["scatter"]["healthy"]) > 0


def test_batch_prediction_endpoint(client):
    diseases_res = client.get("/api/v1/diseases").json()["data"]
    heart = next(d for d in diseases_res if d["id"] == "heart")

    res = client.post(
        "/api/v1/predictions/batch",
        json={
            "disease": "heart",
            "algorithm": "all",
            "rows": [heart["presets"]["normal"], heart["presets"]["high_risk"]],
        },
    )
    assert res.status_code == 200
    data = res.json()["data"]
    assert data["total_rows"] == 2
    assert len(data["results"]) == 2
    assert sum(data["tier_counts"].values()) == 2


def test_counterfactual_endpoint(client):
    diseases_res = client.get("/api/v1/diseases").json()["data"]
    diabetes = next(d for d in diseases_res if d["id"] == "diabetes")

    res = client.post(
        "/api/v1/counterfactual",
        json={"disease": "diabetes", "features": diabetes["presets"]["high_risk"]},
    )
    assert res.status_code == 200
    data = res.json()["data"]
    assert data["combined_probability"] <= data["current_probability"]
    assert len(data["suggestions"]) > 0


def test_thresholds_endpoint(client):
    res = client.get("/api/v1/thresholds?disease=heart")
    assert res.status_code == 200
    data = res.json()["data"]
    assert data["disease"] == "heart"
    assert len(data["thresholds"]) == 13
    assert len(data["models"]["xgboost"]) == 13
