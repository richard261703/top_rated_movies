from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_predict_top_rated_movie():
    payload = {
        "popularity": 85.4,
        "vote_count": 12500,
        "release_year": 1994,
        "release_month": 10,
        "original_language": "en",
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["prediction"] in [0, 1]
    assert "label" in data
    assert 0.0 <= data["probability_top_rated"] <= 1.0
    assert data["risk_level"] in ["Bajo", "Medio", "Alto"]


def test_predict_invalid_payload():
    invalid_payload = {
        "popularity": -10.0,
        "vote_count": 500,
        "release_year": 2020,
        "release_month": 15,
        "original_language": "en",
    }
    response = client.post("/predict", json=invalid_payload)
    assert response.status_code == 422
