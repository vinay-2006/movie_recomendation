"""
Integration and API Tests using FastAPI TestClient.
Tests all endpoints, onboarding, rating submissions, and recommendation workflows.
"""

import pytest
from fastapi.testclient import TestClient
from backend.app.main import app

client = TestClient(app)


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "HEALTHY"
    assert data["models_loaded"] is True
    assert data["database"] == "CONNECTED"


def test_root_endpoint():
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert data["models_ready"] is True


def test_list_movies_pagination():
    response = client.get("/api/v1/movies?page=1&page_size=10")
    assert response.status_code == 200
    data = response.json()
    assert data["total"] == 9742
    assert len(data["items"]) == 10
    assert data["page"] == 1


def test_movie_search_and_filter():
    response = client.get("/api/v1/movies?query=Matrix")
    assert response.status_code == 200
    data = response.json()
    assert any("Matrix" in item["clean_title"] for item in data["items"])

    response_genre = client.get("/api/v1/movies?genre=Animation&page_size=5")
    assert response_genre.status_code == 200
    data_g = response_genre.json()
    assert all("Animation" in item["genres"] for item in data_g["items"])


def test_single_movie_detail():
    response = client.get("/api/v1/movies/1")
    assert response.status_code == 200
    data = response.json()
    assert data["movieId"] == 1
    assert "Toy Story" in data["clean_title"]


def test_similar_movies_content_retrieval():
    response = client.get("/api/v1/movies/1/similar?top_n=5")
    assert response.status_code == 200
    data = response.json()
    assert len(data) == 5
    for item in data:
        assert "movie" in item
        assert "similarity_score" in item
        assert 0.0 <= item["similarity_score"] <= 1.0


def test_list_users():
    response = client.get("/api/v1/users")
    assert response.status_code == 200
    users = response.json()
    assert len(users) >= 4
    # User 1 demo must be present
    assert any(u["id"] == 1 for u in users)


def test_personalized_user_recommendations():
    # User 1
    response = client.get("/api/v1/recommendations/users/1?top_n=10&mode=hybrid")
    assert response.status_code == 200
    data = response.json()
    assert data["user_id"] == 1
    assert len(data["recommendations"]) == 10

    for rec in data["recommendations"]:
        assert "movie_id" in rec
        assert "clean_title" in rec
        assert 0.0 <= rec["recommendation_score"] <= 1.0
        exp = rec["explanation"]
        assert exp["rationale"] != ""
        assert exp["collaborative_weight"] > 0


def test_recommendations_from_selected_movies():
    payload = {
        "ratings": {1: 5.0, 588: 4.5, 364: 5.0},  # Toy Story, Aladdin, Lion King
        "top_n": 5,
        "alpha": 0.6,
    }
    response = client.post("/api/v1/recommendations/from-movies", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert len(data["recommendations"]) == 5
    # Input movies must be excluded
    rec_ids = {r["movie_id"] for r in data["recommendations"]}
    assert not rec_ids.intersection({1, 588, 364})


def test_new_user_onboarding_and_subsequent_recommendation():
    username = f"test_user_{int(pytest.importorskip('time').time())}"
    payload = {
        "username": username,
        "ratings": {
            2571: 5.0,  # Matrix
            296: 5.0,   # Pulp Fiction
            50: 4.5,    # Usual Suspects
        },
    }
    response = client.post("/api/v1/users/onboarding", json=payload)
    assert response.status_code == 200
    data = response.json()
    new_user_id = data["user_id"]
    assert new_user_id >= 1000

    # Retrieve recommendations for this newly onboarded user
    rec_resp = client.get(f"/api/v1/recommendations/users/{new_user_id}?top_n=5")
    assert rec_resp.status_code == 200
    rec_data = rec_resp.json()
    assert len(rec_data["recommendations"]) == 5
    # Rated movies must not appear
    for r in rec_data["recommendations"]:
        assert r["movie_id"] not in {2571, 296, 50}


def test_user_rating_submission():
    # Submit rating for movie 32 (Twelve Monkeys)
    payload = {"movie_id": 32, "rating": 4.5}
    response = client.post("/api/v1/users/1000/ratings", json=payload)
    assert response.status_code == 200

    # Verify rating exists in history
    history_resp = client.get("/api/v1/users/1000/ratings")
    assert history_resp.status_code == 200
    history = history_resp.json()
    assert any(h["movie_id"] == 32 and h["rating"] == 4.5 for h in history)


def test_model_status_and_evaluation_endpoints():
    status_resp = client.get("/api/v1/models/status")
    assert status_resp.status_code == 200
    status_data = status_resp.json()
    assert status_data["status"] == "READY"
    assert status_data["content_model_loaded"] is True
    assert status_data["collab_model_loaded"] is True

    eval_resp = client.get("/api/v1/models/evaluation")
    assert eval_resp.status_code == 200
    eval_data = eval_resp.json()
    assert "rating_prediction" in eval_data
    assert "ranking_evaluation" in eval_data
    assert eval_data["rating_prediction"]["rmse"] < 1.0


def test_admin_retrain_authentication():
    # Request without key must fail
    res = client.post("/api/v1/models/train?epochs=1")
    assert res.status_code == 422 or res.status_code == 403

    # Request with invalid key must return 403
    res_bad = client.post("/api/v1/models/train?epochs=1", headers={"x-admin-key": "wrong_key"})
    assert res_bad.status_code == 403
