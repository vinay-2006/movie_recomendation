"""
Unit tests for Content-Based, Collaborative Filtering, and Hybrid Recommendation Models.
Includes critical verification that missing artifacts raise ModelUnavailableError
rather than silently returning static recommendations.
"""

from pathlib import Path
import pandas as pd
import pytest
import torch

from ml.collaborative_model import CollaborativeRecommender, MatrixFactorizationNet
from ml.content_model import ContentRecommender
from ml.hybrid_model import HybridRecommender, ModelUnavailableError


@pytest.fixture(scope="module")
def movies_df():
    return pd.read_csv("data/processed/movies_processed.csv")


@pytest.fixture(scope="module")
def content_model(movies_df):
    model = ContentRecommender(artifacts_dir="artifacts/content_model")
    model.load(movies_df)
    return model


@pytest.fixture(scope="module")
def collab_model():
    model = CollaborativeRecommender(artifacts_dir="artifacts/collaborative_model")
    model.load()
    return model


@pytest.fixture(scope="module")
def hybrid_recommender(content_model, collab_model, movies_df):
    recommender = HybridRecommender(
        content_model=content_model,
        collab_model=collab_model,
        artifacts_dir="artifacts/hybrid_model",
        default_alpha=0.65,
    )
    recommender.load_catalog(movies_df)
    return recommender


def test_content_model_similar_movies(content_model):
    # Toy Story is movieId 1
    similar = content_model.get_similar_movies(movie_id=1, top_n=5)
    assert len(similar) == 5
    # Ensure excluded movie is not in results
    assert all(r["movie_id"] != 1 for r in similar)
    # Scores must be sorted descending and within [0, 1]
    scores = [r["similarity_score"] for r in similar]
    assert scores == sorted(scores, reverse=True)
    assert all(0.0 <= s <= 1.0 for s in scores)


def test_content_model_profile_recommendation(content_model):
    # User likes Animation / Adventure: Toy Story (1: 5.0), Aladdin (588: 5.0)
    recs = content_model.recommend_from_profile(
        movie_ratings={1: 5.0, 588: 5.0},
        top_n=5,
        exclude_rated=True,
    )
    assert len(recs) == 5
    assert all(r["movie_id"] not in {1, 588} for r in recs)
    assert all(0.0 <= r["content_score"] <= 1.0 for r in recs)


def test_collaborative_model_known_prediction(collab_model):
    # Known user in training set (e.g. userId 1)
    assert collab_model.is_known_user(1)
    # Known movie (e.g. movieId 1)
    assert collab_model.is_known_movie(1)

    pred = collab_model.predict_rating(user_id=1, movie_id=1)
    assert pred is not None
    assert 0.5 <= pred <= 5.0


def test_collaborative_model_unknown_user(collab_model):
    # User 999999 does not exist in MovieLens
    assert not collab_model.is_known_user(999999)
    pred = collab_model.predict_rating(user_id=999999, movie_id=1)
    assert pred is None


def test_collaborative_model_latent_projection(collab_model):
    # Onboarded user with 3 ratings
    sample_ratings = {1: 5.0, 50: 4.5, 260: 5.0}  # Toy Story, Usual Suspects, Star Wars
    preds = collab_model.infer_user_factors_and_predict(sample_ratings, exclude_rated=True)
    assert len(preds) > 0
    # Rated items must be excluded
    for mid in sample_ratings:
        assert mid not in preds
    # Predictions must be valid rating range
    assert all(0.5 <= val <= 5.0 for val in preds.values())


def test_hybrid_recommender_personalized(hybrid_recommender):
    user_ratings = {1: 4.0, 3: 4.0, 6: 4.0, 47: 5.0, 50: 5.0}
    recs = hybrid_recommender.recommend_for_user(
        user_id=1,
        user_ratings=user_ratings,
        top_n=10,
        model_mode="hybrid",
    )
    assert len(recs) == 10
    # Must exclude rated movies
    for r in recs:
        assert r["movie_id"] not in user_ratings
        assert 0.0 <= r["recommendation_score"] <= 1.0
        assert "explanation" in r
        assert "predicted_rating" in r["explanation"]
        assert "rationale" in r["explanation"]


def test_hybrid_recommender_excludes_rated_movies(hybrid_recommender):
    # User gives ratings to 10 specific movies
    user_ratings = {1: 5.0, 2: 3.0, 3: 2.0, 4: 1.0, 5: 3.0, 6: 4.0, 7: 3.5, 8: 2.5, 9: 1.5, 10: 4.0}
    recs = hybrid_recommender.recommend_for_user(
        user_id=1,
        user_ratings=user_ratings,
        top_n=20,
    )
    recommended_ids = {r["movie_id"] for r in recs}
    overlap = recommended_ids.intersection(set(user_ratings.keys()))
    assert len(overlap) == 0, f"Rated movies leaked into recommendations: {overlap}"


def test_mandatory_missing_model_exception_prevents_static_fallback():
    """
    CRITICAL CONSTRAINT: If model artifacts are missing or uninitialized,
    recommendation must report ModelUnavailableError rather than silently returning
    static fallback recommendations!
    """
    unloaded_hybrid = HybridRecommender(content_model=None, collab_model=None)
    with pytest.raises(ModelUnavailableError) as exc_info:
        unloaded_hybrid.recommend_for_user(user_id=1, user_ratings={1: 5.0})
    assert "not loaded" in str(exc_info.value).lower()
