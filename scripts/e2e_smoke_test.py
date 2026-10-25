"""
End-to-End Smoke Test Script.
Validates the complete machine learning recommendation engine pipeline:
1. Real dataset verification
2. Artifact loading in a fresh process
3. Dynamic model inference execution
4. Strict exclusion of previously rated movies
5. Verification of missing-artifact exception (no static fallbacks)
6. Authentic evaluation metrics report integrity
"""

import json
import logging
import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
from ml.collaborative_model import CollaborativeRecommender
from ml.content_model import ContentRecommender
from ml.hybrid_model import HybridRecommender, ModelUnavailableError

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s]: %(message)s")
logger = logging.getLogger("e2e_smoke_test")


def run_e2e_smoke_test():
    logger.info("=======================================================")
    logger.info("Starting End-to-End Recommendation Engine Smoke Test")
    logger.info("=======================================================")

    # 1. Dataset Verification
    logger.info("Step 1: Checking raw & processed MovieLens data...")
    raw_ratings = PROJECT_ROOT / "data" / "raw" / "ml-latest-small" / "ratings.csv"
    processed_movies = PROJECT_ROOT / "data" / "processed" / "movies_processed.csv"
    train_ratings = PROJECT_ROOT / "data" / "processed" / "train_ratings.csv"
    test_ratings = PROJECT_ROOT / "data" / "processed" / "test_ratings.csv"

    assert raw_ratings.exists(), f"Raw ratings missing at {raw_ratings}"
    assert processed_movies.exists(), f"Processed movies missing at {processed_movies}"
    assert train_ratings.exists(), f"Train ratings missing at {train_ratings}"
    assert test_ratings.exists(), f"Test ratings missing at {test_ratings}"

    movies_df = pd.read_csv(processed_movies)
    train_df = pd.read_csv(train_ratings)
    test_df = pd.read_csv(test_ratings)
    logger.info(f"Verified: {len(movies_df)} movies, {len(train_df)} train ratings, {len(test_df)} test ratings.")

    # 2. Fresh Model Loading
    logger.info("Step 2: Loading model artifacts in a fresh inference instance...")
    content_model = ContentRecommender(artifacts_dir=str(PROJECT_ROOT / "artifacts" / "content_model"))
    content_model.load(movies_df)

    collab_model = CollaborativeRecommender(artifacts_dir=str(PROJECT_ROOT / "artifacts" / "collaborative_model"))
    collab_model.load()

    hybrid_recommender = HybridRecommender(
        content_model=content_model,
        collab_model=collab_model,
        artifacts_dir=str(PROJECT_ROOT / "artifacts" / "hybrid_model"),
        default_alpha=0.65,
    )
    hybrid_recommender.load_catalog(movies_df)
    hybrid_recommender.load_config()
    logger.info("Models loaded successfully.")

    # 3. Model Inference Test for Known User
    logger.info("Step 3: Running personalized hybrid recommendation for User 1...")
    user_1_ratings = dict(zip(
        train_df[train_df["userId"] == 1]["movieId"],
        train_df[train_df["userId"] == 1]["rating"]
    ))
    assert len(user_1_ratings) > 0, "User 1 has no train ratings"

    recs = hybrid_recommender.recommend_for_user(
        user_id=1,
        user_ratings=user_1_ratings,
        top_n=10,
        alpha=0.65,
        model_mode="hybrid",
    )
    assert len(recs) == 10, f"Expected 10 recommendations, got {len(recs)}"

    # 4. Rated Items Exclusion Guarantee
    logger.info("Step 4: Verifying rated movie exclusion...")
    rec_ids = {r["movie_id"] for r in recs}
    overlap = rec_ids.intersection(set(user_1_ratings.keys()))
    assert len(overlap) == 0, f"LEAKAGE DETECTED: Rated movies found in recommendations: {overlap}"
    logger.info(f"Verified: 0 of {len(user_1_ratings)} rated movies leaked into recommendations.")

    # 5. Recommendation Structure & Explainability
    logger.info("Step 5: Verifying explainability and output integrity...")
    for idx, r in enumerate(recs, 1):
        assert "clean_title" in r and r["clean_title"]
        assert 0.0 <= r["recommendation_score"] <= 1.0
        exp = r["explanation"]
        assert exp["rationale"] != ""
        logger.info(f" Rec #{idx}: '{r['clean_title']}' ({r['release_year']}) | Score: {r['recommendation_score']} | {exp['rationale']}")

    # 6. Missing Artifact Error Protection (NO static fallbacks allowed)
    logger.info("Step 6: Verifying missing-artifact safeguard (must raise ModelUnavailableError)...")
    empty_hybrid = HybridRecommender(content_model=None, collab_model=None)
    try:
        empty_hybrid.recommend_for_user(user_id=1, user_ratings={1: 5.0})
        raise AssertionError("FAILURE: Uninitialized hybrid model returned recommendations instead of raising error!")
    except ModelUnavailableError as e:
        logger.info(f"Verified: Raised expected ModelUnavailableError: '{e}'")

    # 7. Evaluation Metrics Report Integrity
    logger.info("Step 7: Verifying evaluation metrics report integrity...")
    metrics_path = PROJECT_ROOT / "artifacts" / "evaluation" / "metrics.json"
    assert metrics_path.exists(), f"Evaluation report missing at {metrics_path}"

    with open(metrics_path, "r", encoding="utf-8") as f:
        metrics = json.load(f)

    rmse = metrics["rating_prediction"]["rmse"]
    mae = metrics["rating_prediction"]["mae"]
    assert 0.5 <= rmse <= 1.2, f"RMSE {rmse} outside realistic bounds"
    assert 0.4 <= mae <= 1.0, f"MAE {mae} outside realistic bounds"
    assert "ranking_evaluation" in metrics
    logger.info(f"Verified evaluation report: RMSE={rmse:.4f}, MAE={mae:.4f}")

    logger.info("=======================================================")
    logger.info("All End-to-End Smoke Test Verification Steps PASSED!")
    logger.info("=======================================================")


if __name__ == "__main__":
    run_e2e_smoke_test()
