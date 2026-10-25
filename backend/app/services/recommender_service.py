"""
Recommender Service: Coordinates Model Loading, Inference, and Rating Resolution.
Strictly ensures 503 Service Unavailable if artifacts are missing or corrupt,
preventing any silent fallback to hardcoded or static lists.
"""

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional
from fastapi import HTTPException
import pandas as pd
from sqlalchemy.orm import Session

from backend.app.config import settings
from backend.app.models.db_models import Rating as DBRating, User as DBUser
from backend.app.schemas.schemas import (
    MovieOut,
    RecommendationExplanation,
    RecommendationItem,
    RecommendationResponse,
)
from ml.collaborative_model import CollaborativeRecommender
from ml.content_model import ContentRecommender
from ml.hybrid_model import HybridRecommender, ModelUnavailableError

logger = logging.getLogger("backend.recommender_service")


class RecommenderService:
    def __init__(self):
        self.content_model: Optional[ContentRecommender] = None
        self.collab_model: Optional[CollaborativeRecommender] = None
        self.hybrid_model: Optional[HybridRecommender] = None
        self.movies_df: Optional[pd.DataFrame] = None
        self.train_ratings_df: Optional[pd.DataFrame] = None
        self.is_initialized: bool = False
        self.model_version: str = "Unknown"
        self._load_models()

    def _load_models(self) -> None:
        """
        Attempts to load all model artifacts. If missing, keeps service in uninitialized state.
        """
        try:
            movies_csv = settings.DATA_DIR / "processed" / "movies_processed.csv"
            train_ratings_csv = settings.DATA_DIR / "processed" / "train_ratings.csv"
            version_json = settings.ARTIFACTS_DIR / "metadata" / "version.json"

            if not (movies_csv.exists() and train_ratings_csv.exists()):
                logger.warning("Processed dataset files missing. Run training pipeline first.")
                return

            self.movies_df = pd.read_csv(movies_csv)
            self.train_ratings_df = pd.read_csv(train_ratings_csv)

            if version_json.exists():
                with open(version_json, "r", encoding="utf-8") as f:
                    v_data = json.load(f)
                    self.model_version = v_data.get("model_version", "1.0.0")

            # Load Content Model
            self.content_model = ContentRecommender(artifacts_dir=str(settings.ARTIFACTS_DIR / "content_model"))
            self.content_model.load(self.movies_df)

            # Load Collaborative Model
            self.collab_model = CollaborativeRecommender(artifacts_dir=str(settings.ARTIFACTS_DIR / "collaborative_model"))
            self.collab_model.load()

            # Initialize Hybrid Model
            self.hybrid_model = HybridRecommender(
                content_model=self.content_model,
                collab_model=self.collab_model,
                artifacts_dir=str(settings.ARTIFACTS_DIR / "hybrid_model"),
                default_alpha=settings.HYBRID_ALPHA,
            )
            self.hybrid_model.load_catalog(self.movies_df)
            self.hybrid_model.load_config()

            self.is_initialized = True
            logger.info("RecommenderService successfully initialized with all ML artifacts.")
        except Exception as e:
            logger.warning(f"Could not load recommendation artifacts: {e}")
            self.is_initialized = False

    def check_ready(self) -> None:
        """
        Guarantees that inference fails with HTTP 503 if models are not ready.
        Zero silent static fallbacks.
        """
        if not self.is_initialized or self.hybrid_model is None:
            raise HTTPException(
                status_code=503,
                detail="Recommendation model artifacts are unavailable or uninitialized. Train the model via /api/v1/admin/models/train or CLI first.",
            )

    def get_user_ratings(self, db: Session, user_id: int) -> Dict[int, float]:
        """
        Combines ratings from persistent SQLite database and MovieLens training ratings.
        """
        ratings_dict: Dict[int, float] = {}

        # 1. Historical MovieLens ratings for this user (if user_id matches MovieLens)
        if self.train_ratings_df is not None:
            user_ml_ratings = self.train_ratings_df[self.train_ratings_df["userId"] == user_id]
            for _, row in user_ml_ratings.iterrows():
                ratings_dict[int(row["movieId"])] = float(row["rating"])

        # 2. Database ratings (overrides or supplements historical ratings)
        db_ratings = db.query(DBRating).filter(DBRating.user_id == user_id).all()
        for r in db_ratings:
            ratings_dict[int(r.movie_id)] = float(r.rating)

        return ratings_dict

    def get_recommendations_for_user(
        self,
        db: Session,
        user_id: int,
        top_n: int = 10,
        alpha: Optional[float] = None,
        mode: str = "hybrid",
    ) -> RecommendationResponse:
        self.check_ready()
        user_ratings = self.get_user_ratings(db, user_id)

        if not user_ratings:
            raise HTTPException(
                status_code=400,
                detail=f"User {user_id} has no ratings. Complete onboarding or submit movie ratings first.",
            )

        try:
            raw_recs = self.hybrid_model.recommend_for_user(
                user_id=user_id,
                user_ratings=user_ratings,
                top_n=top_n,
                alpha=alpha,
                model_mode=mode,
            )
        except ModelUnavailableError as e:
            raise HTTPException(status_code=503, detail=str(e))
        except Exception as e:
            logger.error(f"Inference error for user {user_id}: {e}")
            raise HTTPException(status_code=500, detail=f"Inference error: {str(e)}")

        items = []
        for r in raw_recs:
            exp_data = r["explanation"]
            explanation = RecommendationExplanation(
                predicted_rating=exp_data.get("predicted_rating"),
                collaborative_score=exp_data.get("collaborative_score"),
                content_score=exp_data.get("content_score"),
                collaborative_weight=exp_data.get("collaborative_weight", 0.0),
                content_weight=exp_data.get("content_weight", 1.0),
                rationale=exp_data.get("rationale", ""),
                similar_rated_movies=exp_data.get("similar_rated_movies", []),
            )
            items.append(
                RecommendationItem(
                    movie_id=r["movie_id"],
                    title=r["title"],
                    clean_title=r["clean_title"],
                    release_year=r["release_year"],
                    genres=r["genres"],
                    avg_rating=r["avg_rating"],
                    rating_count=r["rating_count"],
                    recommendation_score=r["recommendation_score"],
                    recommendation_mode=r["recommendation_mode"],
                    explanation=explanation,
                )
            )

        return RecommendationResponse(
            user_id=user_id,
            top_n=top_n,
            recommendation_mode=mode,
            model_version=self.model_version,
            recommendations=items,
        )

    def get_recommendations_from_movies(
        self,
        movie_ratings: Dict[int, float],
        top_n: int = 10,
        alpha: Optional[float] = None,
    ) -> RecommendationResponse:
        self.check_ready()

        if not movie_ratings:
            raise HTTPException(status_code=400, detail="Must provide at least one movie rating.")

        try:
            raw_recs = self.hybrid_model.recommend_from_selected_movies(
                movie_ratings=movie_ratings,
                top_n=top_n,
                alpha=alpha,
            )
        except ModelUnavailableError as e:
            raise HTTPException(status_code=503, detail=str(e))
        except Exception as e:
            logger.error(f"Inference error for selected movies: {e}")
            raise HTTPException(status_code=500, detail=f"Inference error: {str(e)}")

        items = []
        for r in raw_recs:
            exp_data = r["explanation"]
            explanation = RecommendationExplanation(
                predicted_rating=exp_data.get("predicted_rating"),
                collaborative_score=exp_data.get("collaborative_score"),
                content_score=exp_data.get("content_score"),
                collaborative_weight=exp_data.get("collaborative_weight", 0.0),
                content_weight=exp_data.get("content_weight", 1.0),
                rationale=exp_data.get("rationale", ""),
                similar_rated_movies=exp_data.get("similar_rated_movies", []),
            )
            items.append(
                RecommendationItem(
                    movie_id=r["movie_id"],
                    title=r["title"],
                    clean_title=r["clean_title"],
                    release_year=r["release_year"],
                    genres=r["genres"],
                    avg_rating=r["avg_rating"],
                    rating_count=r["rating_count"],
                    recommendation_score=r["recommendation_score"],
                    recommendation_mode=r["recommendation_mode"],
                    explanation=explanation,
                )
            )

        return RecommendationResponse(
            user_id=None,
            top_n=top_n,
            recommendation_mode="from_selected_movies",
            model_version=self.model_version,
            recommendations=items,
        )


recommender_service = RecommenderService()
