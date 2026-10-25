"""
Hybrid Recommendation Engine.
Combines Content-Based and Collaborative Filtering models with calibrated score normalization.
Ensures zero hardcoded fallback recommendations and produces transparent factor breakdowns.
"""

import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from ml.collaborative_model import CollaborativeRecommender
from ml.content_model import ContentRecommender

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("ml.hybrid_model")


class ModelUnavailableError(Exception):
    """Raised when required recommendation model artifacts are missing or uninitialized."""
    pass


class HybridRecommender:
    """
    Hybrid Recommender combining collaborative latent predictions and content TF-IDF similarity.
    Score formulation:
    S_collab = (pred_rating - 0.5) / 4.5
    S_content = max(0.0, cosine_sim)
    S_hybrid = alpha * S_collab + (1 - alpha) * S_content
    """

    def __init__(
        self,
        content_model: Optional[ContentRecommender] = None,
        collab_model: Optional[CollaborativeRecommender] = None,
        artifacts_dir: str = "artifacts/hybrid_model",
        default_alpha: float = 0.65,
    ):
        self.content_model = content_model
        self.collab_model = collab_model
        self.artifacts_dir = Path(artifacts_dir)
        self.default_alpha = default_alpha
        self.movies_catalog: Dict[int, Dict[str, Any]] = {}
        self.is_loaded = False

    def load_catalog(self, movies_df: pd.DataFrame) -> None:
        """
        Loads the movie catalog into an in-memory dictionary for rapid metadata lookup.
        """
        self.movies_catalog = {}
        for _, row in movies_df.iterrows():
            mid = int(row["movieId"])
            self.movies_catalog[mid] = {
                "movieId": mid,
                "title": row["title"],
                "clean_title": row.get("clean_title", row["title"]),
                "release_year": str(row.get("release_year", "Unknown")),
                "genres": str(row.get("genres", "")).split("|"),
                "genres_str": str(row.get("genres", "")),
                "tags": [t for t in str(row.get("tags_clean", "")).split() if t],
                "avg_rating": float(row.get("avg_rating", 0.0)),
                "rating_count": int(row.get("rating_count", 0)),
            }

    def check_availability(self) -> None:
        """
        Ensures both models are loaded. If not, raises ModelUnavailableError.
        Strictly prohibits silent fallback to static lists.
        """
        if self.content_model is None or not self.content_model.is_loaded:
            raise ModelUnavailableError(
                "Content-based recommendation model artifacts are not loaded. "
                "Train the model or verify artifacts in artifacts/content_model/"
            )
        if self.collab_model is None or not self.collab_model.is_loaded:
            raise ModelUnavailableError(
                "Collaborative filtering model artifacts are not loaded. "
                "Train the model or verify artifacts in artifacts/collaborative_model/"
            )

    def save_config(self) -> None:
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        config = {
            "default_alpha": self.default_alpha,
            "formula": "S_hybrid = alpha * S_collab + (1 - alpha) * S_content",
            "score_normalization": {
                "collab": "(r_hat - 0.5) / 4.5",
                "content": "max(0.0, cosine_sim)",
            },
        }
        with open(self.artifacts_dir / "hybrid_config.json", "w", encoding="utf-8") as f:
            json.dump(config, f, indent=2)

    def load_config(self) -> None:
        config_path = self.artifacts_dir / "hybrid_config.json"
        if config_path.exists():
            with open(config_path, "r", encoding="utf-8") as f:
                cfg = json.load(f)
                self.default_alpha = float(cfg.get("default_alpha", self.default_alpha))

    def _generate_explanation(
        self,
        movie_id: int,
        predicted_rating: Optional[float],
        collab_score: Optional[float],
        content_score: Optional[float],
        user_ratings: Dict[int, float],
        alpha: float,
    ) -> Dict[str, Any]:
        """
        Generates factual, transparent explanation based on actual model outputs.
        """
        item_info = self.movies_catalog.get(movie_id, {})
        target_genres = set(item_info.get("genres", []))
        target_tags = set(item_info.get("tags", []))

        # Find top positively rated movies by the user that share genres or tags
        top_user_movies = []
        for rated_id, r in sorted(user_ratings.items(), key=lambda x: x[1], reverse=True):
            if r >= 3.5 and rated_id in self.movies_catalog:
                u_item = self.movies_catalog[rated_id]
                common_genres = list(target_genres.intersection(set(u_item.get("genres", []))))
                common_tags = list(target_tags.intersection(set(u_item.get("tags", []))))
                if common_genres or common_tags:
                    top_user_movies.append({
                        "title": u_item["clean_title"],
                        "user_rating": r,
                        "shared_genres": common_genres[:3],
                        "shared_tags": common_tags[:3],
                    })
                if len(top_user_movies) >= 2:
                    break

        summary_factors = []
        if collab_score is not None and predicted_rating is not None:
            summary_factors.append(f"Predicted rating: {predicted_rating:.1f}/5.0 via collaborative latent factors")
        if top_user_movies:
            match = top_user_movies[0]
            shared_reason = []
            if match["shared_genres"]:
                shared_reason.append(f"genres: {', '.join(match['shared_genres'])}")
            if match["shared_tags"]:
                shared_reason.append(f"tags: {', '.join(match['shared_tags'])}")
            summary_factors.append(f"High similarity to '{match['title']}' (rated {match['user_rating']}) with shared {' and '.join(shared_reason)}")
        elif content_score is not None:
            summary_factors.append(f"Content similarity index: {content_score*100:.1f}% based on themes and genres")

        return {
            "predicted_rating": round(predicted_rating, 2) if predicted_rating is not None else None,
            "collaborative_score": round(collab_score, 4) if collab_score is not None else None,
            "content_score": round(content_score, 4) if content_score is not None else None,
            "collaborative_weight": round(alpha, 2) if collab_score is not None else 0.0,
            "content_weight": round(1.0 - alpha, 2) if content_score is not None else 1.0,
            "rationale": " | ".join(summary_factors),
            "similar_rated_movies": top_user_movies,
        }

    def recommend_for_user(
        self,
        user_id: int,
        user_ratings: Dict[int, float],
        top_n: int = 10,
        alpha: Optional[float] = None,
        model_mode: str = "hybrid",  # 'hybrid', 'collaborative', 'content'
    ) -> List[Dict[str, Any]]:
        """
        Generates personalized recommendations for a known user.
        Excludes movies the user has already rated.
        """
        self.check_availability()
        alpha = self.default_alpha if alpha is None else float(np.clip(alpha, 0.0, 1.0))

        if not user_ratings:
            raise ValueError(f"User {user_id} has no ratings available to ground recommendations.")

        exclude_ids = set(user_ratings.keys())
        is_known = self.collab_model.is_known_user(user_id)

        # 1. Collaborative scores
        collab_ratings: Dict[int, float] = {}
        if is_known and model_mode in ("hybrid", "collaborative"):
            collab_ratings = self.collab_model.predict_all_for_user(user_id, exclude_movie_ids=list(exclude_ids))
        elif not is_known and model_mode in ("hybrid", "collaborative"):
            # Onboarded user with known ratings: infer latent factors
            collab_ratings = self.collab_model.infer_user_factors_and_predict(user_ratings, exclude_rated=True)

        # 2. Content scores
        content_scores: Dict[int, float] = {}
        if model_mode in ("hybrid", "content"):
            content_scores = self.content_model.compute_all_scores_for_profile(user_ratings)

        # 3. Combine scores
        candidate_ids = set()
        if model_mode == "collaborative":
            candidate_ids = set(collab_ratings.keys())
        elif model_mode == "content":
            candidate_ids = set(content_scores.keys()) - exclude_ids
        else:  # hybrid
            candidate_ids = (set(collab_ratings.keys()) | set(content_scores.keys())) - exclude_ids

        scored_candidates = []
        for mid in candidate_ids:
            if mid not in self.movies_catalog:
                continue

            r_pred = collab_ratings.get(mid)
            c_score = content_scores.get(mid)

            if model_mode == "collaborative":
                if r_pred is None:
                    continue
                norm_collab = float(np.clip((r_pred - 0.5) / 4.5, 0.0, 1.0))
                final_score = norm_collab
            elif model_mode == "content":
                if c_score is None:
                    continue
                norm_collab = None
                final_score = c_score
            else:  # hybrid
                if r_pred is not None and c_score is not None:
                    norm_collab = float(np.clip((r_pred - 0.5) / 4.5, 0.0, 1.0))
                    final_score = alpha * norm_collab + (1.0 - alpha) * c_score
                elif r_pred is not None:
                    norm_collab = float(np.clip((r_pred - 0.5) / 4.5, 0.0, 1.0))
                    final_score = norm_collab
                elif c_score is not None:
                    norm_collab = None
                    final_score = c_score
                else:
                    continue

            scored_candidates.append((mid, final_score, r_pred, norm_collab, c_score))

        # Sort descending by final hybrid score
        scored_candidates.sort(key=lambda x: x[1], reverse=True)
        top_slice = scored_candidates[:top_n]

        results = []
        for mid, final_score, r_pred, norm_collab, c_score in top_slice:
            catalog_item = self.movies_catalog.get(mid, {})
            explanation = self._generate_explanation(
                movie_id=mid,
                predicted_rating=r_pred,
                collab_score=norm_collab,
                content_score=c_score,
                user_ratings=user_ratings,
                alpha=alpha,
            )
            results.append({
                "movie_id": mid,
                "title": catalog_item.get("title", f"Movie {mid}"),
                "clean_title": catalog_item.get("clean_title", f"Movie {mid}"),
                "release_year": catalog_item.get("release_year", "Unknown"),
                "genres": catalog_item.get("genres", []),
                "avg_rating": catalog_item.get("avg_rating", 0.0),
                "rating_count": catalog_item.get("rating_count", 0),
                "recommendation_score": round(float(final_score), 4),
                "recommendation_mode": model_mode,
                "explanation": explanation,
            })

        return results

    def recommend_from_selected_movies(
        self,
        movie_ratings: Dict[int, float],
        top_n: int = 10,
        alpha: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        """
        Recommends movies based on an arbitrary set of selected movies with user ratings.
        Uses latent factor projection and content centroid.
        """
        return self.recommend_for_user(
            user_id=-1,  # Ephemeral user ID
            user_ratings=movie_ratings,
            top_n=top_n,
            alpha=alpha,
            model_mode="hybrid",
        )
