"""
Content-Based Recommendation Model.
Learns TF-IDF representations from enriched movie metadata (title, genres, tags, release year).
Retrieves items via cosine similarity and constructs weighted user preference centroids.
"""

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("ml.content_model")


class ContentRecommender:
    """
    Content-Based Recommender using TF-IDF feature representations
    and cosine similarity retrieval.
    """

    def __init__(self, artifacts_dir: str = "artifacts/content_model"):
        self.artifacts_dir = Path(artifacts_dir)
        self.vectorizer: Optional[TfidfVectorizer] = None
        self.tfidf_matrix: Optional[sparse.csr_matrix] = None
        self.movie_id_to_idx: Dict[int, int] = {}
        self.idx_to_movie_id: Dict[int, int] = {}
        self.movies_df: Optional[pd.DataFrame] = None
        self.is_loaded: bool = False

    def fit(
        self,
        movies_df: pd.DataFrame,
        max_features: int = 5000,
        ngram_range: Tuple[int, int] = (1, 2),
    ) -> Dict[str, Any]:
        """
        Fits TF-IDF vectorizer on movie content soups and builds the content matrix.
        """
        logger.info(f"Fitting ContentRecommender on {len(movies_df)} movies...")
        self.movies_df = movies_df.copy().reset_index(drop=True)

        # ID mappings
        self.movie_id_to_idx = {int(row["movieId"]): i for i, row in self.movies_df.iterrows()}
        self.idx_to_movie_id = {i: int(row["movieId"]) for i, row in self.movies_df.iterrows()}

        # Fit TF-IDF Vectorizer
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            min_df=2,
            stop_words="english",
            sublinear_tf=True,
        )

        soups = self.movies_df["content_soup"].fillna("").astype(str).tolist()
        self.tfidf_matrix = self.vectorizer.fit_transform(soups)

        stats = {
            "num_movies": int(self.tfidf_matrix.shape[0]),
            "vocab_size": int(self.tfidf_matrix.shape[1]),
            "matrix_density": float(self.tfidf_matrix.nnz / (self.tfidf_matrix.shape[0] * self.tfidf_matrix.shape[1])),
            "ngram_range": ngram_range,
            "max_features": max_features,
        }

        self.is_loaded = True
        logger.info(f"ContentRecommender fit complete: {stats['num_movies']} movies, {stats['vocab_size']} features.")
        return stats

    def save(self) -> None:
        """
        Persists fitted vectorizer, sparse matrix, mappings, and metadata.
        """
        if not self.is_loaded or self.vectorizer is None or self.tfidf_matrix is None:
            raise RuntimeError("Cannot save unfitted ContentRecommender.")

        self.artifacts_dir.mkdir(parents=True, exist_ok=True)

        joblib.dump(self.vectorizer, self.artifacts_dir / "tfidf_vectorizer.joblib")
        sparse.save_npz(self.artifacts_dir / "tfidf_matrix.npz", self.tfidf_matrix)

        with open(self.artifacts_dir / "movie_id_to_idx.json", "w", encoding="utf-8") as f:
            json.dump({str(k): v for k, v in self.movie_id_to_idx.items()}, f)

        with open(self.artifacts_dir / "idx_to_movie_id.json", "w", encoding="utf-8") as f:
            json.dump({str(k): v for k, v in self.idx_to_movie_id.items()}, f)

        # Save metadata info
        metadata = {
            "num_movies": int(self.tfidf_matrix.shape[0]),
            "vocab_size": int(self.tfidf_matrix.shape[1]),
            "vectorizer_type": "TfidfVectorizer",
        }
        with open(self.artifacts_dir / "metadata.json", "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)

        logger.info(f"ContentRecommender artifacts saved successfully to {self.artifacts_dir}")

    def load(self, movies_df: Optional[pd.DataFrame] = None) -> None:
        """
        Loads serialized artifacts from disk.
        """
        vectorizer_path = self.artifacts_dir / "tfidf_vectorizer.joblib"
        matrix_path = self.artifacts_dir / "tfidf_matrix.npz"
        map_path = self.artifacts_dir / "movie_id_to_idx.json"
        rev_map_path = self.artifacts_dir / "idx_to_movie_id.json"

        if not (vectorizer_path.exists() and matrix_path.exists() and map_path.exists()):
            raise FileNotFoundError(
                f"Missing content model artifacts in {self.artifacts_dir}. Run training pipeline first."
            )

        self.vectorizer = joblib.load(vectorizer_path)
        self.tfidf_matrix = sparse.load_npz(matrix_path)

        with open(map_path, "r", encoding="utf-8") as f:
            self.movie_id_to_idx = {int(k): v for k, v in json.load(f).items()}

        with open(rev_map_path, "r", encoding="utf-8") as f:
            self.idx_to_movie_id = {int(k): v for k, v in json.load(f).items()}

        if movies_df is not None:
            self.movies_df = movies_df.copy().reset_index(drop=True)

        self.is_loaded = True
        logger.info(f"Loaded ContentRecommender: {self.tfidf_matrix.shape[0]} movies, {self.tfidf_matrix.shape[1]} features.")

    def get_movie_vector(self, movie_id: int) -> Optional[sparse.csr_matrix]:
        """
        Retrieves the sparse TF-IDF feature vector for a given movie ID.
        """
        if not self.is_loaded or self.tfidf_matrix is None:
            raise RuntimeError("ContentRecommender is not loaded.")
        idx = self.movie_id_to_idx.get(movie_id)
        if idx is None:
            return None
        return self.tfidf_matrix[idx]

    def get_similar_movies(
        self,
        movie_id: int,
        top_n: int = 10,
        exclude_ids: Optional[List[int]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Finds movies most similar to a target movie using cosine similarity.
        """
        if not self.is_loaded or self.tfidf_matrix is None:
            raise RuntimeError("ContentRecommender is not loaded.")

        target_idx = self.movie_id_to_idx.get(movie_id)
        if target_idx is None:
            raise KeyError(f"Movie ID {movie_id} not found in content catalog.")

        exclude_set = set(exclude_ids or [])
        exclude_set.add(movie_id)

        target_vec = self.tfidf_matrix[target_idx]
        sim_scores = cosine_similarity(target_vec, self.tfidf_matrix).flatten()

        # Sort indices by similarity descending
        sorted_indices = np.argsort(-sim_scores)

        results = []
        for idx in sorted_indices:
            m_id = self.idx_to_movie_id[idx]
            if m_id in exclude_set:
                continue

            score = float(sim_scores[idx])
            results.append({
                "movie_id": m_id,
                "content_score": round(score, 4),
                "similarity_score": round(score, 4),
            })
            if len(results) >= top_n:
                break

        return results

    def recommend_from_profile(
        self,
        movie_ratings: Dict[int, float],
        top_n: int = 10,
        exclude_rated: bool = True,
        neutral_rating: float = 3.0,
    ) -> List[Dict[str, Any]]:
        """
        Builds a user profile vector from rated movies and retrieves top-N recommendations.
        Ratings > neutral_rating contribute positively; ratings < neutral_rating contribute negatively.
        """
        if not self.is_loaded or self.tfidf_matrix is None:
            raise RuntimeError("ContentRecommender is not loaded.")

        if not movie_ratings:
            raise ValueError("Movie ratings dictionary cannot be empty.")

        # Compute weighted centroid vector
        profile_vec = np.zeros((1, self.tfidf_matrix.shape[1]))
        total_weight = 0.0
        used_movie_ids = []

        for m_id, rating in movie_ratings.items():
            idx = self.movie_id_to_idx.get(m_id)
            if idx is None:
                continue

            # Centered rating weight
            weight = rating - neutral_rating
            vec = self.tfidf_matrix[idx].toarray()
            profile_vec += weight * vec
            total_weight += abs(weight)
            used_movie_ids.append(m_id)

        if total_weight > 0:
            profile_vec = profile_vec / total_weight

        # L2 normalize user profile vector
        norm = np.linalg.norm(profile_vec)
        if norm > 0:
            profile_vec = profile_vec / norm

        # Compute cosine similarity across all movies
        sim_scores = cosine_similarity(profile_vec, self.tfidf_matrix).flatten()

        exclude_set = set(used_movie_ids) if exclude_rated else set()
        sorted_indices = np.argsort(-sim_scores)

        results = []
        for idx in sorted_indices:
            m_id = self.idx_to_movie_id[idx]
            if m_id in exclude_set:
                continue

            score = float(sim_scores[idx])
            # Bound cosine score to [0, 1] for recommender blending
            norm_score = max(0.0, score)
            results.append({
                "movie_id": m_id,
                "content_score": round(norm_score, 4),
                "raw_cosine": round(score, 4),
            })
            if len(results) >= top_n:
                break

        return results

    def compute_all_scores_for_profile(
        self,
        movie_ratings: Dict[int, float],
        neutral_rating: float = 3.0,
    ) -> Dict[int, float]:
        """
        Computes normalized content scores [0, 1] for all catalog movies given user ratings.
        Used by the hybrid model.
        """
        if not self.is_loaded or self.tfidf_matrix is None:
            raise RuntimeError("ContentRecommender is not loaded.")

        profile_vec = np.zeros((1, self.tfidf_matrix.shape[1]))
        total_weight = 0.0

        for m_id, rating in movie_ratings.items():
            idx = self.movie_id_to_idx.get(m_id)
            if idx is None:
                continue
            weight = rating - neutral_rating
            vec = self.tfidf_matrix[idx].toarray()
            profile_vec += weight * vec
            total_weight += abs(weight)

        if total_weight > 0:
            profile_vec = profile_vec / total_weight

        norm = np.linalg.norm(profile_vec)
        if norm > 0:
            profile_vec = profile_vec / norm

        sim_scores = cosine_similarity(profile_vec, self.tfidf_matrix).flatten()
        return {
            self.idx_to_movie_id[i]: float(np.clip(sim_scores[i], 0.0, 1.0))
            for i in range(len(sim_scores))
        }
