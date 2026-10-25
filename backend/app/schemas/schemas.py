"""
Pydantic schemas for request and response validation.
"""

import datetime
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class HealthOut(BaseModel):
    status: str
    models_loaded: bool
    version: str
    database: str
    timestamp: str


class MovieOut(BaseModel):
    movieId: int
    title: str
    clean_title: str
    release_year: str
    genres: List[str]
    genres_str: str
    tags: List[str]
    avg_rating: float
    rating_count: int


class MoviePagination(BaseModel):
    total: int
    page: int
    page_size: int
    total_pages: int
    items: List[MovieOut]


class RatingCreate(BaseModel):
    movie_id: int
    rating: float = Field(..., ge=0.5, le=5.0, description="Rating must be between 0.5 and 5.0")


class RatingOut(BaseModel):
    id: int
    user_id: int
    movie_id: int
    movie_title: Optional[str] = None
    rating: float
    timestamp: datetime.datetime


class UserOut(BaseModel):
    id: int
    username: str
    created_at: datetime.datetime
    ratings_count: int


class UserOnboardingRequest(BaseModel):
    username: str = Field(..., min_length=2, max_length=50)
    ratings: Dict[int, float] = Field(..., description="Dict of {movie_id: rating}")


class RecommendFromMoviesRequest(BaseModel):
    ratings: Dict[int, float] = Field(..., description="Dict of {movie_id: rating}")
    top_n: int = Field(default=10, ge=1, le=50)
    alpha: Optional[float] = Field(default=0.65, ge=0.0, le=1.0)


class RecommendationExplanation(BaseModel):
    predicted_rating: Optional[float] = None
    collaborative_score: Optional[float] = None
    content_score: Optional[float] = None
    collaborative_weight: float
    content_weight: float
    rationale: str
    similar_rated_movies: List[Dict[str, Any]] = []


class RecommendationItem(BaseModel):
    movie_id: int
    title: str
    clean_title: str
    release_year: str
    genres: List[str]
    avg_rating: float
    rating_count: int
    recommendation_score: float
    recommendation_mode: str
    explanation: RecommendationExplanation


class RecommendationResponse(BaseModel):
    model_config = {"protected_namespaces": ()}
    user_id: Optional[int]
    top_n: int
    recommendation_mode: str
    model_version: str
    recommendations: List[RecommendationItem]


class ModelStatusOut(BaseModel):
    model_config = {"protected_namespaces": ()}
    status: str
    model_version: str
    content_model_loaded: bool
    collab_model_loaded: bool
    hybrid_recommender_ready: bool
    dataset_summary: Optional[Dict[str, Any]] = None
    version_info: Optional[Dict[str, Any]] = None
    train_history: Optional[List[Dict[str, Any]]] = None


class TrainJobResponse(BaseModel):
    message: str
    status: str
    version_info: Dict[str, Any]
