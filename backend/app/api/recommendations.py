"""
Recommendations API Router: Top-N Personalized and Movie-to-Movie recommendations.
"""

from typing import Optional
from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from backend.app.database import get_db
from backend.app.schemas.schemas import (
    RecommendFromMoviesRequest,
    RecommendationResponse,
)
from backend.app.services.recommender_service import recommender_service

router = APIRouter(prefix="/api/v1/recommendations", tags=["Recommendations"])


@router.get("/users/{user_id}", response_model=RecommendationResponse)
def get_user_recommendations(
    user_id: int,
    top_n: int = Query(10, ge=1, le=50, description="Number of recommendations"),
    alpha: Optional[float] = Query(None, ge=0.0, le=1.0, description="Hybrid blend weight (alpha * collab + (1-alpha) * content)"),
    mode: str = Query("hybrid", description="Recommendation algorithm mode: hybrid, collaborative, content"),
    db: Session = Depends(get_db),
):
    """
    Returns personalized top-N recommendations for the given user ID.
    Excludes movies the user has already rated.
    Requires trained ML models; returns 503 if artifacts are missing.
    """
    valid_modes = {"hybrid", "collaborative", "content"}
    if mode not in valid_modes:
        raise HTTPException(status_code=400, detail=f"Invalid mode '{mode}'. Choose from: {valid_modes}")

    return recommender_service.get_recommendations_for_user(
        db=db,
        user_id=user_id,
        top_n=top_n,
        alpha=alpha,
        mode=mode,
    )


@router.post("/from-movies", response_model=RecommendationResponse)
def get_recommendations_from_selected(
    payload: RecommendFromMoviesRequest,
):
    """
    Generates recommendations given an arbitrary dictionary of {movieId: rating}.
    Uses content centroid vector and collaborative latent factor projection.
    """
    return recommender_service.get_recommendations_from_movies(
        movie_ratings=payload.ratings,
        top_n=payload.top_n,
        alpha=payload.alpha,
    )
