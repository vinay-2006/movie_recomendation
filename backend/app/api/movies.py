"""
Movies API Router: Catalog search, filtering, and single movie details.
"""

from typing import List, Optional
from fastapi import APIRouter, HTTPException, Query
from backend.app.schemas.schemas import MovieOut, MoviePagination
from backend.app.services.catalog_service import catalog_service
from backend.app.services.recommender_service import recommender_service

router = APIRouter(prefix="/api/v1/movies", tags=["Movies"])


@router.get("", response_model=MoviePagination)
def list_movies(
    query: Optional[str] = Query(None, description="Search by title or tags"),
    genre: Optional[str] = Query(None, description="Filter by genre"),
    year: Optional[str] = Query(None, description="Filter by release year"),
    sort_by: str = Query("popularity", description="Sort by: popularity, rating, year, title"),
    page: int = Query(1, ge=1, description="Page number"),
    page_size: int = Query(20, ge=1, le=100, description="Items per page"),
):
    return catalog_service.search(
        query=query,
        genre=genre,
        year=year,
        sort_by=sort_by,
        page=page,
        page_size=page_size,
    )


@router.get("/genres", response_model=List[str])
def list_genres():
    return catalog_service.get_genres()


@router.get("/{movie_id}", response_model=MovieOut)
def get_movie(movie_id: int):
    movie = catalog_service.get_by_id(movie_id)
    if not movie:
        raise HTTPException(status_code=404, detail=f"Movie ID {movie_id} not found in catalog.")
    return movie


@router.get("/{movie_id}/similar")
def get_similar_movies(
    movie_id: int,
    top_n: int = Query(6, ge=1, le=30),
):
    recommender_service.check_ready()
    movie = catalog_service.get_by_id(movie_id)
    if not movie:
        raise HTTPException(status_code=404, detail=f"Movie ID {movie_id} not found.")

    try:
        similar_items = recommender_service.content_model.get_similar_movies(movie_id, top_n=top_n)
        results = []
        for item in similar_items:
            m = catalog_service.get_by_id(item["movie_id"])
            if m:
                results.append({
                    "movie": m,
                    "similarity_score": item["similarity_score"],
                })
        return results
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error finding similar movies: {e}")
