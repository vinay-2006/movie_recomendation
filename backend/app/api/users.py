"""
Users API Router: User listing, onboarding, rating submissions, and history.
"""

import datetime
from typing import Any, Dict, List, Optional
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from backend.app.database import get_db
from backend.app.models.db_models import Rating as DBRating, User as DBUser
from backend.app.schemas.schemas import RatingCreate, RatingOut, UserOnboardingRequest, UserOut
from backend.app.services.catalog_service import catalog_service
from backend.app.services.recommender_service import recommender_service

router = APIRouter(prefix="/api/v1/users", tags=["Users"])

# Curated MovieLens test users for instant demo switching
DEMO_MOVIELENS_USERS = [
    {"id": 1, "username": "Demo User 1 (Classic/Action Fan)", "ml_user": True},
    {"id": 15, "username": "Demo User 15 (Sci-Fi & Drama)", "ml_user": True},
    {"id": 414, "username": "Demo User 414 (Prolific Cinephile)", "ml_user": True},
    {"id": 610, "username": "Demo User 610 (Thriller / Dark Comedy)", "ml_user": True},
]


@router.get("", response_model=List[Dict[str, Any]])
def list_users(db: Session = Depends(get_db)):
    """
    Returns available users, merging registered database users with curated MovieLens demo users.
    """
    db_users = db.query(DBUser).all()
    user_list = []

    # Add DB users first
    for u in db_users:
        r_count = db.query(DBRating).filter(DBRating.user_id == u.id).count()
        user_list.append({
            "id": u.id,
            "username": u.username,
            "created_at": u.created_at.isoformat(),
            "ratings_count": r_count,
            "is_custom": True,
        })

    # Add demo users
    for demo in DEMO_MOVIELENS_USERS:
        # Check if already present in DB
        if not any(u["id"] == demo["id"] for u in user_list):
            # Count ratings in train set
            ml_count = 0
            if recommender_service.train_ratings_df is not None:
                ml_count = int((recommender_service.train_ratings_df["userId"] == demo["id"]).sum())
            user_list.append({
                "id": demo["id"],
                "username": demo["username"],
                "created_at": "MovieLens Standard Profile",
                "ratings_count": ml_count,
                "is_custom": False,
            })

    return user_list


@router.get("/{user_id}", response_model=Dict[str, Any])
def get_user_profile(user_id: int, db: Session = Depends(get_db)):
    db_user = db.query(DBUser).filter(DBUser.id == user_id).first()
    ratings_dict = recommender_service.get_user_ratings(db, user_id)

    if db_user:
        return {
            "id": db_user.id,
            "username": db_user.username,
            "created_at": db_user.created_at.isoformat(),
            "ratings_count": len(ratings_dict),
            "is_custom": True,
        }

    # Check demo user
    demo_match = next((d for d in DEMO_MOVIELENS_USERS if d["id"] == user_id), None)
    if demo_match:
        return {
            "id": user_id,
            "username": demo_match["username"],
            "created_at": "MovieLens Dataset",
            "ratings_count": len(ratings_dict),
            "is_custom": False,
        }

    if ratings_dict:
        return {
            "id": user_id,
            "username": f"User {user_id}",
            "created_at": "MovieLens Dataset",
            "ratings_count": len(ratings_dict),
            "is_custom": False,
        }

    raise HTTPException(status_code=404, detail=f"User {user_id} not found.")


@router.post("/onboarding", response_model=Dict[str, Any])
def onboard_user(payload: UserOnboardingRequest, db: Session = Depends(get_db)):
    """
    Onboards a new user with chosen initial ratings, persisting them to the database.
    """
    if len(payload.ratings) < 3:
        raise HTTPException(status_code=400, detail="Onboarding requires rating at least 3 movies.")

    # Validate ratings range
    for mid, r in payload.ratings.items():
        if r < 0.5 or r > 5.0:
            raise HTTPException(status_code=400, detail=f"Rating for movie {mid} must be between 0.5 and 5.0")

    # Check username collision
    existing = db.query(DBUser).filter(DBUser.username == payload.username).first()
    if existing:
        user = existing
    else:
        # Generate an ID that does not collide with MovieLens (e.g. >= 1000)
        max_db_id = db.query(DBUser.id).order_by(DBUser.id.desc()).first()
        start_id = max(1000, (max_db_id[0] + 1) if max_db_id else 1000)
        user = DBUser(id=start_id, username=payload.username)
        db.add(user)
        db.commit()
        db.refresh(user)

    # Persist ratings
    for mid, r in payload.ratings.items():
        # Check if already exists
        existing_r = db.query(DBRating).filter(DBRating.user_id == user.id, DBRating.movie_id == mid).first()
        if existing_r:
            existing_r.rating = r
            existing_r.timestamp = datetime.datetime.utcnow()
        else:
            new_r = DBRating(user_id=user.id, movie_id=mid, rating=r)
            db.add(new_r)

    db.commit()

    return {
        "message": f"Successfully onboarded user '{user.username}' with {len(payload.ratings)} ratings.",
        "user_id": user.id,
        "username": user.username,
        "ratings_count": len(payload.ratings),
    }


@router.get("/{user_id}/ratings", response_model=List[Dict[str, Any]])
def get_user_ratings_list(user_id: int, db: Session = Depends(get_db)):
    ratings_dict = recommender_service.get_user_ratings(db, user_id)
    results = []
    for mid, r in sorted(ratings_dict.items(), key=lambda x: x[1], reverse=True):
        m = catalog_service.get_by_id(mid)
        results.append({
            "movie_id": mid,
            "rating": r,
            "title": m.clean_title if m else f"Movie {mid}",
            "release_year": m.release_year if m else "Unknown",
            "genres": m.genres if m else [],
            "avg_rating": m.avg_rating if m else 0.0,
        })
    return results


@router.post("/{user_id}/ratings", response_model=Dict[str, Any])
def submit_rating(user_id: int, payload: RatingCreate, db: Session = Depends(get_db)):
    """
    Submits a rating for a movie. Persists into SQLite DB for future model retraining.
    """
    # Ensure user exists in DB or create placeholder for demo user
    user = db.query(DBUser).filter(DBUser.id == user_id).first()
    if not user:
        user = DBUser(id=user_id, username=f"User {user_id}")
        db.add(user)
        db.commit()

    # Ensure movie exists in catalog
    movie = catalog_service.get_by_id(payload.movie_id)
    if not movie:
        raise HTTPException(status_code=404, detail=f"Movie {payload.movie_id} does not exist in catalog.")

    existing_r = db.query(DBRating).filter(DBRating.user_id == user_id, DBRating.movie_id == payload.movie_id).first()
    if existing_r:
        existing_r.rating = payload.rating
        existing_r.timestamp = datetime.datetime.utcnow()
    else:
        new_r = DBRating(user_id=user_id, movie_id=payload.movie_id, rating=payload.rating)
        db.add(new_r)

    db.commit()

    return {
        "message": f"Rating of {payload.rating} for '{movie.clean_title}' saved successfully.",
        "user_id": user_id,
        "movie_id": payload.movie_id,
        "rating": payload.rating,
    }
