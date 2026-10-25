"""
FastAPI Main Application.
"""

import datetime
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.app.api.models_api import router as models_router
from backend.app.api.movies import router as movies_router
from backend.app.api.recommendations import router as recommendations_router
from backend.app.api.users import router as users_router
from backend.app.config import settings
from backend.app.database import Base, engine
from backend.app.schemas.schemas import HealthOut
from backend.app.services.recommender_service import recommender_service

# Initialize database tables
Base.metadata.create_all(bind=engine)

app = FastAPI(
    title="ML-Powered Movie Recommendation Engine",
    description="Production-grade movie recommender powered by PyTorch Matrix Factorization and TF-IDF Content Modeling on MovieLens.",
    version="1.0.0",
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allow all during development to avoid frontend dev server port mismatches
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount API Routers
app.include_router(movies_router)
app.include_router(recommendations_router)
app.include_router(users_router)
app.include_router(models_router)


@app.get("/health", response_model=HealthOut, tags=["System"])
def health_check():
    """System health check and recommendation engine readiness status."""
    return HealthOut(
        status="HEALTHY" if recommender_service.is_initialized else "DEGRADED",
        models_loaded=recommender_service.is_initialized,
        version=recommender_service.model_version,
        database="CONNECTED",
        timestamp=datetime.datetime.utcnow().isoformat() + "Z",
    )


@app.get("/", tags=["System"])
def root_info():
    return {
        "name": "ML-Powered Movie Recommendation Engine",
        "version": recommender_service.model_version,
        "docs_url": "/docs",
        "health_url": "/health",
        "models_ready": recommender_service.is_initialized,
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend.app.main:app", host=settings.HOST, port=settings.PORT, reload=settings.DEBUG)
