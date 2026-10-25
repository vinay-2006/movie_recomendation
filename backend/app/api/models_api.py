"""
Models API Router: Model status, evaluation metrics, and protected administrative retraining.
"""

import json
from pathlib import Path
from typing import Any, Dict
from fastapi import APIRouter, Header, HTTPException, Query
from backend.app.config import settings
from backend.app.schemas.schemas import ModelStatusOut, TrainJobResponse
from backend.app.services.recommender_service import recommender_service
from ml.train_pipeline import run_pipeline

router = APIRouter(prefix="/api/v1/models", tags=["Models"])


@router.get("/status", response_model=ModelStatusOut)
def get_model_status():
    """
    Returns live health and configuration of all trained recommendation models.
    """
    dataset_summary = None
    version_info = None
    train_history = None

    summary_file = settings.ARTIFACTS_DIR / "metadata" / "dataset_summary.json"
    if summary_file.exists():
        with open(summary_file, "r", encoding="utf-8") as f:
            dataset_summary = json.load(f)

    version_file = settings.ARTIFACTS_DIR / "metadata" / "version.json"
    if version_file.exists():
        with open(version_file, "r", encoding="utf-8") as f:
            version_info = json.load(f)

    hist_file = settings.ARTIFACTS_DIR / "collaborative_model" / "train_history.json"
    if hist_file.exists():
        with open(hist_file, "r", encoding="utf-8") as f:
            train_history = json.load(f)

    c_loaded = recommender_service.content_model is not None and recommender_service.content_model.is_loaded
    collab_loaded = recommender_service.collab_model is not None and recommender_service.collab_model.is_loaded
    ready = recommender_service.is_initialized

    return ModelStatusOut(
        status="READY" if ready else "UNINITIALIZED",
        model_version=recommender_service.model_version,
        content_model_loaded=c_loaded,
        collab_model_loaded=collab_loaded,
        hybrid_recommender_ready=ready,
        dataset_summary=dataset_summary,
        version_info=version_info,
        train_history=train_history,
    )


@router.get("/evaluation")
def get_evaluation_metrics():
    """
    Returns actual measured evaluation metrics from held-out test split.
    Zero fabricated numbers.
    """
    metrics_file = settings.ARTIFACTS_DIR / "evaluation" / "metrics.json"
    if not metrics_file.exists():
        raise HTTPException(status_code=404, detail="Evaluation metrics file not found. Run model evaluation first.")

    with open(metrics_file, "r", encoding="utf-8") as f:
        metrics = json.load(f)

    return metrics


@router.post("/train", response_model=TrainJobResponse)
def trigger_retraining(
    epochs: int = Query(20, ge=1, le=50),
    dim: int = Query(32, ge=8, le=128),
    lr: float = Query(0.005, ge=0.0001, le=0.1),
    x_admin_key: str = Header(..., description="Admin authentication key"),
):
    """
    Protected administrative endpoint to trigger retraining of the recommendation models.
    """
    if x_admin_key != settings.ADMIN_API_KEY:
        raise HTTPException(status_code=403, detail="Invalid admin API key.")

    try:
        new_version_info = run_pipeline(
            dataset_name="ml-latest-small",
            embedding_dim=dim,
            epochs=epochs,
            lr=lr,
            force_ingest=False,
        )
        # Reload service models
        recommender_service._load_models()

        return TrainJobResponse(
            message="Model retraining completed successfully and new artifacts loaded into memory.",
            status="SUCCESS",
            version_info=new_version_info,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Retraining failed: {str(e)}")
