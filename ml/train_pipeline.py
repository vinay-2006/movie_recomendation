"""
Master Training Pipeline Orchestrator for ML-Powered Movie Recommendation Engine.
Executes ingestion, preprocessing, content model training, collaborative model training,
hybrid configuration, and test-set evaluation. Persists all versioned artifacts.
"""

import argparse
import datetime
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from ml.collaborative_model import CollaborativeRecommender
from ml.content_model import ContentRecommender
from ml.evaluation import run_full_evaluation
from ml.hybrid_model import HybridRecommender
from ml.ingestion import download_dataset, save_summary_metadata, validate_dataset
from ml.preprocessing import run_preprocessing_pipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("ml.train_pipeline")


def run_pipeline(
    dataset_name: str = "ml-latest-small",
    embedding_dim: int = 32,
    epochs: int = 25,
    lr: float = 0.005,
    batch_size: int = 1024,
    random_seed: int = 42,
    force_ingest: bool = False,
) -> Dict[str, Any]:
    """
    Executes the entire end-to-end training and evaluation pipeline.
    """
    logger.info("==================================================================")
    logger.info("Starting Complete ML Movie Recommendation Pipeline Training")
    logger.info("==================================================================")

    # 1. Dataset Acquisition & Validation
    raw_dir = Path("data/raw") / dataset_name
    if force_ingest or not raw_dir.exists():
        download_dataset(dataset_name=dataset_name, raw_dir="data/raw")
    validation_report = validate_dataset(raw_dir, dataset_name=dataset_name)
    save_summary_metadata(validation_report, output_dir="artifacts/metadata")

    # 2. Preprocessing & Temporal Train/Val/Test Splits
    processed_dir = Path("data/processed")
    if force_ingest or not (processed_dir / "movies_processed.csv").exists():
        run_preprocessing_pipeline(raw_dir=str(raw_dir), processed_dir=str(processed_dir))

    movies_df = pd.read_csv(processed_dir / "movies_processed.csv")
    train_df = pd.read_csv(processed_dir / "train_ratings.csv")
    val_df = pd.read_csv(processed_dir / "val_ratings.csv")
    test_df = pd.read_csv(processed_dir / "test_ratings.csv")

    # 3. Model A: Content-Based Recommender
    logger.info("--- Step 1: Fitting Content-Based TF-IDF Model ---")
    content_model = ContentRecommender(artifacts_dir="artifacts/content_model")
    content_stats = content_model.fit(movies_df, max_features=5000, ngram_range=(1, 2))
    content_model.save()

    # 4. Model B: Collaborative Filtering PyTorch Latent Factor Model
    logger.info("--- Step 2: Training PyTorch Collaborative Matrix Factorization ---")
    collab_model = CollaborativeRecommender(artifacts_dir="artifacts/collaborative_model")
    collab_config = collab_model.fit(
        train_df=train_df,
        val_df=val_df,
        embedding_dim=embedding_dim,
        batch_size=batch_size,
        epochs=epochs,
        lr=lr,
        random_seed=random_seed,
    )
    collab_model.save()

    # 5. Model C: Hybrid Recommender Setup
    logger.info("--- Step 3: Configuring Hybrid Recommender ---")
    hybrid_model = HybridRecommender(
        content_model=content_model,
        collab_model=collab_model,
        artifacts_dir="artifacts/hybrid_model",
        default_alpha=0.65,
    )
    hybrid_model.load_catalog(movies_df)
    hybrid_model.save_config()

    # 6. Comprehensive Test Evaluation
    logger.info("--- Step 4: Running Test Set Evaluation ---")
    eval_metrics = run_full_evaluation(
        content_model=content_model,
        collab_model=collab_model,
        hybrid_model=hybrid_model,
        processed_dir="data/processed",
        output_dir="artifacts/evaluation",
    )

    # 7. Model Version & Metadata Serialization
    version_info = {
        "model_version": "1.0.0",
        "training_timestamp": datetime.datetime.utcnow().isoformat() + "Z",
        "dataset": dataset_name,
        "dataset_ratings": len(train_df) + len(val_df) + len(test_df),
        "dataset_movies": len(movies_df),
        "content_features": content_stats["vocab_size"],
        "collaborative_latent_dim": embedding_dim,
        "collaborative_best_val_rmse": collab_config["best_val_rmse"],
        "test_rmse": eval_metrics["rating_prediction"]["rmse"],
        "test_mae": eval_metrics["rating_prediction"]["mae"],
        "hybrid_precision_at_10": eval_metrics["ranking_evaluation"]["hybrid_model"]["k_10"]["precision"],
        "hybrid_ndcg_at_10": eval_metrics["ranking_evaluation"]["hybrid_model"]["k_10"]["ndcg"],
        "hybrid_catalog_coverage": eval_metrics["ranking_evaluation"]["hybrid_model"]["catalog_coverage"],
    }

    with open("artifacts/metadata/version.json", "w", encoding="utf-8") as f:
        json.dump(version_info, f, indent=2)

    # 8. Sanity Inference Verification
    logger.info("--- Step 5: Sanity Inference Verification ---")
    sample_user_id = int(train_df["userId"].iloc[0])
    sample_user_ratings = dict(
        zip(
            train_df[train_df["userId"] == sample_user_id]["movieId"],
            train_df[train_df["userId"] == sample_user_id]["rating"],
        )
    )
    sample_recs = hybrid_model.recommend_for_user(
        user_id=sample_user_id,
        user_ratings=sample_user_ratings,
        top_n=3,
        model_mode="hybrid",
    )
    logger.info(f"Verification recommendation for User {sample_user_id}:")
    for r in sample_recs:
        logger.info(f" -> '{r['clean_title']}' ({r['release_year']}) | Score: {r['recommendation_score']} | {r['explanation']['rationale']}")

    logger.info("==================================================================")
    logger.info("ML Training Pipeline Completed Successfully!")
    logger.info("==================================================================")
    return version_info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Movie Recommendation Engine Models")
    parser.add_argument("--epochs", type=int, default=25, help="Number of training epochs")
    parser.add_argument("--dim", type=int, default=32, help="Embedding dimension")
    parser.add_argument("--lr", type=float, default=0.005, help="Learning rate")
    parser.add_argument("--force", action="store_true", help="Force re-ingestion and preprocessing")
    args = parser.parse_args()

    run_pipeline(epochs=args.epochs, embedding_dim=args.dim, lr=args.lr, force_ingest=args.force)
