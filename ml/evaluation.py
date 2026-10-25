"""
Model Evaluation Framework.
Evaluates Rating Prediction (RMSE, MAE) and Top-N Ranking (Precision@K, Recall@K, NDCG@K, HitRate@K, Coverage)
on the held-out test split without data leakage. Benchmarks against a Popularity baseline.
"""

import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from ml.collaborative_model import CollaborativeRecommender
from ml.content_model import ContentRecommender
from ml.hybrid_model import HybridRecommender

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("ml.evaluation")


def dcg_at_k(r: List[int], k: int) -> float:
    """Computes Discounted Cumulative Gain at rank K."""
    r_arr = np.asarray(r, dtype=float)[:k]
    if r_arr.size == 0:
        return 0.0
    return float(np.sum(r_arr / np.log2(np.arange(2, r_arr.size + 2))))


def ndcg_at_k(r: List[int], k: int) -> float:
    """Computes Normalized Discounted Cumulative Gain at rank K."""
    dcg_max = dcg_at_k(sorted(r, reverse=True), k)
    if not dcg_max:
        return 0.0
    return float(dcg_at_k(r, k) / dcg_max)


def evaluate_rating_prediction(
    collab_model: CollaborativeRecommender,
    test_df: pd.DataFrame,
) -> Dict[str, float]:
    """
    Evaluates RMSE and MAE for rating prediction on known user-item pairs in the test set.
    """
    logger.info("Evaluating collaborative rating prediction on test split...")
    squared_errors = []
    absolute_errors = []
    unseen_count = 0

    for _, row in test_df.iterrows():
        uid = int(row["userId"])
        mid = int(row["movieId"])
        actual = float(row["rating"])

        pred = collab_model.predict_rating(uid, mid)
        if pred is None:
            unseen_count += 1
            continue

        squared_errors.append((pred - actual) ** 2)
        absolute_errors.append(abs(pred - actual))

    n_eval = len(squared_errors)
    rmse = float(np.sqrt(np.mean(squared_errors))) if n_eval > 0 else 0.0
    mae = float(np.mean(absolute_errors)) if n_eval > 0 else 0.0

    logger.info(f"Rating Prediction - Evaluated: {n_eval}/{len(test_df)}, RMSE: {rmse:.4f}, MAE: {mae:.4f}")
    return {
        "test_eval_count": n_eval,
        "test_unseen_count": unseen_count,
        "rmse": round(rmse, 4),
        "mae": round(mae, 4),
    }


def evaluate_ranking(
    hybrid_recommender: HybridRecommender,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    k_list: List[int] = [5, 10, 20],
    relevant_threshold: float = 3.5,
    sample_users: int = 150,
    random_seed: int = 42,
) -> Dict[str, Any]:
    """
    Evaluates Top-N ranking metrics (Precision@K, Recall@K, NDCG@K, HitRate@K, Catalog Coverage)
    across a sample of test users. Compares Hybrid vs Popularity Baseline.
    """
    logger.info("Evaluating Top-N recommendation ranking on test split...")
    rng = np.random.default_rng(random_seed)

    # Precompute popular items for baseline benchmark (from train set only to avoid leakage)
    popular_movies = (
        train_df.groupby("movieId")
        .agg(count=("rating", "count"), avg=("rating", "mean"))
        .query("count >= 10")
        .sort_values(by=["avg", "count"], ascending=False)
        .index.tolist()
    )

    # Group test ratings by user
    test_grouped = test_df.groupby("userId")
    eligible_users = [
        uid for uid, g in test_grouped
        if (g["rating"] >= relevant_threshold).sum() >= 1
    ]

    if len(eligible_users) > sample_users:
        eval_users = list(rng.choice(eligible_users, size=sample_users, replace=False))
    else:
        eval_users = eligible_users

    logger.info(f"Evaluating ranking across {len(eval_users)} test users with relevant holdouts...")

    # Train ratings map
    train_ratings_map = {}
    for uid, g in train_df.groupby("userId"):
        train_ratings_map[int(uid)] = dict(zip(g["movieId"].astype(int), g["rating"].astype(float)))

    metrics_hybrid: Dict[int, Dict[str, List[float]]] = {k: {"precision": [], "recall": [], "ndcg": [], "hit": []} for k in k_list}
    metrics_baseline: Dict[int, Dict[str, List[float]]] = {k: {"precision": [], "recall": [], "ndcg": [], "hit": []} for k in k_list}

    all_recommended_hybrid: Set[int] = set()
    all_recommended_baseline: Set[int] = set()

    for uid in eval_users:
        user_test = test_df[test_df["userId"] == uid]
        relevant_items = set(user_test[user_test["rating"] >= relevant_threshold]["movieId"])
        if not relevant_items:
            continue

        user_train_ratings = train_ratings_map.get(uid, {})
        if not user_train_ratings:
            continue

        max_k = max(k_list)

        # 1. Hybrid Recommender Predictions
        try:
            hybrid_recs = hybrid_recommender.recommend_for_user(
                user_id=uid,
                user_ratings=user_train_ratings,
                top_n=max_k,
                model_mode="hybrid",
            )
            hybrid_ids = [r["movie_id"] for r in hybrid_recs]
        except Exception as e:
            logger.debug(f"Hybrid recommendation failed for user {uid}: {e}")
            continue

        # 2. Baseline Recommender Predictions (Top popular excluding train items)
        train_ids = set(user_train_ratings.keys())
        baseline_ids = [mid for mid in popular_movies if mid not in train_ids][:max_k]

        all_recommended_hybrid.update(hybrid_ids)
        all_recommended_baseline.update(baseline_ids)

        for k in k_list:
            # Hybrid
            h_slice = hybrid_ids[:k]
            h_hits = [1 if mid in relevant_items else 0 for mid in h_slice]
            h_hit_count = sum(h_hits)

            metrics_hybrid[k]["precision"].append(h_hit_count / k)
            metrics_hybrid[k]["recall"].append(h_hit_count / len(relevant_items))
            metrics_hybrid[k]["hit"].append(1.0 if h_hit_count > 0 else 0.0)
            metrics_hybrid[k]["ndcg"].append(ndcg_at_k(h_hits, k))

            # Baseline
            b_slice = baseline_ids[:k]
            b_hits = [1 if mid in relevant_items else 0 for mid in b_slice]
            b_hit_count = sum(b_hits)

            metrics_baseline[k]["precision"].append(b_hit_count / k)
            metrics_baseline[k]["recall"].append(b_hit_count / len(relevant_items))
            metrics_baseline[k]["hit"].append(1.0 if b_hit_count > 0 else 0.0)
            metrics_baseline[k]["ndcg"].append(ndcg_at_k(b_hits, k))

    total_catalog_size = len(hybrid_recommender.movies_catalog)
    coverage_hybrid = round(len(all_recommended_hybrid) / total_catalog_size, 4) if total_catalog_size > 0 else 0.0
    coverage_baseline = round(len(all_recommended_baseline) / total_catalog_size, 4) if total_catalog_size > 0 else 0.0

    ranking_summary = {
        "num_evaluated_users": len(metrics_hybrid[k_list[0]]["precision"]),
        "catalog_size": total_catalog_size,
        "hybrid_model": {
            "catalog_coverage": coverage_hybrid,
            "unique_items_recommended": len(all_recommended_hybrid),
        },
        "popularity_baseline": {
            "catalog_coverage": coverage_baseline,
            "unique_items_recommended": len(all_recommended_baseline),
        },
    }

    for k in k_list:
        ranking_summary["hybrid_model"][f"k_{k}"] = {
            "precision": round(float(np.mean(metrics_hybrid[k]["precision"])), 4),
            "recall": round(float(np.mean(metrics_hybrid[k]["recall"])), 4),
            "ndcg": round(float(np.mean(metrics_hybrid[k]["ndcg"])), 4),
            "hit_rate": round(float(np.mean(metrics_hybrid[k]["hit"])), 4),
        }
        ranking_summary["popularity_baseline"][f"k_{k}"] = {
            "precision": round(float(np.mean(metrics_baseline[k]["precision"])), 4),
            "recall": round(float(np.mean(metrics_baseline[k]["recall"])), 4),
            "ndcg": round(float(np.mean(metrics_baseline[k]["ndcg"])), 4),
            "hit_rate": round(float(np.mean(metrics_baseline[k]["hit"])), 4),
        }

    return ranking_summary


def run_full_evaluation(
    content_model: ContentRecommender,
    collab_model: CollaborativeRecommender,
    hybrid_model: HybridRecommender,
    processed_dir: str = "data/processed",
    output_dir: str = "artifacts/evaluation",
) -> Dict[str, Any]:
    """
    Runs rating prediction and Top-N ranking evaluations, saving metrics.json.
    """
    p_path = Path(processed_dir)
    train_df = pd.read_csv(p_path / "train_ratings.csv")
    test_df = pd.read_csv(p_path / "test_ratings.csv")

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # 1. Rating prediction
    rating_metrics = evaluate_rating_prediction(collab_model, test_df)

    # 2. Ranking metrics
    ranking_metrics = evaluate_ranking(
        hybrid_recommender=hybrid_model,
        train_df=train_df,
        test_df=test_df,
        k_list=[5, 10, 20],
    )

    full_evaluation = {
        "dataset": "MovieLens ml-latest-small",
        "split_strategy": "Per-user temporal split (80/10/10)",
        "rating_prediction": rating_metrics,
        "ranking_evaluation": ranking_metrics,
        "model_architecture": {
            "collaborative": "PyTorch Latent Factor Matrix Factorization",
            "content": "TF-IDF + Cosine Similarity",
            "hybrid": "Score-Normalized Blended Recommender",
        },
    }

    metrics_file = out_path / "metrics.json"
    with open(metrics_file, "w", encoding="utf-8") as f:
        json.dump(full_evaluation, f, indent=2)

    logger.info(f"Evaluation complete! Saved comprehensive report to {metrics_file}")
    return full_evaluation
