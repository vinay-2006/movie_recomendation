"""
Data Preprocessing and Train/Val/Test Split Module for MovieLens.
Enriches movie metadata with release years and aggregated user tags.
Performs a leak-free stratified temporal split of interactions.
"""

import json
import logging
import re
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("ml.preprocessing")


def extract_year_and_clean_title(title: str) -> Tuple[str, str]:
    """
    Extracts release year from title e.g., 'Toy Story (1995)' -> ('Toy Story', '1995').
    If no year found, returns (title, 'Unknown').
    """
    if not isinstance(title, str):
        return "", "Unknown"

    title = title.strip()
    match = re.search(r"\((\d{4})\)$", title)
    if match:
        year = match.group(1)
        clean = title[: match.start()].strip()
        # Handle trailing articles e.g., 'Matrix, The' -> 'The Matrix'
        if ", The" in clean:
            clean = "The " + clean.replace(", The", "")
        elif ", A" in clean:
            clean = "A " + clean.replace(", A", "")
        elif ", An" in clean:
            clean = "An " + clean.replace(", An", "")
        return clean, year
    return title, "Unknown"


def enrich_movie_metadata(raw_dir: str = "data/raw/ml-latest-small") -> pd.DataFrame:
    """
    Loads raw movies, ratings, and tags; extracts years, aggregates tags,
    computes catalog rating metrics, and constructs a content soup.
    """
    raw_path = Path(raw_dir)
    movies_df = pd.read_csv(raw_path / "movies.csv")
    ratings_df = pd.read_csv(raw_path / "ratings.csv")
    tags_df = pd.read_csv(raw_path / "tags.csv")

    logger.info("Enriching movie metadata...")

    # Extract year and clean title
    years = []
    clean_titles = []
    for t in movies_df["title"]:
        c_title, yr = extract_year_and_clean_title(t)
        clean_titles.append(c_title)
        years.append(yr)

    movies_df["clean_title"] = clean_titles
    movies_df["release_year"] = years

    # Clean genres: replace pipe with space, handle '(no genres listed)'
    def clean_genres(g: str) -> str:
        if not isinstance(g, str) or g == "(no genres listed)":
            return ""
        return " ".join([genre.replace("-", "").strip() for genre in g.split("|")])

    movies_df["genres_clean"] = movies_df["genres"].apply(clean_genres)

    # Aggregate tags per movie
    tags_df["tag_clean"] = tags_df["tag"].astype(str).str.lower().str.replace(r"[^\w\s]", " ", regex=True).str.strip()
    # Deduplicate tags per movie
    movie_tags = (
        tags_df.groupby("movieId")["tag_clean"]
        .apply(lambda s: " ".join(sorted(set(s.dropna()))))
        .reset_index(name="tags_clean")
    )

    movies_df = movies_df.merge(movie_tags, on="movieId", how="left")
    movies_df["tags_clean"] = movies_df["tags_clean"].fillna("")

    # Rating statistics per movie
    rating_stats = (
        ratings_df.groupby("movieId")
        .agg(
            rating_count=("rating", "count"),
            avg_rating=("rating", "mean"),
        )
        .reset_index()
    )
    rating_stats["avg_rating"] = rating_stats["avg_rating"].round(2)

    movies_df = movies_df.merge(rating_stats, on="movieId", how="left")
    movies_df["rating_count"] = movies_df["rating_count"].fillna(0).astype(int)
    movies_df["avg_rating"] = movies_df["avg_rating"].fillna(0.0)

    # Construct rich text soup for content representation:
    # We combine clean title (weighted), genres (weighted), release year, and user tags
    def build_soup(row) -> str:
        tokens = []
        # Include clean title
        tokens.append(row["clean_title"])
        # Duplicate genres to give appropriate weight to thematic genre signals
        if row["genres_clean"]:
            tokens.append(row["genres_clean"])
            tokens.append(row["genres_clean"])
        # Include tags
        if row["tags_clean"]:
            tokens.append(row["tags_clean"])
        # Include year if known
        if row["release_year"] != "Unknown":
            tokens.append(f"year_{row['release_year']}")
        return " ".join(tokens)

    movies_df["content_soup"] = movies_df.apply(build_soup, axis=1)

    logger.info(f"Processed metadata for {len(movies_df)} movies.")
    return movies_df


def create_train_val_test_splits(
    raw_dir: str = "data/raw/ml-latest-small",
    test_ratio: float = 0.10,
    val_ratio: float = 0.10,
    min_ratings_per_user: int = 5,
    random_seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict]:
    """
    Creates reproducible, leak-free train/val/test splits using a per-user temporal split.
    For each user with at least `min_ratings_per_user`, interactions are sorted chronologically:
    - Earliest (1 - val_ratio - test_ratio) -> Train
    - Subsequent val_ratio -> Validation
    - Final test_ratio -> Test
    This simulates actual deployment where past interactions predict future recommendations.
    """
    logger.info("Splitting ratings chronologically per user...")
    ratings_path = Path(raw_dir) / "ratings.csv"
    ratings_df = pd.read_csv(ratings_path)

    # Sort globally by userId and timestamp
    ratings_df = ratings_df.sort_values(by=["userId", "timestamp"]).reset_index(drop=True)

    train_rows = []
    val_rows = []
    test_rows = []

    user_grouped = ratings_df.groupby("userId")
    for user_id, group in user_grouped:
        n = len(group)
        if n < min_ratings_per_user:
            # For users with very few ratings, keep in training to ensure latent factor estimation
            train_rows.append(group)
        else:
            n_test = max(1, int(np.round(n * test_ratio)))
            n_val = max(1, int(np.round(n * val_ratio)))
            n_train = n - n_val - n_test

            if n_train < 1:
                n_train = max(1, n - 2)
                n_val = 1
                n_test = max(0, n - n_train - n_val)

            train_rows.append(group.iloc[:n_train])
            val_rows.append(group.iloc[n_train : n_train + n_val])
            test_rows.append(group.iloc[n_train + n_val :])

    train_df = pd.concat(train_rows, ignore_index=True)
    val_df = pd.concat(val_rows, ignore_index=True)
    test_df = pd.concat(test_rows, ignore_index=True)

    split_meta = {
        "strategy": "per_user_temporal_split",
        "random_seed": random_seed,
        "total_interactions": len(ratings_df),
        "train_interactions": len(train_df),
        "val_interactions": len(val_df),
        "test_interactions": len(test_df),
        "train_ratio_actual": round(len(train_df) / len(ratings_df), 4),
        "val_ratio_actual": round(len(val_df) / len(ratings_df), 4),
        "test_ratio_actual": round(len(test_df) / len(ratings_df), 4),
        "train_users": int(train_df["userId"].nunique()),
        "val_users": int(val_df["userId"].nunique()),
        "test_users": int(test_df["userId"].nunique()),
        "train_movies": int(train_df["movieId"].nunique()),
        "val_movies": int(val_df["movieId"].nunique()),
        "test_movies": int(test_df["movieId"].nunique()),
    }

    logger.info(
        f"Split complete: Train={len(train_df)} ({split_meta['train_ratio_actual']*100:.1f}%), "
        f"Val={len(val_df)} ({split_meta['val_ratio_actual']*100:.1f}%), "
        f"Test={len(test_df)} ({split_meta['test_ratio_actual']*100:.1f}%)"
    )

    return train_df, val_df, test_df, split_meta


def run_preprocessing_pipeline(
    raw_dir: str = "data/raw/ml-latest-small",
    processed_dir: str = "data/processed",
) -> Dict:
    """
    Orchestrates metadata enrichment and interaction splitting, saving processed files.
    """
    out_dir = Path(processed_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Enrich movies
    movies_df = enrich_movie_metadata(raw_dir)
    movies_path = out_dir / "movies_processed.csv"
    movies_df.to_csv(movies_path, index=False)
    logger.info(f"Saved processed movies to {movies_path}")

    # 2. Split ratings
    train_df, val_df, test_df, split_meta = create_train_val_test_splits(raw_dir)
    train_df.to_csv(out_dir / "train_ratings.csv", index=False)
    val_df.to_csv(out_dir / "val_ratings.csv", index=False)
    test_df.to_csv(out_dir / "test_ratings.csv", index=False)

    # 3. Save split metadata
    meta_path = out_dir / "split_metadata.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(split_meta, f, indent=2)

    logger.info(f"Saved split metadata to {meta_path}")
    return split_meta


if __name__ == "__main__":
    run_preprocessing_pipeline()
