"""
Tests for Data Ingestion, Schema Validation, and Preprocessing Splits.
"""

import json
from pathlib import Path
import pandas as pd
import pytest

from ml.preprocessing import extract_year_and_clean_title


def test_title_year_extraction():
    clean, year = extract_year_and_clean_title("Toy Story (1995)")
    assert clean == "Toy Story"
    assert year == "1995"

    clean, year = extract_year_and_clean_title("Matrix, The (1999)")
    assert clean == "The Matrix"
    assert year == "1999"

    clean, year = extract_year_and_clean_title("Movie Without Year")
    assert clean == "Movie Without Year"
    assert year == "Unknown"


def test_dataset_summary_exists():
    summary_path = Path("artifacts/metadata/dataset_summary.json")
    assert summary_path.exists(), "dataset_summary.json must exist"

    with open(summary_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    assert data["status"] == "VALIDATED"
    assert data["movie_count"] == 9742
    assert data["rating_count"] == 100836
    assert data["unique_users"] == 610
    assert 0.5 <= data["rating_min"] <= data["rating_max"] <= 5.0


def test_processed_movies_integrity():
    movies_path = Path("data/processed/movies_processed.csv")
    assert movies_path.exists(), "movies_processed.csv must exist"

    df = pd.read_csv(movies_path)
    assert len(df) == 9742
    expected_cols = {
        "movieId",
        "title",
        "genres",
        "clean_title",
        "release_year",
        "genres_clean",
        "tags_clean",
        "rating_count",
        "avg_rating",
        "content_soup",
    }
    assert expected_cols.issubset(set(df.columns))
    assert df["movieId"].nunique() == len(df), "Movie IDs must be unique"
    assert (df["content_soup"].str.len() > 0).all(), "Every movie must have a content soup representation"


def test_temporal_splits_integrity_and_no_leakage():
    train_path = Path("data/processed/train_ratings.csv")
    val_path = Path("data/processed/val_ratings.csv")
    test_path = Path("data/processed/test_ratings.csv")

    assert train_path.exists()
    assert val_path.exists()
    assert test_path.exists()

    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)
    test_df = pd.read_csv(test_path)

    total_len = len(train_df) + len(val_df) + len(test_df)
    assert total_len == 100836, f"Expected 100836 ratings, got {total_len}"

    # Verify temporal ordering per user with >= 5 ratings
    # In each user's history, train timestamp <= val timestamp <= test timestamp
    train_max_ts = train_df.groupby("userId")["timestamp"].max()
    val_min_ts = val_df.groupby("userId")["timestamp"].min()
    val_max_ts = val_df.groupby("userId")["timestamp"].max()
    test_min_ts = test_df.groupby("userId")["timestamp"].min()

    # For users who exist in both train and val:
    common_train_val = train_max_ts.index.intersection(val_min_ts.index)
    assert (train_max_ts.loc[common_train_val] <= val_min_ts.loc[common_train_val]).all(), (
        "Data leakage: train timestamp exceeds val timestamp"
    )

    # For users who exist in both val and test:
    common_val_test = val_max_ts.index.intersection(test_min_ts.index)
    assert (val_max_ts.loc[common_val_test] <= test_min_ts.loc[common_val_test]).all(), (
        "Data leakage: val timestamp exceeds test timestamp"
    )
