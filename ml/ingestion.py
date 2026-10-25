"""
Data Ingestion and Schema Validation for MovieLens Dataset.
Downloads MovieLens dataset, validates schemas, ensures data integrity,
and generates summary statistics without fabricating records.
"""

import io
import json
import logging
import os
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
import requests
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("ml.ingestion")

MOVIELENS_URLS = {
    "ml-latest-small": "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip",
    "ml-25m": "https://files.grouplens.org/datasets/movielens/ml-25m.zip",
}

EXPECTED_FILES = ["movies.csv", "ratings.csv", "tags.csv", "links.csv"]

EXPECTED_SCHEMAS = {
    "movies.csv": {"movieId": "int64", "title": "object", "genres": "object"},
    "ratings.csv": {"userId": "int64", "movieId": "int64", "rating": "float64", "timestamp": "int64"},
    "tags.csv": {"userId": "int64", "movieId": "int64", "tag": "object", "timestamp": "int64"},
    "links.csv": {"movieId": "int64", "imdbId": "object", "tmdbId": "float64"},
}


@dataclass
class DatasetValidationReport:
    dataset_name: str
    source_url: str
    status: str
    raw_path: str
    movie_count: int
    rating_count: int
    tag_count: int
    unique_users: int
    unique_movies_rated: int
    rating_min: float
    rating_max: float
    rating_mean: float
    rating_std: float
    missing_values: Dict[str, Dict[str, int]]
    duplicate_ratings: int
    unmatched_movie_ids_in_ratings: int
    timestamp_min: int
    timestamp_max: int
    genres_count: int


def download_dataset(
    dataset_name: str = "ml-latest-small",
    raw_dir: str = "data/raw",
    force_download: bool = False,
) -> Path:
    """
    Downloads and extracts the MovieLens dataset into the raw directory.
    """
    if dataset_name not in MOVIELENS_URLS:
        raise ValueError(f"Unsupported dataset: {dataset_name}. Supported: {list(MOVIELENS_URLS.keys())}")

    dest_folder = Path(raw_dir) / dataset_name
    dest_folder.mkdir(parents=True, exist_ok=True)

    all_exist = all((dest_folder / f).is_file() for f in EXPECTED_FILES)
    if all_exist and not force_download:
        logger.info(f"Dataset '{dataset_name}' already exists at {dest_folder}. Skipping download.")
        return dest_folder

    url = MOVIELENS_URLS[dataset_name]
    logger.info(f"Downloading {dataset_name} from {url}...")

    response = requests.get(url, stream=True, timeout=60)
    response.raise_for_status()

    zip_bytes = io.BytesIO(response.content)
    with zipfile.ZipFile(zip_bytes) as z:
        for member in z.namelist():
            # Zip contains a root folder like 'ml-latest-small/movies.csv'
            parts = member.split("/")
            if len(parts) > 1 and parts[1] in EXPECTED_FILES:
                filename = parts[1]
                target_path = dest_folder / filename
                with z.open(member) as src, open(target_path, "wb") as dst:
                    dst.write(src.read())
                logger.info(f"Extracted {filename} -> {target_path}")

    logger.info(f"Successfully downloaded and extracted {dataset_name} to {dest_folder}")
    return dest_folder


def validate_dataset(dataset_folder: Path, dataset_name: str = "ml-latest-small") -> DatasetValidationReport:
    """
    Validates schemas, data constraints, missing values, duplicates, and ranges.
    """
    logger.info(f"Validating dataset at {dataset_folder}...")

    for f in EXPECTED_FILES:
        path = dataset_folder / f
        if not path.is_file():
            raise FileNotFoundError(f"Missing required dataset file: {path}")

    # Load dataframes
    movies_df = pd.read_csv(dataset_folder / "movies.csv")
    ratings_df = pd.read_csv(dataset_folder / "ratings.csv")
    tags_df = pd.read_csv(dataset_folder / "tags.csv")
    links_df = pd.read_csv(dataset_folder / "links.csv")

    # 1. Schema check
    for df, name in [(movies_df, "movies.csv"), (ratings_df, "ratings.csv"), (tags_df, "tags.csv")]:
        expected_cols = set(EXPECTED_SCHEMAS[name].keys())
        actual_cols = set(df.columns)
        if not expected_cols.issubset(actual_cols):
            raise ValueError(f"Schema mismatch in {name}. Expected at least {expected_cols}, got {actual_cols}")

    # 2. Rating range check (MovieLens ratings are 0.5 to 5.0 in steps of 0.5)
    r_min = float(ratings_df["rating"].min())
    r_max = float(ratings_df["rating"].max())
    if r_min < 0.5 or r_max > 5.0:
        raise ValueError(f"Invalid rating values found: range [{r_min}, {r_max}], expected [0.5, 5.0]")

    # 3. Duplicate rating check for (userId, movieId)
    dup_count = int(ratings_df.duplicated(subset=["userId", "movieId"]).sum())
    if dup_count > 0:
        logger.warning(f"Found {dup_count} duplicate (userId, movieId) entries in ratings.csv")

    # 4. Check for orphan ratings (movieId in ratings but not in movies)
    movie_ids_in_catalog = set(movies_df["movieId"])
    rating_movie_ids = set(ratings_df["movieId"])
    unmatched_movies = len(rating_movie_ids - movie_ids_in_catalog)
    if unmatched_movies > 0:
        logger.warning(f"Found {unmatched_movies} movie IDs in ratings that do not exist in movies.csv")

    # 5. Missing values
    missing_info = {
        "movies": {k: int(v) for k, v in movies_df.isnull().sum().items()},
        "ratings": {k: int(v) for k, v in ratings_df.isnull().sum().items()},
        "tags": {k: int(v) for k, v in tags_df.isnull().sum().items()},
        "links": {k: int(v) for k, v in links_df.isnull().sum().items()},
    }

    # 6. Extract unique genres
    genres_set = set()
    for g_str in movies_df["genres"].dropna():
        for g in g_str.split("|"):
            genres_set.add(g.strip())

    report = DatasetValidationReport(
        dataset_name=dataset_name,
        source_url=MOVIELENS_URLS.get(dataset_name, ""),
        status="VALIDATED",
        raw_path=str(dataset_folder),
        movie_count=len(movies_df),
        rating_count=len(ratings_df),
        tag_count=len(tags_df),
        unique_users=int(ratings_df["userId"].nunique()),
        unique_movies_rated=int(ratings_df["movieId"].nunique()),
        rating_min=r_min,
        rating_max=r_max,
        rating_mean=float(ratings_df["rating"].mean()),
        rating_std=float(ratings_df["rating"].std()),
        missing_values=missing_info,
        duplicate_ratings=dup_count,
        unmatched_movie_ids_in_ratings=unmatched_movies,
        timestamp_min=int(ratings_df["timestamp"].min()),
        timestamp_max=int(ratings_df["timestamp"].max()),
        genres_count=len(genres_set),
    )

    logger.info(
        f"Validation PASSED: {report.movie_count} movies, {report.rating_count} ratings across "
        f"{report.unique_users} users. Rating mean: {report.rating_mean:.2f} (std: {report.rating_std:.2f})."
    )
    return report


def save_summary_metadata(report: DatasetValidationReport, output_dir: str = "artifacts/metadata") -> Path:
    """
    Saves the dataset validation report to artifacts/metadata/dataset_summary.json.
    """
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    summary_file = out_path / "dataset_summary.json"

    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump(asdict(report), f, indent=2)

    logger.info(f"Saved dataset metadata summary to {summary_file}")
    return summary_file


if __name__ == "__main__":
    folder = download_dataset("ml-latest-small")
    rep = validate_dataset(folder, "ml-latest-small")
    save_summary_metadata(rep)
