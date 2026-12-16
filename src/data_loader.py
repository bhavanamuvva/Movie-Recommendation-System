"""Dataset loading, preprocessing, and chronological splitting utilities."""

from __future__ import annotations

import tempfile
import urllib.request
import zipfile
from pathlib import Path
from typing import Optional, Tuple

import pandas as pd
from sklearn.model_selection import train_test_split

MOVIELENS_SMALL_URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"


def get_project_root() -> Path:
    """Return the repository root directory regardless of caller location."""
    return Path(__file__).resolve().parent.parent


def resolve_dataset_dir(data_dir: Optional[str | Path] = None) -> Path:
    """Locate the extracted MovieLens Latest Small directory or extract from ZIP.

    Checks user-specified path, repository `data/ml-latest-small`, relative paths
    for notebook execution, system temp cache, and `/content/ml-latest-small` for Google Colab.
    """
    candidates: list[Path] = []
    if data_dir is not None:
        candidates.append(Path(data_dir))

    root = get_project_root()
    candidates.extend(
        [
            root / "data" / "ml-latest-small",
            Path("data/ml-latest-small"),
            Path("../data/ml-latest-small"),
            Path("ml-latest-small"),
            Path(tempfile.gettempdir()) / "movielens_data" / "ml-latest-small",
            Path("/content/ml-latest-small"),
        ]
    )

    for candidate in candidates:
        if (candidate / "movies.csv").exists() and (candidate / "ratings.csv").exists():
            return candidate.resolve()

    zip_candidates = [
        root / "data" / "ml-latest-small.zip",
        root / "ml-latest-small.zip",
        Path("data/ml-latest-small.zip"),
        Path("../data/ml-latest-small.zip"),
        Path("ml-latest-small.zip"),
        Path("/content/ml-latest-small.zip"),
    ]
    for zip_path in zip_candidates:
        if zip_path.exists():
            extract_parent = zip_path.parent
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(extract_parent)
            extracted = extract_parent / "ml-latest-small"
            if (extracted / "movies.csv").exists():
                return extracted.resolve()

    raise FileNotFoundError(
        "Could not find the MovieLens Latest Small dataset. "
        "Place extracted CSVs in 'data/ml-latest-small/' or download "
        f"ml-latest-small.zip from {MOVIELENS_SMALL_URL}."
    )


def download_movielens_small(target_dir: Optional[str | Path] = None) -> Path:
    """Download and extract the MovieLens Latest Small dataset if missing."""
    data_root = Path(target_dir) if target_dir else (get_project_root() / "data")
    try:
        data_root.mkdir(parents=True, exist_ok=True)
        probe = data_root / ".write_test"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
    except OSError:
        data_root = Path(tempfile.gettempdir()) / "movielens_data"
        data_root.mkdir(parents=True, exist_ok=True)

    extracted_dir = data_root / "ml-latest-small"

    if (extracted_dir / "movies.csv").exists() and (extracted_dir / "ratings.csv").exists():
        return extracted_dir.resolve()

    zip_path = data_root / "ml-latest-small.zip"
    if not zip_path.exists():
        urllib.request.urlretrieve(MOVIELENS_SMALL_URL, zip_path)

    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(data_root)

    return extracted_dir.resolve()


def load_raw_data(
    data_dir: Optional[str | Path] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load raw movies, ratings, and tags DataFrames from MovieLens Latest Small."""
    dataset_path = resolve_dataset_dir(data_dir)
    movies = pd.read_csv(dataset_path / "movies.csv")
    ratings = pd.read_csv(dataset_path / "ratings.csv")
    tags = pd.read_csv(dataset_path / "tags.csv")
    return movies, ratings, tags


def preprocess_data(
    movies: pd.DataFrame,
    ratings: pd.DataFrame,
    tags: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Clean and validate movies, ratings, and tags DataFrames."""
    movies_clean = movies.drop_duplicates(subset="movieId").copy()

    ratings_clean = ratings.drop_duplicates(subset=["userId", "movieId"]).copy()
    ratings_clean = ratings_clean[ratings_clean["rating"].between(0.5, 5.0)].copy()

    valid_movie_ids = set(movies_clean["movieId"])
    ratings_clean = ratings_clean[ratings_clean["movieId"].isin(valid_movie_ids)].copy()

    tags_clean = tags.drop_duplicates().copy()
    tags_clean = tags_clean[tags_clean["movieId"].isin(valid_movie_ids)].copy()
    tags_clean["tag"] = tags_clean["tag"].fillna("").astype(str)

    movies_clean = movies_clean.reset_index(drop=True)
    ratings_clean = ratings_clean.reset_index(drop=True)
    tags_clean = tags_clean.reset_index(drop=True)

    return movies_clean, ratings_clean, tags_clean


def chronological_train_test_split(
    ratings: pd.DataFrame,
    test_size: float = 0.2,
    min_train_ratings: int = 1,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split each user's ratings chronologically by timestamp.

    For each user, ratings are sorted in ascending order of `timestamp` (with
    `movieId` as deterministic tie-breaker). The earliest `(1 - test_size)`
    portion forms the training set and the most recent `test_size` portion
    forms the test set. Per-user chronological splitting avoids future data
    leakage while ensuring every user has historical interactions in train.
    """
    if not 0.0 < test_size < 1.0:
        raise ValueError("test_size must be strictly between 0 and 1.")

    sorted_ratings = ratings.sort_values(["userId", "timestamp", "movieId"]).reset_index(drop=True)

    train_parts: list[pd.DataFrame] = []
    test_parts: list[pd.DataFrame] = []

    for _, user_df in sorted_ratings.groupby("userId", sort=False):
        n_total = len(user_df)
        n_test = max(1, int(round(n_total * test_size)))
        n_train = max(min_train_ratings, n_total - n_test)
        if n_train >= n_total:
            train_parts.append(user_df)
        else:
            train_parts.append(user_df.iloc[:n_train])
            test_parts.append(user_df.iloc[n_train:])

    ratings_train = pd.concat(train_parts, ignore_index=True)
    ratings_test = (
        pd.concat(test_parts, ignore_index=True)
        if test_parts
        else sorted_ratings.iloc[0:0].copy()
    )
    return ratings_train, ratings_test


def random_train_test_split(
    ratings: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Perform standard random train-test split for baseline comparison."""
    return train_test_split(ratings, test_size=test_size, random_state=random_state)


def get_dataset_summary(
    movies: pd.DataFrame,
    ratings: pd.DataFrame,
    tags: pd.DataFrame,
) -> dict:
    """Compute high-level summary statistics for analytics and reporting."""
    n_users = int(ratings["userId"].nunique())
    n_movies_total = int(movies["movieId"].nunique())
    n_movies_rated = int(ratings["movieId"].nunique())
    n_ratings = int(len(ratings))
    sparsity = 1.0 - (n_ratings / (n_users * n_movies_total)) if n_users and n_movies_total else 0.0

    ts_min = pd.to_datetime(ratings["timestamp"].min(), unit="s")
    ts_max = pd.to_datetime(ratings["timestamp"].max(), unit="s")

    return {
        "total_movies": n_movies_total,
        "rated_movies": n_movies_rated,
        "total_users": n_users,
        "total_ratings": n_ratings,
        "total_tags": int(len(tags)),
        "mean_rating": float(ratings["rating"].mean()),
        "median_rating": float(ratings["rating"].median()),
        "matrix_sparsity": float(sparsity),
        "date_start": ts_min.strftime("%Y-%m-%d"),
        "date_end": ts_max.strftime("%Y-%m-%d"),
    }
