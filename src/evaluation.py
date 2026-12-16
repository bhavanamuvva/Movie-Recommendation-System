"""Evaluation metrics (Precision@K, Recall@K, NDCG@K, RMSE) and result exports."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error

from src.data_loader import (
    chronological_train_test_split,
    get_project_root,
    load_raw_data,
    preprocess_data,
)
from src.recommender import MovieRecommenderSuite


def calculate_ranking_metrics(
    recommendation_function: Callable[[int, int], List[int]],
    ratings_test: pd.DataFrame,
    k: int = 10,
    relevance_threshold: float = 4.0,
) -> Dict[str, float]:
    """Compute mean Precision@K, Recall@K, and NDCG@K across test users."""
    precisions: List[float] = []
    recalls: List[float] = []
    ndcgs: List[float] = []

    for user_id, user_data in ratings_test.groupby("userId"):
        relevant_movies = set(
            user_data[user_data["rating"] >= relevance_threshold]["movieId"]
        )
        if not relevant_movies:
            continue

        recommended_movies = recommendation_function(int(user_id), k)
        hits = [1 if mid in relevant_movies else 0 for mid in recommended_movies[:k]]

        precision = sum(hits) / k
        recall = sum(hits) / len(relevant_movies)

        dcg = sum(hit / np.log2(pos + 2) for pos, hit in enumerate(hits))
        ideal_hits = min(len(relevant_movies), k)
        idcg = sum(1.0 / np.log2(pos + 2) for pos in range(ideal_hits))
        ndcg = dcg / idcg if idcg > 0 else 0.0

        precisions.append(precision)
        recalls.append(recall)
        ndcgs.append(ndcg)

    return {
        f"Precision@{k}": float(np.mean(precisions)) if precisions else 0.0,
        f"Recall@{k}": float(np.mean(recalls)) if recalls else 0.0,
        f"NDCG@{k}": float(np.mean(ndcgs)) if ndcgs else 0.0,
        "Evaluated Users": len(precisions),
    }


def evaluate_all_models(
    suite: MovieRecommenderSuite,
    ratings_test: pd.DataFrame,
    k: int = 10,
) -> pd.DataFrame:
    """Evaluate Popularity, Content-Based, KNN, SVD, and Hybrid ranking metrics."""
    model_functions = {
        "Popularity-Based": suite.popularity_recommend_for_user,
        "Content-Based": suite.content_recommend_for_user,
        "KNN Collaborative": suite.knn_recommend_for_user,
        "SVD": suite.svd_recommend_for_user,
        "Hybrid": suite.hybrid_recommend_for_user,
    }

    rows = []
    for model_name, rec_fn in model_functions.items():
        metrics = calculate_ranking_metrics(rec_fn, ratings_test, k=k)
        rows.append({"Model": model_name, **metrics})

    df = pd.DataFrame(rows)
    metric_cols = [f"Precision@{k}", f"Recall@{k}", f"NDCG@{k}"]
    df[metric_cols] = df[metric_cols].round(4)
    return df


def evaluate_rmse_models(
    suite: MovieRecommenderSuite,
    ratings_test: pd.DataFrame,
) -> pd.DataFrame:
    """Evaluate RMSE for models that support explicit rating prediction."""
    y_true = ratings_test["rating"].to_numpy(dtype=float)

    predictors = {
        "Popularity-Based": suite.popularity_predict_rating,
        "KNN Collaborative": suite.knn_predict_rating,
        "SVD": suite.svd_predict_rating,
        "Hybrid": suite.hybrid_predict_rating,
    }

    rows = []
    user_ids = ratings_test["userId"].to_numpy()
    movie_ids = ratings_test["movieId"].to_numpy()

    for model_name, pred_fn in predictors.items():
        preds = np.array(
            [pred_fn(int(uid), int(mid)) for uid, mid in zip(user_ids, movie_ids)],
            dtype=float,
        )
        preds = np.clip(preds, 0.5, 5.0)
        rmse = float(np.sqrt(mean_squared_error(y_true, preds)))
        rows.append({"Model": model_name, "RMSE": round(rmse, 4)})

    return pd.DataFrame(rows)


def save_evaluation_plots(
    ranking_df: pd.DataFrame,
    rmse_df: pd.DataFrame,
    results_dir: Path,
    k: int = 10,
) -> None:
    """Generate and save publication-ready ranking and RMSE comparison figures."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    results_dir.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-darkgrid")

    # 1. Ranking metrics bar chart
    fig, ax = plt.subplots(figsize=(11, 6), dpi=150)
    metric_cols = [f"Precision@{k}", f"Recall@{k}", f"NDCG@{k}"]
    x = np.arange(len(ranking_df))
    width = 0.25
    colors = ["#38bdf8", "#a855f7", "#22c55e"]

    for i, (col, color) in enumerate(zip(metric_cols, colors)):
        bars = ax.bar(x + (i - 1) * width, ranking_df[col], width, label=col, color=color)
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.4f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax.set_title(
        "Chronological Evaluation: Top-10 Ranking Metrics Across Models",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Recommendation Model", fontsize=11)
    ax.set_ylabel("Score", fontsize=11)
    ax.set_xticks(x)
    ax.set_xticklabels(ranking_df["Model"], rotation=15)
    ax.legend()
    plt.tight_layout()
    fig.savefig(results_dir / "ranking_comparison.png", dpi=150)
    plt.close(fig)

    # 2. RMSE comparison bar chart
    fig, ax = plt.subplots(figsize=(9, 5), dpi=150)
    rmse_colors = ["#64748b", "#38bdf8", "#a855f7", "#22c55e"][: len(rmse_df)]
    bars = ax.bar(rmse_df["Model"], rmse_df["RMSE"], color=rmse_colors, width=0.55)
    for bar in bars:
        h = bar.get_height()
        ax.annotate(
            f"{h:.4f}",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )
    ax.set_title(
        "Chronological Evaluation: Rating Prediction RMSE (Lower is Better)",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Recommendation Model", fontsize=11)
    ax.set_ylabel("RMSE", fontsize=11)
    ax.set_ylim(0, max(rmse_df["RMSE"]) * 1.18)
    plt.xticks(rotation=15)
    plt.tight_layout()
    fig.savefig(results_dir / "rmse_comparison.png", dpi=150)
    plt.close(fig)


def run_full_evaluation(
    data_dir: Optional[str | Path] = None,
    results_dir: Optional[str | Path] = None,
    test_size: float = 0.2,
    k: int = 10,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run end-to-end chronological evaluation and export CSVs and plots."""
    root = get_project_root()
    out_dir = Path(results_dir) if results_dir else (root / "results")
    out_dir.mkdir(parents=True, exist_ok=True)

    movies_raw, ratings_raw, tags_raw = load_raw_data(data_dir)
    movies, ratings, tags = preprocess_data(movies_raw, ratings_raw, tags_raw)
    ratings_train, ratings_test = chronological_train_test_split(ratings, test_size=test_size)

    suite = MovieRecommenderSuite()
    suite.fit(movies, ratings_train, tags)

    ranking_df = evaluate_all_models(suite, ratings_test, k=k)
    rmse_df = evaluate_rmse_models(suite, ratings_test)

    combined_df = ranking_df.merge(rmse_df, on="Model", how="left")
    ranking_df.to_csv(out_dir / "ranking_metrics.csv", index=False)
    rmse_df.to_csv(out_dir / "rmse_metrics.csv", index=False)
    combined_df.to_csv(out_dir / "model_comparison.csv", index=False)

    save_evaluation_plots(ranking_df, rmse_df, out_dir, k=k)
    return ranking_df, rmse_df, combined_df


if __name__ == "__main__":
    ranking, rmse, combined = run_full_evaluation()
    print("=== Ranking Metrics (Chronological Split) ===")
    print(ranking.to_string(index=False))
    print("\n=== RMSE Metrics (Chronological Split) ===")
    print(rmse.to_string(index=False))
