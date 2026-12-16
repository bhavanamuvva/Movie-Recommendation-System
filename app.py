"""MovieMatch: Interactive Movie Recommendation Web Application."""

from __future__ import annotations

from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.data_loader import (
    chronological_train_test_split,
    download_movielens_small,
    get_dataset_summary,
    get_project_root,
    load_raw_data,
    preprocess_data,
)
from src.evaluation import evaluate_all_models, evaluate_rmse_models
from src.recommender import HybridWeights, MovieRecommenderSuite

st.set_page_config(
    page_title="MovieMatch | ML Recommendation Engine",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ------------------------------------------------------------------
# Custom Dark Theme Styling
# ------------------------------------------------------------------
st.markdown(
    """
    <style>
    .stApp {
        background: radial-gradient(circle at top right, #162038 0%, #0B0F19 55%);
    }
    .hero-banner {
        background: linear-gradient(135deg, rgba(56, 189, 248, 0.14), rgba(168, 85, 247, 0.14));
        border: 1px solid rgba(148, 163, 184, 0.22);
        border-radius: 16px;
        padding: 1.4rem 1.8rem;
        margin-bottom: 1.2rem;
    }
    .hero-title {
        font-size: 2.1rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        background: linear-gradient(90deg, #38BDF8, #A855F7, #22C55E);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0;
    }
    .hero-subtitle {
        color: #CBD5E1;
        font-size: 0.98rem;
        margin-top: 0.35rem;
        margin-bottom: 0;
    }
    .movie-card {
        background: rgba(19, 26, 42, 0.88);
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 14px;
        padding: 1rem 1.15rem;
        margin-bottom: 0.75rem;
        transition: border-color 0.2s ease;
    }
    .movie-card:hover {
        border-color: rgba(56, 189, 248, 0.55);
    }
    .movie-title {
        font-size: 1.05rem;
        font-weight: 700;
        color: #F8FAFC;
        margin-bottom: 0.3rem;
    }
    .genre-pill {
        display: inline-block;
        background: rgba(56, 189, 248, 0.12);
        color: #7DD3FC;
        border: 1px solid rgba(56, 189, 248, 0.3);
        border-radius: 999px;
        padding: 0.12rem 0.55rem;
        font-size: 0.74rem;
        margin-right: 0.3rem;
        margin-bottom: 0.25rem;
    }
    .score-pill {
        display: inline-block;
        background: rgba(34, 197, 94, 0.14);
        color: #86EFAC;
        border: 1px solid rgba(34, 197, 94, 0.35);
        border-radius: 8px;
        padding: 0.18rem 0.6rem;
        font-size: 0.8rem;
        font-weight: 600;
    }
    .meta-text {
        color: #94A3B8;
        font-size: 0.82rem;
        margin-top: 0.35rem;
    }
    div[data-testid="stMetric"] {
        background: rgba(19, 26, 42, 0.85);
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 12px;
        padding: 0.8rem 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ------------------------------------------------------------------
# Cached Data & Model Pipeline
# ------------------------------------------------------------------
@st.cache_resource(show_spinner="Training MovieMatch ML models on MovieLens dataset...")
def load_pipeline():
    try:
        movies_raw, ratings_raw, tags_raw = load_raw_data()
    except FileNotFoundError:
        dataset_dir = download_movielens_small()
        movies_raw, ratings_raw, tags_raw = load_raw_data(dataset_dir)
    movies, ratings, tags = preprocess_data(movies_raw, ratings_raw, tags_raw)
    ratings_train, ratings_test = chronological_train_test_split(ratings, test_size=0.2)

    suite = MovieRecommenderSuite(
        min_popularity_ratings=20,
        knn_neighbors=10,
        svd_components=50,
        like_threshold=4.0,
        hybrid_weights=HybridWeights(collaborative=0.60, content=0.20, popularity=0.20),
    )
    suite.fit(movies, ratings_train, tags)
    summary = get_dataset_summary(movies, ratings, tags)
    return movies, ratings, tags, ratings_train, ratings_test, suite, summary


@st.cache_data(show_spinner="Loading model evaluation benchmarks...")
def load_or_compute_benchmarks(_suite: MovieRecommenderSuite, _ratings_test: pd.DataFrame):
    results_dir = get_project_root() / "results"
    ranking_path = results_dir / "ranking_metrics.csv"
    rmse_path = results_dir / "rmse_metrics.csv"

    if ranking_path.exists() and rmse_path.exists():
        ranking_df = pd.read_csv(ranking_path)
        rmse_df = pd.read_csv(rmse_path)
    else:
        ranking_df = evaluate_all_models(_suite, _ratings_test, k=10)
        rmse_df = evaluate_rmse_models(_suite, _ratings_test)

    combined_df = ranking_df.merge(rmse_df, on="Model", how="left")
    return ranking_df, rmse_df, combined_df


def render_genre_pills(genres_str: str) -> str:
    genres = [g for g in str(genres_str).split("|") if g and g != "(no genres listed)"]
    if not genres:
        return '<span class="genre-pill">Uncategorized</span>'
    return "".join(f'<span class="genre-pill">{g}</span>' for g in genres)


def render_movie_cards(df: pd.DataFrame, primary_score_col: str) -> None:
    if df.empty:
        st.info("No matching movies found for the selected criteria.")
        return

    for _, row in df.iterrows():
        pills = render_genre_pills(row["genres"])
        score_val = row[primary_score_col]
        rank_prefix = f"#{int(row['Rank'])} · " if "Rank" in row else ""
        avg_rating = row.get("avg_rating", 0.0)
        rating_count = row.get("rating_count", 0)

        breakdown_parts: List[str] = []
        for col in ("Collab Score", "Content Score", "Popularity Score"):
            if col in row and pd.notna(row[col]):
                breakdown_parts.append(f"{col}: {row[col]:.3f}")
        breakdown_html = (
            f" &nbsp;|&nbsp; {' · '.join(breakdown_parts)}" if breakdown_parts else ""
        )

        st.markdown(
            f"""
            <div class="movie-card">
                <div style="display:flex; justify-content:space-between; align-items:flex-start; gap:0.75rem; flex-wrap:wrap;">
                    <div>
                        <div class="movie-title">{rank_prefix}{row['title']}</div>
                        <div>{pills}</div>
                    </div>
                    <div class="score-pill">{primary_score_col}: {score_val:.4f}</div>
                </div>
                <div class="meta-text">
                    Community Rating: <b>{avg_rating:.2f} / 5.0</b> ({int(rating_count)} ratings){breakdown_html}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ------------------------------------------------------------------
# Main App Layout
# ------------------------------------------------------------------
movies, ratings, tags, ratings_train, ratings_test, suite, summary = load_pipeline()
ranking_df, rmse_df, combined_df = load_or_compute_benchmarks(suite, ratings_test)

st.markdown(
    """
    <div class="hero-banner">
        <h1 class="hero-title">MovieMatch — Intelligent Movie Recommendation Engine</h1>
        <p class="hero-subtitle">
            Powered by Popularity, TF-IDF Content-Based Filtering, Item-KNN Collaborative Filtering,
            SVD Matrix Factorization, and an Adaptive Cold-Start Hybrid System on MovieLens Latest Small.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Sidebar Controls
with st.sidebar:
    st.markdown("### Recommendation Controls")
    user_mode = st.radio(
        "User Profile Mode",
        ["Existing User", "New User (Cold-Start)"],
        horizontal=False,
    )

    if user_mode == "Existing User":
        selected_user_id = st.selectbox(
            "Select User ID",
            options=suite.all_users,
            index=0,
            help="Choose one of the 610 MovieLens users.",
        )
        selected_algorithm = st.selectbox(
            "Recommendation Algorithm",
            options=[
                "Hybrid",
                "KNN Collaborative",
                "SVD",
                "Content-Based",
                "Popularity-Based",
            ],
            index=0,
        )
    else:
        selected_user_id = 999999
        selected_algorithm = "Hybrid"
        all_genres = sorted(
            {
                g
                for gs in movies["genres"].str.split("|")
                for g in gs
                if g and g != "(no genres listed)"
            }
        )
        preferred_genres = st.multiselect(
            "Preferred Genres (Optional)",
            options=all_genres,
            default=["Sci-Fi", "Action"],
        )
        popular_titles = (
            movies.set_index("movieId")
            .loc[suite.popular_movie_ids[:150]]["title"]
            .tolist()
        )
        seed_titles = st.multiselect(
            "Seed Favorite Movies (Optional)",
            options=popular_titles,
            default=[],
        )

    top_n = st.slider("Number of Recommendations", min_value=5, max_value=20, value=10, step=1)

    custom_weights = suite.hybrid_weights
    if user_mode == "Existing User" and selected_algorithm == "Hybrid":
        with st.expander("Hybrid Weight Tuning", expanded=False):
            w_collab = st.slider("Collaborative Weight", 0.0, 1.0, 0.60, 0.05)
            w_content = st.slider("Content-Based Weight", 0.0, 1.0, 0.20, 0.05)
            w_pop = st.slider("Popularity Weight", 0.0, 1.0, 0.20, 0.05)
            knn_share = st.slider("KNN Share inside Collaborative", 0.0, 1.0, 0.65, 0.05)
            custom_weights = HybridWeights(
                collaborative=w_collab,
                content=w_content,
                popularity=w_pop,
                knn_share_in_collab=knn_share,
            )

    st.divider()
    st.caption(
        f"Dataset: {summary['total_movies']:,} movies · "
        f"{summary['total_users']:,} users · "
        f"{summary['total_ratings']:,} ratings"
    )

# Navigation Tabs
tab_recs, tab_search, tab_eval, tab_analytics = st.tabs(
    [
        "Personalized Recommendations",
        "Movie Search & Similar Movies",
        "Model Performance Dashboard",
        "Dataset Analytics Dashboard",
    ]
)

# ------------------------------------------------------------------
# Tab 1: Personalized & Hybrid Recommendations
# ------------------------------------------------------------------
with tab_recs:
    if user_mode == "Existing User":
        history_df = suite.get_user_history(int(selected_user_id), limit=12)
        rec_df = suite.recommend_with_details(
            user_id=int(selected_user_id),
            method=selected_algorithm,
            top_n=top_n,
            weights=custom_weights,
        )
        score_col = [
            c
            for c in rec_df.columns
            if c.endswith("Score") or c == "Predicted Rating"
        ][0]

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Active User ID", f"User {selected_user_id}")
        c2.metric("Selected Model", selected_algorithm)
        c3.metric(
            "Train History Size",
            f"{int((suite.ratings_train['userId'] == selected_user_id).sum())} ratings",
        )
        c4.metric(
            "Top Match Score",
            f"{rec_df[score_col].iloc[0]:.4f}" if not rec_df.empty else "N/A",
        )

        col_left, col_right = st.columns([1.65, 1.0], gap="large")
        with col_left:
            st.subheader(f"Top {top_n} {selected_algorithm} Recommendations")
            if "strategy" in rec_df.columns and not rec_df.empty:
                st.caption(f"Strategy applied: **{rec_df['strategy'].iloc[0]}**")
            render_movie_cards(rec_df, score_col)

        with col_right:
            st.subheader(f"User {selected_user_id} Top Rated History")
            if history_df.empty:
                st.info("No historical training ratings available for this user.")
            else:
                st.dataframe(
                    history_df[["title", "genres", "rating"]],
                    width="stretch",
                    hide_index=True,
                )
    else:
        cold_df = suite.recommend_for_new_user(
            preferred_genres=preferred_genres,
            seed_movie_titles=seed_titles,
            top_n=top_n,
        )
        strategy_used = cold_df["strategy"].iloc[0] if not cold_df.empty else "Cold-Start"
        c1, c2, c3 = st.columns(3)
        c1.metric("User Mode", "Cold-Start New User")
        c2.metric("Active Strategy", strategy_used)
        c3.metric("Selected Genres", len(preferred_genres))

        st.subheader(f"Cold-Start Recommendations ({strategy_used})")
        st.caption(
            "When no historical user ratings exist, MovieMatch dynamically shifts away from "
            "collaborative filtering and combines TF-IDF content preferences with weighted popularity."
        )
        render_movie_cards(cold_df, "Hybrid Score")

# ------------------------------------------------------------------
# Tab 2: Movie Search & Similar Movies
# ------------------------------------------------------------------
with tab_search:
    st.subheader("Find Similar Movies via TF-IDF Genre & Tag Similarity")
    search_col1, search_col2 = st.columns([2, 1])
    with search_col1:
        search_query = st.text_input(
            "Search by Movie Title",
            value="Toy Story",
            placeholder="Type part of a movie title (e.g., Matrix, Godfather, Inception)...",
        )
    with search_col2:
        sim_top_n = st.slider("Similar Movies Count", min_value=5, max_value=20, value=10, key="sim_n")

    matching_titles = movies[
        movies["title"].str.contains(search_query.strip(), case=False, regex=False)
    ]["title"].tolist()

    if not matching_titles:
        st.warning(f"No movies matched '{search_query}'. Try another title keyword.")
    else:
        chosen_title = st.selectbox(
            f"Matched Titles ({len(matching_titles)} found)",
            options=matching_titles[:100],
            index=0,
        )
        selected_movie, sim_df = suite.recommend_similar_movies(chosen_title, top_n=sim_top_n)

        if selected_movie is not None:
            mstats = suite.popularity_stats[
                suite.popularity_stats["movieId"] == selected_movie["movieId"]
            ]
            avg_r = float(mstats["average_rating"].iloc[0]) if not mstats.empty else 0.0
            cnt_r = int(mstats["rating_count"].iloc[0]) if not mstats.empty else 0

            st.markdown(
                f"""
                <div class="movie-card" style="border-color: rgba(168, 85, 247, 0.5);">
                    <div class="movie-title">Selected Movie: {selected_movie['title']}</div>
                    <div>{render_genre_pills(selected_movie['genres'])}</div>
                    <div class="meta-text">
                        Community Rating: <b>{avg_r:.2f} / 5.0</b> ({cnt_r} training ratings)
                        &nbsp;|&nbsp; Tags: <i>{selected_movie['tags'] if selected_movie['tags'] else 'No user tags'}</i>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        left_sim, right_sim = st.columns([1.35, 1.0], gap="large")
        with left_sim:
            render_movie_cards(sim_df, "Similarity")
        with right_sim:
            if not sim_df.empty:
                fig_sim = px.bar(
                    sim_df.sort_values("Similarity", ascending=True),
                    x="Similarity",
                    y="title",
                    orientation="h",
                    color="Similarity",
                    color_continuous_scale="Tealgrn",
                    title="Cosine Similarity Score",
                )
                fig_sim.update_layout(
                    template="plotly_dark",
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(19,26,42,0.7)",
                    height=460,
                    yaxis_title="",
                    coloraxis_showscale=False,
                )
                st.plotly_chart(fig_sim, width="stretch")

# ------------------------------------------------------------------
# Tab 3: Model Performance Comparison Dashboard
# ------------------------------------------------------------------
with tab_eval:
    st.subheader("Chronological Train-Test Evaluation (Per-User 80/20 Split)")
    st.caption(
        "Each user's ratings are ordered chronologically by timestamp: the earliest 80% form training history "
        "and the latest 20% serve as future held-out ground truth (relevance threshold >= 4.0 stars)."
    )

    best_ndcg_row = ranking_df.sort_values("NDCG@10", ascending=False).iloc[0]
    best_prec_row = ranking_df.sort_values("Precision@10", ascending=False).iloc[0]
    best_rmse_row = rmse_df.sort_values("RMSE", ascending=True).iloc[0]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Best Precision@10", f"{best_prec_row['Precision@10']:.4f}", best_prec_row["Model"])
    k2.metric("Best NDCG@10", f"{best_ndcg_row['NDCG@10']:.4f}", best_ndcg_row["Model"])
    k3.metric("Lowest RMSE", f"{best_rmse_row['RMSE']:.4f}", best_rmse_row["Model"])
    k4.metric("Evaluated Users", f"{int(best_ndcg_row['Evaluated Users'])}")

    chart_col1, chart_col2 = st.columns(2, gap="large")
    with chart_col1:
        melted_rank = ranking_df.melt(
            id_vars="Model",
            value_vars=["Precision@10", "Recall@10", "NDCG@10"],
            var_name="Metric",
            value_name="Score",
        )
        fig_rank = px.bar(
            melted_rank,
            x="Model",
            y="Score",
            color="Metric",
            barmode="group",
            text_auto=".4f",
            color_discrete_sequence=["#38BDF8", "#A855F7", "#22C55E"],
            title="Top-10 Ranking Performance Across All Five Models",
        )
        fig_rank.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(19,26,42,0.7)",
            height=430,
        )
        st.plotly_chart(fig_rank, width="stretch")

    with chart_col2:
        fig_rmse = px.bar(
            rmse_df,
            x="Model",
            y="RMSE",
            color="Model",
            text_auto=".4f",
            color_discrete_sequence=["#64748B", "#38BDF8", "#A855F7", "#22C55E"],
            title="Rating Prediction RMSE (Lower is Better)",
        )
        fig_rmse.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(19,26,42,0.7)",
            height=430,
            showlegend=False,
        )
        st.plotly_chart(fig_rmse, width="stretch")

    st.markdown("#### Full Benchmark Table")
    st.dataframe(combined_df, width="stretch", hide_index=True)
    st.caption(
        "Note: Content-Based Filtering computes TF-IDF cosine similarity for item ranking rather than "
        "explicit 0.5–5.0 star rating prediction, so RMSE is reported for Popularity, KNN, SVD, and Hybrid."
    )

# ------------------------------------------------------------------
# Tab 4: Dataset Analytics Dashboard
# ------------------------------------------------------------------
with tab_analytics:
    st.subheader("MovieLens Latest Small — Exploratory Analytics")
    a1, a2, a3, a4, a5 = st.columns(5)
    a1.metric("Total Movies", f"{summary['total_movies']:,}")
    a2.metric("Active Users", f"{summary['total_users']:,}")
    a3.metric("Total Ratings", f"{summary['total_ratings']:,}")
    a4.metric("Mean Rating", f"{summary['mean_rating']:.2f} ★")
    a5.metric("Matrix Sparsity", f"{summary['matrix_sparsity'] * 100:.2f}%")

    row1_c1, row1_c2 = st.columns(2, gap="large")
    with row1_c1:
        rating_dist = ratings["rating"].value_counts().sort_index().reset_index()
        rating_dist.columns = ["Rating", "Count"]
        fig_rdist = px.bar(
            rating_dist,
            x="Rating",
            y="Count",
            text_auto=True,
            color="Count",
            color_continuous_scale="Blues",
            title="Rating Value Distribution (0.5 to 5.0 Stars)",
        )
        fig_rdist.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(19,26,42,0.7)",
            coloraxis_showscale=False,
        )
        st.plotly_chart(fig_rdist, width="stretch")

    with row1_c2:
        genre_series = movies["genres"].str.split("|").explode()
        genre_series = genre_series[genre_series != "(no genres listed)"]
        genre_df = genre_series.value_counts().head(15).reset_index()
        genre_df.columns = ["Genre", "Movies"]
        fig_genres = px.bar(
            genre_df,
            x="Genre",
            y="Movies",
            color="Movies",
            color_continuous_scale="Purples",
            title="Top 15 Movie Genres",
        )
        fig_genres.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(19,26,42,0.7)",
            coloraxis_showscale=False,
        )
        st.plotly_chart(fig_genres, width="stretch")

    row2_c1, row2_c2 = st.columns(2, gap="large")
    with row2_c1:
        most_rated = (
            ratings.groupby("movieId")
            .agg(rating_count=("rating", "count"), avg_rating=("rating", "mean"))
            .reset_index()
            .merge(movies[["movieId", "title"]], on="movieId")
            .sort_values("rating_count", ascending=False)
            .head(10)
            .sort_values("rating_count", ascending=True)
        )
        fig_top = px.bar(
            most_rated,
            x="rating_count",
            y="title",
            orientation="h",
            color="avg_rating",
            color_continuous_scale="Tealgrn",
            title="Top 10 Most Rated Movies",
        )
        fig_top.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(19,26,42,0.7)",
            yaxis_title="",
        )
        st.plotly_chart(fig_top, width="stretch")

    with row2_c2:
        yearly = (
            pd.to_datetime(ratings["timestamp"], unit="s")
            .dt.year.value_counts()
            .sort_index()
            .reset_index()
        )
        yearly.columns = ["Year", "Ratings"]
        fig_year = px.area(
            yearly,
            x="Year",
            y="Ratings",
            title=f"Rating Volume Over Time ({summary['date_start']} to {summary['date_end']})",
            color_discrete_sequence=["#38BDF8"],
        )
        fig_year.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(19,26,42,0.7)",
        )
        st.plotly_chart(fig_year, width="stretch")
