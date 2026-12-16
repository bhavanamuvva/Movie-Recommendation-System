"""Core recommendation models: Popularity, Content-Based, KNN, SVD, and Hybrid."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.neighbors import NearestNeighbors


def _min_max_normalize(values: np.ndarray) -> np.ndarray:
    """Scale a 1D numeric array to [0, 1], returning zeros if constant."""
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return arr
    v_min = float(np.min(arr))
    v_max = float(np.max(arr))
    if v_max - v_min <= 1e-12:
        return np.zeros_like(arr, dtype=float)
    return (arr - v_min) / (v_max - v_min)


@dataclass
class HybridWeights:
    """Weights controlling the Hybrid Recommendation blend."""

    collaborative: float = 0.60
    content: float = 0.20
    popularity: float = 0.20
    knn_share_in_collab: float = 0.65

    def normalized(self) -> Tuple[float, float, float]:
        total = self.collaborative + self.content + self.popularity
        if total <= 0:
            return (0.60, 0.20, 0.20)
        return (
            self.collaborative / total,
            self.content / total,
            self.popularity / total,
        )


class MovieRecommenderSuite:
    """Unified suite housing all five recommendation algorithms and cold-start logic."""

    MODEL_NAMES = [
        "Popularity-Based",
        "Content-Based",
        "KNN Collaborative",
        "SVD",
        "Hybrid",
    ]

    def __init__(
        self,
        min_popularity_ratings: int = 20,
        knn_neighbors: int = 10,
        svd_components: int = 50,
        like_threshold: float = 4.0,
        hybrid_weights: Optional[HybridWeights] = None,
        random_state: int = 42,
    ) -> None:
        self.min_popularity_ratings = min_popularity_ratings
        self.knn_neighbors = knn_neighbors
        self.svd_components = svd_components
        self.like_threshold = like_threshold
        self.hybrid_weights = hybrid_weights or HybridWeights()
        self.random_state = random_state

        self.is_fitted = False
        self.movies: pd.DataFrame = pd.DataFrame()
        self.ratings_train: pd.DataFrame = pd.DataFrame()
        self.tags: pd.DataFrame = pd.DataFrame()

        self.all_users: List[int] = []
        self.all_movie_ids: List[int] = []
        self.user_to_index: Dict[int, int] = {}
        self.movie_to_index: Dict[int, int] = {}
        self.rating_matrix: np.ndarray = np.empty((0, 0), dtype=np.float32)
        self.global_mean: float = 3.5

        # Popularity artifacts
        self.popularity_stats: pd.DataFrame = pd.DataFrame()
        self.popular_movie_ids: List[int] = []
        self.popularity_rating_map: Dict[int, float] = {}
        self.popularity_score_vector: np.ndarray = np.empty(0, dtype=float)

        # Content-based artifacts
        self.movie_features: pd.DataFrame = pd.DataFrame()
        self.tfidf: Optional[TfidfVectorizer] = None
        self.tfidf_matrix = None
        self.content_knn: Optional[NearestNeighbors] = None
        self.movie_id_to_feature_idx: Dict[int, int] = {}

        # KNN collaborative artifacts
        self.knn_model: Optional[NearestNeighbors] = None
        self.knn_distances: np.ndarray = np.empty((0, 0), dtype=np.float32)
        self.knn_indices: np.ndarray = np.empty((0, 0), dtype=np.int32)

        # SVD artifacts (store compact factors instead of full dense user x movie matrix)
        self.svd_model: Optional[TruncatedSVD] = None
        self.user_factors: np.ndarray = np.empty((0, 0), dtype=np.float32)
        self.svd_components_matrix: np.ndarray = np.empty((0, 0), dtype=np.float32)
        self.explained_variance_ratio: float = 0.0

    def fit(
        self,
        movies: pd.DataFrame,
        ratings_train: pd.DataFrame,
        tags: Optional[pd.DataFrame] = None,
    ) -> "MovieRecommenderSuite":
        """Fit Popularity, Content-Based, KNN Collaborative, and SVD models."""
        self.movies = movies.drop_duplicates(subset="movieId").reset_index(drop=True).copy()
        self.ratings_train = ratings_train.copy()
        self.tags = (
            tags.copy()
            if tags is not None
            else pd.DataFrame(columns=["userId", "movieId", "tag", "timestamp"])
        )

        self.all_users = sorted(self.ratings_train["userId"].unique().tolist())
        self.all_movie_ids = sorted(self.movies["movieId"].unique().tolist())
        self.user_to_index = {uid: idx for idx, uid in enumerate(self.all_users)}
        self.movie_to_index = {mid: idx for idx, mid in enumerate(self.all_movie_ids)}
        self.global_mean = float(self.ratings_train["rating"].mean()) if len(self.ratings_train) else 3.5

        # Build compact float32 user-movie rating matrix directly without heavy DataFrame pivot
        mat = np.zeros((len(self.all_users), len(self.all_movie_ids)), dtype=np.float32)
        u_idx = self.ratings_train["userId"].map(self.user_to_index).to_numpy()
        m_idx = self.ratings_train["movieId"].map(self.movie_to_index).to_numpy()
        mat[u_idx, m_idx] = self.ratings_train["rating"].to_numpy(dtype=np.float32)
        self.rating_matrix = mat

        self._fit_popularity()
        self._fit_content_based()
        self._fit_knn()
        self._fit_svd()

        self.is_fitted = True
        return self

    def _fit_popularity(self) -> None:
        stats = (
            self.ratings_train.groupby("movieId")
            .agg(average_rating=("rating", "mean"), rating_count=("rating", "count"))
            .reset_index()
        )
        self.popularity_stats = stats
        self.popularity_rating_map = (
            stats.set_index("movieId")["average_rating"].to_dict()
        )

        qualified = stats[stats["rating_count"] >= self.min_popularity_ratings].sort_values(
            ["average_rating", "rating_count"],
            ascending=False,
        )
        if qualified.empty:
            qualified = stats.sort_values(["average_rating", "rating_count"], ascending=False)
        self.popular_movie_ids = qualified["movieId"].tolist()

        # Bayesian/weighted popularity vector aligned to all_movie_ids for hybrid & scoring
        m = max(1, self.min_popularity_ratings)
        c = self.global_mean
        raw_pop = np.full(len(self.all_movie_ids), c * 0.5, dtype=float)
        for row in stats.itertuples(index=False):
            idx = self.movie_to_index.get(row.movieId)
            if idx is not None:
                v = float(row.rating_count)
                r = float(row.average_rating)
                weighted = (v / (v + m)) * r + (m / (v + m)) * c
                raw_pop[idx] = weighted * np.log1p(v) / np.log1p(max(stats["rating_count"].max(), 1))
        self.popularity_score_vector = _min_max_normalize(raw_pop)

    def _fit_content_based(self) -> None:
        if not self.tags.empty:
            tag_text = (
                self.tags.groupby("movieId")["tag"]
                .apply(lambda x: " ".join(x.astype(str)))
                .reset_index()
            )
            tag_text.columns = ["movieId", "tags"]
        else:
            tag_text = pd.DataFrame(columns=["movieId", "tags"])

        # Align movie_features to all_movie_ids order for consistent indexing
        ordered_movies = self.movies.set_index("movieId").loc[self.all_movie_ids].reset_index()
        features = ordered_movies.merge(tag_text, on="movieId", how="left")
        features["tags"] = features["tags"].fillna("")
        features["content"] = (
            features["genres"].str.replace("|", " ", regex=False)
            + " "
            + features["tags"]
        )
        features["content"] = features["content"].str.replace(
            "(no genres listed)", "", regex=False
        )
        self.movie_features = features.reset_index(drop=True)
        self.movie_id_to_feature_idx = {
            mid: idx for idx, mid in enumerate(self.movie_features["movieId"])
        }

        self.tfidf = TfidfVectorizer(stop_words="english")
        self.tfidf_matrix = self.tfidf.fit_transform(self.movie_features["content"])

        self.content_knn = NearestNeighbors(metric="cosine", algorithm="brute")
        self.content_knn.fit(self.tfidf_matrix)

    def _fit_knn(self) -> None:
        item_user_sparse = csr_matrix(self.rating_matrix.T)
        n_items = len(self.all_movie_ids)
        n_neighbors = min(self.knn_neighbors + 1, n_items)
        self.knn_model = NearestNeighbors(
            metric="cosine",
            algorithm="brute",
            n_neighbors=n_neighbors,
        )
        self.knn_model.fit(item_user_sparse)

        # Query neighbors in chunks to avoid allocating an N x N dense distance matrix (~1.5 GB spike)
        chunk_size = 512
        dist_chunks = []
        idx_chunks = []
        for start in range(0, n_items, chunk_size):
            end = min(start + chunk_size, n_items)
            d_chunk, i_chunk = self.knn_model.kneighbors(item_user_sparse[start:end])
            dist_chunks.append(d_chunk.astype(np.float32))
            idx_chunks.append(i_chunk.astype(np.int32))
        self.knn_distances = np.vstack(dist_chunks)
        self.knn_indices = np.vstack(idx_chunks)

    def _fit_svd(self) -> None:
        observed_mask = self.rating_matrix > 0
        centered = self.rating_matrix.astype(np.float32, copy=True)
        centered[observed_mask] -= np.float32(self.global_mean)

        n_components = min(self.svd_components, max(1, min(centered.shape) - 1))
        self.svd_model = TruncatedSVD(
            n_components=n_components,
            random_state=self.random_state,
        )
        self.user_factors = self.svd_model.fit_transform(centered).astype(np.float32)
        self.svd_components_matrix = self.svd_model.components_.astype(np.float32)
        self.explained_variance_ratio = float(self.svd_model.explained_variance_ratio_.sum())

    # ------------------------------------------------------------------
    # Helper methods
    # ------------------------------------------------------------------
    def _get_seen_mask(self, user_id: int) -> np.ndarray:
        if user_id not in self.user_to_index:
            return np.zeros(len(self.all_movie_ids), dtype=bool)
        uidx = self.user_to_index[user_id]
        return self.rating_matrix[uidx] > 0

    def is_cold_start_user(self, user_id: int) -> bool:
        return user_id not in self.user_to_index

    def _knn_raw_scores(self, user_id: int) -> np.ndarray:
        scores = np.zeros(len(self.all_movie_ids), dtype=float)
        if user_id not in self.user_to_index:
            return scores

        uidx = self.user_to_index[user_id]
        user_ratings = self.rating_matrix[uidx]
        liked_indices = np.where(user_ratings >= self.like_threshold)[0]
        if liked_indices.size == 0:
            # Fallback to positively rated (>= 3.0) if user has no >= 4.0 ratings
            liked_indices = np.where(user_ratings >= 3.0)[0]

        for movie_idx in liked_indices:
            rating = user_ratings[movie_idx]
            for distance, neighbor_idx in zip(
                self.knn_distances[movie_idx], self.knn_indices[movie_idx]
            ):
                if neighbor_idx == movie_idx or user_ratings[neighbor_idx] > 0:
                    continue
                similarity = max(0.0, 1.0 - float(distance))
                scores[neighbor_idx] += similarity * rating
        return scores

    def _content_raw_scores(self, user_id: int) -> np.ndarray:
        scores = np.zeros(len(self.all_movie_ids), dtype=float)
        if user_id not in self.user_to_index:
            return scores

        uidx = self.user_to_index[user_id]
        user_ratings = self.rating_matrix[uidx]
        liked_indices = np.where(user_ratings >= self.like_threshold)[0]
        if liked_indices.size == 0:
            liked_indices = np.where(user_ratings >= 3.0)[0]
        if liked_indices.size == 0:
            return scores

        user_profile = np.asarray(self.tfidf_matrix[liked_indices].mean(axis=0)).reshape(1, -1)
        similarities = cosine_similarity(user_profile, self.tfidf_matrix).flatten()
        return np.clip(similarities, 0.0, 1.0)

    def _svd_raw_scores(self, user_id: int) -> np.ndarray:
        if user_id not in self.user_to_index:
            return np.full(len(self.all_movie_ids), self.global_mean, dtype=float)
        uidx = self.user_to_index[user_id]
        raw = (self.user_factors[uidx] @ self.svd_components_matrix) + self.global_mean
        return np.clip(raw, 0.5, 5.0).astype(float)

    # ------------------------------------------------------------------
    # Recommendation functions (returning list[movieId])
    # ------------------------------------------------------------------
    def popularity_recommend_for_user(self, user_id: int, top_n: int = 10) -> List[int]:
        """Recommend top popular unseen movies (supports cold-start users)."""
        if user_id not in self.user_to_index:
            return self.popular_movie_ids[:top_n]

        seen_mask = self._get_seen_mask(user_id)
        seen_ids = {self.all_movie_ids[i] for i in np.where(seen_mask)[0]}
        recs = [mid for mid in self.popular_movie_ids if mid not in seen_ids]
        return recs[:top_n]

    def content_recommend_for_user(self, user_id: int, top_n: int = 10) -> List[int]:
        """Recommend movies matching user's TF-IDF genre/tag profile, with cold-start fallback."""
        if user_id not in self.user_to_index:
            return self.popularity_recommend_for_user(user_id, top_n)

        uidx = self.user_to_index[user_id]
        user_ratings = self.rating_matrix[uidx]
        liked_indices = np.where(user_ratings >= self.like_threshold)[0]
        if liked_indices.size == 0:
            return self.popularity_recommend_for_user(user_id, top_n)

        user_profile = np.asarray(self.tfidf_matrix[liked_indices].mean(axis=0)).reshape(1, -1)
        similarities = cosine_similarity(user_profile, self.tfidf_matrix).flatten()
        seen_mask = user_ratings > 0
        similarities[seen_mask] = -1.0

        top_indices = np.argsort(similarities)[::-1][:top_n]
        return [self.all_movie_ids[i] for i in top_indices if similarities[i] >= 0]

    def knn_recommend_for_user(self, user_id: int, top_n: int = 10) -> List[int]:
        """Recommend unseen movies via item-based KNN collaborative filtering."""
        if user_id not in self.user_to_index:
            return self.popularity_recommend_for_user(user_id, top_n)

        uidx = self.user_to_index[user_id]
        user_ratings = self.rating_matrix[uidx]
        liked_indices = np.where(user_ratings >= self.like_threshold)[0]
        if liked_indices.size == 0:
            return self.popularity_recommend_for_user(user_id, top_n)

        scores = self._knn_raw_scores(user_id)
        nonzero_indices = np.where(scores > 0)[0]
        if nonzero_indices.size == 0:
            return self.popularity_recommend_for_user(user_id, top_n)

        sorted_idx = nonzero_indices[np.argsort(scores[nonzero_indices])[::-1]]
        recs = [self.all_movie_ids[i] for i in sorted_idx[:top_n]]
        if len(recs) < top_n:
            seen_or_rec = set(recs) | {self.all_movie_ids[i] for i in np.where(user_ratings > 0)[0]}
            for mid in self.popular_movie_ids:
                if mid not in seen_or_rec:
                    recs.append(mid)
                    seen_or_rec.add(mid)
                if len(recs) == top_n:
                    break
        return recs

    def svd_recommend_for_user(self, user_id: int, top_n: int = 10) -> List[int]:
        """Recommend unseen movies with highest SVD predicted ratings."""
        if user_id not in self.user_to_index:
            return self.popularity_recommend_for_user(user_id, top_n)

        scores = self._svd_raw_scores(user_id)
        seen_mask = self._get_seen_mask(user_id)
        scores[seen_mask] = -1.0

        top_indices = np.argsort(scores)[::-1][:top_n]
        return [self.all_movie_ids[i] for i in top_indices if scores[i] >= 0]

    def hybrid_scores_for_user(
        self,
        user_id: int,
        weights: Optional[HybridWeights] = None,
    ) -> Tuple[np.ndarray, Dict[str, np.ndarray], str]:
        """Compute hybrid score vector and component breakdown for a user."""
        w = weights or self.hybrid_weights
        pop_norm = self.popularity_score_vector.copy()

        if user_id not in self.user_to_index:
            components = {
                "collaborative": np.zeros_like(pop_norm),
                "knn": np.zeros_like(pop_norm),
                "svd": np.zeros_like(pop_norm),
                "content": np.zeros_like(pop_norm),
                "popularity": pop_norm,
            }
            return pop_norm, components, "Cold-Start (New User -> Popularity Fallback)"

        uidx = self.user_to_index[user_id]
        user_ratings = self.rating_matrix[uidx]
        n_rated = int(np.sum(user_ratings > 0))

        knn_norm = _min_max_normalize(self._knn_raw_scores(user_id))
        svd_raw = self._svd_raw_scores(user_id)
        svd_raw_unseen = svd_raw.copy()
        svd_raw_unseen[user_ratings > 0] = self.global_mean
        svd_norm = _min_max_normalize(svd_raw_unseen)
        content_norm = _min_max_normalize(self._content_raw_scores(user_id))

        collab_norm = (
            w.knn_share_in_collab * knn_norm
            + (1.0 - w.knn_share_in_collab) * svd_norm
        )

        w_collab, w_content, w_pop = w.normalized()

        # Adaptive cold-start / sparse-user blending when a user has < 5 ratings
        if n_rated < 5:
            sparse_factor = n_rated / 5.0
            w_collab *= sparse_factor
            w_pop = 1.0 - w_collab - w_content
            strategy = f"Sparse-History Adaptive Hybrid ({n_rated} training ratings)"
        else:
            strategy = "Full Hybrid (Collaborative + Content + Popularity)"

        hybrid_score = (
            w_collab * collab_norm
            + w_content * content_norm
            + w_pop * pop_norm
        )
        hybrid_score[user_ratings > 0] = -1.0

        components = {
            "collaborative": collab_norm,
            "knn": knn_norm,
            "svd": svd_norm,
            "content": content_norm,
            "popularity": pop_norm,
        }
        return hybrid_score, components, strategy

    def hybrid_recommend_for_user(
        self,
        user_id: int,
        top_n: int = 10,
        weights: Optional[HybridWeights] = None,
    ) -> List[int]:
        """Recommend top-N unseen movies using the Hybrid Recommendation System."""
        scores, _, _ = self.hybrid_scores_for_user(user_id, weights=weights)
        seen_mask = self._get_seen_mask(user_id)
        candidate_scores = scores.copy()
        candidate_scores[seen_mask] = -1.0
        top_indices = np.argsort(candidate_scores)[::-1][:top_n]
        return [self.all_movie_ids[i] for i in top_indices if candidate_scores[i] >= 0]

    def recommend_for_user(
        self,
        user_id: int,
        method: str = "Hybrid",
        top_n: int = 10,
        weights: Optional[HybridWeights] = None,
    ) -> List[int]:
        """Dispatch recommendation request by model name."""
        dispatch = {
            "Popularity-Based": lambda uid, n: self.popularity_recommend_for_user(uid, n),
            "Content-Based": lambda uid, n: self.content_recommend_for_user(uid, n),
            "KNN Collaborative": lambda uid, n: self.knn_recommend_for_user(uid, n),
            "SVD": lambda uid, n: self.svd_recommend_for_user(uid, n),
            "Hybrid": lambda uid, n: self.hybrid_recommend_for_user(uid, n, weights=weights),
        }
        if method not in dispatch:
            raise ValueError(f"Unknown model '{method}'. Choose from {list(dispatch.keys())}.")
        return dispatch[method](user_id, top_n)

    # ------------------------------------------------------------------
    # Cold-start new user onboarding (by favorite movies / genres)
    # ------------------------------------------------------------------
    def recommend_for_new_user(
        self,
        preferred_genres: Optional[Sequence[str]] = None,
        seed_movie_titles: Optional[Sequence[str]] = None,
        top_n: int = 10,
    ) -> pd.DataFrame:
        """Cold-start recommender for new users using genres, seed movies, and popularity."""
        pop_norm = self.popularity_score_vector.copy()
        content_scores = np.zeros(len(self.all_movie_ids), dtype=float)
        exclude_indices: set[int] = set()

        seed_vectors = []
        if seed_movie_titles:
            for title in seed_movie_titles:
                matches = self.movie_features[
                    self.movie_features["title"] == title
                ]
                if not matches.empty:
                    idx = int(matches.index[0])
                    exclude_indices.add(idx)
                    seed_vectors.append(self.tfidf_matrix[idx])

        query_parts = []
        if preferred_genres:
            query_parts.append(" ".join(preferred_genres))

        if seed_vectors or query_parts:
            if seed_vectors:
                seed_dense = np.mean([v.toarray() for v in seed_vectors], axis=0)
            else:
                seed_dense = np.zeros((1, self.tfidf_matrix.shape[1]), dtype=float)

            if query_parts:
                genre_vec = self.tfidf.transform([" ".join(query_parts)]).toarray()
                profile = 0.65 * seed_dense + 0.35 * genre_vec if seed_vectors else genre_vec
            else:
                profile = seed_dense

            sims = cosine_similarity(profile, self.tfidf_matrix).flatten()
            content_scores = _min_max_normalize(sims)
            final_scores = 0.65 * content_scores + 0.35 * pop_norm
            strategy = "Cold-Start Content + Popularity"
        else:
            final_scores = pop_norm
            strategy = "Cold-Start Popularity Fallback"

        for idx in exclude_indices:
            final_scores[idx] = -1.0

        top_indices = np.argsort(final_scores)[::-1][:top_n]
        return self._build_recommendation_frame(
            top_indices=top_indices,
            scores=final_scores,
            score_label="Hybrid Score",
            extra_components={"Content Score": content_scores, "Popularity Score": pop_norm},
            strategy=strategy,
        )

    # ------------------------------------------------------------------
    # Rich recommendation output & item-to-item search
    # ------------------------------------------------------------------
    def _build_recommendation_frame(
        self,
        top_indices: Sequence[int],
        scores: np.ndarray,
        score_label: str,
        extra_components: Optional[Dict[str, np.ndarray]] = None,
        strategy: str = "",
    ) -> pd.DataFrame:
        rows = []
        stats_map = (
            self.popularity_stats.set_index("movieId").to_dict("index")
            if not self.popularity_stats.empty
            else {}
        )
        for rank, idx in enumerate(top_indices, start=1):
            mid = self.all_movie_ids[idx]
            movie_row = self.movie_features.iloc[idx]
            mstats = stats_map.get(mid, {})
            entry = {
                "Rank": rank,
                "movieId": int(mid),
                "title": movie_row["title"],
                "genres": movie_row["genres"],
                score_label: round(float(scores[idx]), 4),
                "avg_rating": round(float(mstats.get("average_rating", 0.0)), 2),
                "rating_count": int(mstats.get("rating_count", 0)),
            }
            if extra_components:
                for col_name, vec in extra_components.items():
                    entry[col_name] = round(float(vec[idx]), 4)
            if strategy:
                entry["strategy"] = strategy
            rows.append(entry)
        return pd.DataFrame(rows)

    def recommend_with_details(
        self,
        user_id: int,
        method: str = "Hybrid",
        top_n: int = 10,
        weights: Optional[HybridWeights] = None,
    ) -> pd.DataFrame:
        """Return recommendations with genres, scores, and metadata for UI display."""
        if method == "Hybrid":
            scores, components, strategy = self.hybrid_scores_for_user(user_id, weights=weights)
            seen_mask = self._get_seen_mask(user_id)
            candidate_scores = scores.copy()
            candidate_scores[seen_mask] = -1.0
            top_indices = np.argsort(candidate_scores)[::-1][:top_n]
            top_indices = [i for i in top_indices if candidate_scores[i] >= 0]
            return self._build_recommendation_frame(
                top_indices=top_indices,
                scores=candidate_scores,
                score_label="Hybrid Score",
                extra_components={
                    "Collab Score": components["collaborative"],
                    "Content Score": components["content"],
                    "Popularity Score": components["popularity"],
                },
                strategy=strategy,
            )

        rec_ids = self.recommend_for_user(user_id, method=method, top_n=top_n, weights=weights)
        top_indices = [self.movie_to_index[mid] for mid in rec_ids if mid in self.movie_to_index]

        if method == "Popularity-Based":
            score_vec = self.popularity_score_vector
            label = "Popularity Score"
        elif method == "Content-Based":
            score_vec = _min_max_normalize(self._content_raw_scores(user_id))
            if self.is_cold_start_user(user_id) or np.all(score_vec == 0):
                score_vec = self.popularity_score_vector
            label = "Similarity Score"
        elif method == "KNN Collaborative":
            raw_knn = self._knn_raw_scores(user_id)
            score_vec = _min_max_normalize(raw_knn) if np.any(raw_knn > 0) else self.popularity_score_vector
            label = "KNN Affinity Score"
        else:
            score_vec = self._svd_raw_scores(user_id)
            label = "Predicted Rating"

        strategy = "Cold-Start Popularity Fallback" if self.is_cold_start_user(user_id) else method
        return self._build_recommendation_frame(
            top_indices=top_indices,
            scores=score_vec,
            score_label=label,
            strategy=strategy,
        )

    def recommend_similar_movies(
        self,
        movie_title: str,
        top_n: int = 10,
    ) -> Tuple[Optional[pd.Series], pd.DataFrame]:
        """Find movies with similar genres and tags via TF-IDF cosine similarity."""
        matches = self.movie_features[
            self.movie_features["title"].str.contains(
                movie_title.strip(),
                case=False,
                regex=False,
            )
        ]
        if matches.empty:
            return None, pd.DataFrame()

        # Prefer exact match if available
        exact = matches[matches["title"].str.lower() == movie_title.strip().lower()]
        selected_movie = exact.iloc[0] if not exact.empty else matches.iloc[0]
        movie_idx = self.movie_id_to_feature_idx[int(selected_movie["movieId"])]

        distances, indices = self.content_knn.kneighbors(
            self.tfidf_matrix[movie_idx],
            n_neighbors=min(top_n + 1, len(self.movie_features)),
        )

        stats_map = (
            self.popularity_stats.set_index("movieId").to_dict("index")
            if not self.popularity_stats.empty
            else {}
        )
        rows = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx == movie_idx:
                continue
            row = self.movie_features.iloc[idx]
            mid = int(row["movieId"])
            mstats = stats_map.get(mid, {})
            rows.append(
                {
                    "movieId": mid,
                    "title": row["title"],
                    "genres": row["genres"],
                    "Similarity": round(float(max(0.0, 1.0 - dist)), 4),
                    "avg_rating": round(float(mstats.get("average_rating", 0.0)), 2),
                    "rating_count": int(mstats.get("rating_count", 0)),
                }
            )
            if len(rows) == top_n:
                break

        return selected_movie, pd.DataFrame(rows)

    def get_user_history(self, user_id: int, limit: int = 15) -> pd.DataFrame:
        """Return a user's historical ratings joined with movie metadata."""
        user_df = self.ratings_train[self.ratings_train["userId"] == user_id]
        if user_df.empty:
            return pd.DataFrame(columns=["movieId", "title", "genres", "rating", "timestamp"])
        merged = user_df.merge(
            self.movies[["movieId", "title", "genres"]],
            on="movieId",
            how="left",
        ).sort_values(["rating", "timestamp"], ascending=[False, False])
        return merged.head(limit).reset_index(drop=True)

    # ------------------------------------------------------------------
    # Rating prediction functions (for RMSE evaluation)
    # ------------------------------------------------------------------
    def popularity_predict_rating(self, user_id: int, movie_id: int) -> float:
        pred = self.popularity_rating_map.get(movie_id, self.global_mean)
        return float(np.clip(pred, 0.5, 5.0))

    def knn_predict_rating(self, user_id: int, movie_id: int) -> float:
        if user_id not in self.user_to_index or movie_id not in self.movie_to_index:
            return self.popularity_predict_rating(user_id, movie_id)

        uidx = self.user_to_index[user_id]
        midx = self.movie_to_index[movie_id]
        user_ratings = self.rating_matrix[uidx]

        weighted_sum = 0.0
        similarity_sum = 0.0
        for distance, neighbor_idx in zip(self.knn_distances[midx], self.knn_indices[midx]):
            if neighbor_idx == midx:
                continue
            rating = user_ratings[neighbor_idx]
            similarity = max(0.0, 1.0 - float(distance))
            if rating > 0 and similarity > 0:
                weighted_sum += similarity * rating
                similarity_sum += similarity

        if similarity_sum == 0.0:
            return self.popularity_predict_rating(user_id, movie_id)
        return float(np.clip(weighted_sum / similarity_sum, 0.5, 5.0))

    def svd_predict_rating(self, user_id: int, movie_id: int) -> float:
        if user_id not in self.user_to_index or movie_id not in self.movie_to_index:
            return self.popularity_predict_rating(user_id, movie_id)
        uidx = self.user_to_index[user_id]
        midx = self.movie_to_index[movie_id]
        pred = float(np.dot(self.user_factors[uidx], self.svd_components_matrix[:, midx])) + self.global_mean
        return float(np.clip(pred, 0.5, 5.0))

    def hybrid_predict_rating(self, user_id: int, movie_id: int) -> float:
        """Predict rating by blending KNN, SVD, and Popularity priors."""
        pop_pred = self.popularity_predict_rating(user_id, movie_id)
        if user_id not in self.user_to_index or movie_id not in self.movie_to_index:
            return pop_pred
        knn_pred = self.knn_predict_rating(user_id, movie_id)
        svd_pred = self.svd_predict_rating(user_id, movie_id)
        blended = 0.45 * knn_pred + 0.35 * svd_pred + 0.20 * pop_pred
        return float(np.clip(blended, 0.5, 5.0))
