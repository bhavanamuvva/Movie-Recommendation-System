# MovieMatch — Hybrid Movie Recommendation System

**Live Web App:** **<https://movie-recommendation-system-jyjatt7y36suhiejngye6t.streamlit.app/>**

An end-to-end, production-structured Machine Learning movie recommendation engine and dark-themed interactive **Streamlit** web application (**MovieMatch**) built on the **MovieLens Latest Small** dataset and deployed on **Streamlit Community Cloud**.

The project compares five recommendation paradigms—**Popularity-Based Filtering**, **Content-Based Filtering**, **Item-Based KNN Collaborative Filtering**, **SVD Matrix Factorization**, and an **Adaptive Cold-Start Hybrid System**—evaluated via **per-user chronological train-test splitting** on **Precision@10**, **Recall@10**, **NDCG@10**, and **RMSE**.

### Technology Stack
- **Machine Learning & Data:** Python, NumPy, Pandas, SciPy, Scikit-learn (`TfidfVectorizer`, `NearestNeighbors`, `TruncatedSVD`)
- **Visualization & UI:** Streamlit, Plotly, Matplotlib, Seaborn
- **Hosting & Tooling:** Streamlit Community Cloud (Free Tier), Jupyter Notebook, Git & GitHub

---

## Table of Contents
1. [Project Overview](#project-overview)
2. [Problem Statement](#problem-statement)
3. [Objectives](#objectives)
4. [Dataset Description & Licensing](#dataset-description--licensing)
5. [System Architecture](#system-architecture)
6. [Machine Learning Workflow](#machine-learning-workflow)
7. [Algorithms & Explanations](#algorithms--explanations)
8. [Evaluation Metrics](#evaluation-metrics)
9. [Actual Model Comparison Results](#actual-model-comparison-results)
10. [Application Screenshots](#application-screenshots)
11. [Installation Instructions](#installation-instructions)
12. [Steps to Run the Notebook](#steps-to-run-the-notebook)
13. [Steps to Run the Streamlit Application](#steps-to-run-the-streamlit-application)
14. [Project Folder Structure](#project-folder-structure)
15. [Limitations](#limitations)
16. [Future Improvements](#future-improvements)
17. [Contributors & Acknowledgments](#contributors--acknowledgments)

---

## Project Overview

**MovieMatch** combines classical collaborative filtering, latent factor matrix factorization, and TF-IDF metadata similarity into a modular Python package (`src/`), a reproducible analytical notebook (`notebooks/`), and an interactive Streamlit dashboard (`app.py`).

Key engineering highlights:
- **Portable Execution:** Works seamlessly in local Jupyter, Python scripts, and Google Colab without hardcoded paths.
- **Chronological Evaluation:** Evaluates models on *future* user interactions ordered by rating timestamps rather than random splits that leak future preferences.
- **Cold-Start Handling:** Gracefully handles unseen users (popularity fallback or genre/seed-movie onboarding) and sparse-history users via adaptive score weighting.
- **Interactive UI:** Dark-themed Streamlit application featuring live algorithm switching, hybrid weight tuning, movie similarity search, benchmark visualizations, and dataset analytics.

---

## Problem Statement

Online streaming platforms host thousands of titles, creating choice overload for users. Single-strategy recommenders each suffer from distinct weaknesses:
- **Popularity models** ignore personal taste.
- **Collaborative filtering** struggles on cold-start users and rarely rated items (98.3% matrix sparsity in MovieLens Latest Small).
- **Content-based models** lack collaborative quality signals across users.

A unified **hybrid architecture** is needed to combine complementary signals, adapt to user history sparsity, and provide both accurate top-N rankings and rating predictions.

---

## Objectives

1. Clean, validate, and analyze the MovieLens Latest Small dataset (`movies.csv`, `ratings.csv`, `tags.csv`).
2. Implement and preserve four foundational recommendation algorithms: Popularity-Based, Content-Based, KNN Collaborative Filtering, and SVD Matrix Factorization.
3. Build a **Hybrid Recommendation System** blending normalized collaborative, content-based, and popularity scores with cold-start handling.
4. Evaluate all five models under a **chronological timestamp-based train-test split** using Precision@10, Recall@10, NDCG@10, and RMSE.
5. Export reproducible CSV benchmarks and visualizations (`results/`).
6. Deliver a responsive, dark-themed **MovieMatch** Streamlit web application reusing the core ML pipeline.

---

## Dataset Description & Licensing

This project uses the **MovieLens Latest Small** dataset (`ml-latest-small`) from GroupLens Research:

| Property | Value |
| --- | --- |
| Total Movies | 9,742 (9,724 rated) |
| Total Users | 610 (minimum 20 ratings each) |
| Total Ratings | 100,836 (scale: `0.5` to `5.0` in `0.5` increments) |
| Total Tags | 3,683 free-text user tags |
| User-Movie Matrix Sparsity | 98.30% |
| Rating Date Span | 1996-03-29 to 2018-09-24 |

### Dataset Source & License Conditions
- **Source:** GroupLens Research, Department of Computer Science and Engineering, University of Minnesota (<https://grouplens.org/datasets/movielens/>).
- **Download Instructions:** Raw CSV files are intentionally excluded from Git to avoid duplicating third-party archives. See [`data/README.md`](data/README.md) for manual download steps or run:
  ```bash
  python -c "from src.data_loader import download_movielens_small; print(download_movielens_small())"
  ```
- **License Conditions:** Provided for research and educational use under GroupLens license terms—requires citation/acknowledgment, prohibits commercial/revenue-bearing use without permission, and implies no endorsement by the University of Minnesota.
- **Citation:**
  > F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History and Context. *ACM Transactions on Interactive Intelligent Systems (TiiS)* 5, 4: 19:1–19:19. <https://doi.org/10.1145/2827872>

---

## System Architecture

```mermaid
flowchart LR
    A["MovieLens CSVs (movies, ratings, tags)"] --> B["src/data_loader.py (Preprocessing & Chronological Split)"]
    B --> C["src/recommender.py (MovieRecommenderSuite)"]
    C --> C1["Popularity-Based"]
    C --> C2["Content-Based (TF-IDF)"]
    C --> C3["Item-KNN Collaborative"]
    C --> C4["TruncatedSVD"]
    C1 & C2 & C3 & C4 --> C5["Adaptive Hybrid Blender + Cold-Start"]
    C --> D["src/evaluation.py (Precision@10, Recall@10, NDCG@10, RMSE)"]
    D --> E["results/ (CSVs & Plots)"]
    C5 --> F["app.py (MovieMatch Streamlit UI)"]
    D --> F
```

---

## Machine Learning Workflow

1. **Data Ingestion & Preprocessing:** Deduplicate `movieId` and `(userId, movieId)` pairs, validate rating bounds `[0.5, 5.0]`, and align `ratings` and `tags` to valid movie IDs.
2. **Chronological Train-Test Split:** Sort each user's interactions by `(timestamp, movieId)` ascending; assign the earliest 80% to `ratings_train` and the latest 20% to `ratings_test`. Per-user chronological splitting prevents future leakage while retaining all 610 users in both splits (whereas a global timestamp cutoff leaves only 28 overlapping users).
3. **Model Training (`MovieRecommenderSuite.fit`):** Fit Popularity statistics, TF-IDF genre+tag vectorizer, sparse item-user KNN index, and mean-centered TruncatedSVD factors strictly on `ratings_train`.
4. **Evaluation & Export (`src/evaluation.py`):** Compute top-10 ranking metrics across 592 test users having relevant held-out ratings (`>= 4.0` stars) and RMSE across all 20,417 test ratings; export CSVs and plots to `results/`.
5. **Serving (`app.py`):** Cache the fitted pipeline via `@st.cache_resource` to serve low-latency recommendations, similarity search, and interactive analytics.

---

## Algorithms & Explanations

1. **Popularity-Based Filtering:** Ranks movies with at least 20 training ratings by mean rating and rating count, with Bayesian-weighted smoothing for hybrid scoring. Serves as a reliable baseline and cold-start fallback for brand-new users.
2. **Content-Based Filtering:** Concatenates pipe-split genres and user-contributed tags into TF-IDF vectors (`TfidfVectorizer(stop_words="english")`). Builds a user taste profile by averaging TF-IDF vectors of movies rated `>= 4.0` and ranks unseen movies via cosine similarity; also powers item-to-item *Similar Movies* search.
3. **Item-Based KNN Collaborative Filtering:** Constructs a sparse item-user rating matrix (`csr_matrix`) and fits `NearestNeighbors(metric="cosine", algorithm="brute", n_neighbors=11)`. Predicts unseen item affinity as a similarity-weighted sum over a user's liked movies (`>= 4.0`), and predicts explicit ratings via similarity-weighted neighbor averaging.
4. **SVD Matrix Factorization:** Mean-centers observed entries in the user-movie matrix using the training global mean and applies `TruncatedSVD(n_components=50, random_state=42)` to reconstruct predicted ratings clipped to `[0.5, 5.0]`.
5. **Hybrid Recommendation System:** Min-max normalizes Collaborative (`0.65 * norm_KNN + 0.35 * norm_SVD`), Content-Based cosine similarity, and Bayesian Popularity scores into `[0, 1]`, combining them via `0.60 * Collaborative + 0.20 * Content + 0.20 * Popularity`.
   - **Cold-Start Handling:** New users with no history automatically fall back to Popularity (or `0.65 * Content + 0.35 * Popularity` when selecting preferred genres/seed titles in MovieMatch). Users with `< 5` ratings receive attenuated collaborative weights. Explicit rating prediction blends `0.45 * KNN + 0.35 * SVD + 0.20 * Popularity`.

---

## Evaluation Metrics

- **Precision@10:** Fraction of the top 10 recommended movies that are relevant (`rating >= 4.0` in the held-out future test set).
- **Recall@10:** Fraction of a user's relevant future movies captured within the top 10 recommendations.
- **NDCG@10 (Normalized Discounted Cumulative Gain):** Position-aware ranking metric rewarding relevant hits ranked closer to position #1.
- **RMSE (Root Mean Squared Error):** Measures explicit rating prediction error across all 20,417 chronological test interactions (reported for Popularity, KNN, SVD, and Hybrid; Content-Based produces similarity rankings rather than star ratings).

---

## Actual Model Comparison Results

All results below were measured on the **per-user 80/20 chronological split** (592 evaluated test users with `>= 4.0` held-out ratings; exported in [`results/model_comparison.csv`](results/model_comparison.csv)):

| Model | Precision@10 | Recall@10 | NDCG@10 | RMSE |
| --- | ---: | ---: | ---: | ---: |
| Popularity-Based | 0.0206 | 0.0169 | 0.0300 | 1.0236 |
| Content-Based | 0.0037 | 0.0068 | 0.0055 | — |
| KNN Collaborative | 0.0762 | 0.0767 | 0.1026 | 1.0350 |
| SVD | 0.0777 | 0.0737 | 0.0998 | 1.0457 |
| **Hybrid** | **0.0846** | **0.0830** | **0.1103** | **0.9685** |

### Visual Comparison
![Top-10 Ranking Comparison](results/ranking_comparison.png)
![RMSE Comparison](results/rmse_comparison.png)

**Key Takeaway:** Under realistic chronological evaluation, the **Hybrid** system outperforms every standalone algorithm across all four metrics—improving **Precision@10 by +8.9%** over SVD (`0.0846` vs `0.0777`), **NDCG@10 by +7.5%** over KNN (`0.1103` vs `0.1026`), and reducing **RMSE from `1.0236` to `0.9685`**.

---

## Application Screenshots

| Personalized & Hybrid Recommendations | Movie Search & Similar Movies |
| :---: | :---: |
| ![Personalized Hybrid Recommendations](screenshots/01_personalized_hybrid.png) | ![Movie Search and Similar Movies](screenshots/02_movie_search_similar.png) |

| Model Performance Dashboard | Dataset Analytics Dashboard |
| :---: | :---: |
| ![Model Performance Dashboard](screenshots/03_model_performance.png) | ![Dataset Analytics Dashboard](screenshots/04_dataset_analytics.png) |

---

## Installation Instructions

1. **Clone the repository:**
   ```bash
   git clone https://github.com/bhavanamuvva/Movie-Recommendation-System.git
   cd Movie-Recommendation-System
   ```
2. **Create and activate a virtual environment (recommended):**
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   # macOS / Linux:
   source .venv/bin/activate
   ```
3. **Install dependencies:**
   ```bash
   # Core application & ML pipeline dependencies (also used by Streamlit Community Cloud)
   pip install -r requirements.txt

   # Optional: include Jupyter & interactive widgets to run the notebook locally
   pip install -r requirements-notebook.txt
   ```
4. **Ensure the MovieLens Latest Small dataset is available:**
   ```bash
   python -c "from src.data_loader import download_movielens_small; print(download_movielens_small())"
   ```

---

## Steps to Run the Notebook

Run the reproducible evaluation script or launch Jupyter:

```bash
# Optional: regenerate evaluation CSVs and plots in results/
python -m src.evaluation

# Launch Jupyter Notebook
jupyter notebook notebooks/movie_recommendation_system.ipynb
```

Or execute headless end-to-end from a fresh kernel:
```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/movie_recommendation_system.ipynb
```

---

## Steps to Run the Streamlit Application

### Live Public Deployment
Open the hosted application directly in your browser (no local setup required):
- **Live URL:** <https://movie-recommendation-system-jyjatt7y36suhiejngye6t.streamlit.app/>

### Run Locally
```bash
streamlit run app.py
```

Then open **<http://localhost:8501>** in your browser.

---

## Project Folder Structure

```text
RecommendationSystems/
├── .streamlit/
│   └── config.toml                        # Dark theme configuration for Streamlit
├── data/
│   └── README.md                          # Dataset documentation & download instructions
├── notebooks/
│   └── movie_recommendation_system.ipynb  # Fixed & enhanced end-to-end ML notebook
├── results/
│   ├── model_comparison.csv               # Combined ranking & RMSE benchmark table
│   ├── ranking_metrics.csv                # Precision@10, Recall@10, NDCG@10 results
│   ├── rmse_metrics.csv                   # RMSE results
│   ├── ranking_comparison.png             # Ranking comparison bar chart
│   └── rmse_comparison.png                # RMSE comparison bar chart
├── screenshots/
│   ├── 01_personalized_hybrid.png         # Personalized & Hybrid UI screenshot
│   ├── 02_movie_search_similar.png        # Movie Search & Similar Movies screenshot
│   ├── 03_model_performance.png           # Model Performance Dashboard screenshot
│   └── 04_dataset_analytics.png           # Dataset Analytics Dashboard screenshot
├── src/
│   ├── __init__.py
│   ├── data_loader.py                     # Portable loading, cleaning & chronological split
│   ├── recommender.py                     # All 5 models + Cold-Start Hybrid engine
│   └── evaluation.py                      # Metric calculation & CSV/plot generation
├── app.py                                 # MovieMatch Streamlit application
├── requirements.txt                       # Core ML & Streamlit Cloud dependencies
├── requirements-notebook.txt              # Optional Jupyter & ipywidgets dependencies
├── .gitignore                             # Excludes raw dataset archives & caches
└── README.md                              # Project documentation
```

---

## Limitations

- **Zero-Imputation in TruncatedSVD:** Mean-centered unseen entries are treated as zero residuals during `TruncatedSVD`, which can shrink predicted ratings toward the global mean compared to specialized explicit-feedback solvers (e.g., ALS or SGD SVD++).
- **Sparse User Tags:** Only 3,683 tag applications exist across 9,742 movies, so Content-Based representations rely primarily on genres for un-tagged titles.
- **Static Dataset Snapshot:** Trained offline on the fixed MovieLens Latest Small snapshot (`1996–2018`) without online incremental updates or external poster/synopsis APIs.

---

## Future Improvements

- Upgrade matrix factorization to regularized SGD/ALS or neural collaborative filtering (NCF) trained strictly on observed ratings.
- Enrich content embeddings with movie plots, directors, and cast metadata using sentence-transformer embeddings.
- Add hyperparameter cross-validation (number of SVD components, KNN neighborhood size, and learned meta-weights for the Hybrid blender).
- Incorporate diversity/novelty metrics (Intra-List Diversity, Catalog Coverage) alongside accuracy metrics.

---

## Contributors & Acknowledgments

### Contributors
- **Sri Grisha Arza**
- **Kaveri**
- **Bhavana**
- **Rajeswari**
- **Yuvanya**

### Acknowledgments
We gratefully acknowledge **GroupLens Research** at the **University of Minnesota** for curating and sharing the **MovieLens** dataset (<https://grouplens.org/datasets/movielens/>), as documented by F. Maxwell Harper and Joseph A. Konstan (2015).
