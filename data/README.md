# Dataset Directory (`ml-latest-small`)

This project uses the **MovieLens Latest Small** dataset curated by GroupLens Research at the University of Minnesota.

## Dataset Summary
- **Ratings:** 100,836 ratings (0.5 to 5.0 stars in 0.5-star increments)
- **Tags:** 3,683 free-text tag applications
- **Movies:** 9,742 movies with genres and external links
- **Users:** 610 anonymized users (each with at least 20 ratings)
- **Time Span:** March 29, 1996 – September 24, 2018

## Download Instructions

The raw dataset files are excluded from Git tracking via `.gitignore` to avoid unnecessarily duplicating third-party datasets.

1. Download `ml-latest-small.zip` from GroupLens:
   <https://files.grouplens.org/datasets/movielens/ml-latest-small.zip>
2. Extract the archive into this `data/` folder so the resulting structure is:
   ```text
   data/
   └── ml-latest-small/
       ├── links.csv
       ├── movies.csv
       ├── ratings.csv
       ├── README.txt
       └── tags.csv
   ```
3. Alternatively, run the Python helper to download and extract automatically:
   ```bash
   python -c "from src.data_loader import download_movielens_small; print(download_movielens_small())"
   ```

## Citation & License
Please cite:
> F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History and Context. *ACM Transactions on Interactive Intelligent Systems (TiiS)* 5, 4: 19:1–19:19. <https://doi.org/10.1145/2827872>

Usage is subject to the GroupLens Research license terms included in the original dataset `README.txt` (non-commercial research/educational use, attribution required, no implied endorsement).
