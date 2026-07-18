"""
data_loader.py
--------------
Loads the raw movies CSV with Pandas and applies a small cleaning
pipeline: consistent types, no missing values in key columns, and a
normalized title for reliable lookups (case/whitespace-insensitive).

Keeping cleaning logic here means every other module can assume a
tidy, predictable DataFrame -- no defensive null-checking scattered
throughout the recommendation logic.
"""

import logging

import pandas as pd

from recommender import config

logger = logging.getLogger("recommender.data_loader")


def load_movies() -> pd.DataFrame:
    """
    Load movies.csv into a cleaned DataFrame with columns:
    title, year, genres, director, cast, overview, rating, votes,
    plus a derived 'title_normalized' column used for lookups.
    """
    try:
        df = pd.read_csv(config.DATASET_PATH)
    except FileNotFoundError:
        logger.error("Dataset not found at %s", config.DATASET_PATH)
        raise

    # --- Type safety -----------------------------------------------------
    df["year"] = pd.to_numeric(df["year"], errors="coerce").astype("Int64")
    df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
    df["votes"] = pd.to_numeric(df["votes"], errors="coerce")

    # --- Fill missing text fields so downstream string ops never crash ---
    text_columns = ["genres", "director", "cast", "overview"]
    for col in text_columns:
        df[col] = df[col].fillna("")

    # --- Drop rows with no title or no genres (unusable for recommending) -
    df = df.dropna(subset=["title"])
    df = df[df["genres"].str.strip() != ""]

    # --- Deduplicate in case the same movie appears twice -----------------
    df = df.drop_duplicates(subset=["title", "year"])

    # --- Normalized title for case/whitespace-insensitive lookups ---------
    df["title_normalized"] = df["title"].str.strip().str.lower()

    df = df.reset_index(drop=True)
    logger.info("Loaded and cleaned %d movies.", len(df))
    return df
