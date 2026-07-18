"""
recommender.py
---------------
The core recommendation engine: content-based filtering using TF-IDF
vectorization + cosine similarity.

How it works, in plain terms:
  1. Every movie's combined "tags" text (genres + director + cast +
     overview) is converted into a TF-IDF vector -- a list of numbers
     representing which words matter most for that movie, weighted by
     how distinctive they are across the whole dataset.
  2. Cosine similarity measures the angle between two movies' vectors --
     movies that share more distinctive words point in a similar
     "direction" and get a high similarity score (close to 1.0).
  3. To recommend movies similar to "Inception", we look up its vector,
     compute similarity against every other movie, and return the
     highest-scoring ones.

This is a classic, well-understood approach (used in early versions of
real production recommenders) and works well without needing user
ratings/history -- it only needs the movie's own metadata, which makes
it immune to the "cold start" problem for new movies.
"""

from __future__ import annotations

import logging

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from recommender import config
from recommender.data_loader import load_movies
from recommender.feature_engineering import build_tags

logger = logging.getLogger("recommender.recommender")


class MovieRecommender:
    def __init__(self):
        self.df: pd.DataFrame = load_movies()
        self.df = build_tags(self.df)

        # stop_words="english" removes common filler words (the, a, of, ...)
        # so they don't dilute the similarity signal.
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.tfidf_matrix = self.vectorizer.fit_transform(self.df["tags"])

        # Precompute the full similarity matrix once at startup -- fine for
        # datasets up to a few tens of thousands of movies. For much larger
        # catalogs you'd compute similarity on demand instead.
        self.similarity_matrix = cosine_similarity(self.tfidf_matrix)

        logger.info(
            "Recommender ready: %d movies, %d TF-IDF features.",
            len(self.df), self.tfidf_matrix.shape[1],
        )

    # ------------------------------------------------------------------ #
    # Lookup helpers
    # ------------------------------------------------------------------ #
    def find_movie_index(self, title: str) -> int | None:
        """Case/whitespace-insensitive exact match. Returns None if not found."""
        normalized = title.strip().lower()
        matches = self.df.index[self.df["title_normalized"] == normalized]
        return int(matches[0]) if len(matches) else None

    def search(self, query: str, limit: int = 8) -> pd.DataFrame:
        """Substring search over titles -- handy when the user isn't sure of exact spelling."""
        query_normalized = query.strip().lower()
        matches = self.df[self.df["title_normalized"].str.contains(query_normalized, na=False)]
        return matches[["title", "year", "genres", "rating"]].head(limit)

    # ------------------------------------------------------------------ #
    # Content-based recommendations
    # ------------------------------------------------------------------ #
    def recommend(self, title: str, top_n: int = config.DEFAULT_TOP_N) -> pd.DataFrame | None:
        """
        Returns a DataFrame of the top_n most similar movies to `title`,
        with a 'similarity' column (0-1) and a 'shared_genres' column
        explaining *why* each recommendation was picked.
        Returns None if the title isn't found in the dataset.
        """
        idx = self.find_movie_index(title)
        if idx is None:
            return None

        similarity_scores = list(enumerate(self.similarity_matrix[idx]))
        # Exclude the movie itself (always similarity 1.0 with itself)
        similarity_scores = [s for s in similarity_scores if s[0] != idx]
        similarity_scores.sort(key=lambda x: x[1], reverse=True)
        top_matches = similarity_scores[:top_n]

        indices = [i for i, _ in top_matches]
        scores = [round(score, 3) for _, score in top_matches]

        result = self.df.loc[indices, ["title", "year", "genres", "director", "rating"]].copy()
        result["similarity"] = scores

        source_genres = set(self.df.loc[idx, "genres"].split())
        result["shared_genres"] = result["genres"].apply(
            lambda g: ", ".join(sorted(source_genres & set(g.split())))
        )

        return result.reset_index(drop=True)

    def recommend_by_genre(self, genre: str, top_n: int = config.DEFAULT_TOP_N) -> pd.DataFrame:
        """Returns the highest-rated movies containing the given genre."""
        genre_normalized = genre.strip().lower()
        matches = self.df[self.df["genres"].str.lower().str.contains(genre_normalized)]
        matches = matches.sort_values("rating", ascending=False)
        return matches[["title", "year", "genres", "rating"]].head(top_n).reset_index(drop=True)
