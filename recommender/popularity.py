"""
popularity.py
--------------
Popularity-based recommendations -- used when there's no specific movie
to base recommendations on (e.g. a brand-new user with no history yet,
often called the "cold start" problem).

Uses a weighted rating formula (the same idea IMDB's "Top 250" uses)
instead of sorting by raw average rating. This matters because a movie
with a 9.5 rating from only 50 votes shouldn't outrank a movie with a
8.7 rating from 2 million votes -- the small-sample movie's rating is
statistically much less trustworthy.
"""

import pandas as pd

from recommender import config


def _weighted_rating(row: pd.Series, mean_rating: float, min_votes: int) -> float:
    v = row["votes"]
    R = row["rating"]
    # IMDB weighted rating formula: (v/(v+m))*R + (m/(v+m))*C
    return (v / (v + min_votes)) * R + (min_votes / (v + min_votes)) * mean_rating


def top_movies(df: pd.DataFrame, top_n: int = config.DEFAULT_TOP_N) -> pd.DataFrame:
    """Returns the top_n movies ranked by weighted rating (popularity + quality)."""
    eligible = df[df["votes"] >= config.MIN_VOTES_FOR_POPULARITY].copy()

    if eligible.empty:
        # Fall back to the full dataset if nothing meets the vote threshold
        eligible = df.copy()

    mean_rating = eligible["rating"].mean()
    eligible["weighted_score"] = eligible.apply(
        lambda row: _weighted_rating(row, mean_rating, config.MIN_VOTES_FOR_POPULARITY),
        axis=1,
    )

    result = eligible.sort_values("weighted_score", ascending=False)
    return result[["title", "year", "genres", "rating", "votes"]].head(top_n).reset_index(drop=True)
