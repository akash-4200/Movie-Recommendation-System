"""
feature_engineering.py
-----------------------
Turns each movie's structured metadata (genres, director, cast, overview)
into a single "tags" string per movie -- this is the text the content-based
recommender actually compares between movies.

Why combine everything into one field instead of comparing genres,
cast, etc. separately: a single combined vocabulary lets TF-IDF +
cosine similarity naturally weigh whichever shared terms matter most
(shared director, shared lead actor, shared genre, similar themes in
the overview) without needing to hand-tune separate weights for each field.
"""

import pandas as pd


def _clean_names(text: str) -> str:
    """
    Collapse multi-word names into single tokens (e.g. "Leonardo DiCaprio"
    -> "leonardodicaprio") so the vectorizer treats a shared actor/director
    as one strong signal instead of two weak, common single-word ones.
    Without this, "Christopher Nolan" vs "Christopher Columbus" would
    incorrectly share the token "christopher".
    """
    return text.replace(",", " ").replace(" ", "").lower()


def build_tags(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds a 'tags' column to the DataFrame combining genres, director,
    cast, and overview into one text blob per movie, weighted by
    repeating the most important signals (genre, director, cast) so
    they count more heavily than incidental words in the overview.
    """
    df = df.copy()

    def make_tags(row) -> str:
        genres = row["genres"].lower()
        director = _clean_names(row["director"])
        cast = " ".join(_clean_names(name) for name in row["cast"].split(","))
        overview = row["overview"].lower()

        # Repeat genres and director so they weigh more heavily than the
        # free-text overview when computing similarity.
        return " ".join([genres, genres, director, director, cast, overview])

    df["tags"] = df.apply(make_tags, axis=1)
    return df
