"""
config.py
---------
Central place for editable settings: dataset path and recommendation
tuning parameters.
"""

import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_PATH = os.path.join(BASE_DIR, "data", "movies.csv")

# Number of recommendations to return by default
DEFAULT_TOP_N = 5

# Minimum vote count for a movie to be eligible for the popularity chart.
# This mirrors IMDB's weighted rating approach: movies with very few votes
# shouldn't outrank well-established films just because of one 10/10 rating.
MIN_VOTES_FOR_POPULARITY = 300000
