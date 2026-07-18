# Movie Recommendation System

A content-based movie recommendation engine built with **Python** and
**Pandas**, using **scikit-learn's** TF-IDF vectorization and cosine
similarity to find movies similar to ones you already like — plus a
popularity-based fallback and an interactive **Streamlit** web app for
demos.

## Features

- 🎯 **Content-Based Filtering** — recommends movies similar to a given title using TF-IDF + cosine similarity over genres, director, cast, and plot overview
- 🔗 **Recommendation Explanations** — shows the shared genres behind each recommendation, plus a similarity score
- 🎭 **Genre-Based Browsing** — top-rated movies within any genre
- ⭐ **Popularity-Based Ranking** — an IMDB-style weighted rating formula for a "cold start" fallback when there's no specific movie to base recommendations on
- 🔍 **Title Search** — substring search to find a movie's exact title
- 🧹 **Data Cleaning Pipeline** — handles missing values, type coercion, and duplicate rows with Pandas
- 🖥️ **Two interfaces** — a command-line tool for quick testing and a Streamlit web app for a live, clickable demo

## Skills Used

- **Python**
- **Pandas** — data loading, cleaning, and transformation
- **scikit-learn** — `TfidfVectorizer` and `cosine_similarity` for the recommendation engine (lightweight, no deep learning needed)
- **Streamlit** — interactive web UI, ideal for demoing in an interview without deploying a full frontend

## Project Structure

```
movie_recommender/
├── app.py                        # Streamlit web app — run this for the demo
├── cli.py                        # Command-line interface
├── requirements.txt
├── README.md
├── data/
│   ├── movies.csv                 # sample dataset (60 movies)
│   └── generate_dataset.py        # regenerates movies.csv
└── recommender/
    ├── __init__.py
    ├── config.py                  # paths & tuning parameters
    ├── data_loader.py              # Pandas cleaning pipeline
    ├── feature_engineering.py      # builds the combined "tags" text per movie
    ├── recommender.py              # TF-IDF + cosine similarity engine
    └── popularity.py               # weighted-rating popularity fallback
```

## Setup

```bash
python -m venv venv
source venv/bin/activate      # macOS/Linux
venv\Scripts\activate         # Windows

pip install -r requirements.txt
```

## How to Run

### Option 1 — Streamlit web app (recommended for demos/interviews)
```bash
streamlit run app.py
```
Opens a browser tab with three tabs: pick a movie for similar recommendations,
browse by genre, or see the overall top-rated list.

### Option 2 — Command line
```bash
python cli.py
```
Then try:
```
> recommend Inception
> search dark
> genre Sci-Fi
> top
> help
```

## How It Works

1. **`data_loader.py`** loads `movies.csv` with Pandas and cleans it: coerces types, fills missing text fields, drops unusable rows, and adds a normalized title column for reliable lookups regardless of capitalization.
2. **`feature_engineering.py`** combines each movie's genres, director, cast, and overview into one "tags" string per movie — with genre and director repeated so they carry more weight than incidental words in the plot summary.
3. **`recommender.py`** converts every movie's tags into a TF-IDF vector (a numeric representation of which words are most distinctive to that movie) and precomputes cosine similarity between every pair of movies. Asking for recommendations is then just: look up a movie's similarity scores against every other movie, and return the highest ones.
4. **`popularity.py`** handles the case where there's no specific movie to compare against — e.g. a new user — using a weighted rating formula so a movie with few votes can't outrank a well-established one just from one high rating.
5. **`app.py`** / **`cli.py`** are just presentation layers on top of the same `MovieRecommender` engine — neither contains any recommendation logic itself.

## Using a Larger, Real-World Dataset

The included `movies.csv` (60 movies) is meant to make the project fully
functional out of the box. For a stronger placement portfolio, swap it out
for a real dataset:

- **[MovieLens "latest-small"](https://grouplens.org/datasets/movielens/)** — free, widely used in recommendation-system tutorials and papers
- **TMDB 5000 Movies dataset** (searchable on Kaggle) — richer metadata (keywords, production companies, budget)

As long as the replacement CSV has the same column names (`title`, `year`,
`genres`, `director`, `cast`, `overview`, `rating`, `votes`), none of the
code in `recommender/` needs to change — only `config.DATASET_PATH` if you
rename the file.

## Possible Extensions (good talking points in an interview)

- **Collaborative filtering** — recommend based on what *similar users* liked, not just movie metadata (would need a user-ratings dataset like MovieLens)
- **Hybrid approach** — blend content-based and collaborative filtering scores
- **Poster images** — pull movie posters via the free TMDB API for a more visual Streamlit UI
- **Fuzzy title matching** — use a library like `rapidfuzz` so typos in a searched title still resolve correctly
