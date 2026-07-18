"""
app.py
------
Interactive web UI for the movie recommender, built with Streamlit.

Run with:
    streamlit run app.py

This is the piece worth showing in a portfolio/placement interview --
a live, clickable demo says more in 30 seconds than a page of code.
"""

import streamlit as st

from recommender.recommender import MovieRecommender
from recommender import popularity

st.set_page_config(page_title="Movie Recommender", page_icon="🎬", layout="centered")


@st.cache_resource(show_spinner="Building recommendation model...")
def get_engine():
    return MovieRecommender()


engine = get_engine()

st.title("🎬 Movie Recommendation System")
st.caption("Content-based filtering with TF-IDF + cosine similarity, built with Python & Pandas.")

tab_recommend, tab_genre, tab_top = st.tabs(["🔎 Similar Movies", "🎭 By Genre", "⭐ Top Rated"])

# --------------------------------------------------------------------------- #
# Tab 1: Content-based recommendations
# --------------------------------------------------------------------------- #
with tab_recommend:
    st.subheader("Find movies similar to one you like")

    all_titles = sorted(engine.df["title"].tolist())
    selected_title = st.selectbox(
        "Pick a movie:", all_titles, index=all_titles.index("Inception") if "Inception" in all_titles else 0
    )
    top_n = st.slider("Number of recommendations:", min_value=3, max_value=10, value=5, key="rec_slider")

    if st.button("Get Recommendations", type="primary"):
        results = engine.recommend(selected_title, top_n=top_n)

        if results is None or results.empty:
            st.warning("No recommendations found for that title.")
        else:
            st.write(f"### Because you liked *{selected_title}*:")
            for _, row in results.iterrows():
                with st.container(border=True):
                    col1, col2 = st.columns([3, 1])
                    with col1:
                        st.markdown(f"**{row['title']}** ({row['year']})")
                        st.caption(f"{row['genres']} · Directed by {row['director']}")
                        if row["shared_genres"]:
                            st.caption(f"🔗 Shared genres: {row['shared_genres']}")
                    with col2:
                        st.metric("Match", f"{row['similarity'] * 100:.0f}%")
                        st.caption(f"⭐ {row['rating']}")

# --------------------------------------------------------------------------- #
# Tab 2: Genre-based browsing
# --------------------------------------------------------------------------- #
with tab_genre:
    st.subheader("Top rated movies in a genre")

    all_genres = sorted(set(
        genre for genres in engine.df["genres"] for genre in genres.split()
    ))
    selected_genre = st.selectbox("Pick a genre:", all_genres)
    genre_top_n = st.slider("Number of movies:", min_value=3, max_value=15, value=8, key="genre_slider")

    genre_results = engine.recommend_by_genre(selected_genre, top_n=genre_top_n)
    st.dataframe(genre_results, use_container_width=True, hide_index=True)

# --------------------------------------------------------------------------- #
# Tab 3: Overall top-rated (popularity-based, cold-start friendly)
# --------------------------------------------------------------------------- #
with tab_top:
    st.subheader("Top rated movies overall")
    st.caption("Ranked using a weighted rating formula (like IMDB's Top 250) so movies with very few votes can't outrank well-established films.")

    top_results = popularity.top_movies(engine.df, top_n=10)
    st.dataframe(top_results, use_container_width=True, hide_index=True)

st.divider()
st.caption("Dataset: 60 hand-curated movies. Swap in MovieLens or TMDB data via `data/generate_dataset.py` for a larger catalog.")
