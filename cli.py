"""
cli.py
------
Command-line interface for the movie recommender -- useful for quick
testing without spinning up the Streamlit web app.

Run with:
    python cli.py
"""

import logging

from recommender.recommender import MovieRecommender
from recommender import popularity

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def print_table(df, empty_message="No results found."):
    if df is None or df.empty:
        print(empty_message)
        return
    print(df.to_string(index=False))


def main():
    print("=" * 60)
    print("  MOVIE RECOMMENDATION SYSTEM")
    print("=" * 60)
    print("Loading dataset and building similarity model...\n")

    engine = MovieRecommender()
    print(f"Ready! Loaded {len(engine.df)} movies.\n")

    HELP_TEXT = (
        "\nCommands:\n"
        "  recommend <movie title>   - get similar movies\n"
        "  search <partial title>    - find a movie's exact title\n"
        "  genre <genre name>        - top rated movies in a genre\n"
        "  top                       - overall top rated movies\n"
        "  help                      - show this message\n"
        "  exit                      - quit\n"
    )
    print(HELP_TEXT)

    while True:
        raw = input("\n> ").strip()
        if not raw:
            continue

        parts = raw.split(" ", 1)
        cmd = parts[0].lower()
        arg = parts[1] if len(parts) > 1 else ""

        if cmd in ("exit", "quit"):
            print("Goodbye!")
            break

        elif cmd == "help":
            print(HELP_TEXT)

        elif cmd == "recommend":
            if not arg:
                print("Usage: recommend <movie title>")
                continue
            results = engine.recommend(arg)
            if results is None:
                print(f"'{arg}' not found. Try 'search {arg}' to find the exact title.")
            else:
                print(f"\nBecause you liked '{arg.title()}':\n")
                print_table(results)

        elif cmd == "search":
            if not arg:
                print("Usage: search <partial title>")
                continue
            print_table(engine.search(arg))

        elif cmd == "genre":
            if not arg:
                print("Usage: genre <genre name>")
                continue
            print_table(engine.recommend_by_genre(arg))

        elif cmd == "top":
            print_table(popularity.top_movies(engine.df))

        else:
            print(f"Unknown command '{cmd}'. Type 'help' for options.")


if __name__ == "__main__":
    main()
