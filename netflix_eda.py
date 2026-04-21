"""
netflix_eda.py — Exploratory Data Analysis on Netflix Content Dataset
Dataset : Auto-downloaded from GitHub (Kaggle Netflix dataset)
Questions:
  1. How has Netflix content grown over the years?
  2. What is the Movies vs TV Shows split?
  3. Which countries produce the most content?
  4. What are the most popular genres/categories?
  5. What ratings are most common?
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from utils import print_section, print_stat, save_fig, bar_chart, pie_chart

OUTPUT_DIR = "outputs/netflix"

DATASET_URL = (
    "https://raw.githubusercontent.com/dsrscientist/"
    "dataset1/master/netflix_titles.csv"
)


def load_data() -> pd.DataFrame:
    """Load Netflix dataset from GitHub."""
    print("Loading Netflix dataset...")
    try:
        df = pd.read_csv(DATASET_URL)
        print(f"  Shape: {df.shape[0]} rows × {df.shape[1]} columns")
    except Exception:
        print("  (Using synthetic demo data — check internet connection)")
        df = _synthetic_netflix()
    return df


def _synthetic_netflix() -> pd.DataFrame:
    """Generate synthetic Netflix-like data for offline demo."""
    import numpy as np
    np.random.seed(42)
    n = 500
    return pd.DataFrame({
        "type":         np.random.choice(["Movie", "TV Show"], n, p=[0.7, 0.3]),
        "title":        [f"Title {i}" for i in range(n)],
        "country":      np.random.choice(["United States","India","United Kingdom",
                                          "Canada","France"], n),
        "date_added":   pd.date_range("2015-01-01", periods=n, freq="7D").strftime("%B %d, %Y"),
        "release_year": np.random.randint(2010, 2023, n),
        "rating":       np.random.choice(["TV-MA","TV-14","R","PG-13","TV-PG"], n),
        "listed_in":    np.random.choice(["Dramas","Comedies","Documentaries",
                                          "Action","Thrillers"], n),
        "duration":     [f"{np.random.randint(80,180)} min" if t == "Movie"
                         else f"{np.random.randint(1,5)} Season(s)"
                         for t in np.random.choice(["Movie","TV Show"], n, p=[0.7,0.3])],
    })


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean and prepare the Netflix dataset."""
    df = df.copy()
    df.drop_duplicates(inplace=True)
    df["date_added"]   = pd.to_datetime(df["date_added"].str.strip(), errors="coerce")
    df["year_added"]   = df["date_added"].dt.year
    df["month_added"]  = df["date_added"].dt.month
    df["country"]      = df["country"].str.split(",").str[0].str.strip()
    df["listed_in"]    = df["listed_in"].str.split(",").str[0].str.strip()
    df.fillna({"country": "Unknown", "rating": "Unknown"}, inplace=True)
    return df


def content_overview(df: pd.DataFrame) -> None:
    """High-level content statistics."""
    print_section("NETFLIX CONTENT OVERVIEW")
    print_stat("Total titles", len(df))

    type_counts = df["type"].value_counts()
    for t, c in type_counts.items():
        print_stat(f"{t} count", f"{c} ({c/len(df)*100:.1f}%)")

    print_stat("Date range", f"{df['year_added'].min():.0f} – {df['year_added'].max():.0f}")
    print_stat("Unique countries", df["country"].nunique())
    print_stat("Unique genres", df["listed_in"].nunique())

    pie_chart(type_counts, "Netflix — Movies vs TV Shows",
              f"{OUTPUT_DIR}/01_type_distribution.png")


def content_growth(df: pd.DataFrame) -> None:
    """Analyze how Netflix content grew over the years."""
    print_section("CONTENT GROWTH OVER YEARS")

    yearly = df.groupby(["year_added", "type"]).size().unstack(fill_value=0)
    yearly = yearly[yearly.index >= 2015]

    peak_year = yearly.sum(axis=1).idxmax()
    print_stat("Peak content addition year", int(peak_year))
    print_stat("Titles added in peak year", int(yearly.sum(axis=1).max()))

    fig, ax = plt.subplots(figsize=(12, 5))
    yearly.plot(kind="bar", ax=ax, color=["#D85A30", "#7F77DD"], rot=45)
    ax.set_title("Netflix Content Added Per Year", fontsize=13, fontweight="bold")
    ax.set_xlabel("Year")
    ax.set_ylabel("Number of Titles")
    ax.legend(title="Type")
    fig.tight_layout()
    save_fig(fig, f"{OUTPUT_DIR}/02_content_growth.png")


def country_analysis(df: pd.DataFrame) -> None:
    """Analyze content by country."""
    print_section("CONTENT BY COUNTRY")

    top_countries = df[df["country"] != "Unknown"]["country"].value_counts().head(10)
    print_stat("Top producing country", top_countries.index[0])
    print_stat("Titles from top country", int(top_countries.iloc[0]))

    bar_chart(top_countries, "Top 10 Content-Producing Countries",
              "Country", "Number of Titles",
              f"{OUTPUT_DIR}/03_top_countries.png",
              color="#5DCAA5", horizontal=True)


def genre_analysis(df: pd.DataFrame) -> None:
    """Analyze content genres."""
    print_section("GENRE ANALYSIS")

    top_genres = df["listed_in"].value_counts().head(12)
    print_stat("Most popular genre", top_genres.index[0])
    print_stat("Titles in top genre", int(top_genres.iloc[0]))

    bar_chart(top_genres, "Top 12 Genres on Netflix",
              "Genre", "Count",
              f"{OUTPUT_DIR}/04_top_genres.png",
              color="#7F77DD", horizontal=True)


def rating_analysis(df: pd.DataFrame) -> None:
    """Analyze content ratings."""
    print_section("RATING ANALYSIS")

    ratings = df[df["rating"] != "Unknown"]["rating"].value_counts().head(8)
    print_stat("Most common rating", ratings.index[0])

    bar_chart(ratings, "Netflix Content by Rating",
              "Rating", "Count",
              f"{OUTPUT_DIR}/05_ratings.png",
              color="#FAC775")

    # Movies vs TV by rating
    fig, ax = plt.subplots(figsize=(12, 5))
    top_ratings = ratings.index.tolist()
    filtered = df[df["rating"].isin(top_ratings)]
    rating_type = filtered.groupby(["rating", "type"]).size().unstack(fill_value=0)
    rating_type.plot(kind="bar", ax=ax, color=["#D85A30", "#7F77DD"], rot=45)
    ax.set_title("Movies vs TV Shows by Rating", fontsize=13, fontweight="bold")
    ax.set_xlabel("Rating")
    ax.set_ylabel("Count")
    ax.legend(title="Type")
    fig.tight_layout()
    save_fig(fig, f"{OUTPUT_DIR}/06_rating_by_type.png")


def run() -> None:
    """Run the full Netflix EDA pipeline."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print_section("NETFLIX CONTENT ANALYSIS")

    df = load_data()
    df = clean_data(df)

    content_overview(df)
    content_growth(df)
    country_analysis(df)
    genre_analysis(df)
    rating_analysis(df)

    print_section("NETFLIX EDA COMPLETE")
    print(f"  All charts saved to: {OUTPUT_DIR}/")
    print(f"  Total plots generated: 6")


if __name__ == "__main__":
    run()
