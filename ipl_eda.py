"""
ipl_eda.py — Exploratory Data Analysis on IPL Cricket Dataset
Dataset : Auto-downloaded from GitHub
Questions:
  1. Which teams have won the most matches?
  2. Does winning the toss help win the match?
  3. Which venues host the most matches?
  4. Top run scorers and wicket takers?
  5. How have scores changed over seasons?
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from utils import print_section, print_stat, save_fig, bar_chart, pie_chart

OUTPUT_DIR = "outputs/ipl"

MATCHES_URL  = "https://raw.githubusercontent.com/dsrscientist/IPL/master/matches.csv"
DELIVERY_URL = "https://raw.githubusercontent.com/dsrscientist/IPL/master/deliveries.csv"


def load_data() -> tuple:
    """Load IPL matches and deliveries datasets."""
    print("Loading IPL dataset...")
    try:
        matches   = pd.read_csv(MATCHES_URL)
        deliveries = pd.read_csv(DELIVERY_URL)
        print(f"  Matches   : {matches.shape[0]} rows")
        print(f"  Deliveries: {deliveries.shape[0]} rows")
    except Exception:
        print("  (Using synthetic demo data)")
        matches, deliveries = _synthetic_ipl()
    return matches, deliveries


def _synthetic_ipl():
    """Synthetic IPL data for offline demo."""
    np.random.seed(42)
    n = 800
    teams = ["Mumbai Indians", "Chennai Super Kings", "Royal Challengers Bangalore",
             "Kolkata Knight Riders", "Delhi Capitals", "Sunrisers Hyderabad",
             "Rajasthan Royals", "Punjab Kings"]
    venues = ["Wankhede Stadium", "Eden Gardens", "Chepauk", "Chinnaswamy",
              "Feroz Shah Kotla", "Rajiv Gandhi Intl"]

    matches = pd.DataFrame({
        "id":           range(1, n+1),
        "season":       np.random.randint(2008, 2023, n),
        "venue":        np.random.choice(venues, n),
        "team1":        np.random.choice(teams, n),
        "team2":        np.random.choice(teams, n),
        "toss_winner":  np.random.choice(teams, n),
        "toss_decision":np.random.choice(["bat","field"], n),
        "winner":       np.random.choice(teams, n),
        "player_of_match": [f"Player_{np.random.randint(1,50)}" for _ in range(n)],
    })

    nd = 3000
    deliveries = pd.DataFrame({
        "match_id":     np.random.randint(1, n+1, nd),
        "batting_team": np.random.choice(teams, nd),
        "batsman":      [f"Batsman_{np.random.randint(1,30)}" for _ in range(nd)],
        "bowler":       [f"Bowler_{np.random.randint(1,30)}" for _ in range(nd)],
        "batsman_runs": np.random.randint(0, 7, nd),
        "total_runs":   np.random.randint(0, 7, nd),
        "player_dismissed": np.where(np.random.random(nd) < 0.1,
                                     [f"Batsman_{np.random.randint(1,30)}"
                                      for _ in range(nd)], None).astype(object),
        "dismissal_kind":   np.where(np.random.random(nd) < 0.1, "caught", None).astype(object),
    })
    return matches, deliveries


def clean_data(matches: pd.DataFrame, deliveries: pd.DataFrame) -> tuple:
    """Clean IPL datasets."""
    matches   = matches.dropna(subset=["winner"])
    deliveries = deliveries.copy()
    return matches, deliveries


def team_analysis(matches: pd.DataFrame) -> None:
    """Analyze team win records."""
    print_section("TEAM WIN ANALYSIS")

    win_counts = matches["winner"].value_counts().head(8)
    print_stat("Most successful team", win_counts.index[0])
    print_stat("Total wins (top team)", int(win_counts.iloc[0]))
    print_stat("Total matches analyzed", len(matches))

    bar_chart(win_counts, "IPL — Most Match Wins by Team",
              "Team", "Wins",
              f"{OUTPUT_DIR}/01_team_wins.png",
              color="#5DCAA5", horizontal=True)


def toss_analysis(matches: pd.DataFrame) -> None:
    """Analyze toss impact on match results."""
    print_section("TOSS ANALYSIS")

    matches = matches.copy()
    matches["toss_won_match"] = (matches["toss_winner"] == matches["winner"])
    toss_win_rate = matches["toss_won_match"].mean() * 100
    print_stat("Toss winner wins match", f"{toss_win_rate:.1f}%")

    toss_decision = matches["toss_decision"].value_counts()
    print_stat("Teams choose to field", f"{toss_decision.get('field',0)}")
    print_stat("Teams choose to bat", f"{toss_decision.get('bat',0)}")

    pie_chart(toss_decision,
              "Toss Decision — Bat vs Field",
              f"{OUTPUT_DIR}/02_toss_decision.png")

    # Toss win = match win
    toss_match = matches["toss_won_match"].value_counts()
    toss_match.index = ["Did not win", "Won match"] if False in toss_match.index else ["Won match", "Did not win"]
    pie_chart(toss_match,
              f"Does Toss Win = Match Win? ({toss_win_rate:.1f}% Yes)",
              f"{OUTPUT_DIR}/03_toss_win_impact.png")


def venue_analysis(matches: pd.DataFrame) -> None:
    """Analyze match venues."""
    print_section("VENUE ANALYSIS")

    venue_counts = matches["venue"].value_counts().head(8)
    print_stat("Most used venue", venue_counts.index[0])
    print_stat("Matches at top venue", int(venue_counts.iloc[0]))

    bar_chart(venue_counts, "Top 8 IPL Venues by Matches Hosted",
              "Venue", "Matches",
              f"{OUTPUT_DIR}/04_top_venues.png",
              color="#7F77DD", horizontal=True)


def batting_analysis(deliveries: pd.DataFrame) -> None:
    """Analyze top batsmen."""
    print_section("TOP BATSMEN")

    top_scorers = deliveries.groupby("batsman")["batsman_runs"].sum().sort_values(ascending=False).head(10)
    print_stat("Top run scorer", top_scorers.index[0])
    print_stat("Total runs (top scorer)", int(top_scorers.iloc[0]))

    bar_chart(top_scorers, "IPL — Top 10 Run Scorers",
              "Batsman", "Total Runs",
              f"{OUTPUT_DIR}/05_top_batsmen.png",
              color="#FAC775", horizontal=True)


def bowling_analysis(deliveries: pd.DataFrame) -> None:
    """Analyze top bowlers."""
    print_section("TOP BOWLERS")

    wickets = deliveries[deliveries["player_dismissed"].notna() &
                         ~deliveries["dismissal_kind"].isin(["run out", "retired hurt"])]
    top_bowlers = wickets.groupby("bowler").size().sort_values(ascending=False).head(10)
    print_stat("Top wicket taker", top_bowlers.index[0])
    print_stat("Total wickets (top bowler)", int(top_bowlers.iloc[0]))

    bar_chart(top_bowlers, "IPL — Top 10 Wicket Takers",
              "Bowler", "Wickets",
              f"{OUTPUT_DIR}/06_top_bowlers.png",
              color="#D85A30", horizontal=True)


def season_analysis(matches: pd.DataFrame, deliveries: pd.DataFrame) -> None:
    """Analyze scores by season."""
    print_section("SEASON TRENDS")

    if "season" in matches.columns:
        season_matches = matches.groupby("season").size()
        fig, ax = plt.subplots(figsize=(12, 5))
        season_matches.plot(kind="bar", ax=ax, color="#5DCAA5", rot=45)
        ax.set_title("Number of Matches Per Season", fontsize=13, fontweight="bold")
        ax.set_xlabel("Season")
        ax.set_ylabel("Matches")
        fig.tight_layout()
        save_fig(fig, f"{OUTPUT_DIR}/07_matches_per_season.png")


def run() -> None:
    """Run the full IPL EDA pipeline."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print_section("IPL CRICKET DATA ANALYSIS")

    matches, deliveries = load_data()
    matches, deliveries = clean_data(matches, deliveries)

    team_analysis(matches)
    toss_analysis(matches)
    venue_analysis(matches)
    batting_analysis(deliveries)
    bowling_analysis(deliveries)
    season_analysis(matches, deliveries)

    print_section("IPL EDA COMPLETE")
    print(f"  All charts saved to: {OUTPUT_DIR}/")
    print(f"  Total plots generated: 7")


if __name__ == "__main__":
    run()
