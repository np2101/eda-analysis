"""
titanic_eda.py — Exploratory Data Analysis on Titanic Dataset
Dataset : Auto-downloaded from seaborn's built-in datasets
Questions:
  1. What was the overall survival rate?
  2. How did gender affect survival?
  3. How did passenger class affect survival?
  4. What was the age distribution of survivors vs non-survivors?
  5. What was the fare distribution by class?
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from utils import print_section, print_stat, save_fig, bar_chart, pie_chart, heatmap

OUTPUT_DIR = "outputs/titanic"


def load_data() -> pd.DataFrame:
    """Load Titanic dataset from seaborn (auto-downloads)."""
    print("Loading Titanic dataset...")
    df = sns.load_dataset("titanic")
    print(f"  Shape: {df.shape[0]} rows × {df.shape[1]} columns")
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Handle missing values and engineer features."""
    df = df.copy()
    df["age"].fillna(df["age"].median(), inplace=True)
    df["embarked"].fillna(df["embarked"].mode()[0], inplace=True)
    df["deck"] = df["deck"].astype(str).replace("nan", "Unknown")
    df["age_group"] = pd.cut(df["age"],
                              bins=[0, 12, 18, 35, 60, 100],
                              labels=["Child", "Teen", "Adult", "Middle-aged", "Senior"])
    df["fare_group"] = pd.qcut(df["fare"], q=4,
                                labels=["Low", "Medium", "High", "Very High"])
    return df


def univariate_analysis(df: pd.DataFrame) -> None:
    """Analyze individual variables."""
    print_section("UNIVARIATE ANALYSIS")

    # Survival rate
    survival_rate = df["survived"].mean() * 100
    print_stat("Overall survival rate", f"{survival_rate:.1f}%")
    print_stat("Total passengers", len(df))
    print_stat("Survivors", df["survived"].sum())
    print_stat("Non-survivors", (df["survived"] == 0).sum())

    # Survival pie chart
    survival_counts = df["survived"].map({1: "Survived", 0: "Did not survive"}).value_counts()
    pie_chart(survival_counts, "Titanic — Survival Rate",
              f"{OUTPUT_DIR}/01_survival_rate.png")

    # Age distribution
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(df["age"].dropna(), bins=30, color="#5DCAA5", edgecolor="white", alpha=0.85)
    ax.set_title("Age Distribution of Passengers", fontsize=13, fontweight="bold")
    ax.set_xlabel("Age")
    ax.set_ylabel("Count")
    fig.tight_layout()
    save_fig(fig, f"{OUTPUT_DIR}/02_age_distribution.png")

    # Class distribution
    class_counts = df["pclass"].value_counts().sort_index()
    class_counts.index = ["1st Class", "2nd Class", "3rd Class"]
    bar_chart(class_counts, "Passenger Class Distribution",
              "Class", "Count", f"{OUTPUT_DIR}/03_class_distribution.png",
              color="#7F77DD")


def bivariate_analysis(df: pd.DataFrame) -> None:
    """Analyze relationships between variables."""
    print_section("BIVARIATE ANALYSIS")

    # Survival by gender
    gender_survival = df.groupby("sex")["survived"].mean() * 100
    print_stat("Female survival rate", f"{gender_survival['female']:.1f}%")
    print_stat("Male survival rate", f"{gender_survival['male']:.1f}%")

    fig, ax = plt.subplots(figsize=(8, 5))
    colors = ["#5DCAA5", "#7F77DD"]
    gender_survival.plot(kind="bar", ax=ax, color=colors, rot=0)
    ax.set_title("Survival Rate by Gender", fontsize=13, fontweight="bold")
    ax.set_xlabel("Gender")
    ax.set_ylabel("Survival Rate (%)")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0f}%"))
    for bar in ax.patches:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f"{bar.get_height():.1f}%", ha="center", va="bottom", fontsize=11)
    fig.tight_layout()
    save_fig(fig, f"{OUTPUT_DIR}/04_survival_by_gender.png")

    # Survival by class
    class_survival = df.groupby("pclass")["survived"].mean() * 100
    print_stat("1st class survival rate", f"{class_survival[1]:.1f}%")
    print_stat("2nd class survival rate", f"{class_survival[2]:.1f}%")
    print_stat("3rd class survival rate", f"{class_survival[3]:.1f}%")

    fig, ax = plt.subplots(figsize=(8, 5))
    class_survival.index = ["1st Class", "2nd Class", "3rd Class"]
    class_survival.plot(kind="bar", ax=ax, color=["#FAC775", "#EF9F27", "#BA7517"], rot=0)
    ax.set_title("Survival Rate by Passenger Class", fontsize=13, fontweight="bold")
    ax.set_xlabel("Passenger Class")
    ax.set_ylabel("Survival Rate (%)")
    for bar in ax.patches:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f"{bar.get_height():.1f}%", ha="center", va="bottom", fontsize=11)
    fig.tight_layout()
    save_fig(fig, f"{OUTPUT_DIR}/05_survival_by_class.png")

    # Age vs Survival
    fig, ax = plt.subplots(figsize=(10, 5))
    df[df["survived"] == 1]["age"].hist(bins=25, ax=ax, alpha=0.7,
                                         color="#5DCAA5", label="Survived")
    df[df["survived"] == 0]["age"].hist(bins=25, ax=ax, alpha=0.7,
                                         color="#D85A30", label="Did not survive")
    ax.set_title("Age Distribution: Survivors vs Non-Survivors",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("Age")
    ax.set_ylabel("Count")
    ax.legend()
    fig.tight_layout()
    save_fig(fig, f"{OUTPUT_DIR}/06_age_vs_survival.png")

    # Fare by class boxplot
    fig, ax = plt.subplots(figsize=(9, 5))
    df.boxplot(column="fare", by="pclass", ax=ax,
               patch_artist=True)
    ax.set_title("Fare Distribution by Passenger Class", fontsize=13, fontweight="bold")
    ax.set_xlabel("Passenger Class")
    ax.set_ylabel("Fare (£)")
    plt.suptitle("")
    fig.tight_layout()
    save_fig(fig, f"{OUTPUT_DIR}/07_fare_by_class.png")


def multivariate_analysis(df: pd.DataFrame) -> None:
    """Analyze multiple variables together."""
    print_section("MULTIVARIATE ANALYSIS")

    # Gender + Class survival heatmap
    pivot = df.pivot_table(values="survived", index="sex",
                           columns="pclass", aggfunc="mean") * 100
    pivot.columns = ["1st Class", "2nd Class", "3rd Class"]
    heatmap(pivot, "Survival Rate (%) by Gender and Class",
            f"{OUTPUT_DIR}/08_gender_class_heatmap.png")

    # Age group survival
    age_survival = df.groupby("age_group", observed=True)["survived"].mean() * 100
    fig, ax = plt.subplots(figsize=(9, 5))
    colors = sns.color_palette("muted", len(age_survival))
    age_survival.plot(kind="bar", ax=ax, color=colors, rot=0)
    ax.set_title("Survival Rate by Age Group", fontsize=13, fontweight="bold")
    ax.set_xlabel("Age Group")
    ax.set_ylabel("Survival Rate (%)")
    for bar in ax.patches:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f"{bar.get_height():.1f}%", ha="center", va="bottom", fontsize=10)
    fig.tight_layout()
    save_fig(fig, f"{OUTPUT_DIR}/09_survival_by_age_group.png")

    # Correlation matrix
    numeric_cols = ["survived", "pclass", "age", "sibsp", "parch", "fare"]
    corr = df[numeric_cols].corr()
    heatmap(corr, "Correlation Matrix — Titanic Features",
            f"{OUTPUT_DIR}/10_correlation_matrix.png")


def run() -> None:
    """Run the full Titanic EDA pipeline."""
    import os
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print_section("TITANIC SURVIVAL ANALYSIS")

    df  = load_data()
    df  = clean_data(df)

    univariate_analysis(df)
    bivariate_analysis(df)
    multivariate_analysis(df)

    print_section("TITANIC EDA COMPLETE")
    print(f"  All charts saved to: {OUTPUT_DIR}/")
    print(f"  Total plots generated: 10")


if __name__ == "__main__":
    run()
