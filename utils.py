"""
utils.py — Shared plotting and helper utilities for all EDA modules.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import pandas as pd

# ── Global style ──────────────────────────────────────────────────────────────
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams.update({
    "figure.dpi":       150,
    "figure.facecolor": "white",
    "axes.facecolor":   "white",
    "axes.spines.top":  False,
    "axes.spines.right":False,
    "font.size":        11,
})

PALETTE = sns.color_palette("muted")


def ensure_dir(path: str) -> None:
    """Create directory if it doesn't exist."""
    os.makedirs(path, exist_ok=True)


def save_fig(fig: plt.Figure, path: str) -> None:
    """Save figure and close it."""
    ensure_dir(os.path.dirname(path))
    fig.savefig(path, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"  Saved → {path}")


def print_section(title: str) -> None:
    """Print a formatted section header."""
    print(f"\n{'='*55}")
    print(f"  {title}")
    print(f"{'='*55}")


def print_stat(label: str, value, fmt: str = "") -> None:
    """Print a single statistic."""
    if fmt:
        print(f"  {label:<35} {value:{fmt}}")
    else:
        print(f"  {label:<35} {value}")


def bar_chart(data: pd.Series, title: str, xlabel: str, ylabel: str,
              save_path: str, color: str = None, top_n: int = None,
              horizontal: bool = False) -> None:
    """Reusable bar chart function."""
    if top_n:
        data = data.head(top_n)

    fig, ax = plt.subplots(figsize=(10, 5))
    c = color or PALETTE[0]

    if horizontal:
        data.sort_values().plot(kind="barh", ax=ax, color=c)
        ax.set_xlabel(ylabel)
        ax.set_ylabel(xlabel)
    else:
        data.plot(kind="bar", ax=ax, color=c, rot=45)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)

    ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
    fig.tight_layout()
    save_fig(fig, save_path)


def pie_chart(data: pd.Series, title: str, save_path: str) -> None:
    """Reusable pie chart function."""
    fig, ax = plt.subplots(figsize=(7, 6))
    wedges, texts, autotexts = ax.pie(
        data.values,
        labels=data.index,
        autopct="%1.1f%%",
        startangle=140,
        colors=sns.color_palette("muted", len(data)),
    )
    for at in autotexts:
        at.set_fontsize(10)
    ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
    fig.tight_layout()
    save_fig(fig, save_path)


def count_plot(df: pd.DataFrame, col: str, hue: str = None,
               title: str = "", save_path: str = "") -> None:
    """Seaborn count plot wrapper."""
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.countplot(data=df, x=col, hue=hue, ax=ax, palette="muted")
    ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel(col)
    ax.set_ylabel("Count")
    if hue:
        ax.legend(title=hue)
    fig.tight_layout()
    save_fig(fig, save_path)


def heatmap(data: pd.DataFrame, title: str, save_path: str) -> None:
    """Correlation heatmap."""
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(data, annot=True, fmt=".2f", cmap="coolwarm",
                center=0, ax=ax, linewidths=0.5)
    ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
    fig.tight_layout()
    save_fig(fig, save_path)
