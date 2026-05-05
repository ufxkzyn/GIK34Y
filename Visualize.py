"""
visualize.py
------------
Ready-to-use seaborn visualisations for the survey data.
Run directly to generate all plots, or call individual functions.

    python visualize.py
"""

import matplotlib.pyplot as plt
import seaborn as sns
from Data import df, get_group, CATEGORIES

# ── Global style ──────────────────────────────────────────────────────────────

sns.set_theme(style="whitegrid", palette="muted")
SAVE = True        # set False to only show, not save
OUT  = "plots/"    # folder where PNGs are saved

import os
os.makedirs(OUT, exist_ok=True)

def _save(filename: str):
    if SAVE:
        path = OUT + filename
        plt.savefig(path, bbox_inches="tight", dpi=150)
        print(f"  Saved → {path}")
    plt.show()
    plt.close()


# ── 1. Distribution — histogram for any single column ────────────────────────

def plot_distribution(column: str):
    """
    Histogram + KDE for one numeric column.

    Example
    -------
    plot_distribution("Age")
    plot_distribution("Happiness in life")
    """
    data = df[column].dropna()
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.histplot(data, kde=True, ax=ax, color="steelblue")
    ax.set_title(f"Distribution of '{column}'", fontsize=14)
    ax.set_xlabel(column)
    ax.set_ylabel("Count")
    _save(f"dist_{column.replace(' ', '_')}.png")


# ── 2. Group means — bar chart for all columns in a group ────────────────────

def plot_group_means(group: str, hue: str = None):
    """
    Horizontal bar chart of mean scores for every column in a group.
    Optionally split by a categorical column (e.g. Gender, Education).

    Example
    -------
    plot_group_means("Music")
    plot_group_means("Phobias", hue="Gender")
    """
    grp_df = get_group(group).select_dtypes(include="number")

    if hue:
        # Melt + groupby for split bars
        melted = grp_df.copy()
        melted[hue] = df[hue].values
        melted = melted.dropna(subset=[hue])
        melted = melted.melt(id_vars=hue, var_name="Question", value_name="Score")
        means  = melted.groupby(["Question", hue])["Score"].mean().reset_index()

        fig, ax = plt.subplots(figsize=(10, max(4, len(grp_df.columns) * 0.5)))
        sns.barplot(data=means, y="Question", x="Score", hue=hue,
                    orient="h", ax=ax)
        ax.set_title(f"[{group}] — Mean scores by {hue}", fontsize=14)
    else:
        means = grp_df.mean().sort_values()
        fig, ax = plt.subplots(figsize=(10, max(4, len(means) * 0.5)))
        sns.barplot(x=means.values, y=means.index, orient="h",
                    color="steelblue", ax=ax)
        ax.set_title(f"[{group}] — Mean scores", fontsize=14)

    ax.set_xlabel("Mean score (1–5)")
    ax.set_ylabel("")
    suffix = f"_by_{hue}" if hue else ""
    _save(f"means_{group.replace(' ', '_')}{suffix}.png")


# ── 3. Compare groups — boxplot for one column split by a category ────────────

def plot_compare(column: str, by: str = "Gender"):
    """
    Boxplot comparing one numeric column across categories.

    Example
    -------
    plot_compare("Happiness in life", by="Gender")
    plot_compare("Active sport", by="Education")
    plot_compare("Age", by="Village - town")
    """
    tmp = df[[column, by]].dropna()
    order = tmp[by].value_counts().index.tolist()

    fig, ax = plt.subplots(figsize=(9, 5))
    sns.boxplot(data=tmp, x=by, y=column, order=order,
                palette="muted", ax=ax)
    sns.stripplot(data=tmp, x=by, y=column, order=order,
                  color="black", alpha=0.2, size=2, ax=ax)
    ax.set_title(f"'{column}'  by  {by}", fontsize=14)
    ax.set_xlabel(by)
    ax.set_ylabel(column)
    plt.xticks(rotation=20, ha="right")
    _save(f"compare_{column.replace(' ', '_')}_by_{by.replace(' ', '_')}.png")


# ── 4. Correlation heatmap for a group ───────────────────────────────────────

def plot_correlation(group: str):
    """
    Heatmap of Pearson correlations between all numeric columns in a group.

    Example
    -------
    plot_correlation("Music")
    plot_correlation("Personality & Values")
    """
    grp_df = get_group(group).select_dtypes(include="number").dropna()
    corr   = grp_df.corr()

    size = max(8, len(corr) * 0.7)
    fig, ax = plt.subplots(figsize=(size, size * 0.85))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm",
                center=0, linewidths=0.5, square=True,
                annot_kws={"size": 8}, ax=ax)
    ax.set_title(f"[{group}] — Correlation heatmap", fontsize=14)
    plt.xticks(rotation=45, ha="right")
    _save(f"corr_{group.replace(' ', '_')}.png")


# ── 5. Categorical breakdown — count bar chart ────────────────────────────────

def plot_categorical(column: str):
    """
    Count bar chart for a categorical column.

    Example
    -------
    plot_categorical("Gender")
    plot_categorical("Education")
    plot_categorical("Smoking")
    """
    counts = df[column].value_counts(dropna=True)
    fig, ax = plt.subplots(figsize=(9, 4))
    sns.barplot(x=counts.index.astype(str), y=counts.values,
                palette="muted", ax=ax)
    ax.set_title(f"Breakdown: {column}", fontsize=14)
    ax.set_xlabel(column)
    ax.set_ylabel("Count")
    plt.xticks(rotation=25, ha="right")
    _save(f"cat_{column.replace(' ', '_')}.png")


# ── 6. Scatter — two numeric columns, coloured by category ───────────────────

def plot_scatter(x: str, y: str, hue: str = "Gender"):
    """
    Scatter plot between two numeric columns, coloured by a category.

    Example
    -------
    plot_scatter("Age", "Happiness in life")
    plot_scatter("Active sport", "Health", hue="Gender")
    """
    tmp = df[[x, y, hue]].dropna()
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.scatterplot(data=tmp, x=x, y=y, hue=hue,
                    alpha=0.5, ax=ax)
    ax.set_title(f"{x}  vs  {y}  (by {hue})", fontsize=14)
    _save(f"scatter_{x.replace(' ', '_')}_vs_{y.replace(' ', '_')}.png")


# ── Run all plots when executed directly ─────────────────────────────────────

if __name__ == "__main__":

    print("── Distributions ───────────────────────────────────────────")
    plot_distribution("Age")
    plot_distribution("Happiness in life")
    plot_distribution("Active sport")

    print("\n── Group means ─────────────────────────────────────────────")
    for group in CATEGORIES:
        plot_group_means(group)

    print("\n── Group means split by Gender ─────────────────────────────")
    plot_group_means("Music",               hue="Gender")
    plot_group_means("Phobias",             hue="Gender")
    plot_group_means("Hobbies & Interests", hue="Gender")

    print("\n── Group comparisons ───────────────────────────────────────")
    plot_compare("Happiness in life",  by="Gender")
    plot_compare("Active sport",       by="Gender")
    plot_compare("Happiness in life",  by="Education")
    plot_compare("Age",                by="Village - town")
    plot_compare("Health",             by="Smoking")

    print("\n── Correlation heatmaps ────────────────────────────────────")
    for group in CATEGORIES:
        grp_df = get_group(group).select_dtypes(include="number")
        if len(grp_df.columns) >= 2:   # need at least 2 columns to correlate
            plot_correlation(group)

    print("\n── Categorical breakdowns ──────────────────────────────────")
    plot_categorical("Gender")
    plot_categorical("Education")
    plot_categorical("Smoking")
    plot_categorical("Alcohol")
    plot_categorical("Village - town")

    print("\n── Scatter plots ───────────────────────────────────────────")
    plot_scatter("Age",          "Happiness in life", hue="Gender")
    plot_scatter("Active sport", "Health",            hue="Gender")
    plot_scatter("Age",          "Health",            hue="Village - town")

    print("\nDone! All plots saved to", OUT)