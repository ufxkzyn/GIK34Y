"""
hiphop_lifestruggles.py
-----------------------
Analyserar "Hiphop, Rap" och "Life struggles" uppdelat på kön.

    python hiphop_lifestruggles.py
"""

import os
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from Data import df

sns.set_theme(style="whitegrid", palette="muted")
os.makedirs("plots", exist_ok=True)

COLS    = ["Hiphop, Rap", "Life struggles"]
COLORS  = {"female": sns.color_palette("muted")[3],
           "male":   sns.color_palette("muted")[0]}

gender_df = df[df["Gender"].isin(["female", "male"])].copy()
women     = gender_df[gender_df["Gender"] == "female"]
men       = gender_df[gender_df["Gender"] == "male"]

# ── Statistik ─────────────────────────────────────────────────────────────────

print("=" * 55)
for col in COLS:
    w = women[col].dropna().astype(float)
    m = men[col].dropna().astype(float)
    stat, p = stats.mannwhitneyu(w, m, alternative="two-sided")

    print(f"\n{col}")
    print(f"  Kvinnor  — medel: {w.mean():.2f}  median: {w.median():.1f}  std: {w.std():.2f}")
    print(f"  Män      — medel: {m.mean():.2f}  median: {m.median():.1f}  std: {m.std():.2f}")
    print(f"  Diff (K−M): {w.mean()-m.mean():+.2f}")
    print(f"  Mann-Whitney p = {p:.4f}  {'✓ signifikant' if p < 0.05 else '✗ ej signifikant'}")
print("=" * 55)

# ── Graf 1: Boxplot sida vid sida ─────────────────────────────────────────────

fig, axes = plt.subplots(1, 2, figsize=(11, 5))

for ax, col in zip(axes, COLS):
    sns.boxplot(data=gender_df, x="Gender", y=col,
                palette=COLORS, order=["female", "male"], ax=ax)
    sns.stripplot(data=gender_df, x="Gender", y=col,
                  order=["female", "male"],
                  color="black", alpha=0.15, size=2, ax=ax)

    w = women[col].dropna().astype(float)
    m = men[col].dropna().astype(float)
    _, p = stats.mannwhitneyu(w, m, alternative="two-sided")

    ax.set_title(f"{col}\np = {p:.4f}  {'✓' if p < 0.05 else '✗'}", fontsize=12)
    ax.set_xlabel("")
    ax.set_ylabel("Score (1–5)")
    ax.set_xticklabels(["Kvinnor", "Män"])
    ax.set_ylim(0.5, 5.5)

fig.suptitle("Hiphop, Rap  &  Life struggles — Kvinnor vs Män", fontsize=14)
plt.tight_layout()
plt.savefig("plots/hiphop_lifestruggles_boxplot.png", dpi=150, bbox_inches="tight")
plt.show()
plt.close()

# ── Graf 2: Fördelning (histogram + KDE) ──────────────────────────────────────

fig, axes = plt.subplots(2, 2, figsize=(12, 8))

for col_i, col in enumerate(COLS):
    for gender_i, (gender, subset, label) in enumerate([
        ("female", women, "Kvinnor"),
        ("male",   men,   "Män"),
    ]):
        ax = axes[col_i][gender_i]
        data = subset[col].dropna().astype(float)
        sns.histplot(data, bins=5, kde=True, ax=ax,
                     color=COLORS[gender], stat="density")
        ax.set_title(f"{col} — {label}", fontsize=11)
        ax.set_xlabel("Score (1–5)")
        ax.set_ylabel("Densitet")
        ax.set_xlim(0.5, 5.5)
        ax.text(0.97, 0.95, f"m={data.mean():.2f}", transform=ax.transAxes,
                ha="right", va="top", fontsize=10,
                bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.7))

fig.suptitle("Fördelning — Hiphop, Rap  &  Life struggles", fontsize=14)
plt.tight_layout()
plt.savefig("plots/hiphop_lifestruggles_distribution.png", dpi=150, bbox_inches="tight")
plt.show()
plt.close()

# ── Graf 3: Medelvärde med konfidensintervall ─────────────────────────────────

import pandas as pd
melted = gender_df[COLS + ["Gender"]].melt(
    id_vars="Gender", var_name="Fråga", value_name="Score"
)

fig, ax = plt.subplots(figsize=(8, 5))
sns.barplot(data=melted, x="Fråga", y="Score", hue="Gender",
            palette=COLORS, order=COLS,
            hue_order=["female", "male"],
            capsize=0.1, ax=ax)

handles, labels = ax.get_legend_handles_labels()
ax.legend(handles, ["Kvinnor", "Män"])
ax.set_title("Medelvärde med 95% KI\nHiphop, Rap  &  Life struggles", fontsize=13)
ax.set_xlabel("")
ax.set_ylabel("Medelvärde (1–5)")
ax.set_ylim(0, 5)

plt.tight_layout()
plt.savefig("plots/hiphop_lifestruggles_means.png", dpi=150, bbox_inches="tight")
plt.show()
plt.close()

print("\nKlart! Grafer sparade i plots/")