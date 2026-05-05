"""
age_music_drinking.py
---------------------
Analyserar samband mellan ålder, Hiphop, Klassisk musik och dryckesvanor.

    python age_music_drinking.py
"""

import os
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from scipy import stats
from Data import df

sns.set_theme(style="whitegrid", palette="muted")
os.makedirs("plots", exist_ok=True)

MUSIC_COLS = ["Hiphop, Rap", "Classical music"]
DRINK_COL  = "Alcohol"
AGE_COL    = "Age"

clean = df[MUSIC_COLS + [DRINK_COL, AGE_COL]].dropna()
drink_order = ["never", "social drinker", "drink a lot"]
clean = clean[clean[DRINK_COL].isin(drink_order)]

# ── Statistik ─────────────────────────────────────────────────────────────────

print("=" * 55)
print("KORRELATIONER MED ÅLDER")
for col in MUSIC_COLS:
    r, p = stats.pearsonr(clean[AGE_COL].astype(float),
                          clean[col].astype(float))
    print(f"  {col:<20} r={r:+.3f}  p={p:.4f}  {'✓' if p < 0.05 else '✗'}")

print("\nDRYCKESVANOR — medelvärden")
for drink in drink_order:
    grp = clean[clean[DRINK_COL] == drink]
    print(f"\n  [{drink}]  n={len(grp)}")
    for col in [AGE_COL] + MUSIC_COLS:
        print(f"    {col:<22} medel={grp[col].astype(float).mean():.2f}")
print("=" * 55)

# ── Graf 1: Scatter — Ålder vs Hiphop & Klassiskt ────────────────────────────

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

for ax, col in zip(axes, MUSIC_COLS):
    plot_data = clean[[AGE_COL, col]].astype(float)
    sns.regplot(data=plot_data, x=AGE_COL, y=col,
                scatter_kws={"alpha": 0.25, "s": 20},
                line_kws={"color": "red"},
                ax=ax)
    r, p = stats.pearsonr(clean[AGE_COL].astype(float),
                          clean[col].astype(float))
    ax.set_title(f"{col}\nr = {r:+.3f},  p = {p:.4f}", fontsize=12)
    ax.set_xlabel("Ålder")
    ax.set_ylabel("Score (1–5)")
    ax.set_ylim(0.5, 5.5)

fig.suptitle("Ålder vs Musiksmak", fontsize=14)
plt.tight_layout()
plt.savefig("plots/age_music_scatter.png", dpi=150, bbox_inches="tight")
plt.show()
plt.close()

# ── Graf 2: Dryckesvanor vs musik (boxplot) ───────────────────────────────────

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

for ax, col in zip(axes, MUSIC_COLS):
    sns.boxplot(data=clean, x=DRINK_COL, y=col,
                order=drink_order, palette="muted", ax=ax)
    sns.stripplot(data=clean, x=DRINK_COL, y=col,
                  order=drink_order, color="black",
                  alpha=0.15, size=2, ax=ax)

    # ANOVA
    groups = [clean[clean[DRINK_COL] == d][col].astype(float).dropna()
              for d in drink_order]
    f, p = stats.f_oneway(*groups)
    ax.set_title(f"{col}\nANOVA p = {p:.4f}  {'✓' if p < 0.05 else '✗'}", fontsize=12)
    ax.set_xlabel("Dryckesvanor")
    ax.set_ylabel("Score (1–5)")
    ax.set_xticklabels(["Aldrig", "Socialt", "Mycket"], rotation=15)
    ax.set_ylim(0.5, 5.5)

fig.suptitle("Dryckesvanor vs Musiksmak", fontsize=14)
plt.tight_layout()
plt.savefig("plots/drinking_music_boxplot.png", dpi=150, bbox_inches="tight")
plt.show()
plt.close()

# ── Graf 3: Ålder per dryckesgrupp ───────────────────────────────────────────

fig, ax = plt.subplots(figsize=(8, 5))
sns.boxplot(data=clean, x=DRINK_COL, y=AGE_COL,
            order=drink_order, palette="muted", ax=ax)
sns.stripplot(data=clean, x=DRINK_COL, y=AGE_COL,
              order=drink_order, color="black", alpha=0.15, size=2, ax=ax)

f, p = stats.f_oneway(*[clean[clean[DRINK_COL] == d][AGE_COL].astype(float).dropna()
                         for d in drink_order])
ax.set_title(f"Ålder per dryckesvanor\nANOVA p = {p:.4f}  {'✓' if p < 0.05 else '✗'}", fontsize=13)
ax.set_xlabel("Dryckesvanor")
ax.set_ylabel("Ålder")
ax.set_xticklabels(["Aldrig", "Socialt", "Mycket"], rotation=15)
plt.tight_layout()
plt.savefig("plots/drinking_age_boxplot.png", dpi=150, bbox_inches="tight")
plt.show()
plt.close()

# ── Graf 4: Medelvärde musik per dryckesgrupp (barplot) ──────────────────────

melted = clean.melt(id_vars=[DRINK_COL], value_vars=MUSIC_COLS,
                    var_name="Genre", value_name="Score")

fig, ax = plt.subplots(figsize=(9, 5))
sns.barplot(data=melted, x=DRINK_COL, y="Score", hue="Genre",
            order=drink_order, palette="muted", capsize=0.1, ax=ax)
ax.set_title("Medelvärde musiksmak per dryckesgrupp\n(med 95% KI)", fontsize=13)
ax.set_xlabel("Dryckesvanor")
ax.set_ylabel("Medelvärde (1–5)")
ax.set_xticklabels(["Aldrig", "Socialt", "Mycket"])
ax.set_ylim(0, 5)
plt.tight_layout()
plt.savefig("plots/drinking_music_means.png", dpi=150, bbox_inches="tight")
plt.show()
plt.close()

# ── Graf 5: Heatmap — korrelationsmatris ──────────────────────────────────────

corr_df = clean[MUSIC_COLS + [AGE_COL]].apply(pd.to_numeric, errors="coerce").corr()

fig, ax = plt.subplots(figsize=(5, 4))
sns.heatmap(corr_df, annot=True, fmt=".2f", cmap="coolwarm",
            center=0, linewidths=0.5, square=True, ax=ax)
ax.set_title("Korrelationsmatris\nÅlder, Hiphop & Klassisk musik", fontsize=12)
plt.tight_layout()
plt.savefig("plots/age_music_correlation.png", dpi=150, bbox_inches="tight")
plt.show()
plt.close()

print("\nKlart! Grafer sparade i plots/")