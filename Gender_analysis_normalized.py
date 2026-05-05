"""
gender_analysis_normalized.py
------------------------------
Samma grafer som gender_analysis.py men med viktad normalisering.
Alla svar behålls — kvinnors bidrag viktas ner med faktorn n_män/n_kvinnor
så att grupperna väger lika mycket i alla beräkningar.

    python gender_analysis_normalized.py
"""

import os
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from scipy import stats
from Data import df, COLUMN_GROUPS

sns.set_theme(style="whitegrid", palette="muted")
os.makedirs("plots/gender_normalized", exist_ok=True)

COLORS = {"female": "#E07B8A", "male": "#6A8EBF"}

# ── Viktad normalisering ──────────────────────────────────────────────────────

all_gender = df[df["Gender"].isin(["female", "male"])].copy()
women      = all_gender[all_gender["Gender"] == "female"]
men        = all_gender[all_gender["Gender"] == "male"]

n_women = len(women)
n_men   = len(men)

# Vikt per svar: kvinnor viktas ner, män behåller vikt 1
W_FEMALE = n_men / n_women   # ≈ 0.69
W_MALE   = 1.0

print(f"Kvinnor: {n_women}  Män: {n_men}  Vikt per kvinna: {W_FEMALE:.4f}")

PHOBIA_COLS = [
    "Flying", "Storm", "Darkness", "Heights", "Spiders", "Snakes",
    "Rats", "Ageing", "Dangerous dogs", "Fear of public speaking",
]

def sig_label(p):
    if p < 0.001: return "***"
    if p < 0.01:  return "**"
    if p < 0.05:  return "*"
    return "ns"

def wmean(series, weight):
    vals = series.dropna().astype(float)
    return np.average(vals, weights=np.full(len(vals), weight))

def mann_whitney(col, alternative="two-sided"):
    """Mann-Whitney är robust mot ojämna grupper — viktat medelvärde används för visualisering."""
    w = women[col].dropna().astype(float)
    m = men[col].dropna().astype(float)
    _, p = stats.mannwhitneyu(w, m, alternative=alternative)
    return wmean(women[col], W_FEMALE), men[col].dropna().astype(float).mean(), p

skip = {"Gender","Left - right handed","Education","Only child",
        "Village - town","House - block of flats","Smoking","Alcohol",
        "Punctuality","Lying","Internet usage"}


# ══════════════════════════════════════════════════════════════════════════════
# Graf 1 — Fobier: Grouped barplot med signifikansmärkning
# ══════════════════════════════════════════════════════════════════════════════

print("Genererar graf 1...")
fig, ax = plt.subplots(figsize=(14, 6))

phobia_rows = []
for col in PHOBIA_COLS:
    wm, mm, p = mann_whitney(col, alternative="greater")
    phobia_rows.append({"Fobi": col, "Grupp": "Kvinnor", "Medel": wm, "p": p})
    phobia_rows.append({"Fobi": col, "Grupp": "Män",     "Medel": mm, "p": p})

sns.barplot(data=pd.DataFrame(phobia_rows), x="Fobi", y="Medel", hue="Grupp",
            palette={"Kvinnor": COLORS["female"], "Män": COLORS["male"]},
            capsize=0.08, ax=ax)

for i, col in enumerate(PHOBIA_COLS):
    wm, mm, p = mann_whitney(col, alternative="greater")
    ax.text(i, max(wm, mm) + 0.15, sig_label(p), ha="center", fontsize=12,
            color="red" if p < 0.05 else "gray", fontweight="bold")

ax.set_title("Fobier — Viktat medelvärde per kön\n(* p<0.05  ** p<0.01  *** p<0.001)", fontsize=14)
ax.set_xlabel("")
ax.set_ylabel("Viktat medelvärde (1–5)")
ax.set_xticklabels(PHOBIA_COLS, rotation=35, ha="right")
ax.set_ylim(0, 5.5)
ax.legend(title="Kön")
plt.tight_layout()
plt.savefig("plots/gender_normalized/01_fobier_barplot.png", dpi=150, bbox_inches="tight")
plt.show(); plt.close()


# ══════════════════════════════════════════════════════════════════════════════
# Graf 2 — Fobier: Heatmap
# ══════════════════════════════════════════════════════════════════════════════

print("Genererar graf 2...")
heat_data = pd.DataFrame({
    "Kvinnor": [wmean(women[c], W_FEMALE) for c in PHOBIA_COLS],
    "Män":     [men[c].astype(float).mean() for c in PHOBIA_COLS],
}, index=PHOBIA_COLS)

fig, ax = plt.subplots(figsize=(5, 8))
sns.heatmap(heat_data, annot=True, fmt=".2f", cmap="RdYlBu_r",
            vmin=1, vmax=5, linewidths=0.5, ax=ax)
ax.set_title("Fobier — Heatmap viktat medelvärde\nper kön", fontsize=13)
plt.tight_layout()
plt.savefig("plots/gender_normalized/02_fobier_heatmap.png", dpi=150, bbox_inches="tight")
plt.show(); plt.close()


# ══════════════════════════════════════════════════════════════════════════════
# Graf 3 — Fobier: Violin plots med viktade KDE
# ══════════════════════════════════════════════════════════════════════════════

print("Genererar graf 3...")
fig, axes = plt.subplots(2, 5, figsize=(18, 8), sharey=True)
axes = axes.flatten()

x_grid = np.linspace(0.5, 5.5, 200)

for i, col in enumerate(PHOBIA_COLS):
    ax = axes[i]
    for gender_grp, label, color, weight in [
        (women, "Kvinnor", COLORS["female"], W_FEMALE),
        (men,   "Män",     COLORS["male"],   W_MALE),
    ]:
        data = gender_grp[col].dropna().astype(float)
        w    = np.full(len(data), weight)
        kde  = stats.gaussian_kde(data, weights=w)
        y    = kde(x_grid)
        ax.plot(x_grid, y, color=color, label=label, linewidth=2)
        ax.fill_between(x_grid, y, alpha=0.3, color=color)
    wm, mm, p = mann_whitney(col, alternative="greater")
    ax.set_title(f"{col}\np={p:.3f} {sig_label(p)}", fontsize=9)
    ax.set_xlabel("Score (1–5)")
    ax.set_xlim(0.5, 5.5)
    if i == 0:
        ax.legend(fontsize=7)

fig.suptitle("Fobier — Viktad KDE-fördelning per kön", fontsize=14)
plt.tight_layout()
plt.savefig("plots/gender_normalized/03_fobier_violin.png", dpi=150, bbox_inches="tight")
plt.show(); plt.close()


# ══════════════════════════════════════════════════════════════════════════════
# Graf 4 — Alla grupper: Differens kvinnor−män (viktat)
# ══════════════════════════════════════════════════════════════════════════════

print("Genererar graf 4...")
all_cols = [c for group in COLUMN_GROUPS.values()
            for c in group if c in all_gender.columns and c not in skip]

diff_data = []
for col in all_cols:
    wm, mm, p = mann_whitney(col)
    diff_data.append({"Kolumn": col, "Diff": wm - mm, "p": p})

diff_df  = pd.DataFrame(diff_data).sort_values("Diff", ascending=False)
sig_diff = diff_df[diff_df["p"] < 0.05]

fig, ax = plt.subplots(figsize=(10, len(sig_diff) * 0.38 + 1))
colors = [COLORS["female"] if d > 0 else COLORS["male"] for d in sig_diff["Diff"]]
bars   = ax.barh(sig_diff["Kolumn"], sig_diff["Diff"], color=colors)
ax.axvline(0, color="black", linewidth=0.8)
ax.set_xlabel("Differens i viktat medelvärde (Kvinnor − Män)")
ax.set_title("Alla signifikanta könsskillnader (viktnormaliserat)\n(rosa = kvinnor högre, blå = män högre)", fontsize=13)

for bar, (_, row) in zip(bars, sig_diff.iterrows()):
    x = bar.get_width()
    ax.text(x + (0.02 if x >= 0 else -0.02),
            bar.get_y() + bar.get_height() / 2,
            sig_label(row["p"]), va="center",
            ha="left" if x >= 0 else "right", fontsize=8)

plt.tight_layout()
plt.savefig("plots/gender_normalized/04_alla_diff.png", dpi=150, bbox_inches="tight")
plt.show(); plt.close()


# ══════════════════════════════════════════════════════════════════════════════
# Graf 5 — Radarplot
# ══════════════════════════════════════════════════════════════════════════════

print("Genererar graf 5...")
N      = len(PHOBIA_COLS)
angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
angles += angles[:1]

w_vals = [wmean(women[c], W_FEMALE) for c in PHOBIA_COLS] + [wmean(women[PHOBIA_COLS[0]], W_FEMALE)]
m_vals = [men[c].astype(float).mean() for c in PHOBIA_COLS] + [men[PHOBIA_COLS[0]].astype(float).mean()]

fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
ax.plot(angles, w_vals, color=COLORS["female"], linewidth=2, label="Kvinnor")
ax.fill(angles, w_vals, color=COLORS["female"], alpha=0.2)
ax.plot(angles, m_vals, color=COLORS["male"],   linewidth=2, label="Män")
ax.fill(angles, m_vals, color=COLORS["male"],   alpha=0.2)
ax.set_xticks(angles[:-1])
ax.set_xticklabels(PHOBIA_COLS, size=9)
ax.set_ylim(0, 5)
ax.set_title("Fobier — Radarplot viktnormaliserat", fontsize=14, pad=20)
ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1))
plt.tight_layout()
plt.savefig("plots/gender_normalized/05_fobier_radar.png", dpi=150, bbox_inches="tight")
plt.show(); plt.close()


# ══════════════════════════════════════════════════════════════════════════════
# Graf 6 — KDE: Topp 5 fobier
# ══════════════════════════════════════════════════════════════════════════════

print("Genererar graf 6...")
top_phobias = ["Spiders", "Snakes", "Darkness", "Rats", "Storm"]
x_grid = np.linspace(0.5, 5.5, 200)

fig, axes = plt.subplots(1, 5, figsize=(16, 4))
for ax, col in zip(axes, top_phobias):
    for gender_grp, label, color, weight in [
        (women, "Kvinnor", COLORS["female"], W_FEMALE),
        (men,   "Män",     COLORS["male"],   W_MALE),
    ]:
        data = gender_grp[col].dropna().astype(float)
        kde  = stats.gaussian_kde(data, weights=np.full(len(data), weight))
        y    = kde(x_grid)
        ax.plot(x_grid, y, color=color, label=label, linewidth=2)
        ax.fill_between(x_grid, y, alpha=0.3, color=color)
    wm, mm, p = mann_whitney(col, alternative="greater")
    ax.set_title(f"{col}\nK={wm:.2f}  M={mm:.2f}\np={p:.4f} {sig_label(p)}", fontsize=10)
    ax.set_xlabel("Score (1–5)")
    ax.set_xlim(0.5, 5.5)
    if ax == axes[0]:
        ax.legend(fontsize=8)

fig.suptitle("KDE — Topp 5 fobier, viktnormaliserat", fontsize=14)
plt.tight_layout()
plt.savefig("plots/gender_normalized/06_kde_topfobier.png", dpi=150, bbox_inches="tight")
plt.show(); plt.close()


# ══════════════════════════════════════════════════════════════════════════════
# Graf 7 — Diff heatmap per kategori
# ══════════════════════════════════════════════════════════════════════════════

print("Genererar graf 7...")
group_names = ["Music", "Movies", "Hobbies & Interests", "Phobias", "Personality & Values"]

fig, axes = plt.subplots(1, len(group_names), figsize=(20, 10))
for ax, grp in zip(axes, group_names):
    cols = [c for c in COLUMN_GROUPS[grp]
            if c in all_gender.columns and c not in skip]
    diff_vals = {col: round(wmean(women[col], W_FEMALE) -
                             men[col].astype(float).mean(), 2)
                 for col in cols}
    diff_series = pd.DataFrame.from_dict(diff_vals, orient="index", columns=["Diff"])
    sns.heatmap(diff_series, annot=True, fmt=".2f", cmap="RdBu_r",
                center=0, linewidths=0.5, ax=ax, vmin=-1.5, vmax=1.5,
                cbar=grp == group_names[-1])
    ax.set_title(grp, fontsize=11)
    ax.set_xlabel("")

fig.suptitle("Viktat diff: Kvinnor − Män per kategori\n(röd = kvinnor högre, blå = män högre)", fontsize=14)
plt.tight_layout()
plt.savefig("plots/gender_normalized/07_diff_heatmap_grupper.png", dpi=150, bbox_inches="tight")
plt.show(); plt.close()


# ══════════════════════════════════════════════════════════════════════════════
# Graf 8 — Scatter: Mäns vs Kvinnors viktat medelvärde
# ══════════════════════════════════════════════════════════════════════════════

print("Genererar graf 8...")
scatter_data = []
for col in PHOBIA_COLS:
    wm, mm, p = mann_whitney(col, alternative="greater")
    scatter_data.append({"Fobi": col, "Kvinnor": wm, "Män": mm, "p": p})

scatter_df = pd.DataFrame(scatter_data)
sig_mask   = scatter_df["p"] < 0.05

fig, ax = plt.subplots(figsize=(8, 8))
ax.scatter(scatter_df.loc[~sig_mask, "Män"],
           scatter_df.loc[~sig_mask, "Kvinnor"],
           s=150, color="gray", alpha=0.5, label="Ej signifikant", zorder=3)
ax.scatter(scatter_df.loc[sig_mask, "Män"],
           scatter_df.loc[sig_mask, "Kvinnor"],
           s=200, color=COLORS["female"], alpha=0.8,
           label="Signifikant (p<0.05)", zorder=4)

for _, row in scatter_df.iterrows():
    ax.annotate(row["Fobi"], (row["Män"], row["Kvinnor"]),
                xytext=(5, 5), textcoords="offset points", fontsize=8)

lims = [1, 5]
ax.plot(lims, lims, "k--", linewidth=0.8, alpha=0.5, label="Ingen skillnad")
ax.fill_between(lims, lims, [5, 5], alpha=0.05, color=COLORS["female"])
ax.set_xlim(1, 4.5); ax.set_ylim(1, 4.5)
ax.set_xlabel("Mäns medelvärde")
ax.set_ylabel("Kvinnors viktade medelvärde")
ax.set_title("Fobier — Mäns vs Kvinnors viktat medelvärde\n(ovanför linjen = kvinnor räddare)", fontsize=13)
ax.legend()
plt.tight_layout()
plt.savefig("plots/gender_normalized/08_scatter_fobier.png", dpi=150, bbox_inches="tight")
plt.show(); plt.close()

print(f"\nKlart! 8 grafer sparade i plots/gender_normalized/")
print(f"Viktnormalisering: vikt per kvinna = {W_FEMALE:.4f}  (alla {n_women} svar behålls)")