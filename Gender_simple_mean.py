"""
gender_simple_average.py
------------------------
Beräknar medelvärde som: summan av svar / antal svarande per kön.
Ingen viktning — ren genomsnittsberäkning.

    python gender_simple_average.py
"""

import os
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import pandas as pd
import numpy as np
from scipy import stats
from Data import df, COLUMN_GROUPS

sns.set_theme(style="whitegrid", palette="muted")
os.makedirs("plots/simple_average", exist_ok=True)

COLORS = {"female": "#E07B8A", "male": "#6A8EBF"}

gender_df = df[df["Gender"].isin(["female", "male"])].copy()
women     = gender_df[gender_df["Gender"] == "female"]
men       = gender_df[gender_df["Gender"] == "male"]

print(f"Kvinnor: {len(women)}  Män: {len(men)}")
print("Medelvärde = summa av svar / antal svarande per kön\n")

PHOBIA_COLS = [
    "Flying", "Storm", "Darkness", "Heights", "Spiders", "Snakes",
    "Rats", "Ageing", "Dangerous dogs", "Fear of public speaking",
]

skip = {"Gender","Left - right handed","Education","Only child",
        "Village - town","House - block of flats","Smoking","Alcohol",
        "Punctuality","Lying","Internet usage"}

def sig_label(p):
    if p < 0.001: return "***"
    if p < 0.01:  return "**"
    if p < 0.05:  return "*"
    return "ns"

def avg(series):
    """Summa / antal — explicit genomsnittsberäkning."""
    vals = series.dropna().astype(float)
    return vals.sum() / len(vals)

def mann_whitney(col, alternative="two-sided"):
    w = women[col].dropna().astype(float)
    m = men[col].dropna().astype(float)
    _, p = stats.mannwhitneyu(w, m, alternative=alternative)
    return avg(women[col]), avg(men[col]), p


# ══════════════════════════════════════════════════════════════════════════════
# Graf 1 — Fobier: Grouped barplot med signifikansmärkning
# ══════════════════════════════════════════════════════════════════════════════

print("Genererar graf 1...")
fig, ax = plt.subplots(figsize=(14, 6))

rows = []
for col in PHOBIA_COLS:
    wm, mm, p = mann_whitney(col, alternative="greater")
    rows.append({"Fobi": col, "Grupp": "Kvinnor", "Medel": wm, "p": p})
    rows.append({"Fobi": col, "Grupp": "Män",     "Medel": mm, "p": p})

sns.barplot(data=pd.DataFrame(rows), x="Fobi", y="Medel", hue="Grupp",
            palette={"Kvinnor": COLORS["female"], "Män": COLORS["male"]},
            capsize=0.08, ax=ax)

for i, col in enumerate(PHOBIA_COLS):
    wm, mm, p = mann_whitney(col, alternative="greater")
    ax.text(i, max(wm, mm) + 0.15, sig_label(p), ha="center", fontsize=12,
            color="red" if p < 0.05 else "gray", fontweight="bold")

ax.set_title(f"Fobier — Medelvärde (Σsvar / n) per kön\n"
             f"Kvinnor n={len(women)}, Män n={len(men)}\n"
             f"(* p<0.05  ** p<0.01  *** p<0.001)", fontsize=13)
ax.set_xlabel("")
ax.set_ylabel("Medelvärde (1–5)")
ax.set_xticklabels(PHOBIA_COLS, rotation=35, ha="right")
ax.set_ylim(0, 5.5)
ax.legend(title="Kön")
plt.tight_layout()
plt.savefig("plots/simple_average/01_fobier_barplot.png", dpi=150, bbox_inches="tight")
plt.show(); plt.close()


# ══════════════════════════════════════════════════════════════════════════════
# Graf 2 — Fobier: Heatmap
# ══════════════════════════════════════════════════════════════════════════════

print("Genererar graf 2...")
heat_data = pd.DataFrame({
    f"Women\n(n={len(women)})": [avg(women[c]) for c in PHOBIA_COLS],
    f"Men\n(n={len(men)})":       [avg(men[c])   for c in PHOBIA_COLS],
}, index=PHOBIA_COLS)

fig, ax = plt.subplots(figsize=(5, 8))
sns.heatmap(heat_data, annot=True, fmt=".2f", cmap="RdYlBu_r",
            vmin=1, vmax=5, linewidths=0.5, ax=ax)
ax.set_title(f"Phobias — Heatmap mean (Σ/n)\n Women n={len(women)}, Men n={len(men)}", fontsize=12)
plt.tight_layout()
plt.savefig("plots/simple_average/02_phobias_heatmap.png", dpi=150, bbox_inches="tight")
plt.show(); plt.close()


# ══════════════════════════════════════════════════════════════════════════════
# Graf 3 — Fobier: Violin plots
# ══════════════════════════════════════════════════════════════════════════════

print("Genererar graf 3...")
melted = gender_df[PHOBIA_COLS + ["Gender"]].melt(
    id_vars="Gender", var_name="Fobi", value_name="Score")
melted["Score"] = pd.to_numeric(melted["Score"], errors="coerce")

fig, axes = plt.subplots(2, 5, figsize=(18, 8), sharey=True)
axes = axes.flatten()

for i, col in enumerate(PHOBIA_COLS):
    data = melted[melted["Fobi"] == col]
    sns.violinplot(data=data, x="Gender", y="Score",
                   palette={"female": COLORS["female"], "male": COLORS["male"]},
                   order=["female", "male"], inner="box", ax=axes[i])
    wm, mm, p = mann_whitney(col, alternative="greater")
    axes[i].set_title(f"{col}\nK={wm:.2f}  M={mm:.2f}\np={p:.3f} {sig_label(p)}", fontsize=9)
    axes[i].set_xlabel("")
    axes[i].set_xticklabels(["K", "M"])
    axes[i].set_ylim(0.5, 5.5)

fig.suptitle(f"Fobier — Fördelning per kön  (Kvinnor n={len(women)}, Män n={len(men)})", fontsize=14)
plt.tight_layout()
plt.savefig("plots/simple_average/03_fobier_violin.png", dpi=150, bbox_inches="tight")
plt.show(); plt.close()


# ══════════════════════════════════════════════════════════════════════════════
# Graf 4 — Alla grupper: Differens kvinnor−män
# ══════════════════════════════════════════════════════════════════════════════

print("Genererar graf 4...")
all_cols = [c for group in COLUMN_GROUPS.values()
            for c in group if c in gender_df.columns and c not in skip]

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
ax.set_xlabel("Differens i medelvärde (Σ/n): Kvinnor − Män")
ax.set_title(f"Alla signifikanta könsskillnader\n"
             f"Kvinnor n={len(women)}, Män n={len(men)}\n"
             f"(rosa = kvinnor högre, blå = män högre)", fontsize=13)

for bar, (_, row) in zip(bars, sig_diff.iterrows()):
    x = bar.get_width()
    ax.text(x + (0.02 if x >= 0 else -0.02),
            bar.get_y() + bar.get_height() / 2,
            sig_label(row["p"]), va="center",
            ha="left" if x >= 0 else "right", fontsize=8)

plt.tight_layout()
plt.savefig("plots/simple_average/04_alla_diff.png", dpi=150, bbox_inches="tight")
plt.show(); plt.close()


# ══════════════════════════════════════════════════════════════════════════════
# Graf 5 — Radarplot
# ══════════════════════════════════════════════════════════════════════════════

print("Genererar graf 5...")
N      = len(PHOBIA_COLS)
angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
angles += angles[:1]

w_vals = [avg(women[c]) for c in PHOBIA_COLS] + [avg(women[PHOBIA_COLS[0]])]
m_vals = [avg(men[c])   for c in PHOBIA_COLS] + [avg(men[PHOBIA_COLS[0]])]

fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
ax.plot(angles, w_vals, color=COLORS["female"], linewidth=2, label=f"Women (n={len(women)})")
ax.fill(angles, w_vals, color=COLORS["female"], alpha=0.2)
ax.plot(angles, m_vals, color=COLORS["male"],   linewidth=2, label=f"Men (n={len(men)})")
ax.fill(angles, m_vals, color=COLORS["male"],   alpha=0.2)
ax.set_xticks(angles[:-1])
ax.set_xticklabels(PHOBIA_COLS, size=9)
ax.set_ylim(0, 5)
ax.set_title("Phobias — Radarplot (Σ/n for each gender)", fontsize=14, pad=20)
ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1))
plt.tight_layout()
plt.savefig("plots/simple_average/05_phobias_radar.png", dpi=150, bbox_inches="tight")
plt.show(); plt.close()


# ══════════════════════════════════════════════════════════════════════════════
# Graf 6 — KDE: Topp 5 fobias
# ══════════════════════════════════════════════════════════════════════════════

print("Genererar graf 6...")
top_phobias = ["Spiders", "Snakes", "Darkness", "Rats", "Storm"]
x_grid = np.linspace(0.5, 5.5, 200)

fig, axes = plt.subplots(1, 5, figsize=(16, 4))
for ax, col in zip(axes, top_phobias):
    for gender_grp, label, color in [
        (women, f"Kvinnor (n={len(women)})", COLORS["female"]),
        (men,   f"Män (n={len(men)})",       COLORS["male"]),
    ]:
        data = gender_grp[col].dropna().astype(float)
        kde  = stats.gaussian_kde(data)
        ax.plot(x_grid, kde(x_grid), color=color, label=label, linewidth=2)
        ax.fill_between(x_grid, kde(x_grid), alpha=0.3, color=color)

    wm, mm, p = mann_whitney(col, alternative="greater")
    ax.set_title(f"{col}\nK={wm:.2f}  M={mm:.2f}\np={p:.4f} {sig_label(p)}", fontsize=10)
    ax.set_xlabel("Score (1–5)")
    ax.set_xlim(0.5, 5.5)
    if ax == axes[0]:
        ax.legend(fontsize=7)

fig.suptitle("KDE — Topp 5 fobier (ej viktade)", fontsize=14)
plt.tight_layout()
plt.savefig("plots/simple_average/06_kde_topfobier.png", dpi=150, bbox_inches="tight")
plt.show(); plt.close()


# ══════════════════════════════════════════════════════════════════════════════
# Graf 7 — Diff heatmap per kategori
# ══════════════════════════════════════════════════════════════════════════════

print("Genererar graf 7...")
group_names = ["Music", "Movies", "Hobbies & Interests", "Phobias", "Personality & Values"]

fig, axes = plt.subplots(1, len(group_names), figsize=(20, 10))
for ax, grp in zip(axes, group_names):
    cols = [c for c in COLUMN_GROUPS[grp]
            if c in gender_df.columns and c not in skip]
    diff_vals = {col: round(avg(women[col]) - avg(men[col]), 2) for col in cols}
    diff_series = pd.DataFrame.from_dict(diff_vals, orient="index", columns=["Diff"])
    sns.heatmap(diff_series, annot=True, fmt=".2f", cmap="RdBu_r",
                center=0, linewidths=0.5, ax=ax, vmin=-1.5, vmax=1.5,
                cbar=grp == group_names[-1])
    ax.set_title(grp, fontsize=11)
    ax.set_xlabel("")

fig.suptitle(f"Diff (Σ/n): Kvinnor − Män per kategori\n"
             f"Kvinnor n={len(women)}, Män n={len(men)}\n"
             f"(röd = kvinnor högre, blå = män högre)", fontsize=13)
plt.tight_layout()
plt.savefig("plots/simple_average/07_diff_heatmap_grupper.png", dpi=150, bbox_inches="tight")
plt.show(); plt.close()


# ══════════════════════════════════════════════════════════════════════════════
# Graf 8 — Scatter: Mäns vs Kvinnors medelvärde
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
ax.set_xlabel(f"Mäns medelvärde (Σ/n,  n={len(men)})")
ax.set_ylabel(f"Kvinnors medelvärde (Σ/n,  n={len(women)})")
ax.set_title("Fobier — Mäns vs Kvinnors medelvärde (Σ/n)\n(ovanför linjen = kvinnor räddare)", fontsize=13)
ax.legend()
plt.tight_layout()
plt.savefig("plots/simple_average/08_scatter_fobier.png", dpi=150, bbox_inches="tight")
plt.show(); plt.close()

print(f"\nKlart! 8 grafer sparade i plots/simple_average/")
print(f"Beräkning: medelvärde = Σsvar / antal svarande per kön")
print(f"Kvinnor n={len(women)},  Män n={len(men)}")