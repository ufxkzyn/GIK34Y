"""
finance_hobbies.py
------------------
Analyserar samband mellan "Finances" och alla hobbies/intressen.
Inkluderar korrelationsheatmap.

    python finance_hobbies.py
"""

import os
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from scipy import stats
from Data import df, COLUMN_GROUPS

sns.set_theme(style="whitegrid", palette="muted")
os.makedirs("plots/finance", exist_ok=True)

COLORS = {"female": "#E07B8A", "male": "#6A8EBF"}

HOBBY_COLS = [c for c in COLUMN_GROUPS["Hobbies & Interests"]
              if c in df.columns]

gender_df = df[df["Gender"].isin(["female", "male"])].copy()

def sig_label(p):
    if p < 0.001: return "***"
    if p < 0.01:  return "**"
    if p < 0.05:  return "*"
    return "ns"

# ── Korrelationer: Finances vs varje hobby ────────────────────────────────────

print("=" * 60)
print("PEARSON-KORRELATION: Finances vs Hobbies")
print("=" * 60)

corr_data = []
for col in HOBBY_COLS:
    tmp = df[["Finances", col]].dropna().astype(float)
    if len(tmp) > 10:
        r, p = stats.pearsonr(tmp["Finances"], tmp[col])
        corr_data.append({"Hobby": col, "r": round(r, 3), "p": round(p, 4),
                          "Signifikant": p < 0.05})

corr_df = pd.DataFrame(corr_data).sort_values("r", ascending=False)
print(corr_df.to_string(index=False))


# ══════════════════════════════════════════════════════════════════════════════
# Graf 1 — Korrelationsheatmap: Finances + alla hobbies
# ══════════════════════════════════════════════════════════════════════════════

print("\nGenererar graf 1...")
heat_cols = ["Finances"] + HOBBY_COLS
heat_data = df[heat_cols].dropna().astype(float)
corr_matrix = heat_data.corr()

size = max(12, len(heat_cols) * 0.6)
fig, ax = plt.subplots(figsize=(size, size * 0.85))
mask = np.zeros_like(corr_matrix, dtype=bool)
mask[np.triu_indices_from(mask)] = True  # visa bara nedre triangeln

sns.heatmap(corr_matrix, mask=mask, annot=True, fmt=".2f",
            cmap="coolwarm", center=0, linewidths=0.4,
            annot_kws={"size": 7}, square=True, ax=ax,
            vmin=-0.5, vmax=0.5)
ax.set_title("Korrelationsheatmap — Finances & Hobbies\n(Pearson r, nedre triangeln)", fontsize=14)
plt.xticks(rotation=45, ha="right", fontsize=8)
plt.yticks(fontsize=8)
plt.tight_layout()
plt.savefig("plots/finance/hobbies_correlation_heatmap.png", dpi=150, bbox_inches="tight")
plt.show(); plt.close()


# ══════════════════════════════════════════════════════════════════════════════
# Graf 2 — Finances vs hobbies: horisontell barplot (r-värden)
# ══════════════════════════════════════════════════════════════════════════════

print("Genererar graf 2...")
sorted_corr = corr_df.sort_values("r", ascending=True)
colors = ["#c0392b" if r > 0 else "#2980b9" for r in sorted_corr["r"]]
# Gör signifikanta mörkare
colors = ["#922b21" if (r > 0 and sig) else "#5dade2" if (r <= 0 and sig)
          else "#f1948a" if r > 0 else "#aed6f1"
          for r, sig in zip(sorted_corr["r"], sorted_corr["Signifikant"])]

fig, ax = plt.subplots(figsize=(9, len(sorted_corr) * 0.38 + 1))
bars = ax.barh(sorted_corr["Hobby"], sorted_corr["r"], color=colors)
ax.axvline(0, color="black", linewidth=0.8)
ax.set_xlabel("Pearson r")
ax.set_title("Korrelation: Finances vs varje hobby\n(mörk = signifikant p<0.05)", fontsize=13)

for bar, (_, row) in zip(bars, sorted_corr.iterrows()):
    x = bar.get_width()
    ax.text(x + (0.005 if x >= 0 else -0.005), bar.get_y() + bar.get_height() / 2,
            sig_label(row["p"]) if row["Signifikant"] else "",
            va="center", ha="left" if x >= 0 else "right", fontsize=9)

plt.tight_layout()
plt.savefig("plots/finance/hobbies_finance_correlations.png", dpi=150, bbox_inches="tight")
plt.show(); plt.close()


# ══════════════════════════════════════════════════════════════════════════════
# Graf 3 — Scatter: Top 4 starkaste korrelationer med Finances
# ══════════════════════════════════════════════════════════════════════════════

print("Genererar graf 3...")
top4 = corr_df.reindex(corr_df["r"].abs().sort_values(ascending=False).index).head(4)["Hobby"].tolist()

fig, axes = plt.subplots(1, 4, figsize=(16, 5))
for ax, col in zip(axes, top4):
    tmp = gender_df[["Finances", col, "Gender"]].dropna()
    tmp["Finances"] = pd.to_numeric(tmp["Finances"], errors="coerce")
    tmp[col]        = pd.to_numeric(tmp[col],        errors="coerce")
    tmp = tmp.dropna()

    for gender, label, color in [("female","Kvinnor",COLORS["female"]),
                                   ("male",  "Män",   COLORS["male"])]:
        sub = tmp[tmp["Gender"] == gender]
        ax.scatter(sub["Finances"], sub[col], color=color, alpha=0.25, s=15, label=label)

    # Regressionslinje (alla)
    m_reg, b, r, p, _ = stats.linregress(tmp["Finances"].astype(float),
                                          tmp[col].astype(float))
    x_line = np.array([1, 5])
    ax.plot(x_line, m_reg * x_line + b, color="black", linewidth=1.5)

    ax.set_title(f"{col}\nr={r:.3f}  p={p:.4f} {sig_label(p)}", fontsize=10)
    ax.set_xlabel("Finances (1–5)")
    ax.set_ylabel(col + " (1–5)" if ax == axes[0] else "")
    ax.set_xlim(0.5, 5.5); ax.set_ylim(0.5, 5.5)
    if ax == axes[0]:
        ax.legend(fontsize=8)

fig.suptitle("Top 4 starkaste korrelationer med Finances\n(regressionslinje = alla respondenter)", fontsize=13)
plt.tight_layout()
plt.savefig("plots/finance/hobbies_top4_scatter.png", dpi=150, bbox_inches="tight")
plt.show(); plt.close()


# ══════════════════════════════════════════════════════════════════════════════
# Graf 4 — Finances per kön + hobby-medelvärde per finansgrupp
# ══════════════════════════════════════════════════════════════════════════════

print("Genererar graf 4...")
tmp = df[["Finances"] + HOBBY_COLS].dropna().copy()
tmp["Finances"] = pd.to_numeric(tmp["Finances"], errors="coerce")
for c in HOBBY_COLS:
    tmp[c] = pd.to_numeric(tmp[c], errors="coerce")
tmp = tmp.dropna()

# Medelpoäng per hobbygrupp för varje finansscore
means = tmp.groupby("Finances")[HOBBY_COLS].mean()

fig, ax = plt.subplots(figsize=(11, 5))
for col in HOBBY_COLS:
    ax.plot(means.index, means[col], alpha=0.3, linewidth=1, color="steelblue")

# Markera de signifikanta med färg
sig_hobbies = corr_df[corr_df["Signifikant"]]["Hobby"].tolist()
palette     = sns.color_palette("tab10", len(sig_hobbies))
for col, color in zip(sig_hobbies, palette):
    if col in means.columns:
        ax.plot(means.index, means[col], linewidth=2.5, label=col, color=color)

ax.set_xlabel("Finances score (1–5)")
ax.set_ylabel("Medelvärde hobby (1–5)")
ax.set_title("Hobbyintressen per finansscore\n(färgade linjer = signifikanta korrelationer med Finances)", fontsize=13)
ax.legend(fontsize=8, bbox_to_anchor=(1.01, 1), loc="upper left")
plt.tight_layout()
plt.savefig("plots/finance/hobbies_per_finance_score.png", dpi=150, bbox_inches="tight")
plt.show(); plt.close()

print("\nKlart! 4 grafer sparade i plots/finance/")
print("  hobbies_correlation_heatmap.png")
print("  hobbies_finance_correlations.png")
print("  hobbies_top4_scatter.png")
print("  hobbies_per_finance_score.png")