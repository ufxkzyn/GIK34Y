"""
strongest_correlations.py
--------------------------
Finds the strongest Pearson r correlations between ALL numeric columns
in the dataset. Shows top and bottom N pairs.

    python strongest_correlations.py
"""

import os
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from scipy import stats
from Data import df

os.makedirs("plots", exist_ok=True)

# ── Get all numeric columns ───────────────────────────────────────────────────

numeric_df = df.select_dtypes(include="number")

# ── Compute all pairwise Pearson r ────────────────────────────────────────────

print("Computing correlations — this may take a moment...")

results = []
cols = numeric_df.columns.tolist()

for i, col_a in enumerate(cols):
    for col_b in cols[i + 1:]:   # upper triangle only — avoids duplicates
        tmp = numeric_df[[col_a, col_b]].dropna().astype(float)
        if len(tmp) < 30:        # skip pairs with too few data points
            continue
        r, p = stats.pearsonr(tmp[col_a], tmp[col_b])
        results.append({
            "Column A": col_a,
            "Column B": col_b,
            "r":        round(r, 4),
            "p":        round(p, 4),
            "abs_r":    abs(round(r, 4)),
        })

corr_df = pd.DataFrame(results).sort_values("abs_r", ascending=False)

TOP_N = 20
top    = corr_df.head(TOP_N)
bottom = corr_df.sort_values("r", ascending=True).head(TOP_N)

print("\n" + "=" * 65)
print(f"TOP {TOP_N} STRONGEST POSITIVE CORRELATIONS")
print("=" * 65)
print(top[["Column A", "Column B", "r", "p"]].to_string(index=False))

print("\n" + "=" * 65)
print(f"TOP {TOP_N} STRONGEST NEGATIVE CORRELATIONS")
print("=" * 65)
print(bottom[["Column A", "Column B", "r", "p"]].to_string(index=False))


# ══════════════════════════════════════════════════════════════════════════════
# Graf 1 — Top 20 strongest (positive + negative) as bar chart
# ══════════════════════════════════════════════════════════════════════════════

# Combine top positive and top negative, sort by r
plot_df = pd.concat([
    corr_df.head(TOP_N),
    corr_df.sort_values("r", ascending=True).head(TOP_N)
]).drop_duplicates().sort_values("r", ascending=True)

plot_df["Pair"] = plot_df["Column A"] + "  ↔  " + plot_df["Column B"]

norm       = plt.Normalize(vmin=-1, vmax=1)
bar_colors = [plt.cm.coolwarm(norm(r)) for r in plot_df["r"]]

fig, ax = plt.subplots(figsize=(12, len(plot_df) * 0.45 + 2))
ax.barh(plot_df["Pair"], plot_df["r"], color=bar_colors)
ax.axvline(0,    color="black",   linewidth=0.8)
ax.axvline( 0.3, color="gray",    linewidth=0.6, linestyle="--", alpha=0.6, label="±0.30")
ax.axvline(-0.3, color="gray",    linewidth=0.6, linestyle="--", alpha=0.6)

for i, (_, row) in enumerate(plot_df.iterrows()):
    x = row["r"]
    ax.text(x + (0.01 if x >= 0 else -0.01), i,
            f"r={x:+.3f}  p={row['p']:.4f}",
            va="center", ha="left" if x >= 0 else "right", fontsize=8)

import matplotlib.cm as cm
sm = cm.ScalarMappable(cmap="coolwarm", norm=norm)
sm.set_array([])
plt.colorbar(sm, ax=ax, label="Pearson r", shrink=0.5)

ax.set_xlabel("Pearson r")
ax.set_title(f"Strongest correlations across all columns\nTop & bottom {TOP_N} pairs", fontsize=13)
ax.set_xlim(-1.1, 1.1)
plt.tight_layout()
plt.savefig("plots/strongest_correlations.png", dpi=150, bbox_inches="tight")
plt.show(); plt.close()


# ══════════════════════════════════════════════════════════════════════════════
# Graf 2 — Full correlation heatmap (all numeric columns)
# ══════════════════════════════════════════════════════════════════════════════

corr_matrix = numeric_df.corr()
size        = max(16, len(corr_matrix) * 0.4)

fig, ax = plt.subplots(figsize=(size, size * 0.85))
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))  # hide upper triangle

sns_imported = False
try:
    import seaborn as sns
    sns_imported = True
except ImportError:
    pass

if sns_imported:
    import seaborn as sns
    sns.heatmap(corr_matrix, mask=mask, cmap="coolwarm", center=0,
                vmin=-0.5, vmax=0.5, linewidths=0.2,
                xticklabels=True, yticklabels=True,
                annot=False, ax=ax)
else:
    im = ax.imshow(corr_matrix, cmap="coolwarm", vmin=-0.5, vmax=0.5)
    plt.colorbar(im, ax=ax)

ax.set_title("Full correlation heatmap — all numeric columns\n(lower triangle, blue=negative, red=positive)", fontsize=14)
plt.xticks(rotation=45, ha="right", fontsize=7)
plt.yticks(fontsize=7)
plt.tight_layout()
plt.savefig("plots/full_correlation_heatmap.png", dpi=150, bbox_inches="tight")
plt.show(); plt.close()

print(f"\nTotal pairs computed: {len(corr_df):,}")
print("Saved →  plots/strongest_correlations.png")
print("         plots/full_correlation_heatmap.png")