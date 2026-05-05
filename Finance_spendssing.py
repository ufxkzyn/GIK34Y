"""
finance_spending_graphs.py
---------------------------
Three clean separate graphs:
  1. Bubble scatter — Finances vs each spending column
  2. Pearson r bar chart
  3. Chi-square bar chart

    python finance_spending_graphs.py
"""

import os
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import pandas as pd
import numpy as np
from scipy import stats
from matplotlib.patches import Patch
from Data import df, COLUMN_GROUPS

os.makedirs("plots/finance", exist_ok=True)

SPENDING_COLS = [
    "Entertainment spending", "Spending on looks", "Spending on gadgets",
    "Spending on healthy eating", "Shopping", "Shopping centres", "Branded clothing",
]
SPENDING_COLS = [c for c in SPENDING_COLS if c in df.columns]

# ── Compute stats ─────────────────────────────────────────────────────────────

results = []
for col in SPENDING_COLS:
    tmp = df[["Finances", col]].dropna().astype(float)
    if len(tmp) < 10:
        continue
    r, p_r              = stats.pearsonr(tmp["Finances"], tmp[col])
    ct                  = pd.crosstab(tmp["Finances"].astype(int), tmp[col].astype(int))
    chi2, p_chi, dof, _ = stats.chi2_contingency(ct)
    results.append({
        "Column": col, "r": round(r, 4), "p_r": round(p_r, 4),
        "chi2": round(chi2, 3), "p_chi": round(p_chi, 4), "dof": dof,
    })

results_df = pd.DataFrame(results).sort_values("r", ascending=True)


# ══════════════════════════════════════════════════════════════════════════════
# Graph 1 — Bubble scatter grid (one subplot per spending column)
# ══════════════════════════════════════════════════════════════════════════════

print("Generating graph 1 — bubble scatter...")
n_cols  = 4
n_rows  = int(np.ceil(len(SPENDING_COLS) / n_cols))
fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, n_rows * 4))
axes = axes.flatten()

for i, col in enumerate(SPENDING_COLS):
    ax  = axes[i]
    tmp = df[["Finances", col]].dropna().astype(float)

    # Count how many people gave each (x, y) combination
    counts = tmp.groupby(["Finances", col]).size().reset_index(name="n")

    scatter = ax.scatter(
        counts["Finances"], counts[col],
        s=counts["n"] * 12,          # bubble size = count
        c=counts["n"],                # bubble color = count
        cmap="Blues", alpha=0.85,
        edgecolors="steelblue", linewidths=0.5,
    )
    plt.colorbar(scatter, ax=ax, label="Count", shrink=0.7)

    # Regression line
    slope, intercept, r, _, _ = stats.linregress(tmp["Finances"], tmp[col])
    x_line = np.array([1, 5])
    ax.plot(x_line, slope * x_line + intercept,
            color="#c0392b", linewidth=2, linestyle="--")

    row = results_df[results_df["Column"] == col].iloc[0]
    ax.set_title(f"{col}\nr={row['r']:+.3f}  p={row['p_r']:.4f}", fontsize=10)
    ax.set_xlabel("Finances (1–5)")
    ax.set_ylabel("Score (1–5)")
    ax.set_xlim(0.5, 5.5)
    ax.set_ylim(0.5, 5.5)
    ax.set_xticks([1, 2, 3, 4, 5])
    ax.set_yticks([1, 2, 3, 4, 5])

# Hide unused subplots
for j in range(len(SPENDING_COLS), len(axes)):
    axes[j].set_visible(False)

fig.suptitle("Finances vs Spending — Bubble chart",
             fontsize=13)
plt.tight_layout()
plt.savefig("plots/finance/spending_bubble_scatter.png", dpi=150, bbox_inches="tight")
plt.show(); plt.close()


# ══════════════════════════════════════════════════════════════════════════════
# Graph 2 — Pearson r bar chart
# ══════════════════════════════════════════════════════════════════════════════

print("Generating graph 2 — Pearson r...")
norm       = plt.Normalize(vmin=-0.4, vmax=0.4)
bar_colors = [plt.cm.coolwarm(norm(r)) for r in results_df["r"]]

fig, ax = plt.subplots(figsize=(10, 5))
ax.barh(results_df["Column"], results_df["r"], color=bar_colors)
ax.axvline(0,    color="black", linewidth=0.8)
ax.axvline( 0.3, color="gray",  linewidth=0.6, linestyle="--", alpha=0.6, label="±0.30")
ax.axvline(-0.3, color="gray",  linewidth=0.6, linestyle="--", alpha=0.6)

for i, (_, row) in enumerate(results_df.iterrows()):
    x = row["r"]
    ax.text(x + (0.01 if x >= 0 else -0.01), i,
            f"r={x:+.3f}  p={row['p_r']:.4f}",
            va="center", ha="left" if x >= 0 else "right", fontsize=9)

sm = cm.ScalarMappable(cmap="coolwarm", norm=norm)
sm.set_array([])
fig.colorbar(sm, ax=ax, shrink=0.6, label="r")
ax.set_title("Pearson r — Finances vs Spending", fontsize=13)
ax.set_xlabel("r value")
ax.set_xlim(-0.5, 0.1)
plt.tight_layout()
plt.savefig("plots/finance/spending_pearson_r.png", dpi=150, bbox_inches="tight")
plt.show(); plt.close()


# ══════════════════════════════════════════════════════════════════════════════
# Graph 3 — Chi-square bar chart
# ══════════════════════════════════════════════════════════════════════════════

print("Generating graph 3 — Chi-square...")
chi_df     = results_df.sort_values("chi2", ascending=True)
chi_colors = ["#c0392b" if p < 0.001 else "#e67e22" if p < 0.01
              else "#f1c40f" if p < 0.05 else "#95a5a6"
              for p in chi_df["p_chi"]]

fig, ax = plt.subplots(figsize=(10, 5))
ax.barh(chi_df["Column"], chi_df["chi2"], color=chi_colors)

for i, (_, row) in enumerate(chi_df.iterrows()):
    sig = "***" if row["p_chi"] < 0.001 else "**" if row["p_chi"] < 0.01 \
          else "*" if row["p_chi"] < 0.05 else "ns"
    ax.text(row["chi2"] + 0.5, i,
            f"χ²={row['chi2']:.1f}  p={row['p_chi']:.4f}  {sig}",
            va="center", fontsize=9)

legend_items = [
    Patch(color="#c0392b", label="p < 0.001  (***)"),
    Patch(color="#e67e22", label="p < 0.01   (**)"),
    Patch(color="#f1c40f", label="p < 0.05   (*)"),
    Patch(color="#95a5a6", label="p ≥ 0.05   (ns)"),
]
ax.legend(handles=legend_items, fontsize=9)
ax.set_title("Chi-square — Finances vs Spending", fontsize=13)
ax.set_xlabel("χ² value")
ax.set_xlim(0, max(chi_df["chi2"]) * 1.5)
plt.tight_layout()
plt.savefig("plots/finance/spending_chi2.png", dpi=150, bbox_inches="tight")
plt.show(); plt.close()

print("\nDone! Saved:")
print("  plots/finance/spending_bubble_scatter.png")
print("  plots/finance/spending_pearson_r.png")
print("  plots/finance/spending_chi2.png")