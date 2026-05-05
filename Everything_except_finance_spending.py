"""
hobbies_vs_spending.py
-----------------------
Pearson r, chi-square and bubble scatter for all hobbies
(excluding Finances) vs all spending columns.

    python hobbies_vs_spending.py
"""

import os
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import pandas as pd
import numpy as np
from scipy import stats
from matplotlib.patches import Patch
from Data import df, COLUMN_GROUPS

os.makedirs("plots/hobbies_spending", exist_ok=True)

SPENDING_COLS = [
    "Entertainment spending", "Spending on looks", "Spending on gadgets",
    "Spending on healthy eating", "Shopping", "Shopping centres", "Branded clothing",
]
SPENDING_COLS = [c for c in SPENDING_COLS if c in df.columns]

HOBBY_COLS = [c for c in COLUMN_GROUPS["Hobbies & Interests"]
              if c in df.columns and c != "Finances"]

# ── Compute Pearson r and chi-square for every hobby vs every spending col ────

print("Computing correlations...")
results = []
for hobby in HOBBY_COLS:
    for spend in SPENDING_COLS:
        tmp = df[[hobby, spend]].copy().dropna()
        tmp.columns = ["x", "y"]
        tmp = tmp.apply(pd.to_numeric, errors="coerce").dropna()
        if len(tmp) < 10:
            continue
        r, p_r              = stats.pearsonr(tmp["x"], tmp["y"])
        ct                  = pd.crosstab(tmp["x"].astype(int), tmp["y"].astype(int))
        chi2, p_chi, dof, _ = stats.chi2_contingency(ct)
        results.append({
            "Hobby":    hobby,
            "Spending": spend,
            "r":        round(r, 4),
            "p_r":      round(p_r, 4),
            "chi2":     round(chi2, 3),
            "p_chi":    round(p_chi, 4),
        })

results_df = pd.DataFrame(results)

print("=" * 65)
print("Top 15 strongest positive correlations")
print("=" * 65)
print(results_df.sort_values("r", ascending=False).head(15)[
    ["Hobby", "Spending", "r", "p_r"]].to_string(index=False))

print("\nTop 15 strongest negative correlations")
print("=" * 65)
print(results_df.sort_values("r").head(15)[
    ["Hobby", "Spending", "r", "p_r"]].to_string(index=False))


# ══════════════════════════════════════════════════════════════════════════════
# Graph 1 — Heatmap: r values (hobbies vs spending)
# ══════════════════════════════════════════════════════════════════════════════

print("\nGenerating graph 1 — heatmap...")
pivot_r = results_df.pivot(index="Hobby", columns="Spending", values="r")
pivot_p = results_df.pivot(index="Hobby", columns="Spending", values="p_r")

fig, ax = plt.subplots(figsize=(14, max(10, len(HOBBY_COLS) * 0.38)))
im = ax.imshow(pivot_r.values, cmap="coolwarm", vmin=-0.4, vmax=0.4, aspect="auto")
plt.colorbar(im, ax=ax, label="Pearson r", shrink=0.5)

ax.set_xticks(range(len(pivot_r.columns)))
ax.set_xticklabels(pivot_r.columns, rotation=30, ha="right", fontsize=9)
ax.set_yticks(range(len(pivot_r.index)))
ax.set_yticklabels(pivot_r.index, fontsize=8)

# Annotate each cell with r value, mark significant with *
for i in range(len(pivot_r.index)):
    for j in range(len(pivot_r.columns)):
        r_val = pivot_r.values[i, j]
        p_val = pivot_p.values[i, j]
        sig   = "*" if p_val < 0.05 else ""
        ax.text(j, i, f"{r_val:.2f}{sig}", ha="center", va="center",
                fontsize=7, color="black" if abs(r_val) < 0.25 else "white")

ax.set_title("Pearson r — Hobbies vs Spending\n(* = significant p<0.05)", fontsize=13)
plt.tight_layout()
plt.savefig("plots/hobbies_spending/01_heatmap_r.png", dpi=150, bbox_inches="tight")
plt.show(); plt.close()


# ══════════════════════════════════════════════════════════════════════════════
# Graph 2 — Pearson r bar chart per spending column
# ══════════════════════════════════════════════════════════════════════════════

print("Generating graph 2 — Pearson r bars...")
n_spend = len(SPENDING_COLS)
fig, axes = plt.subplots(1, n_spend, figsize=(n_spend * 4, max(8, len(HOBBY_COLS) * 0.35)))

norm = plt.Normalize(vmin=-0.4, vmax=0.4)

for ax, spend_col in zip(axes, SPENDING_COLS):
    sub = results_df[results_df["Spending"] == spend_col].sort_values("r", ascending=True)
    bar_colors = [plt.cm.coolwarm(norm(r)) for r in sub["r"]]

    ax.barh(sub["Hobby"], sub["r"], color=bar_colors)
    ax.axvline(0,     color="black", linewidth=0.8)
    ax.axvline( 0.2,  color="gray",  linewidth=0.5, linestyle="--", alpha=0.5)
    ax.axvline(-0.2,  color="gray",  linewidth=0.5, linestyle="--", alpha=0.5)

    for i, (_, row) in enumerate(sub.iterrows()):
        if abs(row["r"]) >= 0.1:
            sig = "***" if row["p_r"] < 0.001 else "**" if row["p_r"] < 0.01 \
                  else "*" if row["p_r"] < 0.05 else ""
            x = row["r"]
            ax.text(x + (0.005 if x >= 0 else -0.005), i,
                    f"{x:+.2f}{sig}", va="center",
                    ha="left" if x >= 0 else "right", fontsize=7)

    ax.set_title(spend_col, fontsize=9)
    ax.set_xlabel("r")
    ax.set_xlim(-0.45, 0.45)
    if ax != axes[0]:
        ax.set_yticklabels([])

sm = cm.ScalarMappable(cmap="coolwarm", norm=norm)
sm.set_array([])
fig.colorbar(sm, ax=axes[-1], label="r", shrink=0.5)
fig.suptitle("Pearson r — Each hobby vs each spending column", fontsize=13)
plt.tight_layout()
plt.savefig("plots/hobbies_spending/02_pearson_r_bars.png", dpi=150, bbox_inches="tight")
plt.show(); plt.close()


# ══════════════════════════════════════════════════════════════════════════════
# Graph 3 — Chi-square heatmap
# ══════════════════════════════════════════════════════════════════════════════

print("Generating graph 3 — chi-square heatmap...")
pivot_chi = results_df.pivot(index="Hobby", columns="Spending", values="chi2")

fig, ax = plt.subplots(figsize=(14, max(10, len(HOBBY_COLS) * 0.38)))
im = ax.imshow(pivot_chi.values, cmap="Reds", aspect="auto")
plt.colorbar(im, ax=ax, label="χ² value", shrink=0.5)

ax.set_xticks(range(len(pivot_chi.columns)))
ax.set_xticklabels(pivot_chi.columns, rotation=30, ha="right", fontsize=9)
ax.set_yticks(range(len(pivot_chi.index)))
ax.set_yticklabels(pivot_chi.index, fontsize=8)

for i in range(len(pivot_chi.index)):
    for j in range(len(pivot_chi.columns)):
        chi_val = pivot_chi.values[i, j]
        p_val   = pivot_p.values[i, j]
        sig     = "***" if p_val < 0.001 else "**" if p_val < 0.01 \
                  else "*" if p_val < 0.05 else ""
        ax.text(j, i, f"{chi_val:.0f}{sig}", ha="center", va="center",
                fontsize=7, color="white" if chi_val > pivot_chi.values.max() * 0.6 else "black")

ax.set_title("Chi-square — Hobbies vs Spending\n(bigger = stronger relationship, * p<0.05)", fontsize=13)
plt.tight_layout()
plt.savefig("plots/hobbies_spending/03_chi2_heatmap.png", dpi=150, bbox_inches="tight")
plt.show(); plt.close()


# ══════════════════════════════════════════════════════════════════════════════
# Graph 4 — Bubble scatter for top 6 strongest correlations
# ══════════════════════════════════════════════════════════════════════════════

print("Generating graph 4 — bubble scatter top 6...")
top6 = results_df.reindex(
    results_df["r"].abs().sort_values(ascending=False).index
).head(6)

fig, axes = plt.subplots(2, 3, figsize=(14, 9))
axes = axes.flatten()

for ax, (_, row) in zip(axes, top6.iterrows()):
    hobby = row["Hobby"]
    spend = row["Spending"]
    tmp = df[[hobby, spend]].copy().dropna()
    tmp.columns = ["x", "y"]
    tmp = tmp.apply(pd.to_numeric, errors="coerce").dropna()

    counts  = tmp.groupby(["x", "y"]).size().reset_index(name="n")
    scatter = ax.scatter(
        counts["x"], counts["y"],
        s=counts["n"] * 15,
        c=counts["n"], cmap="Blues",
        alpha=0.85, edgecolors="steelblue", linewidths=0.5,
    )
    plt.colorbar(scatter, ax=ax, label="Count", shrink=0.7)

    slope, intercept, r, _, _ = stats.linregress(tmp["x"], tmp["y"])
    x_line = np.array([1, 5])
    ax.plot(x_line, slope * x_line + intercept,
            color="#c0392b", linewidth=2, linestyle="--")

    ax.set_title(f"{hobby}\nvs {spend}\nr={row['r']:+.3f}  p={row['p_r']:.4f}", fontsize=9)
    ax.set_xlabel(hobby + " (1–5)")
    ax.set_ylabel(spend + " (1–5)")
    ax.set_xlim(0.5, 5.5); ax.set_ylim(0.5, 5.5)
    ax.set_xticks([1,2,3,4,5]); ax.set_yticks([1,2,3,4,5])

fig.suptitle("Top 6 strongest correlations — Hobbies vs Spending\n(bubble size = respondent count)", fontsize=13)
plt.tight_layout()
plt.savefig("plots/hobbies_spending/04_bubble_top6.png", dpi=150, bbox_inches="tight")
plt.show(); plt.close()

print("\nDone! Saved to plots/hobbies_spending/")
print("  01_heatmap_r.png      — full r heatmap")
print("  02_pearson_r_bars.png — r bars per spending column")
print("  03_chi2_heatmap.png   — chi-square heatmap")
print("  04_bubble_top6.png    — bubble scatter top 6 pairs")