"""
economy_vs_hobbies_spending.py
-------------------------------
5 different ways to visualize Economy Management vs hobbies and spending.

    python economy_vs_hobbies_spending.py
"""

import os
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import seaborn as sns
import pandas as pd
import numpy as np
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from Data import df, COLUMN_GROUPS

sns.set_theme(style="whitegrid", palette="muted")
os.makedirs("plots/economy", exist_ok=True)

SPENDING_COLS = [c for c in [
    "Entertainment spending", "Spending on looks", "Spending on gadgets",
    "Spending on healthy eating", "Shopping", "Shopping centres", "Branded clothing",
] if c in df.columns]

HOBBY_COLS = [c for c in COLUMN_GROUPS["Hobbies & Interests"]
              if c in df.columns and c != "Finances"]

FOCUS_COL  = "Economy Management"
ALL_COLS   = [FOCUS_COL] + HOBBY_COLS

# ── Compute r for every hobby+economy vs every spending col ───────────────────

print("Computing correlations...")
records = []
for col in ALL_COLS:
    for spend in SPENDING_COLS:
        tmp = df[[col, spend]].copy().dropna()
        tmp.columns = ["x", "y"]
        tmp = tmp.apply(pd.to_numeric, errors="coerce").dropna()
        if len(tmp) < 10:
            continue
        r, p = stats.pearsonr(tmp["x"], tmp["y"])
        records.append({
            "Hobby":    col,
            "Spending": spend,
            "r":        round(r, 4),
            "p":        round(p, 4),
            "is_focus": col == FOCUS_COL,
        })

corr_df = pd.DataFrame(records)
pivot_r = corr_df.pivot_table(index="Hobby", columns="Spending", values="r", aggfunc="mean")
pivot_p = corr_df.pivot_table(index="Hobby", columns="Spending", values="p", aggfunc="mean")


# ══════════════════════════════════════════════════════════════════════════════
# Graph 1 — Side by side heatmaps: Hobbies vs Economy Management
# ══════════════════════════════════════════════════════════════════════════════

print("Generating graph 1 — grouped heatmap...")
hobby_r = pivot_r.drop(index=FOCUS_COL)
econ_r  = pivot_r.loc[[FOCUS_COL]]

fig, axes = plt.subplots(1, 2, figsize=(18, max(10, len(HOBBY_COLS) * 0.35)),
                          gridspec_kw={"width_ratios": [len(HOBBY_COLS), 1]})

# Hobbies heatmap
im1 = axes[0].imshow(hobby_r.T.values, cmap="coolwarm",
                      vmin=-0.4, vmax=0.4, aspect="auto")
axes[0].set_yticks(range(len(SPENDING_COLS)))
axes[0].set_yticklabels(SPENDING_COLS, fontsize=9)
axes[0].set_xticks(range(len(hobby_r.index)))
axes[0].set_xticklabels(hobby_r.index, rotation=45, ha="right", fontsize=8)
axes[0].set_title("All Hobbies vs Spending", fontsize=12)
for i in range(len(SPENDING_COLS)):
    for j in range(len(hobby_r.index)):
        val = hobby_r.T.values[i, j]
        p   = pivot_p.drop(index=FOCUS_COL).T.values[i, j]
        sig = "*" if p < 0.05 else ""
        axes[0].text(j, i, f"{val:.2f}{sig}", ha="center", va="center",
                     fontsize=6.5, color="white" if abs(val) > 0.25 else "black")

# Economy Management heatmap
im2 = axes[1].imshow(econ_r.T.values, cmap="coolwarm",
                      vmin=-0.4, vmax=0.4, aspect="auto")
axes[1].set_yticks(range(len(SPENDING_COLS)))
axes[1].set_yticklabels([])
axes[1].set_xticks([0])
axes[1].set_xticklabels([FOCUS_COL], rotation=45, ha="right", fontsize=9)
axes[1].set_title("Economy Mgmt", fontsize=12)
for i in range(len(SPENDING_COLS)):
    val = econ_r.T.values[i, 0]
    p   = pivot_p.loc[[FOCUS_COL]].T.values[i, 0]
    sig = "*" if p < 0.05 else ""
    axes[1].text(0, i, f"{val:.2f}{sig}", ha="center", va="center",
                 fontsize=9, color="white" if abs(val) > 0.25 else "black")

fig.colorbar(im1, ax=axes, label="Pearson r", shrink=0.4)
fig.suptitle("Pearson r — Hobbies & Economy Management vs Spending\n(* = p<0.05, same color scale)", fontsize=13)
plt.tight_layout()
plt.savefig("plots/economy/01_heatmap_comparison.png", dpi=150, bbox_inches="tight")
plt.show(); plt.close()


# ══════════════════════════════════════════════════════════════════════════════
# Graph 2 — Diverging bar: Economy Management r minus hobby r
# ══════════════════════════════════════════════════════════════════════════════

print("Generating graph 2 — diverging bar chart...")
econ_vals  = corr_df[corr_df["Hobby"] == FOCUS_COL].set_index("Spending")["r"]
hobby_vals = corr_df[corr_df["Hobby"] != FOCUS_COL].groupby("Spending")["r"].mean()
diff_vals  = (econ_vals - hobby_vals).dropna().sort_values()

fig, ax = plt.subplots(figsize=(10, 5))
colors = ["#c0392b" if d > 0 else "#2980b9" for d in diff_vals]
bars   = ax.barh(diff_vals.index, diff_vals.values, color=colors)
ax.axvline(0, color="black", linewidth=0.8)

for bar, (spend, val) in zip(bars, diff_vals.items()):
    x = bar.get_width()
    ax.text(x + (0.002 if x >= 0 else -0.002), bar.get_y() + bar.get_height() / 2,
            f"{val:+.3f}", va="center", ha="left" if x >= 0 else "right", fontsize=9)

ax.set_xlabel("r(Economy Management) − mean r(other hobbies)")
ax.set_title("Where does Economy Management differ from other hobbies?\n"
             "(red = Economy Mgmt has stronger positive r, blue = weaker/more negative)", fontsize=12)
plt.tight_layout()
plt.savefig("plots/economy/02_diverging_diff.png", dpi=150, bbox_inches="tight")
plt.show(); plt.close()


# ══════════════════════════════════════════════════════════════════════════════
# Graph 3 — Scatter matrix: Economy Management score colored by hobby
# ══════════════════════════════════════════════════════════════════════════════

print("Generating graph 3 — scatter matrix...")
top4_hobbies = (corr_df[corr_df["Hobby"] != FOCUS_COL]
                .groupby("Hobby")["r"].apply(lambda x: x.abs().mean())
                .sort_values(ascending=False).head(4).index.tolist())

fig, axes = plt.subplots(len(top4_hobbies), len(SPENDING_COLS),
                          figsize=(len(SPENDING_COLS) * 3, len(top4_hobbies) * 3))

for row_i, hobby in enumerate(top4_hobbies):
    for col_i, spend in enumerate(SPENDING_COLS):
        ax  = axes[row_i][col_i]
        tmp = df[[FOCUS_COL, hobby, spend]].copy().dropna()
        tmp.columns = ["focus", "hobby_val", "spend_val"]
        tmp = tmp.apply(pd.to_numeric, errors="coerce").dropna()

        sc = ax.scatter(tmp["focus"], tmp["spend_val"],
                        c=tmp["hobby_val"], cmap="RdYlGn",
                        alpha=0.3, s=12, vmin=1, vmax=5)

        r, _ = stats.pearsonr(tmp["focus"], tmp["spend_val"])
        ax.set_title(f"r={r:+.2f}", fontsize=8)

        if col_i == 0:
            ax.set_ylabel(hobby[:15], fontsize=8)
        if row_i == 0:
            ax.set_xlabel(spend[:15], fontsize=7, labelpad=2)
            ax.xaxis.set_label_position("top")
        ax.set_xticks([]); ax.set_yticks([])

fig.suptitle("Economy Management vs Spending\n(color = top 4 hobby scores, green=high interest)",
             fontsize=12)
fig.colorbar(sc, ax=axes, label="Hobby score", shrink=0.4)
plt.tight_layout()
plt.savefig("plots/economy/03_scatter_matrix.png", dpi=150, bbox_inches="tight")
plt.show(); plt.close()


# ══════════════════════════════════════════════════════════════════════════════
# Graph 4 — Cluster analysis: spending patterns
# ══════════════════════════════════════════════════════════════════════════════

print("Generating graph 4 — cluster analysis...")
cluster_cols = [FOCUS_COL] + SPENDING_COLS
cluster_data = df[cluster_cols].copy()
for c in cluster_cols:
    cluster_data[c] = pd.to_numeric(cluster_data[c], errors="coerce")
cluster_data = cluster_data.dropna()

scaler  = StandardScaler()
scaled  = scaler.fit_transform(cluster_data)
kmeans  = KMeans(n_clusters=3, random_state=42, n_init=10)
labels  = kmeans.fit_predict(scaled)
cluster_data["Cluster"] = labels

means = cluster_data.groupby("Cluster")[cluster_cols].mean()
means.index = [f"Cluster {i+1}" for i in range(len(means))]

fig, ax = plt.subplots(figsize=(12, 5))
x     = np.arange(len(cluster_cols))
width = 0.25
colors_c = ["#c0392b", "#2980b9", "#27ae60"]

for i, (cluster, row) in enumerate(means.iterrows()):
    bars = ax.bar(x + i * width, row.values, width,
                  label=cluster, color=colors_c[i], alpha=0.85)

ax.set_xticks(x + width)
ax.set_xticklabels(cluster_cols, rotation=30, ha="right", fontsize=9)
ax.set_ylabel("Mean score (1–5)")
ax.set_title("Cluster analysis — Spending profiles by Economy Management interest\n"
             "(3 clusters based on Economy Management + spending patterns)", fontsize=12)
ax.legend()
plt.tight_layout()
plt.savefig("plots/economy/04_cluster.png", dpi=150, bbox_inches="tight")
plt.show(); plt.close()

# Print cluster sizes
print("Cluster sizes:")
for i, n in cluster_data["Cluster"].value_counts().sort_index().items():
    print(f"  Cluster {i+1}: n={n}  "
          f"Economy Mgmt mean={cluster_data[cluster_data['Cluster']==i][FOCUS_COL].mean():.2f}")


# ══════════════════════════════════════════════════════════════════════════════
# Graph 5 — Profile line chart: mean spending per hobby
# ══════════════════════════════════════════════════════════════════════════════

print("Generating graph 5 — profile comparison...")
profile_data = []
for col in ALL_COLS:
    cols_to_select = [col] + SPENDING_COLS
    tmp = df[cols_to_select].copy().dropna()
    tmp.columns = ["focus"] + SPENDING_COLS
    tmp = tmp.apply(pd.to_numeric, errors="coerce").dropna()

    high_interest = tmp[tmp["focus"] >= 4]
    for spend in SPENDING_COLS:
        profile_data.append({
            "Hobby":    col,
            "Spending": spend,
            "Mean":     high_interest[spend].mean(),
        })

profile_df = pd.DataFrame(profile_data)

fig, ax = plt.subplots(figsize=(12, 6))
x = np.arange(len(SPENDING_COLS))

# Draw all hobby lines in gray first
for hobby in HOBBY_COLS:
    sub = profile_df[profile_df["Hobby"] == hobby].groupby("Spending")["Mean"].mean().reindex(SPENDING_COLS)
    ax.plot(x, sub.values, color="lightgray", linewidth=1, alpha=0.6, zorder=1)

# Draw Economy Management on top in red
econ_sub = profile_df[profile_df["Hobby"] == FOCUS_COL].groupby("Spending")["Mean"].mean().reindex(SPENDING_COLS)
ax.plot(x, econ_sub.values, color="#c0392b", linewidth=3,
        marker="o", markersize=7, label="Economy Management", zorder=3)

# Draw average of all other hobbies in blue
avg_sub = profile_df[profile_df["Hobby"] != FOCUS_COL].groupby("Spending")["Mean"].mean().reindex(SPENDING_COLS)
ax.plot(x, avg_sub.values, color="#2980b9", linewidth=2.5,
        marker="s", markersize=6, linestyle="--", label="Average (all other hobbies)", zorder=2)

ax.set_xticks(x)
ax.set_xticklabels(SPENDING_COLS, rotation=25, ha="right", fontsize=9)
ax.set_ylabel("Mean spending score (1–5)\namong people with high interest (score 4–5)")
ax.set_title("Spending profile — Economy Management vs all other hobbies\n"
             "(gray lines = individual hobbies, only high interest group shown)", fontsize=12)
ax.legend(fontsize=10)
ax.set_ylim(1, 5)
plt.tight_layout()
plt.savefig("plots/economy/05_profile_lines.png", dpi=150, bbox_inches="tight")
plt.show(); plt.close()

print("\nDone! Saved to plots/economy/")
print("  01_heatmap_comparison.png")
print("  02_diverging_diff.png")
print("  03_scatter_matrix.png")
print("  04_cluster.png")
print("  05_profile_lines.png")