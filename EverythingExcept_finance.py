"""
all_hobbies_vs_spending.py
---------------------------
Combines all hobby/interest scores (except Finances) into one
aggregate score per person, then compares against spending habits.

    python all_hobbies_vs_spending.py
"""

import os
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from matplotlib.patches import Patch
from Data import df, COLUMN_GROUPS

sns.set_theme(style="whitegrid", palette="muted")
os.makedirs("plots/hobbies_spending", exist_ok=True)

SPENDING_COLS = [c for c in [
    "Entertainment spending", "Spending on looks", "Spending on gadgets",
    "Spending on healthy eating", "Shopping", "Shopping centres", "Branded clothing",
] if c in df.columns]

HOBBY_COLS = [c for c in COLUMN_GROUPS["Hobbies & Interests"]
              if c in df.columns and c != "Finances"]

# ── Build combined dataset using numpy to avoid duplicate column issues ───────

# Extract each column as a clean 1D numpy array
def get_col(col_name):
    """Always returns a clean 1D numpy float array."""
    col = df[col_name]
    if isinstance(col, pd.DataFrame):
        col = col.iloc[:, 0]
    if isinstance(col, pd.Series):
        return pd.to_numeric(col, errors="coerce").to_numpy().flatten()
    return np.array(col, dtype=float).flatten()

hobby_arrays  = {c: get_col(c) for c in HOBBY_COLS}
spend_arrays  = {c: get_col(c) for c in SPENDING_COLS}

# Stack into a clean dataframe row by row
n = len(df)
data_dict = {}
for c, arr in hobby_arrays.items():
    data_dict[c] = arr
for c, arr in spend_arrays.items():
    data_dict[c] = arr

work = pd.DataFrame(data_dict).dropna().reset_index(drop=True)
work["hobby_avg"] = work[HOBBY_COLS].mean(axis=1)

high = work[work["hobby_avg"] >= 4].reset_index(drop=True)
low  = work[work["hobby_avg"] <= 2].reset_index(drop=True)

print(f"High hobby interest (avg ≥ 4): n={len(high)}")
print(f"Low hobby interest  (avg ≤ 2): n={len(low)}")
print(f"Total: n={len(work)}\n")

# ── Compute Pearson r and chi-square ─────────────────────────────────────────

results = []
for spend in SPENDING_COLS:
    x = work["hobby_avg"].squeeze()
    y = work[spend].squeeze()
    if x.ndim != 1 or y.ndim != 1:
        continue
    r, p_r              = stats.pearsonr(x, y)
    ct                  = pd.crosstab(
                              x.round().astype(int),
                              y.astype(int))
    chi2, p_chi, dof, _ = stats.chi2_contingency(ct)
    results.append({
        "Spending": spend,
        "r":        round(r, 4),
        "p_r":      round(p_r, 4),
        "chi2":     round(chi2, 3),
        "p_chi":    round(p_chi, 4),
    })

res_df = pd.DataFrame(results).sort_values("r", ascending=True)

print("=" * 60)
print("Combined hobby avg vs Spending — Pearson r + Chi-square")
print("=" * 60)
print(res_df.to_string(index=False))


# ══════════════════════════════════════════════════════════════════════════════
# Graph 1 — Pearson r bar chart
# ══════════════════════════════════════════════════════════════════════════════

print("\nGenerating graph 1 — Pearson r...")
norm       = plt.Normalize(vmin=-0.4, vmax=0.4)
bar_colors = [plt.cm.coolwarm(norm(r)) for r in res_df["r"]]

fig, ax = plt.subplots(figsize=(10, 5))
ax.barh(res_df["Spending"], res_df["r"], color=bar_colors)
ax.axvline(0,    color="black", linewidth=0.8)
ax.axvline( 0.3, color="gray",  linewidth=0.6, linestyle="--", alpha=0.6)
ax.axvline(-0.3, color="gray",  linewidth=0.6, linestyle="--", alpha=0.6)

for i, (_, row) in enumerate(res_df.iterrows()):
    x = row["r"]
    ax.text(x + (0.005 if x >= 0 else -0.005), i,
            f"r={x:+.3f}  p={row['p_r']:.4f}",
            va="center", ha="left" if x >= 0 else "right", fontsize=9)

import matplotlib.cm as cm
sm = cm.ScalarMappable(cmap="coolwarm", norm=norm)
sm.set_array([])
fig.colorbar(sm, ax=ax, shrink=0.6, label="r")
ax.set_title("Pearson r — Combined hobby interest vs Spending)", fontsize=13)
ax.set_xlabel("r value")
ax.set_xlim(-0.05, 0.3)
plt.tight_layout()
plt.savefig("plots/hobbies_spending/01_pearson_r.png", dpi=150, bbox_inches="tight")
plt.show(); plt.close()


# ══════════════════════════════════════════════════════════════════════════════
# Graph 2 — Chi-square bar chart
# ══════════════════════════════════════════════════════════════════════════════

print("Generating graph 2 — Chi-square...")
chi_df     = res_df.sort_values("chi2", ascending=True)
chi_colors = ["#c0392b" if p < 0.001 else "#e67e22" if p < 0.01
              else "#f1c40f" if p < 0.05 else "#95a5a6"
              for p in chi_df["p_chi"]]

fig, ax = plt.subplots(figsize=(10, 5))
ax.barh(chi_df["Spending"], chi_df["chi2"], color=chi_colors)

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
ax.set_title("Chi-square — Combined hobby interest vs Spending\n(bigger bar = stronger relationship)", fontsize=13)
ax.set_xlabel("χ² value")
ax.set_xlim(0, max(chi_df["chi2"]) * 1.5)
plt.tight_layout()
plt.savefig("plots/hobbies_spending/02_chi2.png", dpi=150, bbox_inches="tight")
plt.show(); plt.close()


# ══════════════════════════════════════════════════════════════════════════════
# Graph 3 — Bubble scatter per spending column
# ══════════════════════════════════════════════════════════════════════════════

print("Generating graph 3 — bubble scatter...")
n_cols = 4
n_rows = int(np.ceil(len(SPENDING_COLS) / n_cols))
fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, n_rows * 4))
axes = axes.flatten()

for i, spend in enumerate(SPENDING_COLS):
    ax     = axes[i]
    x_vals = work["hobby_avg"].squeeze()
    y_vals = work[spend].squeeze()
    tmp    = pd.DataFrame({"hobby_avg": x_vals, spend: y_vals}).dropna()
    tmp["hobby_rounded"] = tmp["hobby_avg"].round()
    counts = tmp.groupby(["hobby_rounded", spend]).size().reset_index(name="n")

    sc = ax.scatter(counts["hobby_rounded"], counts[spend],
                    s=counts["n"] * 12, c=counts["n"],
                    cmap="Blues", alpha=0.85,
                    edgecolors="steelblue", linewidths=0.5)
    plt.colorbar(sc, ax=ax, label="Count", shrink=0.7)

    slope, intercept, r, _, _ = stats.linregress(
        work["hobby_avg"].squeeze(), work[spend].squeeze())
    x_line = np.linspace(1, 5, 100)
    ax.plot(x_line, slope * x_line + intercept,
            color="#c0392b", linewidth=2, linestyle="--")

    row = res_df[res_df["Spending"] == spend].iloc[0]
    ax.set_title(f"{spend}\nr={row['r']:+.3f}  p={row['p_r']:.4f}", fontsize=10)
    ax.set_xlabel("Avg hobby interest (1–5)")
    ax.set_ylabel("Score (1–5)")
    ax.set_xlim(0.5, 5.5); ax.set_ylim(0.5, 5.5)
    ax.set_xticks([1,2,3,4,5]); ax.set_yticks([1,2,3,4,5])

for j in range(len(SPENDING_COLS), len(axes)):
    axes[j].set_visible(False)

fig.suptitle("Bubble chart — Combined hobby interest vs Spending\n(bubble size = number of respondents)", fontsize=13)
plt.tight_layout()
plt.savefig("plots/hobbies_spending/03_bubble_scatter.png", dpi=150, bbox_inches="tight")
plt.show(); plt.close()

""" 
# ══════════════════════════════════════════════════════════════════════════════
# Graph 4 — High vs Low hobby interest: spending profile radar
# ══════════════════════════════════════════════════════════════════════════════

print("Generating graph 4 — radar...")
N      = len(SPENDING_COLS)
angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
angles += angles[:1]

h_vals = [high[s].squeeze().mean() for s in SPENDING_COLS] + [high[SPENDING_COLS[0]].squeeze().mean()]
l_vals = [low[s].squeeze().mean()  for s in SPENDING_COLS] + [low[SPENDING_COLS[0]].squeeze().mean()]

fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
ax.plot(angles, h_vals, color="#c0392b", linewidth=2, label=f"High hobby interest (n={len(high)})")
ax.fill(angles, h_vals, color="#c0392b", alpha=0.15)
ax.plot(angles, l_vals, color="#2980b9", linewidth=2, label=f"Low hobby interest (n={len(low)})")
ax.fill(angles, l_vals, color="#2980b9", alpha=0.15)
ax.set_xticks(angles[:-1])
ax.set_xticklabels(SPENDING_COLS, size=9)
ax.set_ylim(0, 5)
ax.set_title("Spending profile\nHigh vs Low hobby interest", fontsize=14, pad=20)
ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.1))
plt.tight_layout()
plt.savefig("plots/hobbies_spending/04_radar.png", dpi=150, bbox_inches="tight")
plt.show(); plt.close()
 """
""" 
# ══════════════════════════════════════════════════════════════════════════════
# Graph 5 — Cluster analysis
# ══════════════════════════════════════════════════════════════════════════════

print("Generating graph 5 — cluster analysis...")
cluster_data = work[["hobby_avg"] + SPENDING_COLS].copy().dropna()
scaler  = StandardScaler()
scaled  = scaler.fit_transform(cluster_data)
kmeans  = KMeans(n_clusters=3, random_state=42, n_init=10)
labels  = kmeans.fit_predict(scaled)
cluster_data["Cluster"] = labels

means = cluster_data.groupby("Cluster")[["hobby_avg"] + SPENDING_COLS].mean()
means.index = [f"Cluster {i+1}" for i in range(len(means))]

fig, ax = plt.subplots(figsize=(13, 5))
cols_to_plot = ["hobby_avg"] + SPENDING_COLS
x     = np.arange(len(cols_to_plot))
width = 0.25
colors_c = ["#c0392b", "#2980b9", "#27ae60"]

for i, (cluster, row) in enumerate(means.iterrows()):
    ax.bar(x + i * width, row[cols_to_plot].values,
           width, label=cluster, color=colors_c[i], alpha=0.85)

ax.set_xticks(x + width)
ax.set_xticklabels(["Hobby avg"] + SPENDING_COLS, rotation=30, ha="right", fontsize=9)
ax.set_ylabel("Mean score (1–5)")
ax.set_title("Cluster analysis — 3 groups by hobby interest + spending patterns", fontsize=12)
ax.legend()
plt.tight_layout()
plt.savefig("plots/hobbies_spending/05_cluster.png", dpi=150, bbox_inches="tight")
plt.show(); plt.close()
 """
print("\nCluster sizes:")
for i, n in cluster_data["Cluster"].value_counts().sort_index().items():
    print(f"  Cluster {i+1}: n={n}  hobby avg={cluster_data[cluster_data['Cluster']==i]['hobby_avg'].mean():.2f}")

print("\nDone! Saved to plots/hobbies_spending/")
print("  01_pearson_r.png")
print("  02_chi2.png")
print("  03_bubble_scatter.png")
print("  04_radar.png")
print("  05_cluster.png")