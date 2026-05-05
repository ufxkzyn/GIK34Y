"""
finance_deep_dive.py
---------------------
Deep dive into people with high vs low interest in finances
and how that relates to all spending habits and lifestyle.

    python finance_deep_dive.py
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
os.makedirs("plots/finance", exist_ok=True)

SPENDING_COLS = [
    "Entertainment spending", "Spending on looks", "Spending on gadgets",
    "Spending on healthy eating", "Shopping", "Shopping centres", "Branded clothing",
]
SPENDING_COLS = [c for c in SPENDING_COLS if c in df.columns]

# ── Split into High / Low finance interest ────────────────────────────────────
# Score 4-5 = high interest, Score 1-2 = low interest, 3 = neutral (excluded)

finance_clean = df[["Finances"] + SPENDING_COLS].dropna().copy()
finance_clean["Finances"] = pd.to_numeric(finance_clean["Finances"], errors="coerce")
for c in SPENDING_COLS:
    finance_clean[c] = pd.to_numeric(finance_clean[c], errors="coerce")
finance_clean = finance_clean.dropna()

high = finance_clean[finance_clean["Finances"] >= 4]
low  = finance_clean[finance_clean["Finances"] <= 2]
all_tagged = pd.concat([
    high.assign(Group="High finance (4-5)"),
    low.assign(Group="Low finance (1-2)"),
])

print(f"High finance interest (score 4-5): n={len(high)}")
print(f"Low finance interest  (score 1-2): n={len(low)}")
print()

# Print mean comparison
print("=" * 60)
print("Mean spending scores — High vs Low finance interest")
print("=" * 60)
for col in SPENDING_COLS:
    h = high[col].mean()
    l = low[col].mean()
    _, p = stats.mannwhitneyu(high[col], low[col], alternative="two-sided")
    sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"
    print(f"  {col:<30} High={h:.2f}  Low={l:.2f}  diff={h-l:+.2f}  {sig}")


# ══════════════════════════════════════════════════════════════════════════════
# Graph 1 — Spending profile: High vs Low finance (radar)
# ══════════════════════════════════════════════════════════════════════════════

print("\nGenerating graph 1...")
N      = len(SPENDING_COLS)
angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
angles += angles[:1]

h_vals = [high[c].mean() for c in SPENDING_COLS] + [high[SPENDING_COLS[0]].mean()]
l_vals = [low[c].mean()  for c in SPENDING_COLS] + [low[SPENDING_COLS[0]].mean()]

fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
ax.plot(angles, h_vals, color="#c0392b", linewidth=2, label=f"High finance (n={len(high)})")
ax.fill(angles, h_vals, color="#c0392b", alpha=0.15)
ax.plot(angles, l_vals, color="#2980b9", linewidth=2, label=f"Low finance (n={len(low)})")
ax.fill(angles, l_vals, color="#2980b9", alpha=0.15)
ax.set_xticks(angles[:-1])
ax.set_xticklabels(SPENDING_COLS, size=9)
ax.set_ylim(0, 5)
ax.set_title("Spending profile\nHigh vs Low finance interest", fontsize=14, pad=20)
ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.1))
plt.tight_layout()
plt.savefig("plots/finance/dive_01_radar.png", dpi=150, bbox_inches="tight")
plt.show(); plt.close()


# ══════════════════════════════════════════════════════════════════════════════
# Graph 2 — Boxplot: every spending column, High vs Low
# ══════════════════════════════════════════════════════════════════════════════

print("Generating graph 2...")
melted = all_tagged.melt(id_vars="Group", value_vars=SPENDING_COLS,
                          var_name="Category", value_name="Score")

fig, ax = plt.subplots(figsize=(14, 6))
sns.boxplot(data=melted, x="Category", y="Score", hue="Group",
            palette={"High finance (4-5)": "#c0392b", "Low finance (1-2)": "#2980b9"},
            ax=ax)

# Add significance stars
for i, col in enumerate(SPENDING_COLS):
    _, p = stats.mannwhitneyu(high[col], low[col], alternative="two-sided")
    sig  = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
    if sig:
        y = max(high[col].max(), low[col].max()) + 0.15
        ax.text(i, y, sig, ha="center", fontsize=12, color="black", fontweight="bold")

ax.set_title("Spending habits — High vs Low finance interest\n(* p<0.05  ** p<0.01  *** p<0.001)", fontsize=13)
ax.set_xlabel("")
ax.set_ylabel("Score (1–5)")
plt.xticks(rotation=25, ha="right")
plt.tight_layout()
plt.savefig("plots/finance/dive_02_boxplot.png", dpi=150, bbox_inches="tight")
plt.show(); plt.close()


# ══════════════════════════════════════════════════════════════════════════════
# Graph 3 — Mean diff bar chart (High minus Low)
# ══════════════════════════════════════════════════════════════════════════════

print("Generating graph 3...")
diffs = []
for col in SPENDING_COLS:
    h_mean = high[col].mean()
    l_mean = low[col].mean()
    _, p   = stats.mannwhitneyu(high[col], low[col], alternative="two-sided")
    diffs.append({"Category": col, "Diff": round(h_mean - l_mean, 3), "p": p})

diff_df = pd.DataFrame(diffs).sort_values("Diff")
colors  = ["#c0392b" if d > 0 else "#2980b9" for d in diff_df["Diff"]]

fig, ax = plt.subplots(figsize=(10, 5))
bars = ax.barh(diff_df["Category"], diff_df["Diff"], color=colors)
ax.axvline(0, color="black", linewidth=0.8)

for bar, (_, row) in zip(bars, diff_df.iterrows()):
    x   = bar.get_width()
    sig = "***" if row["p"] < 0.001 else "**" if row["p"] < 0.01 \
          else "*" if row["p"] < 0.05 else "ns"
    ax.text(x + (0.01 if x >= 0 else -0.01), bar.get_y() + bar.get_height() / 2,
            f"{x:+.3f}  {sig}", va="center",
            ha="left" if x >= 0 else "right", fontsize=9)

ax.set_xlabel("Mean difference (High − Low finance interest)")
ax.set_title("How much less/more do high-finance people spend?\n(negative = high finance people spend less)", fontsize=13)
plt.tight_layout()
plt.savefig("plots/finance/dive_03_diff.png", dpi=150, bbox_inches="tight")
plt.show(); plt.close()


# ══════════════════════════════════════════════════════════════════════════════
# Graph 4 — Distribution of Finance scores across spending levels
# ══════════════════════════════════════════════════════════════════════════════

print("Generating graph 4...")
fig, axes = plt.subplots(2, 4, figsize=(16, 8))
axes = axes.flatten()

for i, col in enumerate(SPENDING_COLS):
    ax = axes[i]
    tmp = finance_clean[["Finances", col]].dropna()

    for score in [1, 2, 3, 4, 5]:
        group = tmp[tmp[col] == score]["Finances"].astype(float)
        if len(group) > 5:
            kde = stats.gaussian_kde(group)
            x   = np.linspace(1, 5, 100)
            ax.plot(x, kde(x), label=f"Spend={score}", alpha=0.8)

    ax.set_title(col, fontsize=9)
    ax.set_xlabel("Finance score")
    ax.set_ylabel("Density")
    ax.set_xlim(1, 5)
    if i == 0:
        ax.legend(fontsize=7)

# Hide unused subplot
axes[-1].set_visible(False)

fig.suptitle("Finance score distribution — grouped by spending level\n(shows how finance interest shifts across spending scores)", fontsize=13)
plt.tight_layout()
plt.savefig("plots/finance/dive_04_kde_grid.png", dpi=150, bbox_inches="tight")
plt.show(); plt.close()


# ══════════════════════════════════════════════════════════════════════════════
# Graph 5 — Demographics of high finance people
# ══════════════════════════════════════════════════════════════════════════════

print("Generating graph 5...")
demo_cols = ["Gender", "Education", "Village - town", "Age"]
demo_df   = df[["Finances"] + demo_cols].copy()
demo_df["Finances"] = pd.to_numeric(demo_df["Finances"], errors="coerce")
demo_df["Age"]      = pd.to_numeric(demo_df["Age"],      errors="coerce")
demo_df = demo_df.dropna()

demo_high = demo_df[demo_df["Finances"] >= 4]
demo_low  = demo_df[demo_df["Finances"] <= 2]

fig, axes = plt.subplots(1, 3, figsize=(16, 5))

# Gender breakdown
for ax, group, label, color in [
    (axes[0], demo_high, f"High finance\n(n={len(demo_high)})", "#c0392b"),
    (axes[0], demo_low,  f"Low finance\n(n={len(demo_low)})",   "#2980b9"),
]:
    pass

gen_data = pd.DataFrame({
    "High (4-5)": demo_high["Gender"].value_counts(normalize=True) * 100,
    "Low (1-2)":  demo_low["Gender"].value_counts(normalize=True)  * 100,
}).fillna(0)
gen_data.plot(kind="bar", ax=axes[0],
              color={"High (4-5)": "#c0392b", "Low (1-2)": "#2980b9"},
              rot=0, alpha=0.85)
axes[0].set_title("Gender breakdown", fontsize=11)
axes[0].set_ylabel("%")
axes[0].set_ylim(0, 80)

# Education breakdown
edu_data = pd.DataFrame({
    "High (4-5)": demo_high["Education"].value_counts(normalize=True) * 100,
    "Low (1-2)":  demo_low["Education"].value_counts(normalize=True)  * 100,
}).fillna(0)
edu_data.plot(kind="bar", ax=axes[1],
              color={"High (4-5)": "#c0392b", "Low (1-2)": "#2980b9"},
              rot=30, alpha=0.85)
axes[1].set_title("Education breakdown", fontsize=11)
axes[1].set_ylabel("%")

# Age distribution
sns.kdeplot(demo_high["Age"].astype(float), ax=axes[2],
            color="#c0392b", fill=True, alpha=0.3,
            label=f"High finance (n={len(demo_high)})")
sns.kdeplot(demo_low["Age"].astype(float),  ax=axes[2],
            color="#2980b9", fill=True, alpha=0.3,
            label=f"Low finance (n={len(demo_low)})")
axes[2].set_title("Age distribution", fontsize=11)
axes[2].set_xlabel("Age")
axes[2].legend(fontsize=8)

fig.suptitle("Who are the high-finance people? — Demographics", fontsize=14)
plt.tight_layout()
plt.savefig("plots/finance/dive_05_demographics.png", dpi=150, bbox_inches="tight")
plt.show(); plt.close()

print("\nDone! 5 graphs saved to plots/finance/")
print("  dive_01_radar.png        — spending profile radar")
print("  dive_02_boxplot.png      — boxplot high vs low")
print("  dive_03_diff.png         — mean difference bar chart")
print("  dive_04_kde_grid.png     — finance score distribution per spending level")
print("  dive_05_demographics.png — who are the high-finance people")