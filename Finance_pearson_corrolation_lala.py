"""
finance_correlation_full.py
----------------------------
Pearson r correlation between Finances and all hobby + spending columns.
Single horizontal bar chart, no significance filtering.

    python finance_correlation_full.py
"""

import os
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from scipy import stats
from Data import df, COLUMN_GROUPS

os.makedirs("plots/finance", exist_ok=True)

# ── Columns to include ────────────────────────────────────────────────────────

HOBBY_COLS    = [c for c in COLUMN_GROUPS["Hobbies & Interests"] if c in df.columns]
SPENDING_COLS = [c for c in COLUMN_GROUPS["Social & Lifestyle"]
                 if "spending" in c.lower() or c in
                 ["Shopping", "Shopping centres", "Branded clothing"]
                 and c in df.columns]
ALL_COLS = list(dict.fromkeys(HOBBY_COLS + SPENDING_COLS))

# ── Calculate Pearson r for each column vs Finances ───────────────────────────

results = []
for col in ALL_COLS:
    if col == "Finances":
        continue
    tmp = df[["Finances", col]].dropna().astype(float)
    if len(tmp) > 10:
        r, p = stats.pearsonr(tmp["Finances"], tmp[col])
        results.append({
            "Column":   col,
            "r":        round(r, 4),
            "Category": "Spending" if col in SPENDING_COLS else "Hobby",
        })

# Sort by r value and keep only top and bottom 10
corr_df = pd.DataFrame(results).sort_values("r", ascending=False)
corr_df = pd.concat([corr_df.head(10), corr_df.tail(10)])
corr_df = corr_df.sort_values("r", ascending=True)  # re-sort for clean visual

print("Pearson r — Finances vs Hobbies & Spending")
print(corr_df.to_string(index=False))

# ── Bar chart ─────────────────────────────────────────────────────────────────

fig, ax = plt.subplots(figsize=(10, max(8, len(corr_df) * 0.38 + 2)))

# Color bars using a diverging colormap based on r value (blue=negative, red=positive)
norm      = plt.Normalize(vmin=-0.35, vmax=0.35)
bar_colors = [plt.cm.coolwarm(norm(r)) for r in corr_df["r"]]

ax.barh(corr_df["Column"], corr_df["r"], color=bar_colors)

# Reference lines at ±0.10 and ±0.30
ax.axvline(0,    color="black",   linewidth=0.8)
ax.axvline( 0.1, color="#e74c3c", linewidth=0.6, linestyle="--", alpha=0.5)
ax.axvline(-0.1, color="#e74c3c", linewidth=0.6, linestyle="--", alpha=0.5)
ax.axvline( 0.3, color="#c0392b", linewidth=0.8, linestyle="--", alpha=0.7)
ax.axvline(-0.3, color="#c0392b", linewidth=0.8, linestyle="--", alpha=0.7)

# r value label on each bar
for i, (_, row) in enumerate(corr_df.iterrows()):
    x = row["r"]
    ax.text(x + (0.005 if x >= 0 else -0.005), i,
            f"{x:+.3f}", va="center",
            ha="left" if x >= 0 else "right", fontsize=8)

import matplotlib.cm as cm
sm = cm.ScalarMappable(cmap="coolwarm", norm=norm)
sm.set_array([])
plt.colorbar(sm, ax=ax, orientation="vertical", label="Pearson r", shrink=0.5)
ax.set_xlabel("Pearson r")
ax.set_title("Pearson r — Finances vs Hobbies & Spending\nTop & Bottom 10", fontsize=13)
ax.set_xlim(-0.45, 0.45)

plt.tight_layout()
plt.savefig("plots/finance/finance_correlation_full.png", dpi=150, bbox_inches="tight")
plt.show(); plt.close()

print("\nSaved → plots/finance/finance_correlation_full.png")