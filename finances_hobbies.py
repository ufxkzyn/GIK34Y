"""
finance_hobbies_top_bottom.py
------------------------------
Pearson r — topp 3 och botten 3 korrelationer mellan Finances och
hobbies + spending-kolumner (Entertainment, Shopping, etc.)

    python finance_hobbies_top_bottom.py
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

# ── Inkludera hobbies + alla spending-relaterade kolumner ────────────────────

HOBBY_COLS    = [c for c in COLUMN_GROUPS["Hobbies & Interests"] if c in df.columns]
SPENDING_COLS = [c for c in COLUMN_GROUPS["Social & Lifestyle"]
                 if "spending" in c.lower() or c in
                 ["Shopping", "Shopping centres", "Branded clothing"]
                 and c in df.columns]

ALL_COLS = list(dict.fromkeys(HOBBY_COLS + SPENDING_COLS))

# ── Beräkna Pearson r för alla kolumner vs Finances ──────────────────────────

results = []
for col in ALL_COLS:
    if col == "Finances":
        continue
    tmp = df[["Finances", col]].dropna().astype(float)
    if len(tmp) > 10:
        r, p = stats.pearsonr(tmp["Finances"], tmp[col])
        results.append({"Kolumn": col, "r": round(r, 4), "p": round(p, 4),
                        "Kategori": "Spending" if col in SPENDING_COLS else "Hobby"})

corr_df = pd.DataFrame(results).sort_values("r", ascending=False)
top3    = corr_df.head(3)
bottom3 = corr_df.tail(3)
display = pd.concat([top3, bottom3])

print("=" * 55)
print("PEARSON r — Finances vs Hobbies & Spending")
print("=" * 55)
print("\nAlla korrelationer (sorterade):")
print(corr_df.to_string(index=False))
print("\nTopp 3:")
print(top3.to_string(index=False))
print("\nBotten 3:")
print(bottom3.to_string(index=False))


# ══════════════════════════════════════════════════════════════════════════════
# Graf — Scatter topp 3 & botten 3 med jitter
# ══════════════════════════════════════════════════════════════════════════════

fig, axes = plt.subplots(2, 3, figsize=(14, 9))
titles = ["Top 1", "Top 2", "Top 3", "Bottom 1", "Bottom 2", "Bottom 3"]
colors = ["#c0392b","#e74c3c","#f1948a", "#2980b9","#3498db","#85c1e9"]

for ax, (_, row), title, color in zip(axes.flatten(), display.iterrows(), titles, colors):
    tmp = df[["Finances", row["Kolumn"]]].dropna().astype(float)

    jitter_x = tmp["Finances"]    + np.random.uniform(-0.2, 0.2, len(tmp))
    jitter_y = tmp[row["Kolumn"]] + np.random.uniform(-0.2, 0.2, len(tmp))
    ax.scatter(jitter_x, jitter_y, color=color, alpha=0.25, s=15)

    slope, intercept, r, p, _ = stats.linregress(tmp["Finances"], tmp[row["Kolumn"]])
    x_line = np.array([1, 5])
    ax.plot(x_line, slope * x_line + intercept, color="black", linewidth=2)

    ax.set_title(f"{title}  [{row['Kategori']}]\n{row['Kolumn']}\nr = {r:.4f}   p = {row['p']:.4f}", fontsize=10)
    ax.set_xlabel("Finances (1–5)")
    ax.set_ylabel(row["Kolumn"] + " (1–5)")
    ax.set_xlim(0, 6); ax.set_ylim(0, 6)

fig.suptitle("Pearson r — Top 3 & Bottom 3\nFinances vs Hobbies & Spending", fontsize=14)
plt.tight_layout()
plt.savefig("plots/finance/top_bottom3_pearson.png", dpi=150, bbox_inches="tight")
plt.show(); plt.close()

print("\nSparad → plots/finance/top_bottom3_pearson.png")