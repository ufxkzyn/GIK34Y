"""
chi_square_phobias.py
---------------------
Chi-square test för oberoende mellan kön och varje fobi.

    python chi_square_phobias.py
"""

import os
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from scipy import stats
from Data import df

sns.set_theme(style="whitegrid", palette="muted")
os.makedirs("plots/chi_square", exist_ok=True)

COLORS = {"female": "#E07B8A", "male": "#6A8EBF"}

PHOBIA_COLS = [
    "Flying", "Storm", "Darkness", "Heights", "Spiders", "Snakes",
    "Rats", "Ageing", "Dangerous dogs", "Fear of public speaking",
]

gender_df = df[df["Gender"].isin(["female", "male"])].copy()

# ── Chi-square per fobi ───────────────────────────────────────────────────────

print("=" * 65)
print("CHI-SQUARE: Kön vs Fobier")
print("H0: Kön och fobi är oberoende av varandra")
print("=" * 65)

results = []
for col in PHOBIA_COLS:
    tmp = gender_df[["Gender", col]].dropna()
    tmp[col] = pd.to_numeric(tmp[col], errors="coerce").dropna()
    tmp = tmp.dropna()

    contingency = pd.crosstab(tmp["Gender"], tmp[col])
    chi2, p, dof, expected = stats.chi2_contingency(contingency)

    n         = contingency.sum().sum()
    cramers_v = np.sqrt(chi2 / (n * (min(contingency.shape) - 1)))

    results.append({
        "Fobi":       col,
        "chi2":       round(chi2, 3),
        "p":          round(p, 4),
        "dof":        dof,
        "n":          n,
        "Cramér's V": round(cramers_v, 3),
        "Effekt":     "Stor" if cramers_v > 0.3 else "Medel" if cramers_v > 0.1 else "Liten",
        "Signifikant": "✓" if p < 0.05 else "✗",
    })

results_df = pd.DataFrame(results).sort_values("p")
print(results_df.to_string(index=False))
print(f"\n{results_df['Signifikant'].value_counts().get('✓', 0)} av {len(results_df)} fobier signifikanta (p<0.05)")


# ══════════════════════════════════════════════════════════════════════════════
# Graf 1 — Chi2 och Cramér's V per fobi
# ══════════════════════════════════════════════════════════════════════════════

#fig, axes = plt.subplots(1, 2, figsize=(14, 5))

"""
# Cramér's V
sorted_v = results_df.sort_values("Cramér's V")
colors   = ["#c0392b" if e == "Stor" else "#e67e22" if e == "Medel" else "#3498db"
            for e in sorted_v["Effekt"]]
axes[0].barh(sorted_v["Fobi"], sorted_v["Cramér's V"], color=colors)
axes[0].axvline(0.1, color="orange", linestyle="--", linewidth=0.8, label="Medel (0.1)")
axes[0].axvline(0.3, color="red",    linestyle="--", linewidth=0.8, label="Stor (0.3)")
axes[0].set_xlabel("Cramér's V (effektstorlek)")
axes[0].set_title("Cramér's V per fobi")
axes[0].legend(fontsize=8)

for i, (_, row) in enumerate(sorted_v.iterrows()):
    axes[0].text(row["Cramér's V"] + 0.003, i,
                 f"p={row['p']:.4f} {row['Signifikant']}",
                 va="center", fontsize=8)
"""
axes = plt.subplots(figsize=(8, 5))[1]
# Chi2-värde
sorted_chi = results_df.sort_values("chi2")
axes.barh(sorted_chi["Fobi"], sorted_chi["chi2"],
             color=[COLORS["female"] if p < 0.05 else "gray"
                    for p in sorted_chi["p"]])
axes.set_xlabel("Chi²-value")
axes.set_title("Chi²-value for each phobia\n(pink = significant p<0.05)")

plt.plot()
plt.tight_layout()
plt.savefig("plots/chi_square/phobias_chi2_cramers.png", dpi=150, bbox_inches="tight")
plt.show(); plt.close()

""" 
# ══════════════════════════════════════════════════════════════════════════════
# Graf 2 — Svarsfördelning (%) per kön för varje fobi
# ══════════════════════════════════════════════════════════════════════════════

fig, axes = plt.subplots(2, 5, figsize=(18, 8))
axes = axes.flatten()

for i, col in enumerate(PHOBIA_COLS):
    ax = axes[i]
    tmp = gender_df[["Gender", col]].dropna()
    tmp[col] = pd.to_numeric(tmp[col], errors="coerce").dropna()
    tmp = tmp.dropna()

    ct = pd.crosstab(tmp["Gender"], tmp[col], normalize="index") * 100
    ct = ct.reindex(columns=[1,2,3,4,5], fill_value=0).T
    ct.columns = ["Kvinnor", "Män"]

    x     = np.arange(5)
    width = 0.35
    ax.bar(x - width/2, ct["Kvinnor"], width, label="Kvinnor", color=COLORS["female"], alpha=0.85)
    ax.bar(x + width/2, ct["Män"],     width, label="Män",     color=COLORS["male"],   alpha=0.85)

    row = results_df[results_df["Fobi"] == col].iloc[0]
    ax.set_title(f"{col}\nχ²={row['chi2']:.2f}, p={row['p']:.4f}\nV={row["Cramér's V"]:.3f} ({row['Effekt']})",fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(["1","2","3","4","5"])
    ax.set_xlabel("Score")
    ax.set_ylabel("Andel (%)" if i % 5 == 0 else "")
    ax.set_ylim(0, 55)
    if i == 0:
        ax.legend(fontsize=8)

fig.suptitle("Svarsfördelning (%) per kön och fobi\n(chi-square testar om dessa fördelningar skiljer sig)", fontsize=13)
plt.tight_layout()
plt.savefig("plots/chi_square/phobias_distribution.png", dpi=150, bbox_inches="tight")
plt.show(); plt.close()


# ══════════════════════════════════════════════════════════════════════════════
# Graf 3 — Kontingenstabell som heatmap (antal svar)
# ══════════════════════════════════════════════════════════════════════════════

fig, axes = plt.subplots(2, 5, figsize=(18, 8))
axes = axes.flatten()

for i, col in enumerate(PHOBIA_COLS):
    ax = axes[i]
    tmp = gender_df[["Gender", col]].dropna()
    tmp[col] = pd.to_numeric(tmp[col], errors="coerce").dropna()
    tmp = tmp.dropna()

    ct = pd.crosstab(tmp["Gender"], tmp[col])
    ct = ct.reindex(columns=[1,2,3,4,5], fill_value=0)
    ct.index = ["Kvinnor", "Män"]

    sns.heatmap(ct, annot=True, fmt="d", cmap="Blues",
                linewidths=0.5, ax=ax, cbar=False)
    row = results_df[results_df["Fobi"] == col].iloc[0]
    ax.set_title(f"{col}\np={row['p']:.4f} {row['Signifikant']}", fontsize=9)
    ax.set_xlabel("Score (1–5)")
    ax.set_ylabel("")

fig.suptitle("Kontingenstabell — Antal svar per kön och score\n(detta är vad chi-square beräknas på)", fontsize=13)
plt.tight_layout()
plt.savefig("plots/chi_square/phobias_contingency.png", dpi=150, bbox_inches="tight")
plt.show(); plt.close()

print("\nKlart! Grafer sparade i plots/chi_square/") """