"""
finance_entertainment.py
------------------------
Analyserar "Finances" och "Entertainment spending" uppdelat på kön,
ålder, utbildning och boendeform.

    python finance_entertainment.py
"""

import os
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from scipy import stats
from Data import df

sns.set_theme(style="whitegrid", palette="muted")
os.makedirs("plots/finance", exist_ok=True)

COLORS  = {"female": "#E07B8A", "male": "#6A8EBF"}
COLS    = ["Finances", "Entertainment spending"]

gender_df = df[df["Gender"].isin(["female", "male"])].copy()
women     = gender_df[gender_df["Gender"] == "female"]
men       = gender_df[gender_df["Gender"] == "male"]

def sig_label(p):
    if p < 0.001: return "***"
    if p < 0.01:  return "**"
    if p < 0.05:  return "*"
    return "ns"

# ── Statistik i terminalen ────────────────────────────────────────────────────

print("=" * 60)
for col in COLS:
    w = women[col].dropna().astype(float)
    m = men[col].dropna().astype(float)
    _, p_mw  = stats.mannwhitneyu(w, m, alternative="two-sided")
    ct       = pd.crosstab(gender_df["Gender"], gender_df[col].astype(float))
    chi2, p_chi, dof, _ = stats.chi2_contingency(ct)
    cramers_v = np.sqrt(chi2 / (ct.sum().sum() * (min(ct.shape) - 1)))

    print(f"\n{col}")
    print(f"  Kvinnor  — medel={w.mean():.2f}  median={w.median():.1f}  std={w.std():.2f}  n={len(w)}")
    print(f"  Män      — medel={m.mean():.2f}  median={m.median():.1f}  std={m.std():.2f}  n={len(m)}")
    print(f"  Mann-Whitney  p={p_mw:.4f}  {sig_label(p_mw)}")
    print(f"  Chi-square    χ²={chi2:.3f}  p={p_chi:.4f}  V={cramers_v:.3f}  {sig_label(p_chi)}")
print("=" * 60)


# ══════════════════════════════════════════════════════════════════════════════
# Graf 1 — Boxplot: Finances & Entertainment per kön
# ══════════════════════════════════════════════════════════════════════════════

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for ax, col in zip(axes, COLS):
    sns.boxplot(data=gender_df, x="Gender", y=col,
                palette=COLORS, order=["female", "male"], ax=ax)
    sns.stripplot(data=gender_df, x="Gender", y=col,
                  order=["female", "male"],
                  color="black", alpha=0.15, size=2, ax=ax)
    w = women[col].dropna().astype(float)
    m = men[col].dropna().astype(float)
    _, p = stats.mannwhitneyu(w, m, alternative="two-sided")
    ax.set_title(f"{col}\np={p:.4f} {sig_label(p)}", fontsize=12)
    ax.set_xlabel("")
    ax.set_ylabel("Score (1–5)")
    ax.set_xticklabels(["Kvinnor", "Män"])
    ax.set_ylim(0.5, 5.5)

fig.suptitle("Finances & Entertainment spending — Kön", fontsize=14)
plt.tight_layout()
plt.savefig("plots/finance/01_boxplot_gender.png", dpi=150, bbox_inches="tight")
plt.show(); plt.close()


# ══════════════════════════════════════════════════════════════════════════════
# Graf 2 — Svarsfördelning (%) per kön
# ══════════════════════════════════════════════════════════════════════════════

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for ax, col in zip(axes, COLS):
    tmp = gender_df[["Gender", col]].dropna()
    tmp[col] = pd.to_numeric(tmp[col], errors="coerce").dropna()
    tmp = tmp.dropna()

    ct = pd.crosstab(tmp["Gender"], tmp[col], normalize="index") * 100
    ct = ct.reindex(columns=[1,2,3,4,5], fill_value=0).T
    ct.columns = ["Kvinnor", "Män"]

    x, width = np.arange(5), 0.35
    ax.bar(x - width/2, ct["Kvinnor"], width, label="Kvinnor", color=COLORS["female"], alpha=0.85)
    ax.bar(x + width/2, ct["Män"],     width, label="Män",     color=COLORS["male"],   alpha=0.85)

    chi2, p, _, _ = stats.chi2_contingency(pd.crosstab(tmp["Gender"], tmp[col]))
    v = np.sqrt(chi2 / (tmp.shape[0] * (min(pd.crosstab(tmp["Gender"], tmp[col]).shape) - 1)))
    ax.set_title(f"{col}\nχ²={chi2:.2f}  p={p:.4f}  V={v:.3f}", fontsize=11)
    ax.set_xticks(x)
    ax.set_xticklabels(["1","2","3","4","5"])
    ax.set_xlabel("Score")
    ax.set_ylabel("Andel (%)")
    ax.set_ylim(0, 50)
    ax.legend()

fig.suptitle("Svarsfördelning (%) — Kön", fontsize=14)
plt.tight_layout()
plt.savefig("plots/finance/02_distribution_gender.png", dpi=150, bbox_inches="tight")
plt.show(); plt.close()


# ══════════════════════════════════════════════════════════════════════════════
# Graf 3 — Boxplot per utbildningsnivå
# ══════════════════════════════════════════════════════════════════════════════

edu_order = ["primary school", "secondary school",
             "college/bachelor degree", "masters degree", "doctorate degree"]
edu_df = df[df["Education"].isin(edu_order)].copy()

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for ax, col in zip(axes, COLS):
    sns.boxplot(data=edu_df, x="Education", y=col,
                order=edu_order, palette="muted", ax=ax)
    groups = [edu_df[edu_df["Education"] == e][col].dropna().astype(float)
              for e in edu_order if len(edu_df[edu_df["Education"] == e]) > 0]
    f, p = stats.f_oneway(*groups)
    ax.set_title(f"{col}\nANOVA p={p:.4f} {sig_label(p)}", fontsize=11)
    ax.set_xlabel("")
    ax.set_ylabel("Score (1–5)")
    ax.set_xticklabels(["Grundskola","Gymnasium","Kandidat","Master","Doktor"],
                       rotation=20, ha="right")
    ax.set_ylim(0.5, 5.5)

fig.suptitle("Finances & Entertainment — per utbildningsnivå", fontsize=14)
plt.tight_layout()
plt.savefig("plots/finance/03_boxplot_education.png", dpi=150, bbox_inches="tight")
plt.show(); plt.close()


# ══════════════════════════════════════════════════════════════════════════════
# Graf 4 — Scatter: Finances vs Entertainment spending
# ══════════════════════════════════════════════════════════════════════════════

fig, ax = plt.subplots(figsize=(8, 6))
for gender, label, color in [("female","Kvinnor",COLORS["female"]),
                               ("male",  "Män",   COLORS["male"])]:
    subset = gender_df[gender_df["Gender"] == gender][COLS].dropna().astype(float)
    ax.scatter(subset["Finances"], subset["Entertainment spending"],
               color=color, alpha=0.3, s=25, label=label)

r, p = stats.pearsonr(
    gender_df[COLS].dropna().astype(float)["Finances"],
    gender_df[COLS].dropna().astype(float)["Entertainment spending"]
)
ax.set_xlabel("Finances (score 1–5)")
ax.set_ylabel("Entertainment spending (score 1–5)")
ax.set_title(f"Finances vs Entertainment spending\nPearson r={r:.3f}  p={p:.4f} {sig_label(p)}", fontsize=13)
ax.legend()
plt.tight_layout()
plt.savefig("plots/finance/04_scatter.png", dpi=150, bbox_inches="tight")
plt.show(); plt.close()


# ══════════════════════════════════════════════════════════════════════════════
# Graf 5 — Medelvärde per åldersgrupp
# ══════════════════════════════════════════════════════════════════════════════

tmp = df[COLS + ["Age"]].dropna().copy()
tmp["Age"] = pd.to_numeric(tmp["Age"], errors="coerce")
tmp["Åldersgrupp"] = pd.cut(tmp["Age"], bins=[14,19,24,29,35,99],
                             labels=["15–19","20–24","25–29","30–35","36+"])
tmp = tmp.dropna()

melted = tmp.melt(id_vars="Åldersgrupp", value_vars=COLS,
                  var_name="Kolumn", value_name="Score")
melted["Score"] = pd.to_numeric(melted["Score"], errors="coerce")

fig, ax = plt.subplots(figsize=(10, 5))
sns.barplot(data=melted, x="Åldersgrupp", y="Score", hue="Kolumn",
            palette="muted", capsize=0.1, ax=ax)
ax.set_title("Finances & Entertainment spending — per åldersgrupp\n(medelvärde med 95% KI)", fontsize=13)
ax.set_xlabel("Åldersgrupp")
ax.set_ylabel("Medelvärde (1–5)")
ax.set_ylim(0, 5)
plt.tight_layout()
plt.savefig("plots/finance/05_age_groups.png", dpi=150, bbox_inches="tight")
plt.show(); plt.close()


# ══════════════════════════════════════════════════════════════════════════════
# Graf 6 — Stad vs landsbygd
# ══════════════════════════════════════════════════════════════════════════════

loc_df  = df[df["Village - town"].isin(["village", "city"])].copy()
melted2 = loc_df[COLS + ["Village - town"]].melt(
    id_vars="Village - town", var_name="Kolumn", value_name="Score")
melted2["Score"] = pd.to_numeric(melted2["Score"], errors="coerce")

fig, ax = plt.subplots(figsize=(8, 5))
sns.barplot(data=melted2, x="Kolumn", y="Score", hue="Village - town",
            palette={"village": "#8BC34A", "city": "#FF7043"},
            capsize=0.1, ax=ax)
ax.set_title("Finances & Entertainment — Stad vs Landsbygd\n(medelvärde med 95% KI)", fontsize=13)
ax.set_xlabel("")
ax.set_ylabel("Medelvärde (1–5)")
ax.set_ylim(0, 5)
ax.legend(title="Boendeort", labels=["Landsbygd","Stad"])
plt.tight_layout()
plt.savefig("plots/finance/06_city_vs_village.png", dpi=150, bbox_inches="tight")
plt.show(); plt.close()

print("\nKlart! 6 grafer sparade i plots/finance/")