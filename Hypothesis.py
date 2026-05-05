"""
hypothesis.py
-------------
Testar H1a och H1b med statistik och visualiseringar.

    python hypothesis.py
"""

import os
import csv
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from Data import df

sns.set_theme(style="whitegrid", palette="muted")
os.makedirs("plots", exist_ok=True)

# ── Kolumngrupper ─────────────────────────────────────────────────────────────

HOBBY_COLS = [
    "History", "Psychology", "Politics", "Mathematics", "Physics", "Internet",
    "PC", "Economy Management", "Biology", "Chemistry", "Reading", "Geography",
    "Foreign languages", "Medicine", "Law", "Cars", "Art exhibitions",
    "Religion", "Countryside, outdoors", "Dancing", "Musical instruments",
    "Writing", "Passive sport", "Active sport", "Gardening", "Celebrities",
    "Shopping", "Science and technology", "Theatre", "Fun with friends",
    "Adrenaline sports", "Pets",
]

MUSIC_COLS = [
    "Music", "Slow songs or fast songs", "Dance", "Folk", "Country",
    "Classical music", "Musical", "Pop", "Rock", "Metal or Hardrock", "Punk",
    "Hiphop, Rap", "Reggae, Ska", "Swing, Jazz", "Rock n roll", "Alternative",
    "Latino", "Techno, Trance", "Opera",
]

PHOBIA_COLS = [
    "Flying", "Storm", "Darkness", "Heights", "Spiders", "Snakes", "Rats",
    "Ageing", "Dangerous dogs", "Fear of public speaking",
]

ALL_INTEREST_COLS = HOBBY_COLS + MUSIC_COLS


# ══════════════════════════════════════════════════════════════════════════════
# H1a — Vänsterhänta vs Högerhänta
# ══════════════════════════════════════════════════════════════════════════════

def test_h1a():
    left  = df[df["Left - right handed"] == "left handed"]
    right = df[df["Left - right handed"] == "right handed"]

    print("=" * 60)
    print(f"H1a: Vänsterhänta ({len(left)}) vs Högerhänta ({len(right)})")
    print("=" * 60)

    results = []
    for col in ALL_INTEREST_COLS:
        l = left[col].dropna().astype(float)
        r = right[col].dropna().astype(float)
        if len(l) > 5 and len(r) > 5:
            stat, p = stats.mannwhitneyu(l, r, alternative="two-sided")
            results.append({
                "Intresse":      col,
                "Vänster (m)":   round(l.mean(), 2),
                "Höger (m)":     round(r.mean(), 2),
                "Diff":          round(l.mean() - r.mean(), 2),
                "p-värde":       round(p, 4),
                "Signifikant":   "✓" if p < 0.05 else "",
            })

    results_df = pd.DataFrame(results).sort_values("p-värde")
    sig = results_df[results_df["Signifikant"] == "✓"]

    print(f"\nSignifikanta skillnader (p < 0.05): {len(sig)} av {len(results_df)}\n")
    print(sig.to_string(index=False))

    # ── Graf 1: Signifikanta kolumner som grouped bar chart ──────────────────
    if not sig.empty:
        fig, ax = plt.subplots(figsize=(10, max(4, len(sig) * 0.7)))

        x = np.arange(len(sig))
        width = 0.35
        bars1 = ax.barh(x + width / 2, sig["Vänster (m)"], width,
                        label="Vänsterhänta", color=sns.color_palette("muted")[0])
        bars2 = ax.barh(x - width / 2, sig["Höger (m)"], width,
                        label="Högerhänta",  color=sns.color_palette("muted")[1])

        ax.set_yticks(x)
        ax.set_yticklabels(sig["Intresse"])
        ax.set_xlabel("Medelvärde (1–5)")
        ax.set_title("H1a — Signifikanta intresseskillnader\nVänsterhänta vs Högerhänta", fontsize=13)
        ax.legend()
        ax.set_xlim(0, 5)

        for bar in bars1:
            ax.text(bar.get_width() + 0.05, bar.get_y() + bar.get_height() / 2,
                    f"{bar.get_width():.2f}", va="center", fontsize=9)
        for bar in bars2:
            ax.text(bar.get_width() + 0.05, bar.get_y() + bar.get_height() / 2,
                    f"{bar.get_width():.2f}", va="center", fontsize=9)

        plt.tight_layout()
        plt.savefig("plots/H1a_signifikanta.png", dpi=150, bbox_inches="tight")
        plt.show()
        plt.close()

    # ── Graf 2: Boxplot för varje signifikant kolumn ─────────────────────────
    if not sig.empty:
        n = len(sig)
        fig, axes = plt.subplots(1, n, figsize=(n * 3.5, 5), sharey=False)
        if n == 1:
            axes = [axes]

        hand_df = df[df["Left - right handed"].isin(["left handed", "right handed"])]

        for ax, col in zip(axes, sig["Intresse"]):
            sns.boxplot(data=hand_df, x="Left - right handed", y=col,
                        palette="muted", ax=ax,
                        order=["left handed", "right handed"])
            sns.stripplot(data=hand_df, x="Left - right handed", y=col,
                          color="black", alpha=0.2, size=2, ax=ax,
                          order=["left handed", "right handed"])
            ax.set_title(col, fontsize=10)
            ax.set_xlabel("")
            ax.set_xticklabels(["Vänster", "Höger"], rotation=15)

        fig.suptitle("H1a — Boxplots för signifikanta intressen", fontsize=13, y=1.02)
        plt.tight_layout()
        plt.savefig("plots/H1a_boxplots.png", dpi=150, bbox_inches="tight")
        plt.show()
        plt.close()


# ══════════════════════════════════════════════════════════════════════════════
# H1b — Kvinnor ogillar fenomen mer än män
# ══════════════════════════════════════════════════════════════════════════════

def test_h1b():
    women = df[df["Gender"] == "female"]
    men   = df[df["Gender"] == "male"]

    print("\n" + "=" * 60)
    print(f"H1b: Kvinnor ({len(women)}) vs Män ({len(men)})")
    print("=" * 60)

    # Testa alla kolumner — fokus på fobier men visa allt
    all_cols = PHOBIA_COLS + HOBBY_COLS + MUSIC_COLS
    results = []
    for col in all_cols:
        w = women[col].dropna().astype(float)
        m = men[col].dropna().astype(float)
        if len(w) > 5 and len(m) > 5:
            stat, p = stats.mannwhitneyu(w, m, alternative="greater")
            results.append({
                "Kolumn":       col,
                "Kvinnor (m)":  round(w.mean(), 2),
                "Män (m)":      round(m.mean(), 2),
                "Diff":         round(w.mean() - m.mean(), 2),
                "p-värde":      round(p, 4),
                "Signifikant":  "✓" if p < 0.05 else "",
                "Är fobia":     col in PHOBIA_COLS,
            })

    results_df = pd.DataFrame(results).sort_values("p-värde")
    sig = results_df[results_df["Signifikant"] == "✓"]
    sig_phobias = sig[sig["Är fobia"]]

    print(f"\nSignifikanta (p < 0.05, kvinnor > män): {len(sig)} av {len(results_df)}")
    print(f"Varav fobier: {len(sig_phobias)} av {len(PHOBIA_COLS)}\n")
    print(sig.drop(columns=["Är fobia"]).to_string(index=False))

    # ── Graf 3: Fobier — medelvärde kvinnor vs män ───────────────────────────
    phobia_data = results_df[results_df["Är fobia"]].sort_values("Diff", ascending=False)

    fig, ax = plt.subplots(figsize=(11, 5))
    x = np.arange(len(phobia_data))
    width = 0.35

    b1 = ax.bar(x - width / 2, phobia_data["Kvinnor (m)"], width,
                label="Kvinnor", color=sns.color_palette("muted")[3])
    b2 = ax.bar(x + width / 2, phobia_data["Män (m)"], width,
                label="Män",     color=sns.color_palette("muted")[0])

    ax.set_xticks(x)
    ax.set_xticklabels(phobia_data["Kolumn"], rotation=30, ha="right")
    ax.set_ylabel("Medelvärde (1–5)")
    ax.set_title("H1b — Fobier: Kvinnor vs Män\n(* = signifikant p < 0.05)", fontsize=13)
    ax.legend()
    ax.set_ylim(0, 5)

    # Markera signifikanta med stjärna
    for i, (_, row) in enumerate(phobia_data.iterrows()):
        if row["Signifikant"] == "✓":
            ax.text(i, max(row["Kvinnor (m)"], row["Män (m)"]) + 0.1,
                    "*", ha="center", fontsize=14, color="red")

    plt.tight_layout()
    plt.savefig("plots/H1b_fobier.png", dpi=150, bbox_inches="tight")
    plt.show()
    plt.close()

    # ── Graf 4: Top 15 signifikanta skillnader (alla kategorier) ─────────────
    top15 = sig.head(15).sort_values("Diff", ascending=True)

    fig, ax = plt.subplots(figsize=(10, 7))
    colors = [sns.color_palette("muted")[3] if d > 0 else sns.color_palette("muted")[0]
              for d in top15["Diff"]]
    ax.barh(top15["Kolumn"], top15["Diff"], color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Skillnad i medelvärde (Kvinnor − Män)")
    ax.set_title("H1b — Top 15 signifikanta skillnader\n(Kvinnor score högre → positiv diff)", fontsize=13)
    plt.tight_layout()
    plt.savefig("plots/H1b_top15_diff.png", dpi=150, bbox_inches="tight")
    plt.show()
    plt.close()

    # ── Graf 5: Boxplot för fobier ────────────────────────────────────────────
    gender_df = df[df["Gender"].isin(["female", "male"])]
    melted = gender_df[PHOBIA_COLS + ["Gender"]].melt(
        id_vars="Gender", var_name="Fobi", value_name="Score"
    )

    fig, ax = plt.subplots(figsize=(14, 5))
    sns.boxplot(data=melted, x="Fobi", y="Score", hue="Gender",
                palette={"female": sns.color_palette("muted")[3],
                         "male":   sns.color_palette("muted")[0]},
                ax=ax)
    ax.set_title("H1b — Fördelning av fobier per kön", fontsize=13)
    ax.set_xlabel("")
    ax.set_ylabel("Score (1–5)")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig("plots/H1b_boxplot_fobier.png", dpi=150, bbox_inches="tight")
    plt.show()
    plt.close()


# ── Kör allt ──────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    test_h1a()
    test_h1b()
    print("\nKlart! Grafer sparade i plots/")