"""Exploratory data analysis: where does late payment concentrate?

Run:  python src/eda.py
"""
import matplotlib.pyplot as plt
import pandas as pd

from config import DATA_CLEAN, FIGURES, ensure_dirs
from features import TARGET, build_model_table

NAVY, BLUE, LIGHT = "#1F2A44", "#4C78B5", "#B8C4DA"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 9})


def rate_bar(ax, df, col, title, order=None, color=BLUE, rotate=0):
    r = df.groupby(col)[TARGET].agg(["mean", "count"])
    if order:
        r = r.loc[order]
    bars = ax.bar(r.index.astype(str), r["mean"] * 100, color=color)
    ax.axhline(df[TARGET].mean() * 100, ls=":", color="grey", lw=1)
    ax.set(title=title, ylabel="Late rate (%)")
    ax.tick_params(axis="x", rotation=rotate)
    for b, n in zip(bars, r["count"]):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.4, f"n={n:,}",
                ha="center", fontsize=7, color="grey")


def main():
    ensure_dirs()
    df = build_model_table()
    inv = pd.read_csv(DATA_CLEAN / "clean_invoices.csv")
    inv = inv[inv.label_reliable == 1]

    fig, ax = plt.subplots(2, 3, figsize=(13, 7))
    rate_bar(ax[0, 0], df, "term_index", "Late rate by term (1-3: 2023/24, 4-6: 2024/25)", color=NAVY)
    rate_bar(ax[0, 1], df.assign(h=df.prior_late_count.clip(upper=3).map(
        {0: "0", 1: "1", 2: "2", 3: "3+"})), "h", "Late rate by number of EARLIER late invoices")
    rate_bar(ax[0, 2], df, "school_tier", "Late rate by school tier")
    rate_bar(ax[1, 0], df, "preferred_method", "Late rate by usual payment method", rotate=20)
    rate_bar(ax[1, 1], df, "level_group", "Late rate by level", rotate=10)
    d = inv.days_past_due.dropna()
    ax[1, 2].hist(d.clip(-20, 90), bins=55, color=LIGHT, edgecolor="white")
    ax[1, 2].axvline(14, color=NAVY, ls="--")
    ax[1, 2].text(16, ax[1, 2].get_ylim()[1] * 0.85, "late if\n> 14 days", fontsize=8, color=NAVY)
    ax[1, 2].set(title="Days from due date to full payment", xlabel="Days (clipped at -20 / 90)",
                 ylabel="Invoices")
    fig.suptitle("Synthetic school-fee data: exploratory analysis", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES / "eda_overview.png", dpi=150)
    print(df.groupby("preferred_method")[TARGET].mean().round(3))


if __name__ == "__main__":
    main()
