"""Step 6: two README charts, every number computed from the database and the out-of-fold predictions.

Run: python -m src.make_charts   (writes docs/images/*.png at 200 dpi)
"""
from pathlib import Path

import duckdb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import average_precision_score, precision_recall_curve

from src.model import load, oof_predictions
from src.pipeline import DB

OUT = Path(__file__).resolve().parent.parent / "docs" / "images"
MAIN, GREY, DARK = "#1f5aa6", "#b5b9c0", "#2b2f36"
plt.rcParams.update({"font.size": 11, "axes.edgecolor": GREY, "axes.labelcolor": DARK, "text.color": DARK,
                     "xtick.color": DARK, "ytick.color": DARK, "axes.spines.top": False, "axes.spines.right": False})


def bars(ax, labels, rates, highlight):
    ax.bar(labels, rates, color=[MAIN if i == highlight else GREY for i in range(len(rates))], width=0.6)
    for i, r in enumerate(rates):
        ax.text(i, r + 0.007, f"{r:.1%}", ha="center", va="bottom", fontweight="bold")
    ax.spines["left"].set_visible(False)
    ax.tick_params(left=False)


def drivers(path):
    con = duckdb.connect(str(DB), read_only=True)
    overall = con.execute("SELECT avg(attrition) FROM features").fetchone()[0]
    ot = dict(con.execute("SELECT overtime, avg(attrition) FROM features GROUP BY overtime").fetchall())
    ten = con.execute("SELECT tenure_band, avg(attrition) FROM features "
                      "GROUP BY tenure_band ORDER BY min(years_at_company)").fetchall()
    t_lab, t_rate = [t for t, _ in ten], [r for _, r in ten]
    assert all(a > b for a, b in zip(t_rate, t_rate[1:])), "tenure title says attrition falls; data no longer agrees"

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)
    bars(a1, ["No overtime", "Overtime"], [ot[False], ot[True]], highlight=1)
    bars(a2, [f"{t} yrs" for t in t_lab], t_rate, highlight=0)
    a1.set_title(f"Overtime workers leave\n{ot[True] / ot[False]:.1f}x as often", loc="left", fontweight="bold")
    a2.set_title(f"Attrition falls with tenure:\n{t_rate[0]:.0%} in year 0-1, {t_rate[-1]:.0%} at 10+", loc="left",
                 fontweight="bold")
    a1.set_ylabel("Attrition rate")
    a1.set_ylim(0, max(ot[True], t_rate[0]) * 1.18)
    a1.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    fig.tight_layout()  # positions are final now, so the line can span both panels and the gap between them
    to_fig = matplotlib.transforms.blended_transform_factory(fig.transFigure, a1.transData)  # x: figure, y: data
    x0, x1 = a1.get_position().x0, a2.get_position().x1
    fig.add_artist(matplotlib.lines.Line2D([x0, x1], [overall, overall], transform=to_fig, color=DARK, ls="--", lw=1))
    fig.text(x1, overall + 0.006, f"overall {overall:.1%}", transform=to_fig, ha="right", va="bottom", fontsize=9)
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)


def precision_recall(path):
    y, preds = oof_predictions(load())
    base = y.mean()
    ap = {k: average_precision_score(y, p) for k, p in preds.items()}
    assert ap["logistic"] > ap["gradient_boosting"], "title says logistic leads; data no longer agrees"
    names = {"logistic": "Logistic regression", "gradient_boosting": "Gradient boosting"}
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    for k, color, z in (("logistic", MAIN, 3), ("gradient_boosting", GREY, 2)):  # logistic first in the legend
        pr, rc, _ = precision_recall_curve(y, preds[k])
        ax.plot(rc, pr, color=color, lw=2.2, zorder=z, label=f"{names[k]} (PR-AUC {ap[k]:.2f})")
    ax.axhline(base, color=DARK, ls="--", lw=1, label=f"Random baseline ({base:.2f})")
    ax.set(xlabel="Recall (share of leavers found)", ylabel="Precision (share of flagged who leave)",
           xlim=(0, 1), ylim=(0, 1.02))
    ax.set_title(f"Logistic regression leads: PR-AUC {ap['logistic']:.2f} vs {ap['gradient_boosting']:.2f}"
                 f" for boosting\n(random: {base:.2f}), out-of-fold", loc="left", fontweight="bold", fontsize=11)
    ax.legend(loc="upper right", frameon=False)
    ax.grid(axis="y", color="#e6e8eb")
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)
    return ap, base


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    drivers(OUT / "attrition_drivers.png")
    print("pooled out-of-fold PR-AUC, random baseline:", precision_recall(OUT / "precision_recall.png"))
