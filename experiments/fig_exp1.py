"""Figure for experiment 1: results/exp1/finetune.json -> results/exp1/fig_exp1.{pdf,png}.

Fine-tuned ModernBERT-large with each head. Two panels sharing the model rows (no shared value axis):
vote NLL and split AUC, mean ± sd over seeds, main coding ("unclear" counts as not hate). Colors are slots 1-3 of the dataviz skill's validated
categorical palette.
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

DIR = Path(__file__).resolve().parents[1] / "results" / "exp1"
CODING = "unclear_is_no"
COLORS = {"text": "#2a78d6", "text + rater severity": "#eb6834"}
INK, MUTED, GRID = "#1a1a19", "#6b6a64", "#e4e3dc"


NAMES = {"majority": "Majority label", "soft": "Vote fraction", "betabin": "Beta-binomial",
         "probit": "Probit (μ, σ)", "soft+sev": "Vote fraction + severity", "probit+sev": "Probit (μ, σ) + severity"}


def rows():
    """Fine-tuned encoder (finetune.json); exp1 and exp1b's frozen-embedding numbers stay in the tables."""
    runs = json.loads((DIR / "finetune.json").read_text())["runs"]
    return pd.DataFrame([{"model": NAMES[r["head"]],
                          "group": "text + rater severity" if r["head"].endswith("+sev") else "text",
                          "seed": r["seed"], "nll": r["all"]["nll"], "split_auc": r["all"]["split_auc"]}
                         for r in runs if r["coding"] == CODING])


def main():
    df = rows()
    n_seeds = df.seed.nunique()
    order = list(dict.fromkeys(df.model))[::-1]  # first model on top
    g = df.groupby("model").agg(group=("group", "first"), nll=("nll", "mean"), nll_sd=("nll", "std"),
                                auc=("split_auc", "mean"), auc_sd=("split_auc", "std")).loc[order]

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": INK})
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True, gridspec_kw={"wspace": 0.08})
    for ax, (col, sd, title) in zip(axes, [("nll", "nll_sd", "Held-out vote NLL per vote (lower is better)"),
                                           ("auc", "auc_sd", "AUC for flagging split comments (higher is better)")]):
        for i, (name, r) in enumerate(g.iterrows()):
            c = COLORS[r.group]
            ax.hlines(i, r[col] - r[sd], r[col] + r[sd], color=c, lw=2, capstyle="round")
            ax.plot(r[col], i, "o", ms=7, color=c, mec="white", mew=1.5, zorder=3)
        ax.set_title(title, fontsize=9, color=INK, loc="left")
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(range(len(g)), g.index)
    handles = [plt.Line2D([], [], marker="o", ls="", color=c, ms=6, label=l) for l, c in COLORS.items()]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.55, -0.06))
    fig.text(0.01, 1.0, "Measuring Hate Speech, fine-tuned ModernBERT-large: test comments with 3+ raters, "
             f"mean ± sd over {n_seeds} splits",
             color=MUTED, fontsize=8, va="bottom")
    for ext in ("pdf", "png"):
        fig.savefig(DIR / f"fig_exp1.{ext}", bbox_inches="tight", dpi=200)
    print("wrote", DIR / "fig_exp1.pdf")


if __name__ == "__main__":
    main()
