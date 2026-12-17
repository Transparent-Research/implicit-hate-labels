"""Tables for experiment 1: results/exp1/results.json -> results/exp1/summary.md (mean ± sd over seeds)."""

import json
from pathlib import Path

import pandas as pd

from ihl.mhs import CODINGS, FOCUS_GROUPS

DIR = Path(__file__).resolve().parents[1] / "results" / "exp1"
METRICS = {"nll": "NLL per vote ↓", "ece": "ECE ↓", "split_auc": "split AUC ↑", "spread_rho": "spread ρ ↑"}


def frame(runs):
    return pd.DataFrame([{"coding": r["coding"], "seed": r["seed"], "head": r["head"], "scope": s, **r[s]}
                         for r in runs for s in ("all", *FOCUS_GROUPS)])


def table(df, scopes, metrics):
    g = df.groupby(["scope", "head"], sort=False)
    lines = ["| scope | head | n | " + " | ".join(METRICS[x] for x in metrics) + " |",
             "|---|---|---|" + "---|" * len(metrics)]
    for (scope, head), d in g:
        if scope not in scopes:
            continue
        cells = [f"{d[x].mean():.3f} ± {d[x].std():.3f}" for x in metrics]
        lines.append(f"| {scope} | {head} | {d.n.mean():.0f} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    data = json.loads((DIR / "results.json").read_text())
    df = frame(data["runs"])
    out = ["# Experiment 1 results", "", f"Run metadata: `{json.dumps(data['meta'])}`", ""]
    for coding in CODINGS:
        d = df[df.coding == coding]
        nll = d[d.scope == "all"].pivot_table(index="seed", columns="head", values="nll")
        best = nll.idxmin(axis=1).value_counts().to_dict()
        out += [f"## {coding}", "", f"Test comments with three or more raters; {d.seed.nunique()} seeds.",
                f"Lowest NLL by seed: {best}.", "",
                table(d, ["all"], list(METRICS)), "", "By focus group (comments most raters tagged):", "",
                table(d, list(FOCUS_GROUPS), ["nll", "split_auc", "spread_rho"]), ""]
    lin = DIR / "results_linear.json"
    if lin.exists():
        d = frame(json.loads(lin.read_text())["runs"])
        d = d[d.coding == "unclear_is_no"]
        out += ["## Linear heads on frozen embeddings (unclear_is_no)", "",
                f"No hidden layer: each head is linear in the embedding; {d.seed.nunique()} seeds. "
                "Severity variants are in severity_linear.md.", "",
                table(d, ["all"], list(METRICS)), ""]
    ft = DIR / "finetune.json"
    if ft.exists():
        f = json.loads(ft.read_text())
        d = frame(f["runs"])
        out += ["## Fine-tuned encoder (unclear_is_no)", "",
                f"ModernBERT-large fine-tuned end to end per head; {d.seed.nunique()} seeds. The +sev heads add "
                "leak-free rater severity and are scored given each comment's actual raters; their ECE uses "
                "the vote fraction for an average rater (severity 0).", "",
                f"Run metadata: `{json.dumps(f['meta'])}`", "",
                table(d, ["all"], list(METRICS)), "", "By focus group:", "",
                table(d, list(FOCUS_GROUPS), ["nll", "split_auc", "spread_rho"]), ""]
    (DIR / "summary.md").write_text("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    main()
