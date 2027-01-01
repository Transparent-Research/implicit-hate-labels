"""The precedent forms as arms of the joint model, scored side by side (NEXT.md "The paper and its positioning", items
1a and 1b): on MHS, D3CODE and Wikipedia Talk attack, the saved checkpoints of

    rater_scalar+comment      the joint model: each edge's weight gated by the rater's axis, exp(z_j . M h_e)
    matchbox+comment          Matchbox's item trait: the axis reads the summed edges linearly, no per-edge gating
    axis_x_only+comment       the axis reads the non-edge features only
    rater_threshold+comment   a threshold and no axis
    no_rater+comment          neither threshold nor axis
    no_edges+comment          a threshold and an axis, the graph's edges dropped

each scored per test comment (vote NLL per rating, the comment's votes together, as every table here) and paired
against the joint model with a bootstrap over comments pooled across seeds (J.pooled_paired_ci).

    uv run python experiments/precedent_arms.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

import joint_rater_edges as J  # noqa: E402
from ihl.device import pick_device  # noqa: E402

OUT = ROOT / "results" / "exp5" / "precedent_arms.json"
REF = "rater_scalar+comment"
ARMS = (REF, "matchbox+comment", "axis_x_only+comment", "rater_threshold+comment", "no_rater+comment", "no_edges+comment")
SEEDS = range(5)


def percomment_from_checkpoint(path, d, device):
    model, cfg, dm = J.load_checkpoint(path, d, device)
    sp = J.rating_splits(dm, int(path.stem.rsplit("seed", 1)[1]))
    with torch.no_grad():
        g = J.grouped_eval(model, dm, sp["te"], J.item_weights(cfg, device, dm["items"].shape[1]))
    return pd.Series(g["vote"] / g["counts"], index=g["comments"])


def corpus_series(name, device):
    out = {}
    if name == "attack":
        import joint_wikitalk as W
        for arm in ARMS:
            for s in SEEDS:
                p = W.WORK / f"attack_{arm}_seed{s}_percomment.npz"
                if p.exists():
                    z = np.load(p)
                    out.setdefault(arm, {})[s] = pd.Series(z["vote"], index=z["comments"])
        return out
    if name == "mhs":
        d, folder = J.load_data(device), J.JOINT
    else:
        import joint_d3code as D
        d, folder = D.load_data(device), D.WORK
    for arm in ARMS:
        for s in SEEDS:
            p = folder / f"{arm}_seed{s}.pt"
            if p.exists() and J.cfg_path(p).exists():
                out.setdefault(arm, {})[s] = percomment_from_checkpoint(p, d, device)
    return out


def main():
    device = pick_device()
    res = {}
    for name in ("mhs", "d3code", "attack"):
        pcs = corpus_series(name, device)
        table = {a: {"vote_nll": float(np.mean([v.mean() for v in pcs[a].values()])), "per_seed": [float(pcs[a][s].mean()) for s in sorted(pcs[a])]}
                 for a in pcs}
        paired = {}
        for a in pcs:
            if a == REF or REF not in pcs:
                continue
            common = [s for s in pcs[a] if s in pcs[REF]]
            paired[a] = J.pooled_paired_ci([(pcs[a][s] - pcs[REF][s].reindex(pcs[a][s].index)).dropna() for s in common])
            paired[a]["seeds"] = common
        res[name] = {"table": table, "paired_vs_joint": paired}
        print(f"\n{name}")
        for a, t in sorted(table.items(), key=lambda kv: kv[1]["vote_nll"]):
            ci = paired.get(a)
            print(f"  {a:26} {t['vote_nll']:.4f}" + (f"   minus joint {ci['mean']:+.4f} [{ci['lo']:+.4f}, {ci['hi']:+.4f}] ({len(ci['seeds'])} seeds)" if ci else ""))
    OUT.write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
