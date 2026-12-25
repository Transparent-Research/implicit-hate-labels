"""Does the MHS raters' expected vote add to the Latent Hatred classifier? The joint rater-edge model fitted on
Measuring Hate Speech (joint_rater_edges.py, no Latent Hatred label) gives each Latent Hatred post the MHS rater
population's expected hate vote from its graph; that vote joins the text + graph stack of the 80/10/10 protocol
(stack_lib), fitted on the validation posts as the other parts are. Three seeds, both text sources (the fine-tune
and the multi-task head), paired bootstrap on the test posts. Writes results/exp5/joint_lh_stack.json.

    uv run python experiments/joint_lh_stack.py [--sources rater_scalar,no_edges]
    uv run python experiments/joint_lh_stack.py --sources d3code:rater_scalar+hard_edges --out results/exp5/joint_lh_stack_d3code.json
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from stack_lib import combine, corpus, pairs, scores, splits, text_preds, xgb_all

from ihl.device import pick_device

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "exp5" / "joint_lh_stack.json"
JOINT = ROOT / "outputs" / "joint"


def d3code_votes(config, seed, df_ids):
    """The D3CODE raters' expected offensive vote on each Latent Hatred graph (joint_d3code.py, MAP raters)."""
    path = ROOT / "outputs" / "joint_d3code" / f"p_lh_map_{config}_seed{seed}.npy"
    if not path.exists():
        import joint_d3code as D
        import joint_rater_edges as J
        device = pick_device()
        d, dm = D.load_data(device), J.load_data(device)
        lh = dm["lh"]
        assert lh["ids"] == list(df_ids), "Latent Hatred post order differs from the joint data"
        model, dd, _ = D.model_for(config, seed, d, device)
        model.text = None
        side = {**dd, "x": d["lh_x_in_d3_scale"].to(device), "edge_node": lh["edge_node"].to(device), "edge_rel": lh["edge_rel"].to(device),
                "edge_cat": lh["edge_cat"].to(device), "rel": dm["rel"], "text": None}
        np.save(path, J.population_p_yes(model, side, np.arange(len(lh["ids"])), device))
    return np.load(path)


def mhs_votes(source, seed, df_ids):
    if source.startswith("d3code:"):
        return d3code_votes(source.split(":", 1)[1], seed, df_ids)
    path = JOINT / f"p_lh_map_{source}_seed{seed}.npy"
    if not path.exists():
        import joint_rater_edges as J
        device = pick_device()
        d = J.load_data(device)
        lh = d["lh"]
        assert lh["ids"] == list(df_ids), "Latent Hatred post order differs from the joint data"
        dl = {**d, "x": lh["x"].to(device), "edge_node": lh["edge_node"].to(device), "edge_rel": lh["edge_rel"].to(device),
              "edge_cat": lh["edge_cat"].to(device), "text": None}
        model = J.build({**J.DEFAULTS, **J.CONFIGS[source]}, d, device)
        model.load_state_dict(torch.load(JOINT / f"{source}_seed{seed}.pt")); model.eval(); model.text = None
        np.save(path, J.population_p_yes(model, dl, np.arange(len(lh["ids"])), device))
    return np.load(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", default="rater_scalar,no_edges")
    ap.add_argument("--mhs-seed", type=int, default=0)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--out", default=None, help="results file (default results/exp5/joint_lh_stack.json)")
    args = ap.parse_args()
    device = pick_device()
    xdev = "cuda" if device.type == "cuda" else "cpu"
    df, X, feats, has_graph = corpus()
    y = df.y.to_numpy()
    mhs = {s: mhs_votes(s, args.mhs_seed, df.id) for s in args.sources.split(",")}
    runs = []
    for seed in range(args.seeds):
        tr, va, te = splits(y, seed)
        p_g, _ = xgb_all(X[tr], y[tr], X[va], y[va], X, seed, xdev)
        texts = {"finetune": text_preds(seed),
                 "multitask": pd.read_parquet(ROOT / "outputs" / "preds" / f"multitask_80_10_10_seed{seed}.parquet").reindex(df.id).p_label.to_numpy()}
        models = {}
        for tname, pt in texts.items():
            models[f"{tname}+graph"], _ = combine([pt, p_g], va, y)
            for s, pm in mhs.items():
                models[f"{tname}+graph+mhs:{s}"], w = combine([pt, p_g, pm], va, y)
                models[f"{tname}+mhs:{s}"], _ = combine([pt, pm], va, y)
            models[f"{tname}_recal"], _ = combine([pt], va, y)
        for s, pm in mhs.items():
            models[f"mhs:{s} alone"] = pm
        pr = [(f"{t}+graph", f"{t}+graph+mhs:{s}") for t in texts for s in mhs] + [(f"{t}_recal", f"{t}+mhs:{s}") for t in texts for s in mhs]
        sc = scores(models, te, y)
        runs.append({"seed": seed, "scores": sc, "pairs": pairs(models, pr, te, y)})
        print(f"seed {seed}:")
        for k, v in sc.items():
            print(f"  {k:36} macro-F1 {100 * v['macro_f1']:.1f}  AUC {v['auc']:.4f}")
        for k, v in runs[-1]["pairs"].items():
            print(f"  {k:60} AUC {v['auc']['mean']:+.4f} [{v['auc']['lo']:+.4f}, {v['auc']['hi']:+.4f}]")
    names = runs[0]["scores"].keys()
    summary = {k: {"macro_f1": float(np.mean([r["scores"][k]["macro_f1"] for r in runs])), "macro_f1_sd": float(np.std([r["scores"][k]["macro_f1"] for r in runs], ddof=1)),
                   "auc": float(np.mean([r["scores"][k]["auc"] for r in runs]))} for k in names}
    print("mean over seeds:")
    for k, v in summary.items():
        print(f"  {k:36} macro-F1 {100 * v['macro_f1']:.1f} ({100 * v['macro_f1_sd']:.1f})  AUC {v['auc']:.4f}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out = OUT if args.out is None else Path(args.out)
    out.write_text(json.dumps({"mhs_seed": args.mhs_seed, "sources": list(mhs), "runs": runs, "summary": summary}, indent=1))


if __name__ == "__main__":
    main()
