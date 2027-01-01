"""Surface linguistics against the graph, read by annotators described by their covariates (NEXT.md "The paper and its
positioning", item 1d).

Maurer, Linde and Lapesa (arXiv 2605.06318) model MHS and D3CODE labels with 327 surface linguistic features (elfen)
crossed with annotator demographics, random intercepts for annotators and items. Here the same structure is fitted in
the joint model's likelihood, so the item side is the only thing that changes between arms:

    item side       surface: x = the elfen features, no edges
                    graph:   x = the 16 non-edge graph features, plus the edges read linearly (Matchbox form)
                    both:    the two together
    annotator side  a free threshold b_j (around its demographics' mean), and z_j = A d_j from demographics alone (the
                    offsets pinned at zero by lam_z = 1e6): the feature x covariate interactions, rank 8
    item            the comment draw (comment_effect graph): an item intercept integrated out

The features come from data/surface/<corpus>_elfen.parquet (elfen 1.x, en_core_web_sm, without the NRC emotion
lexicons and WordNet, which need manual downloads), standardized and clipped at 5 sd. The reference is the joint
model (rater_scalar+comment: the graph, edges gated by a fitted axis, a fitted threshold), scored on the same test
comments. Ordinal fits on the GPU; five seeds.

    uv run python experiments/precedent_surface.py fit --corpus mhs
    uv run python experiments/precedent_surface.py report --corpus mhs
"""

from __future__ import annotations

import argparse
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
from ihl.device import describe, pick_device  # noqa: E402

SURFACE = ROOT / "data" / "surface"
WORK = ROOT / "outputs" / "precedent_surface"
OUT = ROOT / "results" / "exp5" / "precedent_surface.json"
COVARIATE_READER = {"d_z": 8, "lam_z": 1e6, "comment_effect": "graph", "rater_edges": "linear"}
ARMS = {"surface": {**COVARIATE_READER, "use_edges": False, "x": "surface"},
        "graph": {**COVARIATE_READER, "x": "graph"},
        "surface+graph": {**COVARIATE_READER, "x": "both"}}
REFERENCE = "rater_scalar+comment"


def corpus_data(corpus, device):
    """The corpus's joint-model data and its reference checkpoints' folder; D3CODE with every rater column."""
    if corpus == "mhs":
        return J.load_data(device), J.JOINT, J.DEFAULTS
    import joint_d3code as D
    d = D.load_data(device)
    return D.with_demog(d, {**J.DEFAULTS, **D.CONFIGS[REFERENCE]}), D.WORK, {**J.DEFAULTS, **reference_priors(D.WORK)}


def reference_priors(folder):
    """The reference's tuned priors (D3CODE's were set on validation, lam_b 1), so every arm shares them."""
    cfg = json.loads(J.cfg_path(folder / f"{REFERENCE}_seed0.pt").read_text())
    return {k: cfg[k] for k in ("lam_z", "lam_b")}


def surface_features(corpus, ids) -> np.ndarray:
    S = pd.read_parquet(SURFACE / f"{corpus}_elfen.parquet").set_index("id").reindex([str(i) for i in ids])
    assert not S.isna().all(axis=1).any(), "a comment without surface features"
    S = S.fillna(S.median()).astype(np.float64)
    S = S.loc[:, S.std() > 0]
    Z = ((S - S.mean()) / S.std()).clip(-5, 5)
    return Z.to_numpy(np.float32)


def with_x(d, arm, S):
    x = {"surface": S, "graph": d["x"], "both": torch.cat([d["x"], S], 1)}[ARMS[arm]["x"]]
    return {**d, "x": x}


def percomment(model, d, seed, weights):
    sp = J.rating_splits(d, seed)
    with torch.no_grad():
        g = J.grouped_eval(model, d, sp["te"], weights)
    return pd.Series(g["vote"] / g["counts"], index=g["comments"])


def cmd_fit(args):
    device = pick_device()
    d, ref_dir, defaults = corpus_data(args.corpus, device)
    S = torch.as_tensor(surface_features(args.corpus, d["ids"]), device=device)
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    task = res.setdefault(args.corpus, {"meta": {"n_surface": int(S.shape[1]), **describe(device)}, "runs": {}})
    WORK.mkdir(parents=True, exist_ok=True)
    for arm in args.arms.split(","):
        cfg = {**defaults, **{k: v for k, v in ARMS[arm].items() if k != "x"}}
        dd = with_x(d, arm, S)
        for seed in range(args.seeds):
            key = f"{arm}|{seed}"
            pc_path = WORK / f"{args.corpus}_{arm}_seed{seed}_percomment.npz"
            if key in task["runs"] and pc_path.exists() and not args.force:
                print(f"{args.corpus} {arm} seed {seed}: done"); continue
            model, r, _ = J.fit(cfg, dd, seed, device, lr=cfg["lr"], verbose=args.verbose)
            pc = percomment(model, dd, seed, J.item_weights(cfg, device, dd["items"].shape[1]))
            np.savez(pc_path, comments=pc.index.to_numpy(), vote=pc.to_numpy())
            task["runs"][key] = {"arm": arm, "seed": seed, "cfg": cfg, **r}
            t = r["test"]
            print(f"{args.corpus} {arm} seed {seed}: test vote nll {t['vote_nll']:.4f} rating auc {t['rating_auc']:.4f} epoch {r['best_epoch']} ({r['minutes']} min)", flush=True)
            write_corpus(args.corpus, task)
    # the reference's per-comment NLL from its saved checkpoints
    for seed in range(args.seeds):
        pc_path = WORK / f"{args.corpus}_{REFERENCE}_seed{seed}_percomment.npz"
        path = ref_dir / f"{REFERENCE}_seed{seed}.pt"
        if pc_path.exists() or not path.exists():
            continue
        model, cfg, dm = J.load_checkpoint(path, d, device)
        pc = percomment(model, dm, seed, J.item_weights(cfg, device, dm["items"].shape[1]))
        np.savez(pc_path, comments=pc.index.to_numpy(), vote=pc.to_numpy())


def write_corpus(corpus, task):
    """The corpus's entry only, read back and merged, since the corpora are fitted in parallel processes."""
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    res[corpus] = task
    OUT.write_text(json.dumps(res, indent=1, default=float))


def cmd_report(args):
    res = json.loads(OUT.read_text())
    task = res[args.corpus]
    names = list(ARMS) + [REFERENCE]
    pcs = {}
    for name in names:
        for seed in range(args.seeds):
            p = WORK / f"{args.corpus}_{name}_seed{seed}_percomment.npz"
            if p.exists():
                z = np.load(p)
                pcs.setdefault(name, {})[seed] = pd.Series(z["vote"], index=z["comments"])
    table = {n: {"vote_nll": float(np.mean([s.mean() for s in v.values()])), "seeds": len(v)} for n, v in pcs.items()}
    for n in ARMS:
        rs = [r for r in task["runs"].values() if r["arm"] == n]
        if rs:
            table[n]["rating_auc"] = float(np.mean([r["test"]["rating_auc"] for r in rs]))
    pairs = [("graph", "surface"), ("surface+graph", "surface"), ("surface+graph", "graph"), (REFERENCE, "graph"), (REFERENCE, "surface")]
    paired = {}
    for a, b in pairs:
        if a in pcs and b in pcs:
            diffs = [(pcs[a][s] - pcs[b][s].reindex(pcs[a][s].index)).dropna() for s in pcs[a] if s in pcs[b]]
            paired[f"{a} minus {b}"] = J.pooled_paired_ci(diffs)
    task["report"] = {"table": table, "paired": paired}
    write_corpus(args.corpus, task)
    print(f"{args.corpus}: {task['meta']['n_surface']} surface features")
    for n, t in sorted(table.items(), key=lambda kv: kv[1]["vote_nll"]):
        print(f"  {n:28} vote nll {t['vote_nll']:.4f}" + (f"  rating auc {t['rating_auc']:.4f}" if "rating_auc" in t else "") + f"  ({t['seeds']} seeds)")
    for k, v in paired.items():
        print(f"  {k:40} {v}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("fit"); p.add_argument("--corpus", required=True, choices=["mhs", "d3code"]); p.add_argument("--arms", default=",".join(ARMS))
    p.add_argument("--seeds", type=int, default=5); p.add_argument("--force", action="store_true"); p.add_argument("--verbose", action="store_true"); p.set_defaults(fn=cmd_fit)
    p = sub.add_parser("report"); p.add_argument("--corpus", required=True, choices=["mhs", "d3code"]); p.add_argument("--seeds", type=int, default=5)
    p.set_defaults(fn=cmd_report)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
