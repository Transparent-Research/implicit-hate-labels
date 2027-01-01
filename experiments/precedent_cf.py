"""The rating-only reader against the graph, on comments the model has seen (NEXT.md "The paper and its positioning",
item 1e).

Collaborative filtering scores an item from its own ratings: a latent intercept and vector per comment, read by each
rater's axis (Welinder et al. 2010, OrdRec, ordinal matrix factorization). The protocol of every other table here
holds out whole comments, where such a model has nothing to read, so this one holds out ratings within comments:
for each comment with at least MIN_RATINGS ratings, a fifth of its ratings is test and a tenth validation, the rest
training; comments with fewer ratings train only. Three arms, each with a threshold and one axis per rater and the
comment draw:

    cf          the comment enters only through its latent intercept and vector (no graph, no features)
    graph       the joint model (rater_scalar+comment): the graph, each edge gated by the rater's axis
    graph+cf    the joint model plus the latent terms: the graph as a term beside collaborative filtering (RLFM, CTR)

The latent terms' penalty is chosen on validation averaged over the seeds. Scored as every other table: vote NLL per
rating averaged per test comment, the comment's test votes scored together.

    uv run python experiments/precedent_cf.py fit --corpus d3code
    uv run python experiments/precedent_cf.py report --corpus d3code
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

WORK = ROOT / "outputs" / "precedent_cf"
OUT = ROOT / "results" / "exp5" / "precedent_cf.json"
MIN_RATINGS = {"mhs": 4, "d3code": 5, "attack": 5}
BASE = J.CONFIGS["rater_scalar+comment"]
ARMS = {"cf": {**BASE, "use_edges": False, "zero_x": True, "item_latent": True},
        "graph": dict(BASE),
        "graph+cf": {**BASE, "item_latent": True}}
LAM_ITEM = (3.0, 30.0)


def corpus(name, device):
    """(data, config adjustments, builder) for a corpus, as its own driver fits it."""
    if name == "mhs":
        return J.load_data(device), {}, lambda seed: None
    if name == "d3code":
        import joint_d3code as D
        d = D.load_data(device)
        cfg = json.loads(J.cfg_path(D.WORK / "rater_scalar+comment_seed0.pt").read_text())   # the tuned priors (lam_b 1)
        return D.with_demog(d, {**J.DEFAULTS, **D.CONFIGS["rater_scalar+comment"]}), {k: cfg[k] for k in ("lam_z", "lam_b")}, lambda seed: None
    import joint_wikitalk as W
    d = W.load_data("attack", device)
    pri = W.priors_for("attack", "rater_scalar+comment", dict(J.DEFAULTS))
    return d, {"lam_b": pri["lam_b"], "lam_z": pri["lam_z"]}, lambda seed: W.init_cuts_builder(d, seed)


def within_comment_splits(d, seed, min_ratings):
    rng = np.random.default_rng(2000 + seed)
    rc = d["rating_c"].cpu().numpy()
    order = np.argsort(rc, kind="stable")
    comments, start, counts = np.unique(rc[order], return_index=True, return_counts=True)
    tr, va, te = [], [], []
    for c, s, n in zip(comments, start, counts):
        idx = order[s: s + n]
        if n < min_ratings:
            tr.append(idx); continue
        idx = rng.permutation(idx)
        n_te, n_va = max(1, round(0.2 * n)), max(1, round(0.1 * n))
        te.append(idx[:n_te]); va.append(idx[n_te: n_te + n_va]); tr.append(idx[n_te + n_va:])
    te = np.sort(np.concatenate(te))
    return {"tr": np.sort(np.concatenate(tr)), "va": np.sort(np.concatenate(va)), "te": te, "te_comments": np.unique(rc[te]),
            "te_held": np.array([], int), "held_raters": np.array([], int)}


def run(args, d, adj, builder, arm, lam_item, seed, device, res):
    key = f"{arm}|{lam_item}|{seed}"
    stem = WORK / f"{args.corpus}_{arm}_lam{lam_item}_seed{seed}"
    pc_path, rec_path = Path(f"{stem}_percomment.npz"), Path(f"{stem}.json")
    if rec_path.exists() and pc_path.exists() and not args.force:
        res["runs"][key] = json.loads(rec_path.read_text())
        return res["runs"][key]
    cfg = {**J.DEFAULTS, **ARMS[arm], **adj, "lam_item": lam_item}
    sp = within_comment_splits(d, seed, MIN_RATINGS[args.corpus])
    model, r, _ = J.fit(cfg, d, seed, device, lr=cfg["lr"], verbose=args.verbose, builder=builder(seed), splits=sp)
    dd = J.zero_x(d) if cfg.get("zero_x") else d
    with torch.no_grad():
        g = J.grouped_eval(model, dd, sp["te"], J.item_weights(cfg, device, d["items"].shape[1]))
    np.savez(pc_path, comments=g["comments"], vote=g["vote"] / g["counts"])
    res["runs"][key] = {"arm": arm, "lam_item": lam_item, "seed": seed, "cfg": cfg, **r}
    rec_path.write_text(json.dumps(res["runs"][key], indent=1, default=float))
    print(f"{args.corpus} {arm} lam_item {lam_item} seed {seed}: val {r['val']['vote_nll_per_rating']:.4f} test vote nll {r['test']['vote_nll']:.4f} "
          f"rating auc {r['test']['rating_auc']:.4f} epoch {r['best_epoch']} ({r['minutes']} min)", flush=True)
    return res["runs"][key]


def cmd_fit(args):
    device = pick_device()
    d, adj, builder = corpus(args.corpus, device)
    WORK.mkdir(parents=True, exist_ok=True)
    res = {"meta": {"min_ratings": MIN_RATINGS[args.corpus], **describe(device)}, "runs": {}, "choice": {}}
    for arm in ARMS:
        lams = LAM_ITEM if ARMS[arm].get("item_latent") else (0.0,)
        val = {}
        for lam in lams:
            rs = [run(args, d, adj, builder, arm, lam, s, device, res) for s in range(args.seeds)]
            val[lam] = float(np.mean([r["val"]["vote_nll_per_rating"] for r in rs]))
        res["choice"][arm] = min(val, key=val.get)
    write_corpus(args.corpus, res)


def write_corpus(corpus, res):
    """The corpus's entry only, read back and merged, since the corpora are fitted in parallel processes."""
    allres = json.loads(OUT.read_text()) if OUT.exists() else {}
    allres[corpus] = res
    OUT.write_text(json.dumps(allres, indent=1, default=float))


def cmd_report(args):
    allres = json.loads(OUT.read_text())
    res = allres[args.corpus]
    pcs, table = {}, {}
    for arm, lam in res["choice"].items():
        rs = [r for r in res["runs"].values() if r["arm"] == arm and r["lam_item"] == lam]
        table[arm] = {"lam_item": lam, "vote_nll": float(np.mean([r["test"]["vote_nll"] for r in rs])),
                      "rating_auc": float(np.mean([r["test"]["rating_auc"] for r in rs])), "seeds": len(rs)}
        for r in rs:
            z = np.load(WORK / f"{args.corpus}_{arm}_lam{lam}_seed{r['seed']}_percomment.npz")
            pcs.setdefault(arm, {})[r["seed"]] = pd.Series(z["vote"], index=z["comments"])
    paired = {}
    for a, b in (("graph", "cf"), ("graph+cf", "cf"), ("graph+cf", "graph")):
        if a in pcs and b in pcs:
            paired[f"{a} minus {b}"] = J.pooled_paired_ci([(pcs[a][s] - pcs[b][s].reindex(pcs[a][s].index)).dropna() for s in pcs[a] if s in pcs[b]])
    res["report"] = {"table": table, "paired": paired}
    write_corpus(args.corpus, res)
    print(f"{args.corpus} (comments with {res['meta']['min_ratings']}+ ratings; a fifth of each comment's ratings held out)")
    for a, t in sorted(table.items(), key=lambda kv: kv[1]["vote_nll"]):
        print(f"  {a:10} lam_item {t['lam_item']:>5}  vote nll {t['vote_nll']:.4f}  rating auc {t['rating_auc']:.4f}  ({t['seeds']} seeds)")
    for k, v in paired.items():
        print(f"  {k:24} {v}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("fit"); p.add_argument("--corpus", required=True, choices=list(MIN_RATINGS)); p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--force", action="store_true"); p.add_argument("--verbose", action="store_true"); p.set_defaults(fn=cmd_fit)
    p = sub.add_parser("report"); p.add_argument("--corpus", required=True, choices=list(MIN_RATINGS)); p.set_defaults(fn=cmd_report)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
