"""Canonical relations, the relation x target term and edge context in the MHS joint model (experiments 2 and 3 of
NEXT.md's relation-embeddings plan).

The joint model (ihl.joint, joint_rater_edges.py) reads every rating as an ordered probit of one utility that sums
the comment's edges, each with a continuous weight scaled per rater. Its edge embedding is tanh(node + relation PCA +
carriage/valence/type) over own edges, each edge on its own. Here that embedding is replaced by ihl.edgeset's
EdgeEncoder, everything else held fixed (one rater dimension, the comment effect read from the graph, the priors of
joint-rater-edges.md), one part at a time:

  base                    the joint model as reported (rater_scalar+comment), refitted here for pairing
  es_own                  the edge encoder with the same parts (node, phrase, carriage, valence, type), own edges only
  es_full                 + quoted speakers' edges and the source one-hot
  es_canon                + the canonical relation and family (relation_inventory.py)
  es_canon_only           node + canonical relation, no phrase embedding
  es_canon_bilinear       + the factorized relation x target term
  es_context              es_full + two attention layers over the comment's edges and a post token
  es_canon_bilinear_context

Five seeds of the 70/10/20 comment split; the headline is the vote NLL per rating averaged per test comment, the
comment's votes together (the booster's metric), paired over test comments against `base`. Per-comment scores go to
outputs/joint/relation_joint/<config>_seed<k>.npz; results to results/exp6/relation_joint.json.

    uv run python experiments/relation_joint.py data
    uv run python experiments/relation_joint.py fit --configs base,es_own,es_full,es_context [--seeds 5]
    uv run python experiments/relation_joint.py compare
    uv run python experiments/relation_joint.py weights --config es_canon_bilinear   # learned weight per canonical relation
    uv run python experiments/relation_joint.py --corpus d3code data | fit | compare  # the same on D3CODE (offensiveness)
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
import edge_data  # noqa: E402
import joint_rater_edges as J  # noqa: E402

from ihl.device import describe, pick_device  # noqa: E402
from ihl.edgeset import EdgeEncoder  # noqa: E402
from ihl.joint import JointModel  # noqa: E402

WORK = ROOT / "outputs" / "joint" / "relation_joint"
ES = WORK / "mhs_edgeset.pt"
OUT = ROOT / "results" / "exp6" / "relation_joint.json"
BASE = {**J.DEFAULTS, **J.CONFIGS["rater_scalar+comment"]}
CORPUS = "mhs"


def setup(corpus):
    """MHS (the default) or D3CODE (joint_d3code.py's data and priors: lam_b 1, as chosen there on validation)."""
    global WORK, ES, OUT, BASE, CORPUS
    CORPUS = corpus
    if corpus == "d3code":
        WORK = ROOT / "outputs" / "joint_d3code" / "relation_joint"
        ES = WORK / "d3code_edgeset.pt"
        OUT = ROOT / "results" / "exp6" / "relation_joint_d3code.json"
        BASE = {**J.DEFAULTS, **J.CONFIGS["rater_scalar+comment"], "lam_b": 1.0}


def base_data(device):
    if CORPUS == "d3code":
        import joint_d3code as D
        return D.load_data(device)
    return J.load_data(device)
CONFIGS = {
    "base": {},
    "es_own": {"encoder": {"own_only": True}},
    "es_full": {"encoder": {}},
    "es_canon": {"encoder": {"use_canon": True}},
    "es_canon_only": {"encoder": {"use_canon": True, "use_phrase": False}},
    "es_canon_bilinear": {"encoder": {"use_canon": True, "bilinear": 16}},
    "es_context": {"encoder": {"context": 2}},
    "es_canon_bilinear_context": {"encoder": {"use_canon": True, "bilinear": 16, "context": 2}},
    "es_canon_context": {"encoder": {"use_canon": True, "context": 2}},
    # which part carries the edge weight: the target node alone, the phrase alone, neither
    "es_node_only": {"encoder": {"use_phrase": False}},
    "es_phrase_only": {"encoder": {"use_node": False}},
    "es_types_only": {"encoder": {"use_node": False, "use_phrase": False}},
    "es_canon_no_node": {"encoder": {"use_canon": True, "use_phrase": False, "use_node": False}},
    # the relation phrases through a sentence-embedding model in place of ModernBERT-large's mean pool
    "es_full_e5": {"encoder": {}, "phrase_model": "e5"},
    # the phrase encoder fine-tuned through the ratings (ModernBERT-base, lr 2e-5), with and without canonical relations
    "es_full_ft": {"encoder": {"phrase_ft": True}},
    "es_canon_ft": {"encoder": {"use_canon": True, "phrase_ft": True}},
    "es_canon_e5": {"encoder": {"use_canon": True}, "phrase_model": "e5"},
}
ENC = {"use_node": True, "use_phrase": True, "use_canon": False, "bilinear": 0, "context": 0, "own_only": False, "dropout": 0.0,
       "phrase_ft": False}


def cmd_data(args):
    if CORPUS == "d3code":
        import joint_d3code as D
        d = torch.load(D.DATA, weights_only=False)
    else:
        d = torch.load(J.DATA, weights_only=False)
    ids = [str(i) for i in d["ids"]]
    out = {}
    for own in (True, False):
        T = edge_data.tables(CORPUS, ids, own_only=own)
        print(f"own_only={own}: {json.dumps(edge_data.describe_tables(T))}", flush=True)
        out[own] = {k: torch.as_tensor(v) for k, v in T.items() if k != "n_edges"}
    rels, fams, _, _, gloss = edge_data.canon_tables()
    _, Z = edge_data.phrases()
    WORK.mkdir(parents=True, exist_ok=True)
    torch.save({"tables": out, "Z": torch.as_tensor(Z), "rels": rels, "fams": fams, "gloss": gloss, "nodes": edge_data.nodes()}, ES)
    print(f"wrote {ES}: {len(rels)} canonical relations, {len(fams)} families")


def load(device, own_only):
    d = base_data(device)
    es = torch.load(ES, weights_only=False)
    d["es"] = {k: v.to(device) for k, v in es["tables"][own_only].items()}
    d["es"]["Z"] = es["Z"].to(device)
    d["es_meta"] = {k: es[k] for k in ("rels", "fams", "gloss", "nodes")}
    return d


def canon_init(d):
    gloss = d["es_meta"]["gloss"]
    if not gloss:
        return None
    from ihl.embed import embed
    G = embed(gloss, max_length=64)
    return torch.as_tensor((G - G.mean(0)) / (G.std(0) + 1e-6), dtype=torch.float32)


def builder(cfg, d, device):
    enc_cfg = cfg.get("encoder")
    if enc_cfg is None:
        return J.build(cfg, d, device)
    e = {**ENC, **enc_cfg}
    if e["use_canon"] and not d["es_meta"]["rels"]:
        raise SystemExit("no relation inventory in the edge tables: relation_inventory.py export, then relation_joint.py data")
    pe = None
    if e["phrase_ft"]:
        from ihl.edgeset import PhraseEncoder
        ph, _ = edge_data.phrases()
        pe = PhraseEncoder(ph[: len(d["es"]["Z"])], edge_data.D_REL)
    enc = EdgeEncoder(n_nodes=len(d["es_meta"]["nodes"]), d_rel=edge_data.D_REL, n_canon=len(d["es_meta"]["rels"]),
                      n_family=len(d["es_meta"]["fams"]), d_h=cfg["d_h"], use_node=e["use_node"], use_phrase=e["use_phrase"],
                      use_canon=e["use_canon"], bilinear=e["bilinear"], context=e["context"],
                      d_x=d["x"].shape[1] if e["context"] else 0, dropout=e["dropout"], canon_init=canon_init(d) if e["use_canon"] else None,
                      phrase_encoder=pe)
    return JointModel(n_nodes=1, d_rel=1, n_cat=1, d_x=d["x"].shape[1], n_raters=len(d["rater_ids"]), d_demog=d["demog"].shape[1],
                      item_levels=d.get("levels", J.LEVELS), hate_item=0, yes_from=d.get("yes_from"), d_h=cfg["d_h"], d_z=cfg["d_z"],
                      use_edges=True, rater_bias=cfg["rater_bias"], demographics=cfg["demographics"],
                      d_text=d["text"].shape[1] if cfg["text"] else 0, x_hidden=cfg.get("x_hidden", 0),
                      comment_effect=cfg.get("comment_effect", "none"), encoder=enc).to(device)


def per_comment(model, d, sp, cfg, device):
    weights = J.item_weights(cfg, device, d["items"].shape[1])
    model.eval()
    with torch.no_grad():
        g = J.grouped_eval(model, d, sp["te"], weights)
    pm = np.clip(g["p"], 1e-7, 1 - 1e-7)
    marg = -(g["y"] * np.log(pm) + (1 - g["y"]) * np.log(1 - pm))
    marg_c = pd.Series(marg).groupby(g["rc"]).mean()
    return {"comments": g["comments"], "vote": g["vote"] / g["counts"], "marginal": marg_c.reindex(g["comments"]).to_numpy(),
            "items": g["items"] / g["counts"]}


def cmd_fit(args):
    device = pick_device()
    prev = json.loads(OUT.read_text()) if OUT.exists() else {"meta": {}, "runs": []}
    prev["meta"] = {"protocol": f"{CORPUS} 70/10/20 by comment (ihl.mhs.split), test comments with 3+ raters; joint model rater_scalar+comment "
                                "with the edge encoder of ihl.edgeset in place of its own", "base_cfg": BASE, "encoder_defaults": ENC,
                    **describe(device)}
    data = {}
    for name in args.configs.split(","):
        cfg = {**BASE, **CONFIGS[name]}
        own = (cfg.get("encoder") or {}).get("own_only", False)
        if own not in data:
            data[own] = load(device, own)
        d = data[own]
        if cfg.get("phrase_model"):   # the same tables, the phrase rows through another encoder
            Za = edge_data.phrases_alt(cfg["phrase_model"])
            d = {**d, "es": {**d["es"], "Z": torch.as_tensor(Za[: len(d["es"]["Z"])], device=device)}}
        for seed in range(args.seeds):
            rec_path = WORK / f"{name}_seed{seed}.json"
            if (rec_path.exists() or any(r["config"] == name and r["seed"] == seed for r in prev["runs"])) and not args.force:
                print(f"{name} seed {seed}: done"); continue
            model, res, sp = J.fit(cfg, d, seed, device, lr=cfg["lr"], verbose=args.verbose, builder=builder)
            pc = per_comment(model, d, sp, cfg, device)
            WORK.mkdir(parents=True, exist_ok=True)
            np.savez(WORK / f"{name}_seed{seed}.npz", **pc)
            if args.save:
                torch.save(model.state_dict(), WORK / f"{name}_seed{seed}.pt")
            t = res["test"]
            print(f"{name} seed {seed}: test vote nll {t['vote_nll']:.4f} marginal {t['vote_nll_marginal']:.4f} item nll {t['item_nll_per_rating']:.4f} "
                  f"auc {t['rating_auc']:.4f} rho {t['severity_rho']:.3f} best epoch {res['best_epoch']} ({res['minutes']} min)", flush=True)
            rec = {"config": name, "seed": seed, "cfg": cfg, "params": int(sum(p.numel() for p in model.parameters())), **res}
            rec_path.write_text(json.dumps(rec, indent=1))   # one record per run, so fits may run in parallel processes
            prev = json.loads(OUT.read_text()) if OUT.exists() else prev
            prev["runs"] = [r for r in prev["runs"] if not (r["config"] == name and r["seed"] == seed)] + [rec]
            OUT.parent.mkdir(parents=True, exist_ok=True)
            OUT.write_text(json.dumps(prev, indent=1))
            del model
            torch.cuda.empty_cache() if device.type == "cuda" else None


def paired(a, b, n_boot=2000, seed=0):
    """b - a over test comments, pooled over seeds, resampling comments within each seed."""
    rng = np.random.default_rng(seed)
    diffs = [(pb["vote"] - pa["vote"], pb["marginal"] - pa["marginal"]) for pa, pb in zip(a, b)]
    means = {"together": float(np.mean(np.concatenate([x for x, _ in diffs]))), "alone": float(np.mean(np.concatenate([y for _, y in diffs])))}
    boots = {"together": [], "alone": []}
    for _ in range(n_boot):
        t, al = [], []
        for x, y in diffs:
            k = rng.integers(0, len(x), len(x))
            t.append(x[k]); al.append(y[k])
        boots["together"].append(np.mean(np.concatenate(t))); boots["alone"].append(np.mean(np.concatenate(al)))
    per_seed = [float(x.mean()) for x, _ in diffs]
    return {k: {"mean": means[k], "lo": float(np.percentile(boots[k], 2.5)), "hi": float(np.percentile(boots[k], 97.5))} for k in means} | {
        "per_seed_together": per_seed}


def all_runs():
    """Every run record: the per-run files, and the results file's runs for any not on file."""
    runs = {(r["config"], r["seed"]): r for r in (json.loads(OUT.read_text())["runs"] if OUT.exists() else [])}
    for p in WORK.glob("*_seed*.json"):
        r = json.loads(p.read_text())
        runs[(r["config"], r["seed"])] = r
    return list(runs.values())


def cmd_compare(args):
    res = json.loads(OUT.read_text())
    res["runs"] = sorted(all_runs(), key=lambda r: (r["config"], r["seed"]))
    R = pd.DataFrame([{"config": r["config"], "seed": r["seed"], "vote": r["test"]["vote_nll"], "alone": r["test"]["vote_nll_marginal"],
                       "items": r["test"]["item_nll_per_rating"], "auc": r["test"]["rating_auc"], "rho": r["test"]["severity_rho"],
                       "epoch": r["best_epoch"], "params": r.get("params")} for r in res["runs"]])
    S = R.groupby("config").agg(seeds=("seed", "size"), vote=("vote", "mean"), vote_sd=("vote", "std"), alone=("alone", "mean"),
                                items=("items", "mean"), auc=("auc", "mean"), rho=("rho", "mean"), params=("params", "first"))
    print(S.round(4).to_string())
    out = {"summary": S.round(5).reset_index().to_dict("records"), "paired": {}}
    load_pc = lambda c, s: dict(np.load(WORK / f"{c}_seed{s}.npz"))  # noqa: E731
    pairs_ = [("base", c) for c in CONFIGS if c != "base"] + [("es_full", "es_phrase_only"), ("es_full", "es_node_only"), ("es_full", "es_types_only"),
                                                             ("es_full", "es_full_e5"), ("es_full", "es_full_ft"),
                                                             ("es_full", "es_canon"), ("es_full", "es_context"), ("es_canon", "es_canon_bilinear"),
                                                             ("es_canon", "es_canon_only"), ("es_canon_bilinear", "es_canon_bilinear_context"),
                                                             ("es_canon", "es_canon_context"), ("es_own", "es_full")]
    for a, b in pairs_:
        seeds = sorted(set(R[R.config == a].seed) & set(R[R.config == b].seed))
        if not seeds:
            continue
        A, B = [load_pc(a, s) for s in seeds], [load_pc(b, s) for s in seeds]
        assert all((x["comments"] == y["comments"]).all() for x, y in zip(A, B))
        p = paired(A, B)
        out["paired"][f"{b} - {a}"] = {**p, "seeds": seeds}
        print(f"  {b + ' - ' + a:48} together {p['together']['mean']:+.4f} [{p['together']['lo']:+.4f}, {p['together']['hi']:+.4f}]  "
              f"alone {p['alone']['mean']:+.4f} [{p['alone']['lo']:+.4f}, {p['alone']['hi']:+.4f}]  per seed " + " ".join(f"{x:+.3f}" for x in p["per_seed_together"]))
    res["compare"] = out
    OUT.write_text(json.dumps(res, indent=1))


def cmd_weights(args):
    """The learned population weight w(h_e) of every own edge on training comments, by canonical relation and family,
    and the rater axis's amplification M h_e, for one saved fit (seed 0)."""
    device = pick_device()
    cfg = {**BASE, **CONFIGS[args.config]}
    if cfg.get("encoder") is None:
        raise SystemExit(f"{args.config} has no edge encoder: joint_rater_edges.py weights reads the original model")
    own = cfg["encoder"].get("own_only", False)
    d = load(device, own)
    if cfg.get("phrase_model"):   # as cmd_fit: the phrase rows through the configuration's encoder
        Za = edge_data.phrases_alt(cfg["phrase_model"])
        d = {**d, "es": {**d["es"], "Z": torch.as_tensor(Za[: len(d["es"]["Z"])], device=device)}}
    model = builder(cfg, d, device)
    model.load_state_dict(torch.load(WORK / f"{args.config}_seed{args.seed}.pt"))
    model.eval()
    sp = J.rating_splits(d, args.seed)
    tr_c = np.unique(d["rating_c"][torch.as_tensor(sp["tr"], device=device)].cpu().numpy())
    rels, fams = np.array(["other"] + d["es_meta"]["rels"]), np.array(["other"] + d["es_meta"]["fams"])
    parts = []
    with torch.no_grad():
        for s in range(0, len(tr_c), 4096):
            cc = torch.as_tensor(tr_c[s: s + 4096], device=device)
            h, mask = model.edges(cc, d)
            w = model.w(h).squeeze(-1)
            m = model.M(h).squeeze(-1) if model.d_z == 1 else torch.zeros_like(w)
            keep = (mask > 0).cpu().numpy()
            cat = d["es"]["cat"][cc].cpu().numpy()[keep]
            parts.append(pd.DataFrame({
                "canon": rels[d["es"]["canon"][cc].cpu().numpy()[keep]], "family": fams[d["es"]["family"][cc].cpu().numpy()[keep]],
                "valence": np.array(["hostile", "supportive", "neutral"])[cat[:, 4:7].argmax(1)], "own": cat[:, 14] > 0,
                "carriage": np.array(["stated", "implied_none", "implied_plausible", "implied_high"])[cat[:, :4].argmax(1)],
                "w": w.cpu().numpy()[keep], "m": m.cpu().numpy()[keep]}))
    W = pd.concat(parts, ignore_index=True)
    by_rel = W.groupby("canon").agg(edges=("w", "size"), w=("w", "mean"), w_sd=("w", "std"), m=("m", "mean")).query("edges >= 30").sort_values("w")
    by_fam = W.groupby("family").agg(edges=("w", "size"), w=("w", "mean"), w_sd=("w", "std"), m=("m", "mean")).sort_values("w")
    print(by_fam.round(3).to_string())
    print("\nlowest:\n" + by_rel.head(15).round(3).to_string() + "\nhighest:\n" + by_rel.tail(15).round(3).to_string())
    within = W[W.canon != "other"].groupby("canon").w.std().mean()
    between = W[W.canon != "other"].groupby("canon").w.mean().std()
    res = json.loads(OUT.read_text())
    res.setdefault("weights", {})[args.config] = {
        "seed": args.seed, "n_edges": int(len(W)), "within_relation_sd": float(within), "between_relation_sd": float(between),
        "by_family": by_fam.round(4).reset_index().to_dict("records"), "by_relation": by_rel.round(4).reset_index().to_dict("records"),
        "by_valence_carriage": W.groupby(["valence", "carriage"]).w.agg(["size", "mean"]).round(4).reset_index().to_dict("records")}
    OUT.write_text(json.dumps(res, indent=1))
    print(f"within-relation sd {within:.3f}, between-relation sd {between:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", choices=("mhs", "d3code"), default="mhs")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("data"); p.set_defaults(fn=cmd_data)
    p = sub.add_parser("fit"); p.set_defaults(fn=cmd_fit)
    p.add_argument("--configs", default="base,es_own,es_full,es_context")
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--force", action="store_true")
    p.add_argument("--save", action="store_true")
    p.add_argument("--verbose", action="store_true")
    p = sub.add_parser("compare"); p.set_defaults(fn=cmd_compare)
    p = sub.add_parser("weights"); p.set_defaults(fn=cmd_weights)
    p.add_argument("--config", default="es_canon_bilinear")
    p.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    setup(args.corpus)
    args.fn(args)


if __name__ == "__main__":
    main()
