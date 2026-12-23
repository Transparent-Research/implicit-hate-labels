"""The fine-tuned graph predictor as a saved model, with its predictions for every post we have text for.

graph_predict_curve.py measured the learning curve and threw the models away. This trains the same
multi-head ModernBERT-large (one head per graph feature) on every graphed post except a holdout, keeps it,
and scores three sets: the holdout (for dqp calibration of the predictor against the LLM's graphs), every
ungraphed Latent Hatred binary post, and every ungraphed Measuring Hate Speech comment (for routing: which
posts the LLM should graph first). The holdout is the curve's seed-0 fifth of the graphed posts plus the
posts of --exclude-campaign, so a campaign's reference graphs can be compared with drafts from a model that
never saw them (the patch-mode pilot).

Per post and feature the prediction is the most probable value and its probability; per post, the
predicted number of wrong features (sum over features of 1 - P(predicted value)). Writes
outputs/models/graph_predict/ (weights, feature list), outputs/preds/graph_predict_{holdout,lh,mhs}.parquet
(git-ignored) and results/exp2/graph_predict_model.json (aggregates only).

    uv run python experiments/graph_predict_model.py --exclude-campaign graph_v8_train_r1
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from graph_predict import LH, MHS, ORDINAL, OUT, levels_of, load_graphs
from graph_predict_curve import finetune, kinds, score, split_heads

from ihl import graph_features, latent, mhs
from ihl.device import describe, pick_device

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "outputs" / "models" / "graph_predict"
PREDS = ROOT / "outputs" / "preds"


def empty_table(specs, extra):
    """An empty prediction table with the full schema of table() plus the source's own columns, built from the
    feature specs, so readers of the file keep working once every post is graphed (no previous table needed)."""
    df = table({f: np.zeros((0, w)) if w > 1 else np.zeros(0) for f, w in specs}, [], specs)
    for c, dtype in extra.items():
        df[c] = pd.Series(dtype=dtype)
    return df


def predict(model, tok, texts, specs, device, bs=128):
    """Probabilities per feature for texts the model has not seen."""
    model.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, len(texts), bs):
            enc = tok(texts[i:i + bs], padding=True, truncation=True, max_length=128, return_tensors="pt")
            ids, mask = enc["input_ids"].to(device), enc["attention_mask"].to(device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                out = model(ids, mask)
            outs.append(out.float().cpu())
    return split_heads(torch.cat(outs), specs)


def table(P, ids, specs):
    """One row per post: pred:<feature> (0/1 or level index), p:<feature> (its probability), predicted_wrong."""
    cols, wrong = {}, np.zeros(len(ids))
    for f, w in specs:
        if w == 1:
            p = P[f]
            cols[f"pred:{f}"] = (p >= 0.5).astype(int)
            cols[f"p:{f}"] = np.where(p >= 0.5, p, 1 - p)
        else:
            pr = P[f]
            cols[f"pred:{f}"] = pr.argmax(1)
            cols[f"p:{f}"] = pr.max(1)
        wrong += 1 - cols[f"p:{f}"]
    df = pd.DataFrame(cols, index=pd.Index(ids, name="id"))
    df.insert(0, "predicted_wrong", wrong)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", default="answerdotai/ModernBERT-large")
    ap.add_argument("--seed", type=int, default=0, help="the curve's holdout seed")
    ap.add_argument("--exclude-campaign", action="append", default=[],
                    help="campaign whose posts join the holdout (their graphs are then references the model never saw)")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--fresh-holdout", action="store_true",
                    help="redraw the holdout; by default the holdout of the saved model (spec.json) is kept, so refits after a "
                         "routed round are scored on the same posts and every new graph goes to training")
    ap.add_argument("--tag", default="", help="suffix for the results file, e.g. round1")
    ap.add_argument("--holdout-lh-test", type=int, default=None, metavar="SEED",
                    help="every Latent Hatred post of this seed's test split (ihl.latent.split) joins the holdout, so the "
                         "model can be evaluated on that split (red_team.py's graph_pred arm) without having trained on it")
    ap.add_argument("--model-dir", type=Path, default=MODEL_DIR,
                    help="where to save the model; anything but the default is an evaluation checkpoint: the routing "
                         "model, its holdout and its prediction tables are left untouched")
    args = ap.parse_args()
    routing = args.model_dir.resolve() == MODEL_DIR.resolve()
    if args.holdout_lh_test is not None and routing:
        raise SystemExit("--holdout-lh-test changes the training set: save it with --model-dir, not over the routing model")

    G = load_graphs()
    feats = [c for c in G.columns if c not in ("domain", "text")]
    binary = [f for f in feats if f not in ORDINAL and f != "n_hostile_edges"]
    ordinal = [f for f in feats if f in ORDINAL] + ["n_hostile_edges"]
    Y = G[feats].to_numpy(float)
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(len(G))
    spec_path = MODEL_DIR / "spec.json"
    if spec_path.exists() and not args.fresh_holdout:
        prev = json.loads(spec_path.read_text())
        keep = set(prev.get("curve_holdout_ids") or prev["holdout_ids"])
        te_curve = np.flatnonzero(G.index.isin(keep))
        tr_all = np.flatnonzero(~G.index.isin(keep))
        print(f"holdout kept from the saved model: {len(te_curve)} posts", flush=True)
    else:
        te_curve, tr_all = perm[: len(G) // 5], perm[len(G) // 5:]
    excluded = set()
    for c in args.exclude_campaign:
        for sub in ("exp2", "mhs"):
            excluded |= {p.stem for p in (ROOT / "data" / sub / c).glob("*.json")}
    if args.holdout_lh_test is not None:
        lh_all = latent.load_binary()
        excluded |= set(lh_all.id.iloc[latent.split(lh_all.y.to_numpy(), args.holdout_lh_test)[2]].astype(str))
    is_excl = G.index.isin(excluded)
    tr = np.array([i for i in tr_all if not is_excl[i]])
    te = np.array(sorted(set(te_curve) | set(np.flatnonzero(is_excl))))
    print(f"{len(G)} graphed posts; curve holdout {len(te_curve)}, excluded {int(is_excl.sum())}, "
          f"holdout {len(te)}, training {len(tr)}", flush=True)

    device = pick_device()
    P, model, tok, specs = finetune(G.text.tolist(), Y, feats, binary, ordinal, tr, te, device, args.encoder,
                                    epochs=args.epochs, seed=args.seed, return_model=True)
    args.model_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.model_dir / "model.pt")
    (args.model_dir / "spec.json").write_text(json.dumps(
        {"encoder": args.encoder, "specs": specs, "features": feats, "seed": args.seed,
         "holdout_ids": [str(i) for i in G.index[te]], "curve_holdout_ids": [str(i) for i in G.index[te_curve]],
         "excluded_campaigns": args.exclude_campaign, "holdout_lh_test_seed": args.holdout_lh_test,
         "n_train": int(len(tr)), "tag": args.tag,
         "campaigns": {"lh": list(LH), "mhs": list(MHS)}}, indent=1))

    # holdout scores: the curve's 1,528 alone (comparable to graph_predict_curve.json) and the whole holdout
    pos = {i: k for k, i in enumerate(te)}
    sel = np.array([pos[i] for i in te_curve if i in pos])
    Pc = {f: P[f][sel] for f in P}
    s_curve = score(Pc, Y[te_curve], feats, binary, ordinal, kinds(feats))
    s_all = score(P, Y[te], feats, binary, ordinal, kinds(feats))
    print(f"  curve holdout: wrong/post {s_curve['wrong_per_post']:.2f}  routing 50% {s_curve['routing_50']['routed']:.2f} "
          f"vs random {s_curve['routing_50']['random']:.2f}", flush=True)
    if not routing:
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / f"graph_predict_model_{args.tag or args.model_dir.name}.json").write_text(json.dumps({
            "encoder": args.encoder, "tag": args.tag, "model_dir": str(args.model_dir.relative_to(ROOT)) if args.model_dir.is_relative_to(ROOT) else None,
            "holdout_lh_test_seed": args.holdout_lh_test, "n_train": int(len(tr)), "n_holdout": int(len(te)),
            "curve_holdout": s_curve, "holdout": s_all, **describe(device)}, indent=1))
        print(f"  evaluation checkpoint saved to {args.model_dir}; routing outputs untouched", flush=True)
        return

    PREDS.mkdir(parents=True, exist_ok=True)
    hold = table(P, G.index[te], specs)
    hold["domain"] = G.domain.iloc[te].to_numpy()
    hold["in_curve_holdout"] = np.isin(te, te_curve)
    hold["actual_wrong"] = 0.0
    for f, w in specs:
        v = Y[te, feats.index(f)]
        truth = v.astype(int) if w == 1 else (np.minimum(v, 4).astype(int) if f == "n_hostile_edges" else levels_of(f, v))
        hold[f"true:{f}"] = truth
        hold["actual_wrong"] += hold[f"pred:{f}"].to_numpy() != truth
    hold.to_parquet(PREDS / "graph_predict_holdout.parquet")
    by_domain = hold[hold.in_curve_holdout].groupby("domain").actual_wrong.agg(["mean", "size"])
    print("  curve holdout by domain: " + ", ".join(f"{d} {r['mean']:.2f} (n={int(r['size'])})" for d, r in by_domain.iterrows()), flush=True)

    # every ungraphed Latent Hatred binary post, with its split
    lh = latent.load_binary()
    trn, val, tst = latent.split(lh.y.to_numpy(), 0)
    split = pd.Series("train", index=lh.index)
    split.iloc[val], split.iloc[tst] = "val", "test"
    graphed = set(G.index)
    lh_todo = lh[~lh.id.isin(graphed)]
    if len(lh_todo):   # once every post is graphed there is nothing to score; keep an empty table with the same columns
        out_lh = table(predict(model, tok, lh_todo.post.tolist(), specs, device), lh_todo.id, specs)
        out_lh["split"] = split[lh_todo.index].to_numpy()
        out_lh["y_crowd"] = lh_todo.y.to_numpy()
    else:
        out_lh = empty_table(specs, {"split": "object", "y_crowd": "int64"})
    out_lh.to_parquet(PREDS / "graph_predict_lh.parquet")
    print(f"  scored {len(out_lh)} ungraphed Latent Hatred posts", flush=True)

    # every ungraphed MHS comment, with its rater count
    r = mhs.load_ratings()
    text = r.groupby("comment_id").text.first()
    n_raters = r.groupby("comment_id").size()
    cid = text.index.astype(str)
    keep = ~cid.isin(graphed)
    if keep.any():
        out_m = table(predict(model, tok, text[keep].tolist(), specs, device), cid[keep], specs)
        out_m["n_raters"] = n_raters[keep].to_numpy()
    else:
        out_m = empty_table(specs, {"n_raters": "int64"})
    out_m.to_parquet(PREDS / "graph_predict_mhs.parquet")
    print(f"  scored {len(out_m)} ungraphed MHS comments", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"graph_predict_model{'_' + args.tag if args.tag else ''}.json").write_text(json.dumps({
        "encoder": args.encoder, "tag": args.tag, "n_train": int(len(tr)), "n_holdout": int(len(te)),
        "n_curve_holdout": int(len(te_curve)), "excluded_campaigns": args.exclude_campaign,
        "curve_holdout": s_curve, "holdout": s_all,
        "curve_holdout_by_domain": {d: {"wrong_per_post": float(r["mean"]), "n": int(r["size"])} for d, r in by_domain.iterrows()},
        "predicted_wrong_mean": {"holdout": float(hold.predicted_wrong.mean()), "lh_ungraphed": float(out_lh.predicted_wrong.mean()),
                                 "mhs_ungraphed": float(out_m.predicted_wrong.mean())},
        "n_scored": {"lh": int(len(out_lh)), "mhs": int(len(out_m))}, **describe(device)}, indent=1))


if __name__ == "__main__":
    main()
