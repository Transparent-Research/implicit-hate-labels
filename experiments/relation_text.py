"""Relation text as a query input (item 3 of NEXT.md's edge-weights list).

Every edge carries a free-text relation in the LLM's own words ("casts as invaders", "mocks the reasoning of");
the 45 features keep only its type, whether it is stated, and its deniability. Here the relations of a post's
hostile own edges are embedded (frozen ModernBERT-large, masked mean), averaged per post, reduced by PCA fitted
on the train split, and placed beside the 45 features as query inputs. Does the wording of the edges carry
information about the crowd's verdict that the typed graph drops, and does any of it survive beside the text
model in the stack?

Per seed of the 80/10/10 protocol (graph_benchmark.py), the cached fine-tune as the text model:
  graph_probit / graph_xgb   the 45 features (the benchmark's graph models)
  rel<k>_probit / rel<k>_xgb  the 45 features plus k relation components
  relonly<k>_xgb              k relation components and the hostile-edge count alone
  stack / stack_rel<k>        probit on [logit text, logit graph model] fitted on validation posts
Writes results/exp2/relation_text.json and outputs/preds/relation_text_seed<k>.npz (ids, no text).

    OMP_NUM_THREADS=1 uv run python experiments/relation_text.py --components 16,64
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from graph_predict import LH
from sklearn.decomposition import PCA
from stack_lib import (ENCODER, OUT, PREDS, combine, corpus, pairs, print_pairs, print_part, probit_all, scores, splits,
                       summarize, summarize_pairs, text_preds, xgb_all)

from ihl import graph_features
from ihl.device import describe, pick_device
from ihl.embed import embed

ROOT = Path(__file__).resolve().parents[1]


def relations_of_record() -> dict[str, list[str]]:
    """Post id -> the relation phrases of its hostile own edges, from every Latent Hatred v8 campaign of record
    (the first graph of a post kept, as graph_benchmark.graphs_of_record does)."""
    rel = {}
    for c in LH:
        for p in sorted((ROOT / "data" / "exp2" / c).glob("*.json")):
            g = json.loads(p.read_text())
            if g["id"] in rel:
                continue
            rel[g["id"]] = [e["relation"].strip() for e in graph_features.own_edges(g) if e["valence"] == "hostile"]
    return rel


def pooled_relations(ids, rel, encoder):
    """Mean relation embedding per post (zero where a post has no hostile own edge) and the count."""
    phrases = sorted({r for i in ids for r in rel.get(i, []) if r})
    print(f"{len(phrases)} distinct relation phrases over {len(ids)} posts", flush=True)
    E = embed(phrases, encoder, max_length=32)
    at = {p: k for k, p in enumerate(phrases)}
    R = np.zeros((len(ids), E.shape[1]), np.float32)
    n = np.zeros(len(ids), np.float32)
    for j, i in enumerate(ids):
        rows = [at[r] for r in rel.get(i, []) if r]
        if rows:
            R[j] = E[rows].mean(0)
            n[j] = len(rows)
    return R, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--components", default="16,64")
    ap.add_argument("--encoder", default=ENCODER)
    args = ap.parse_args()
    ks = [int(k) for k in args.components.split(",")]
    device = pick_device()
    xdev = "cuda" if device.type == "cuda" else "cpu"

    df, Xh, feats, has_graph = corpus()
    y = df.y.to_numpy()
    rel = relations_of_record()
    R, n_rel = pooled_relations(df.id.tolist(), rel, args.encoder)
    print(f"{len(df)} posts, {has_graph.sum()} graphed, {(n_rel > 0).sum()} with a hostile own edge "
          f"({n_rel[n_rel > 0].mean():.2f} relations each)", flush=True)
    runs = []
    for seed in range(args.seeds):
        t0 = time.time()
        tr, va, te = splits(y, seed)
        p_text = text_preds(seed, args.encoder)
        trg, vag, teg = tr[has_graph[tr]], va[has_graph[va]], te[has_graph[te]]
        print(f"\nseed {seed}: train {len(trg)} graphed, val {len(vag)}, test {len(teg)}", flush=True)
        models = {"text": p_text}
        models["graph_probit"], _, _ = probit_all(Xh[trg], y[trg], Xh)
        models["graph_xgb"], _ = xgb_all(Xh[trg], y[trg], Xh[vag], y[vag], Xh, seed, xdev)
        weights = {}
        models["text_recal"], weights["text_recal"] = combine([p_text], vag, y)
        models["stack"], weights["stack"] = combine([p_text, models["graph_xgb"]], vag, y)
        pair_list = []
        explained = {}
        for k in ks:
            fit_rows = trg[n_rel[trg] > 0]
            pca = PCA(k, random_state=seed).fit(R[fit_rows])
            Z = pca.transform(R).astype(np.float32)
            Z[n_rel == 0] = 0.0   # no edge: the origin, the count says so
            explained[k] = float(pca.explained_variance_ratio_.sum())
            Xr = np.hstack([Xh, Z])
            Xo = np.hstack([n_rel[:, None], Z])
            models[f"rel{k}_probit"], _, _ = probit_all(Xr[trg], y[trg], Xr)
            models[f"rel{k}_xgb"], _ = xgb_all(Xr[trg], y[trg], Xr[vag], y[vag], Xr, seed, xdev)
            models[f"relonly{k}_xgb"], _ = xgb_all(Xo[trg], y[trg], Xo[vag], y[vag], Xo, seed, xdev)
            models[f"stack_rel{k}"], weights[f"stack_rel{k}"] = combine([p_text, models[f"rel{k}_xgb"]], vag, y)
            pair_list += [("graph_probit", f"rel{k}_probit"), ("graph_xgb", f"rel{k}_xgb"), ("graph_xgb", f"relonly{k}_xgb"),
                          ("stack", f"stack_rel{k}")]
        pair_list += [("text_recal", "stack")]
        run = {"seed": seed, "n": {"train_graphed": int(len(trg)), "val_graphed": int(len(vag)), "test_graphed": int(len(teg))},
               "pca_explained_variance": explained, "graphed_test": scores(models, teg, y),
               "paired_bootstrap_graphed": pairs(models, pair_list, teg, y), "combiner_weights": weights,
               "minutes": round((time.time() - t0) / 60, 1)}
        runs.append(run)
        for k, s in run["graphed_test"].items():
            print(f"  {k:16} auc {s['auc']:.4f}  macro-f1 {s['macro_f1']:.4f}  nll {s['nll']:.4f}", flush=True)
        for k, d in run["paired_bootstrap_graphed"].items():
            print(f"  {k:30} auc {d['auc']['mean']:+.4f} [{d['auc']['lo']:+.4f}, {d['auc']['hi']:+.4f}]  "
                  f"nll {d['nll']['mean']:+.4f} [{d['nll']['lo']:+.4f}, {d['nll']['hi']:+.4f}]", flush=True)
        np.savez(PREDS / f"relation_text_seed{seed}.npz", ids=df.id.to_numpy()[te], y=y[te], **{k: p[te] for k, p in models.items()})
    summary, psum = summarize(runs, "graphed_test"), summarize_pairs(runs, "paired_bootstrap_graphed")
    out = {"protocol": "Latent Hatred implicit_hate vs not_hate, 80/10/10 by seed; relation phrases of hostile own edges embedded "
                       "with the frozen encoder (masked mean, 32 tokens), averaged per post, PCA fitted on graphed train posts with an edge",
           "encoder": args.encoder, "components": ks, "n_graphed_posts": int(has_graph.sum()),
           "n_posts_with_hostile_edge": int((n_rel > 0).sum()), **describe(device), "summary": summary, "paired": psum, "runs": runs}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "relation_text.json").write_text(json.dumps(out, indent=1))
    print_part("graphed test", summary)
    print_pairs("graphed test", psum)


if __name__ == "__main__":
    main()
