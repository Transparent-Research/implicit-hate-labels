"""The soft graph in the stack (item 2 of NEXT.md's edge-weights list).

The stack reads the LLM's graph as 0/1 edge indicators and ordinal levels. A local predictor trained on those
graphs gives every feature a probability instead, a strength the LLM never states. Two questions: does the
strength help beside the LLM's graph (not in place of it), and how much of the graph's gain survives when only
the predictor's strengths are there, the predicted-graph counterfactual report/graph-vs-text.md withdrew?

Soft sources (--soft):
  frozen     the frozen-embedding predictor of graph_predict.py refitted as one multi-head linear probe per fold,
             5-fold over every graphed post of both corpora, so each post's probabilities come from a probe that
             never saw its graph. Cached to outputs/preds/soft_graph_frozen.parquet (both corpora, no text).
  multitask  the feature heads of the multi-task fine-tune (multitask_finetune.py, 80/10/10 seeds), whose graph
             heads trained on the train split and MHS only, so its validation and test posts are unseen. Graph
             models on these are fitted out of fold over validation plus test posts (5-fold), hard features
             under the same protocol, so the two arms differ only in the soft columns.

A soft feature is the predicted expected value on the feature's own scale: P(1) for an indicator, the expected
level / (levels - 1) for an ordinal dimension, the expected count for n_hostile_edges.

Per seed of the 80/10/10 protocol (graph_benchmark.py), with that seed's cached fine-tune as the text model:
  graph_probit / graph_xgb   the 45 LLM features (the benchmark's graph models)
  soft_probit / soft_xgb     the 45 soft features alone: the graph without the LLM
  both_probit / both_xgb     LLM and soft features side by side
  stack                      probit on [logit text, logit graph_xgb] fitted on validation posts (the benchmark's)
  stack_soft / stack_both    the same with soft_xgb / both_xgb in place of graph_xgb
  stack_3                    [text, graph_xgb, soft_xgb]
Writes results/exp2/soft_graph.json and outputs/preds/soft_graph_<source>_seed<k>.npz (ids, no text).

    OMP_NUM_THREADS=1 uv run python experiments/soft_graph_stack.py --soft frozen
    OMP_NUM_THREADS=1 uv run python experiments/soft_graph_stack.py --soft multitask
    OMP_NUM_THREADS=1 uv run python experiments/soft_graph_stack.py --soft frozen --text multitask   # its label head as the text model
"""

import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
from graph_predict import ORDINAL, levels_of, load_graphs
from graph_predict_curve import split_heads
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from stack_lib import (ENCODER, OUT, PREDS, combine, corpus, pairs, print_pairs, print_part, probit_all, scores,
                       splits, summarize, summarize_pairs, text_preds, xgb_all)

from ihl.device import describe, pick_device
from ihl.embed import embed

FROZEN = PREDS / "soft_graph_frozen.parquet"


def specs_of(feats):
    binary = [f for f in feats if f not in ORDINAL and f != "n_hostile_edges"]
    ordinal = [f for f in feats if f in ORDINAL] + ["n_hostile_edges"]
    return [(f, 1) for f in binary] + [(f, 5 if f == "n_hostile_edges" else ORDINAL[f]) for f in ordinal]


def targets_of(Y, feats, specs):
    cols = []
    for f, w in specs:
        v = Y[:, feats.index(f)]
        cols.append(v.astype(int) if w == 1 else (np.minimum(v, 4).astype(int) if f == "n_hostile_edges" else levels_of(f, v)))
    return np.stack(cols, 1)


def head_loss(out, T, specs):
    """Sum over heads of the mean loss, so each head is its own logistic regression."""
    total, at = 0.0, 0
    for j, (f, w) in enumerate(specs):
        if w == 1:
            total = total + torch.nn.functional.binary_cross_entropy_with_logits(out[:, at], T[:, j].float())
        else:
            total = total + torch.nn.functional.cross_entropy(out[:, at: at + w], T[:, j])
        at += w
    return total


def fit_probe(Z, T, specs, C, device, iters=300):
    """One linear layer for every head, L-BFGS on the full batch, L2 as in sklearn's C (penalty / (2 C n))."""
    Zt, Tt = torch.tensor(Z, device=device), torch.tensor(T, device=device)
    lin = torch.nn.Linear(Z.shape[1], sum(w for _, w in specs)).to(device)
    opt = torch.optim.LBFGS(lin.parameters(), max_iter=iters, history_size=20, line_search_fn="strong_wolfe",
                            tolerance_grad=1e-7, tolerance_change=1e-10)

    def closure():
        opt.zero_grad()
        loss = head_loss(lin(Zt), Tt, specs) + (lin.weight ** 2).sum() / (2 * C * len(Zt))
        loss.backward()
        return loss

    opt.step(closure)
    return lin


def expected_values(P, specs):
    """feature -> expected value on the graph's scale."""
    out = {}
    for f, w in specs:
        if w == 1:
            out[f] = P[f]
        else:
            ev = P[f] @ np.arange(w)
            out[f] = ev if f == "n_hostile_edges" else ev / (w - 1)
    return out


def wrong_per_post(P, T, specs):
    err = np.zeros(len(T))
    for j, (f, w) in enumerate(specs):
        pred = (P[f] >= 0.5).astype(int) if w == 1 else P[f].argmax(1)
        err += pred != T[:, j]
    return err


def frozen_soft(encoder, device, folds=5, C=0.5):
    """Out-of-fold soft features for every graphed post of both corpora, cached."""
    if FROZEN.exists():
        return pd.read_parquet(FROZEN), json.loads(FROZEN.with_suffix(".json").read_text())
    t0 = time.time()
    G = load_graphs()
    feats = [c for c in G.columns if c not in ("domain", "text")]
    specs = specs_of(feats)
    Y = G[feats].to_numpy(float)
    T = targets_of(Y, feats, specs)
    print(f"frozen soft graph: {len(G)} graphed posts, embedding with {encoder}", flush=True)
    E = embed(G.text.tolist(), encoder)
    dom = (G.domain == "mhs").to_numpy()
    Z = np.hstack([StandardScaler().fit_transform(E), dom[:, None].astype(float)]).astype(np.float32)
    logits = np.zeros((len(G), sum(w for _, w in specs)), np.float32)
    for k, (tr, te) in enumerate(KFold(folds, shuffle=True, random_state=0).split(Z)):
        lin = fit_probe(Z[tr], T[tr], specs, C, device)
        with torch.no_grad():
            logits[te] = lin(torch.tensor(Z[te], device=device)).cpu().numpy()
        print(f"  fold {k}: probe fitted on {len(tr)} posts", flush=True)
    P = split_heads(torch.tensor(logits), specs)
    err = wrong_per_post(P, T, specs)
    soft = pd.DataFrame({f"soft:{f}": v for f, v in expected_values(P, specs).items()}, index=G.index)
    soft.insert(0, "domain", G.domain.to_numpy())
    info = {"n_posts": int(len(G)), "folds": folds, "C": C, "encoder": encoder, "model": "frozen embeddings + multi-head linear probe, out of fold",
            "wrong_per_post": {"all": float(err.mean()), "lh": float(err[~dom].mean()), "mhs": float(err[dom].mean())},
            "minutes": round((time.time() - t0) / 60, 1), **describe(device)}
    PREDS.mkdir(parents=True, exist_ok=True)
    soft.to_parquet(FROZEN)
    FROZEN.with_suffix(".json").write_text(json.dumps(info, indent=1))
    print(f"  wrong features per post (out of fold): {err.mean():.2f} of {len(specs)} "
          f"(LH {err[~dom].mean():.2f}, MHS {err[dom].mean():.2f}); {info['minutes']} min", flush=True)
    return soft, info


def multitask_preds(seed):
    path = PREDS / f"multitask_80_10_10_seed{seed}.parquet"
    if not path.exists():
        raise SystemExit(f"{path} missing: run multitask_finetune.py --frac 0.8,0.1,0.1 --seed {seed} first")
    return pd.read_parquet(path)


def multitask_soft(seed):
    P = multitask_preds(seed)
    return P[[c for c in P.columns if c.startswith("soft:")]]


def multitask_label(seed, ids):
    """The multi-task model's label head for every post, in corpus order."""
    return multitask_preds(seed).p_label.reindex(ids).to_numpy()


def oof(fit_predict, X, y, idx, seed, folds=5):
    """Out-of-fold predictions over the rows idx (5-fold stratified), a tenth of each training fold held out for
    early stopping; NaN elsewhere."""
    p = np.full(len(y), np.nan)
    for k, (a, b) in enumerate(StratifiedKFold(folds, shuffle=True, random_state=seed).split(idx, y[idx])):
        rng = np.random.default_rng(seed + k)
        tr = rng.permutation(idx[a])
        va, tr = tr[: len(tr) // 10], tr[len(tr) // 10:]
        p[idx[b]] = fit_predict(tr, va, idx[b])
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--soft", default="frozen", help="comma list of soft sources: frozen, multitask")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--encoder", default=ENCODER)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--text", default="finetune", choices=("finetune", "multitask"),
                    help="the text model in the stack: the benchmark's cached fine-tune, or the multi-task model's label head")
    args = ap.parse_args()
    device = pick_device()
    xdev = "cuda" if device.type == "cuda" else "cpu"

    df, Xh, feats, has_graph = corpus()
    y = df.y.to_numpy()
    pos = pd.Series(np.arange(len(df)), index=df.id)
    print(f"{len(df)} posts, {has_graph.sum()} with a graph of record", flush=True)
    results = {"protocol": "Latent Hatred implicit_hate vs not_hate, 80/10/10 by seed (ihl.latent.split); text model = the "
                           "benchmark's cached fine-tune; graph models on graphed train posts; combiners on validation posts",
               "n_graphed_posts": int(has_graph.sum()), "features": feats, **describe(device), "sources": {}}
    out_path = OUT / "soft_graph.json"
    if out_path.exists():
        results["sources"] = json.loads(out_path.read_text()).get("sources", {})

    for source in args.soft.split(","):
        tag = source if args.text == "finetune" else f"{source}+text={args.text}"
        info = {}
        if source == "frozen":
            soft_all, info = frozen_soft(args.encoder, device, args.folds)
            soft_all = soft_all[soft_all.domain == "lh"].drop(columns="domain")
        runs = []
        for seed in range(args.seeds):
            t0 = time.time()
            tr, va, te = splits(y, seed)
            p_text = text_preds(seed, args.encoder) if args.text == "finetune" else multitask_label(seed, df.id)
            soft = multitask_soft(seed) if source == "multitask" else soft_all
            soft = soft.loc[soft.index.intersection(df.id)]
            Xs = np.full((len(df), len(feats)), np.nan, np.float32)
            Xs[pos[soft.index].to_numpy()] = soft[[f"soft:{f}" for f in feats]].to_numpy()
            has_soft = np.isfinite(Xs[:, 0])
            Xb = np.hstack([Xh, Xs])
            ok = has_graph & has_soft
            trg, vag, teg = tr[ok[tr]], va[ok[va]], te[ok[te]]
            print(f"\n[{source}] seed {seed}: train {len(trg)} graphed, val {len(vag)}, test {len(teg)} of {len(te)}", flush=True)
            models = {"text": p_text}
            if source == "frozen":
                for name, X in (("graph", Xh), ("soft", Xs), ("both", Xb)):
                    models[f"{name}_probit"], _, _ = probit_all(X[trg], y[trg], X)
                    models[f"{name}_xgb"], _ = xgb_all(X[trg], y[trg], X[vag], y[vag], X, seed, xdev)
            else:
                # the soft columns are honest only on validation and test posts: every graph model is fitted out of fold
                # over those posts, hard features too, so the arms share the protocol
                pool = np.concatenate([vag, teg])
                for name, X in (("graph", Xh), ("soft", Xs), ("both", Xb)):
                    Xn = np.nan_to_num(X)
                    models[f"{name}_probit"] = oof(lambda a, b, c: probit_all(Xn[np.concatenate([a, b])], y[np.concatenate([a, b])], Xn[c])[0],
                                                   Xn, y, pool, seed, args.folds)
                    models[f"{name}_xgb"] = oof(lambda a, b, c: xgb_all(Xn[a], y[a], Xn[b], y[b], Xn[c], seed, xdev)[0],
                                                Xn, y, pool, seed, args.folds)
            fill = lambda p: np.where(np.isfinite(p), p, 0.5)  # noqa: E731
            weights = {}
            models["text_recal"], weights["text_recal"] = combine([p_text], vag, y)
            models["stack"], weights["stack"] = combine([p_text, fill(models["graph_xgb"])], vag, y)
            models["stack_soft"], weights["stack_soft"] = combine([p_text, fill(models["soft_xgb"])], vag, y)
            models["stack_both"], weights["stack_both"] = combine([p_text, fill(models["both_xgb"])], vag, y)
            models["stack_3"], weights["stack_3"] = combine([p_text, fill(models["graph_xgb"]), fill(models["soft_xgb"])], vag, y)
            run = {"seed": seed, "n": {"train_graphed": int(len(trg)), "val_graphed": int(len(vag)), "test": int(len(te)),
                                       "test_graphed": int(len(teg))},
                   "graphed_test": scores(models, teg, y),
                   "paired_bootstrap_graphed": pairs(models, [("stack", "stack_both"), ("stack", "stack_3"), ("stack", "stack_soft"),
                                                              ("graph_xgb", "both_xgb"), ("graph_xgb", "soft_xgb"),
                                                              ("graph_probit", "both_probit"), ("graph_probit", "soft_probit"),
                                                              ("text_recal", "stack_soft"), ("text_recal", "stack")], teg, y),
                   "combiner_weights": weights, "minutes": round((time.time() - t0) / 60, 1)}
            runs.append(run)
            for k, s in run["graphed_test"].items():
                print(f"  {k:14} auc {s['auc']:.4f}  macro-f1 {s['macro_f1']:.4f}  nll {s['nll']:.4f}", flush=True)
            for k, d in run["paired_bootstrap_graphed"].items():
                print(f"  {k:28} auc {d['auc']['mean']:+.4f} [{d['auc']['lo']:+.4f}, {d['auc']['hi']:+.4f}]  "
                      f"nll {d['nll']['mean']:+.4f} [{d['nll']['lo']:+.4f}, {d['nll']['hi']:+.4f}]", flush=True)
            np.savez(PREDS / f"soft_graph_{tag}_seed{seed}.npz", ids=df.id.to_numpy()[te], y=y[te],
                     **{k: p[te] for k, p in models.items()})
        summary, psum = summarize(runs, "graphed_test"), summarize_pairs(runs, "paired_bootstrap_graphed")
        results["sources"][tag] = {"soft": info, "text": args.text, "summary": summary, "paired": psum, "runs": runs}
        print_part(f"[{tag}] graphed test", summary)
        print_pairs(f"[{tag}] graphed test", psum)
        OUT.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
