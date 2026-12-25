"""The small model as the default and the LLM as a budgeted fallback (step 5 of the small-model plan).

On the 80/10/10 seed's test posts, every post has both an LLM graph and the small model's graph (the multi-task
model's feature heads, honest on test posts). At LLM share s, the posts the small model is least sure of (its
predicted number of wrong features, as the routed labeling rounds ranked them) get the LLM graph and the rest keep
the small model's; the graph model (XGBoost on 45 features, fitted on the LLM graphs of the train split) and the
stack (probit on [logit text, logit graph], fitted on the validation posts with LLM graphs) are then scored on that
mixed test set. Against random routing at the same share, and against the two ends: the small model's graph for
every post (s = 0) and the LLM's for every post (s = 1). Also the wrong features left per post at each share.

    OMP_NUM_THREADS=1 uv run python experiments/graph_router.py --model multitask_80_10_10_seed0 [--seed 0]
"""

import argparse
import json

import numpy as np
import pandas as pd
from graph_predict import ORDINAL
from stack_lib import OUT, PREDS, combine, corpus, score, splits, text_preds, xgb_all

from ihl.device import pick_device

SHARES = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0)


def predicted_graph(P: pd.DataFrame, feats):
    """The model's most probable value per feature on the graph's scale, and its predicted wrong count."""
    X = {}
    for f in feats:
        v = P[f"pred:{f}"].astype(float)
        X[f] = v / (ORDINAL[f] - 1) if f in ORDINAL else v
    return pd.DataFrame(X, index=P.index), P.predicted_wrong if "predicted_wrong" in P else (1 - P[[c for c in P.columns if c.startswith("p:")]]).sum(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="multitask_80_10_10_seed0", help="prediction table under outputs/preds/<model>.parquet")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--boot", type=int, default=0)
    args = ap.parse_args()
    device = pick_device()
    xdev = "cuda" if device.type == "cuda" else "cpu"
    df, Xh, feats, has_graph = corpus()
    y = df.y.to_numpy()
    tr, va, te = splits(y, args.seed)
    p_text = text_preds(args.seed)
    P = pd.read_parquet(PREDS / f"{args.model}.parquet").reindex(df.id)
    Xp_df, wrong = predicted_graph(P, feats)
    Xp = Xp_df.to_numpy(np.float32)
    wrong = wrong.to_numpy()
    assert np.isfinite(Xp[te]).all(), "the model lacks predictions for some test posts"
    # graph model and combiner on LLM graphs, as the benchmark
    p_g, model = xgb_all(Xh[tr], y[tr], Xh[va], y[va], Xh, args.seed, xdev)
    _, w = combine([p_text, p_g], va, y)
    from scipy.special import logit
    from scipy.stats import norm

    def stack_of(X_te):
        pg = model.predict_proba(np.nan_to_num(X_te))[:, 1]
        Z = np.column_stack([logit(np.clip(p_text[te], 1e-4, 1 - 1e-4)), logit(np.clip(pg, 1e-4, 1 - 1e-4))])
        return pg, norm.cdf(Z @ np.array(w["weights"]) + w["intercept"])

    actual_wrong = (np.rint(Xp[te] * 100) != np.rint(np.nan_to_num(Xh[te]) * 100)).sum(1)   # features where the small model differs from the LLM
    order_pred = np.argsort(-wrong[te])
    rng = np.random.default_rng(0)
    order_rand = rng.permutation(len(te))
    rows = []
    for s in SHARES:
        k = int(round(s * len(te)))
        for how, order in (("routed", order_pred), ("random", order_rand)):
            X = Xp[te].copy()
            X[order[:k]] = np.nan_to_num(Xh[te])[order[:k]]
            pg, ps = stack_of(X)
            left = np.ones(len(te), bool)
            left[order[:k]] = False
            rows.append({"llm_share": s, "routing": how, "graph_xgb": {k_: float(v) for k_, v in score(pg, y[te]).items()},
                         "stack": {k_: float(v) for k_, v in score(ps, y[te]).items()},
                         "wrong_features_left_per_post": float(actual_wrong[left].sum() / len(te))})
    text_s = {k_: float(v) for k_, v in score(p_text[te], y[te]).items()}
    print(f"{args.model}, seed {args.seed}: {len(te)} test posts; small model differs from the LLM on {actual_wrong.mean():.2f} of 45 features; "
          f"text alone auc {text_s['auc']:.4f} macro-f1 {text_s['macro_f1']:.4f}")
    print(f"{'share':>6} {'routing':8} {'stack auc':>10} {'macro-f1':>9} {'graph auc':>10} {'wrong left':>11}")
    for r in rows:
        print(f"{r['llm_share']:6.0%} {r['routing']:8} {r['stack']['auc']:10.4f} {r['stack']['macro_f1']:9.4f} {r['graph_xgb']['auc']:10.4f} {r['wrong_features_left_per_post']:11.2f}")
    out_path = OUT / "graph_router.json"
    prev = json.loads(out_path.read_text()) if out_path.exists() else {}
    prev[f"{args.model}/seed{args.seed}"] = {"model": args.model, "seed": args.seed, "n_test": int(len(te)), "text": text_s,
                                             "mean_features_differing": float(actual_wrong.mean()), "rows": rows}
    out_path.write_text(json.dumps(prev, indent=1))


if __name__ == "__main__":
    main()
