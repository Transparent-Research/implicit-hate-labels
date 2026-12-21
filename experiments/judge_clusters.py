"""Do raters cluster by which edges count? Mixtures of rater types over MHS graphs.

Every MHS rating of a graphed comment is a row: rater j, comment i, yes (hatespeech == 2) or not. One rating
per rater (raters with 3 or more) is held out, or with --holdout comment, every rating of a fifth of the
comments, which tests whether the types carry over to comments they were not fitted on. For K = 1..max_k, two mixtures are fitted (ihl.judge_mixture):
types with their own edge weights, and types that share weights and differ only in threshold. Held-out
negative log-likelihood per rating compares them; with --holdout rating, the per-comment yes rate from
training ratings is a reference that needs no graph (a ceiling: it uses ratings of the same comment). K is
chosen on the held-out ratings, so the chosen fit's score is slightly optimistic; the comparison between
the two kinds of types at each K is not affected. For the chosen fit, each type's weights and its share by rater ideology,
race and gender are written. Aggregates only, no comment text:

    uv run python experiments/judge_clusters.py --campaign mhs_v8_linking
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from ihl import graph_features, judge_mixture, mhs

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "mhs"
OUT = ROOT / "results" / "exp3"
GROUPS = {"ideology": "annotator_ideology", "white": "annotator_race_white", "black": "annotator_race_black",
          "gender": "annotator_gender"}


def nll(p, y):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign", action="append", required=True, help="graph campaign(s) under data/mhs")
    ap.add_argument("--max-k", type=int, default=5)
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--restarts", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--holdout", choices=("rating", "comment"), default="rating")
    args = ap.parse_args()

    X = pd.concat([graph_features.load(DATA / c) for c in args.campaign])
    X = graph_features.compact(X[~X.index.duplicated()])
    r = mhs.load_ratings()
    r = r[r.comment_id.astype(str).isin(X.index)].reset_index(drop=True)
    raters, rater = np.unique(r.annotator_id, return_inverse=True)
    y = (r.hatespeech == 2).to_numpy(float)
    A = X.loc[r.comment_id.astype(str)].to_numpy(float)

    rng = np.random.default_rng(args.seed)
    test = np.zeros(len(r), bool)
    if args.holdout == "rating":
        for j, rows in pd.Series(np.arange(len(r))).groupby(rater):
            if len(rows) >= 3:
                test[rng.choice(rows.to_numpy())] = True
    else:
        held = rng.choice(X.index, size=len(X) // 5, replace=False)
        test = r.comment_id.astype(str).isin(held).to_numpy()
    tr = ~test
    print(f"{len(X)} comments, {len(r)} ratings, {len(raters)} raters, {test.sum()} held out")

    if args.holdout == "rating":
        comment_rate = pd.Series(y[tr]).groupby(r.comment_id[tr].to_numpy()).mean()
        ref, ref_name = r.comment_id[test].map(comment_rate).to_numpy(), "comment yes rate (no graph)"
    else:  # held-out comments have no ratings to take a rate from
        ref, ref_name = np.full(test.sum(), y[tr].mean()), "base rate"
    rows = [{"model": ref_name, "K": None, "nll": nll(ref, y[test]), "auc": roc_auc_score(y[test], ref)}]
    fits = {}
    for K in range(1, args.max_k + 1):
        for shared in (True, False) if K > 1 else (False,):
            m = judge_mixture.best_of(A[tr], y[tr], rater[tr], K, restarts=args.restarts, lam=args.lam,
                                      shared_slopes=shared, n_raters=len(raters))
            # raters' posteriors come from their training rows; a rater with none keeps the prior
            p = judge_mixture.predict(m, A[test], rater[test])
            name = "threshold types" if shared else "edge-weight types"
            n_par = (X.shape[1] if shared else K * X.shape[1]) + K + (K - 1)
            rows.append({"model": name, "K": K, "nll": nll(p, y[test]), "auc": roc_auc_score(y[test], p),
                         "train_loglik": m["loglik"], "n_params": n_par})
            fits[(name, K)] = m
            print(f"  {name:18} K={K}  held-out nll {rows[-1]['nll']:.4f}  auc {rows[-1]['auc']:.3f}", flush=True)

    edge_rows = [x for x in rows if x["model"] == "edge-weight types"]
    best = min(edge_rows, key=lambda x: x["nll"])
    m = fits[("edge-weight types", best["K"])]
    # ordered by b, least ready to say yes first; b is not a pure strictness when types' weights differ
    order = np.argsort(m["b"])
    types = []
    hard = m["Q"].argmax(1)
    people = r.groupby(rater).first()
    for rank, k in enumerate(order):
        share = {}
        for g, col in GROUPS.items():
            v = people[col].astype(str)
            share[g] = {lvl: round(float(m["Q"][(v == lvl).to_numpy(), k].mean()), 3)
                        for lvl in v.value_counts().index if (v == lvl).sum() >= 30}
        types.append({"type": rank, "pi": round(float(m["pi"][k]), 3), "n_raters_hard": int((hard == k).sum()),
                      "b": round(float(m["b"][k]), 3),
                      "weights": dict(zip(X.columns, m["W"][k].round(3).tolist())), "share_by_group": share})
    out = {"campaigns": args.campaign, "n_comments": len(X), "n_ratings": len(r), "n_raters": len(raters),
           "holdout": args.holdout, "held_out": int(test.sum()), "lam": args.lam, "features": list(X.columns),
           "models": rows,
           "chosen_K": best["K"], "types": types}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"judge_clusters_{'+'.join(args.campaign)}_{args.holdout}.json").write_text(json.dumps(out, indent=1))
    print(f"chosen K={best['K']}")
    for t in types:
        top = sorted(t["weights"].items(), key=lambda kv: -abs(kv[1]))[:6]
        print(f"  type {t['type']} pi {t['pi']} b {t['b']}: " + ", ".join(f"{k} {v:+.2f}" for k, v in top))
        print(f"    ideology share {t['share_by_group']['ideology']}")


if __name__ == "__main__":
    main()
