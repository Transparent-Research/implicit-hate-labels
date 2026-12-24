"""Do raters cluster by which edges count? Mixtures of rater types over MHS graphs.

Every MHS rating of a graphed comment is a row: rater j, comment i, yes (hatespeech == 2) or not. Rows are
split into train, validation and test, either by rating (--holdout rating: one validation and one test
rating per rater with 4 or more) or by comment (--holdout comment: every rating of a fifth of the comments
each, drawn separately from the linking comments and the rest), which tests whether the types carry over
to comments they were not fitted on. Test scores are also given for linking and other comments apart.

By default only the raters of the campaign's draw are used (--raters drawn): every comment they rated is
graphed, each has about 17 ratings, and the 70 linking comments are about a third of their ratings. With
--raters all, every rating of a graphed comment counts, and the linking comments, rated by thousands of
raters outside the draw, hold most of the rows.

The L2 penalty is chosen on validation with one type, then for K = 1..max_k two mixtures are fitted
(ihl.judge_mixture): types with their own edge weights, and types that share weights and differ only in
threshold. Validation picks K for each kind; test negative log-likelihood per rating compares them. With
--holdout rating, the per-comment yes rate from training ratings, shrunk toward the base rate, is a
reference that needs no graph (near a ceiling on linking comments, which have hundreds of other ratings);
with --holdout comment the reference is the base rate. Under --holdout comment only 14 linking comments
fall in test, so its linking score is noisy; the score on other comments is the steadier one.
For each kind's chosen fit, each type's weights and its share by rater ideology, race and gender are
written, with how sharply raters are assigned. Aggregates only, no comment text:

    uv run python experiments/judge_clusters.py --campaign mhs_v8_raters --holdout comment
"""

import argparse
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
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
LAMS = (0.01, 0.1, 1, 10, 100, 1000)


def nll(p, y):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def split_rows(r, rater, X, linking, how, rng):
    """0 train, 1 validation, 2 test, per row."""
    part = np.zeros(len(r), int)
    if how == "rating":
        for _, rows in pd.Series(np.arange(len(r))).groupby(rater):
            if len(rows) >= 4:
                part[rng.choice(rows.to_numpy(), 2, replace=False)] = (1, 2)
    else:
        cid = r.comment_id.astype(str)
        for pool in (X.index[X.index.isin(linking)], X.index[~X.index.isin(linking)]):
            ids = rng.permutation(pool)
            n = len(ids) // 5
            part[cid.isin(ids[:n]).to_numpy()] = 1
            part[cid.isin(ids[n:2 * n]).to_numpy()] = 2
    return part


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign", action="append", required=True, help="graph campaign(s) under data/mhs")
    ap.add_argument("--tag", default=None, help="name for the results file (default: the campaigns joined by +)")
    ap.add_argument("--max-k", type=int, default=5)
    ap.add_argument("--restarts", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--holdout", choices=("rating", "comment"), default="comment")
    ap.add_argument("--raters", choices=("drawn", "all"), default="drawn")
    args = ap.parse_args()
    args.tag = args.tag or '+'.join(args.campaign)

    X = pd.concat([graph_features.load(DATA / c) for c in args.campaign])
    X = graph_features.compact(X[~X.index.duplicated()])
    r = mhs.load_ratings()
    n_all = r.groupby("comment_id").size()
    linking = set(n_all[n_all >= mhs.LINKING_MIN_RATERS].index.astype(str))
    r = r[r.comment_id.astype(str).isin(X.index)]
    if args.raters == "drawn":
        drawn = {a for c in args.campaign for a in json.loads((DATA / f"{c}_draw.json").read_text()).get("raters", [])}
        if not drawn:
            raise SystemExit("--raters drawn needs a campaign drawn by raters (mhs_graph.py --select raters)")
        r = r[r.annotator_id.isin(drawn)]
    r = r.reset_index(drop=True)
    raters, rater = np.unique(r.annotator_id, return_inverse=True)
    y = (r.hatespeech == 2).to_numpy(float)
    A = X.loc[r.comment_id.astype(str)].to_numpy(float)
    is_link = r.comment_id.astype(str).isin(linking).to_numpy()
    part = split_rows(r, rater, X, linking, args.holdout, np.random.default_rng(args.seed))
    tr, va, te = (part == 0), (part == 1), (part == 2)
    print(f"{len(X)} comments, {len(r)} ratings, {len(raters)} raters; "
          f"train {tr.sum()}, validation {va.sum()}, test {te.sum()} ({(te & ~is_link).sum()} on other comments)",
          flush=True)

    def fit(K, shared, lam, restarts=args.restarts):
        # raters' posteriors come from their training rows; a rater with none keeps the prior
        return judge_mixture.best_of(A[tr], y[tr], rater[tr], K, restarts=restarts, lam=lam,
                                     shared_slopes=shared, n_raters=len(raters))

    def evaluate(m, rows):
        p = judge_mixture.predict(m, A[rows], rater[rows])
        return nll(p, y[rows]), roc_auc_score(y[rows], p)

    def test_scores(p):
        out = {"test_nll": nll(p, y[te]), "test_auc": roc_auc_score(y[te], p)}
        for name, mask in (("linking", is_link[te]), ("other", ~is_link[te])):
            out[f"test_nll_{name}"] = nll(p[mask], y[te][mask])
        return out

    lam_val = {lam: evaluate(fit(1, False, lam, restarts=1), va)[0] for lam in LAMS}
    lam = min(lam_val, key=lam_val.get)
    print("  validation nll by lam: " + ", ".join(f"{k}: {v:.4f}" for k, v in lam_val.items()) + f"; lam {lam}",
          flush=True)

    if args.holdout == "rating":
        # shrunk toward the base rate by one pseudo-rating, so a comment with one or two training ratings
        # does not predict 0 or 1
        base = y[tr].mean()
        g = pd.Series(y[tr]).groupby(r.comment_id[tr].to_numpy())
        comment_rate = (g.sum() + base) / (g.size() + 1)
        ref = r.comment_id[te].map(comment_rate).fillna(base).to_numpy()
        ref_name = "comment yes rate (no graph; shrunk toward the base rate by one rating)"
    else:  # held-out comments have no ratings to take a rate from
        ref, ref_name = np.full(te.sum(), y[tr].mean()), "base rate"
    rows = [{"model": ref_name, "K": None, **test_scores(ref)}]
    fits = {}
    for K in range(1, args.max_k + 1):
        for shared in (True, False) if K > 1 else (False,):
            m = fit(K, shared, lam)
            name = "threshold types" if shared else "edge-weight types"
            v_nll = evaluate(m, va)[0]
            t = test_scores(judge_mixture.predict(m, A[te], rater[te]))
            rows.append({"model": name, "K": K, "val_nll": v_nll, **t,
                         "n_params": (X.shape[1] if shared else K * X.shape[1]) + K + (K - 1)})
            fits[(name, K)] = m
            print(f"  {name:18} K={K}  val {v_nll:.4f}  test {t['test_nll']:.4f} (linking "
                  f"{t['test_nll_linking']:.4f}, other {t['test_nll_other']:.4f})  auc {t['test_auc']:.3f}", flush=True)
    print(f"  {'reference':18}       test {rows[0]['test_nll']:.4f} (linking {rows[0]['test_nll_linking']:.4f}, "
          f"other {rows[0]['test_nll_other']:.4f})")
    chosen = {}
    for name in ("threshold types", "edge-weight types"):
        cands = [x for x in rows if x["model"] == name or (x["model"] == "edge-weight types" and x["K"] == 1)]
        chosen[name] = min(cands, key=lambda x: x["val_nll"])

    has_rows = np.isin(np.arange(len(raters)), rater[tr])
    people = r.groupby(rater).first()

    def describe(m):
        # ordered by b, least ready to say yes first; b is not a pure strictness when types' weights differ
        hard = m["Q"].argmax(1)
        types = []
        for rank, k in enumerate(np.argsort(m["b"])):
            share = {}
            for g, col in GROUPS.items():
                v = people[col].astype(str).to_numpy()
                share[g] = {lvl: {"share": round(float(m["Q"][(v == lvl) & has_rows, k].mean()), 3),
                                  "n": int(((v == lvl) & has_rows).sum())}
                            for lvl in pd.unique(v) if ((v == lvl) & has_rows).sum() >= 30}
            types.append({"type": rank, "pi": round(float(m["pi"][k]), 3),
                          "n_raters_hard": int(((hard == k) & has_rows).sum()), "b": round(float(m["b"][k]), 3),
                          "weights": dict(zip(X.columns, m["W"][k].round(3).tolist())), "share_by_group": share})
        return {"assignment_sharpness": round(float(m["Q"][has_rows].max(1).mean()), 3), "types": types}

    described = {name: {"K": c["K"], "test_nll": c["test_nll"],
                        **describe(fits[(c["model"], c["K"])])} for name, c in chosen.items()}
    out = {"campaigns": args.campaign, "n_comments": len(X), "n_ratings": len(r), "n_raters": len(raters),
           "raters": args.raters, "holdout": args.holdout, "rows": {"train": int(tr.sum()), "val": int(va.sum()), "test": int(te.sum())},
           "lam_val_nll": lam_val, "lam": lam, "features": list(X.columns), "models": rows,
           "chosen": described}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"judge_clusters_{args.tag}_{args.raters}_{args.holdout}.json").write_text(json.dumps(out, indent=1))
    for name, d in described.items():
        print(f"{name}: chosen K={d['K']}, test {d['test_nll']:.4f}, assignment sharpness {d['assignment_sharpness']}")
        for t in d["types"]:
            top = sorted(t["weights"].items(), key=lambda kv: -abs(kv[1]))[:5]
            print(f"  type {t['type']} pi {t['pi']} b {t['b']:+.2f}: " + ", ".join(f"{k} {v:+.2f}" for k, v in top))
            print("    ideology " + ", ".join(f"{k} {v['share']}" for k, v in t["share_by_group"]["ideology"].items()))

if __name__ == "__main__":
    main()
