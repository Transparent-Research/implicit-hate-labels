"""Can a local model predict the graph from text, and how well does its uncertainty say where the LLM is needed?

Every graphed post so far (Latent Hatred campaigns under data/exp2, Measuring Hate Speech under data/mhs)
is a training example: text in, the 45 graph features (ihl.graph_features) out. The local model is the
default one: frozen ModernBERT-large embeddings and one L2 logistic regression per feature (multinomial
over the scale for ordinal features), fitted by stratified 5-fold cross-validation so every post gets an
out-of-fold prediction. Three things are measured:

  1. Per feature: AUC, Brier score and calibration error for 0/1 features; accuracy, mean absolute error in
     scale steps and NLL for ordinal ones. The local graph's quality.
  2. Downstream: the crowd query (probit on compact features, experiments/judge_query.py) on Latent Hatred
     posts, fitted on the LLM's graph against the predicted graph. Whether the predicted graph carries the
     graph's information about the label.
  3. Routing: each post's predicted number of wrong features (the sum of the predicted error probabilities,
     which is what a calibrated model promises) against its actual number. Sorting posts by that score and
     sending the top share to the LLM gives the error left in the local graphs as a function of the LLM
     budget, against random routing. This is the curve data-quality-pipeline routes on.

Writes results/exp2/graph_predict.json (aggregates only).

    uv run python experiments/graph_predict.py
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from judge_query import ece, fit_probit
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler

from ihl import graph_features, latent, mhs
from ihl.embed import embed

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "exp2"
# every v8 Latent Hatred campaign of record (routed rounds included); the pilot re-graphs of train_r1 posts are not
LH = tuple(sorted(d.name for d in (ROOT / "data" / "exp2").glob("graph_v8_*") if d.is_dir() and not d.name.endswith("_packs")))
MHS = tuple(sorted(d.name for d in (ROOT / "data" / "mhs").glob("mhs_v8_*") if d.is_dir() and not d.name.endswith("_packs")))

# ordinal features and their number of levels (ihl.graph_features scales each to [0, 1])
ORDINAL = {k: len(v) for k, v in graph_features.ORDINAL.items()} | {"confidence": 3}


def load_graphs():
    frames, texts = [], {}
    lh = latent.load_binary().set_index("id")
    for c in LH:
        X = graph_features.load(ROOT / "data" / "exp2" / c)
        X["domain"] = "lh"
        frames.append(X)
    text_lh = lh.post
    r = mhs.load_ratings()
    text_mhs = r.groupby("comment_id").text.first()
    text_mhs.index = text_mhs.index.astype(str)
    for c in MHS:
        X = graph_features.load(ROOT / "data" / "mhs" / c)
        X["domain"] = "mhs"
        frames.append(X)
    X = pd.concat(frames)
    X = X[~X.index.duplicated()]
    text = pd.concat([text_lh, text_mhs])
    text = text[~text.index.duplicated()]
    X["text"] = text.reindex(X.index)
    X = X[X.text.notna()]
    return X


def levels_of(name, values):
    """Ordinal feature values in [0, 1] back to level indices."""
    n = ORDINAL[name]
    return np.rint(values * (n - 1)).astype(int)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--encoder", default="answerdotai/ModernBERT-large")
    ap.add_argument("--C", type=float, default=0.5)
    args = ap.parse_args()

    G = load_graphs()
    feats = [c for c in G.columns if c not in ("domain", "text")]
    dom = G.domain.to_numpy()
    print(f"{len(G)} graphed posts ({(dom == 'lh').sum()} Latent Hatred, {(dom == 'mhs').sum()} MHS), {len(feats)} features",
          flush=True)
    E = embed(G.text.tolist(), args.encoder)
    Z = np.hstack([StandardScaler().fit_transform(E), (dom == "mhs")[:, None].astype(float)])
    folds = list(KFold(args.folds, shuffle=True, random_state=0).split(Z))

    binary = [f for f in feats if f not in ORDINAL and f != "n_hostile_edges"]
    ordinal = [f for f in feats if f in ORDINAL]
    count = "n_hostile_edges"  # capped at 4 and treated as ordinal
    Y = G[feats].to_numpy(float)
    P = {}       # feature -> out-of-fold P(1) for binary, (n, levels) for ordinal
    per_feature = {}
    p_err = np.zeros(len(G))   # predicted number of wrong features per post
    err = np.zeros(len(G))     # actual number of wrong features per post (argmax against the LLM's graph)
    expected = pd.DataFrame(index=G.index)  # predicted features on the original scale, for the downstream query

    def oof_logistic(y_cls, n_cls):
        out = np.zeros((len(y_cls), n_cls))
        for tr, te in folds:
            present = np.unique(y_cls[tr])
            if len(present) < 2:
                out[te, present[0]] = 1.0
                continue
            m = LogisticRegression(C=args.C, max_iter=3000).fit(Z[tr], y_cls[tr])
            out[np.ix_(te, m.classes_)] = m.predict_proba(Z[te])
        return out

    for f in binary:
        y = Y[:, feats.index(f)].astype(int)
        p = oof_logistic(y, 2)[:, 1]
        P[f] = p
        expected[f] = p
        pred = (p >= 0.5).astype(int)
        p_err += np.minimum(p, 1 - p)
        err += pred != y
        row = {"kind": "binary", "prevalence": float(y.mean()), "n_pos": int(y.sum()),
               "brier": float(np.mean((p - y) ** 2)), "accuracy": float((pred == y).mean()),
               "majority_accuracy": float(max(y.mean(), 1 - y.mean()))}
        if 0 < y.sum() < len(y):
            row["auc"] = float(roc_auc_score(y, p))
            row["ece"] = ece(p, y)
        per_feature[f] = row
        print(f"  {f:44} n {y.sum():5d}  auc {row.get('auc', float('nan')):.3f}  brier {row['brier']:.3f}  "
              f"acc {row['accuracy']:.3f} (majority {row['majority_accuracy']:.3f})", flush=True)

    for f in ordinal + [count]:
        v = Y[:, feats.index(f)]
        if f == count:
            y, n = np.minimum(v, 4).astype(int), 5
        else:
            y, n = levels_of(f, v), ORDINAL[f]
        pr = oof_logistic(y, n)
        P[f] = pr
        pred = pr.argmax(1)
        levels = np.arange(n)
        ev = pr @ levels
        expected[f] = ev if f == count else ev / (n - 1)
        p_err += 1 - pr.max(1)
        err += pred != y
        nll = float(-np.log(np.clip(pr[np.arange(len(y)), y], 1e-6, 1)).mean())
        per_feature[f] = {"kind": "ordinal", "levels": int(n), "accuracy": float((pred == y).mean()),
                          "majority_accuracy": float(np.bincount(y, minlength=n).max() / len(y)),
                          "mae_steps": float(np.abs(pred - y).mean()), "nll": nll,
                          "spearman": float(pd.Series(ev).corr(pd.Series(y.astype(float)), method="spearman"))}
        r = per_feature[f]
        print(f"  {f:44} lv {n}  acc {r['accuracy']:.3f} (majority {r['majority_accuracy']:.3f})  "
              f"mae {r['mae_steps']:.2f}  rho {r['spearman']:.3f}", flush=True)

    n_feat = len(binary) + len(ordinal) + 1
    by_dom = {d: {"mean_wrong_features": float(err[dom == d].mean()), "predicted": float(p_err[dom == d].mean()),
                  "n": int((dom == d).sum())} for d in ("lh", "mhs")}
    print(f"wrong features per post: actual {err.mean():.2f} of {n_feat}, predicted {p_err.mean():.2f}; "
          + ", ".join(f"{d} {v['mean_wrong_features']:.2f}" for d, v in by_dom.items()), flush=True)

    # routing: send the posts with the largest predicted error to the LLM (their graph becomes exact)
    order = np.argsort(-p_err)
    rng = np.random.default_rng(0)
    rand = rng.permutation(len(G))
    routing = []
    for share in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0):
        k = int(round(share * len(G)))
        left = np.ones(len(G), bool)
        left[order[:k]] = False
        left_r = np.ones(len(G), bool)
        left_r[rand[:k]] = False
        routing.append({"llm_share": share,
                        "wrong_per_post_routed": float(err[left].sum() / len(G)),
                        "wrong_per_post_random": float(err[left_r].sum() / len(G)),
                        "predicted_wrong_per_post_routed": float(p_err[left].sum() / len(G)),
                        "posts_fully_correct_share": float(((err == 0) | ~left).mean())})
    print("routing (LLM share -> wrong features per post left in the local graphs; random routing in brackets):")
    print("  " + "  ".join(f"{r['llm_share']:.0%}: {r['wrong_per_post_routed']:.2f} [{r['wrong_per_post_random']:.2f}]"
                           for r in routing))
    # calibration of the routing score, by decile of predicted error
    dec = pd.qcut(p_err, 10, labels=False, duplicates="drop")
    cal = pd.DataFrame({"predicted": p_err, "actual": err}).groupby(dec).mean()
    print("  routing score by decile (predicted -> actual wrong features): "
          + ", ".join(f"{a:.1f}->{b:.1f}" for a, b in zip(cal.predicted, cal.actual)))

    # downstream: the crowd query on Latent Hatred posts, true graph against predicted graph
    lh_mask = dom == "lh"
    yl = latent.load_binary().set_index("id").y.reindex(G.index[lh_mask]).to_numpy()
    A_true = graph_features.compact(G.loc[lh_mask, feats]).to_numpy(float)
    A_pred = graph_features.compact(expected.loc[lh_mask]).to_numpy(float)
    down = {}
    for name, A in (("true_graph", A_true), ("predicted_graph", A_pred), ("text_embeddings", Z[lh_mask])):
        p = np.empty(len(yl))
        for tr, te in StratifiedKFold(args.folds, shuffle=True, random_state=0).split(A, yl):
            if name == "text_embeddings":
                m = LogisticRegression(C=0.05, max_iter=3000).fit(A[tr], yl[tr])
                p[te] = m.predict_proba(A[te])[:, 1]
            else:
                w, b = fit_probit(A[tr], yl[tr], 1.0)
                p[te] = norm.cdf(A[te] @ w + b)
        down[name] = {"auc": float(roc_auc_score(yl, p)), "nll": float(-np.mean(yl * np.log(np.clip(p, 1e-6, 1)) + (1 - yl) * np.log(np.clip(1 - p, 1e-6, 1))))}
        print(f"  crowd label from {name:16} auc {down[name]['auc']:.3f}  nll {down[name]['nll']:.3f}")

    out = {"n_posts": int(len(G)), "by_domain": by_dom, "n_features": n_feat, "encoder": args.encoder,
           "model": "frozen embeddings + L2 logistic per feature (multinomial for ordinal), domain indicator",
           "C": args.C, "folds": args.folds, "per_feature": per_feature,
           "wrong_features_per_post": {"actual": float(err.mean()), "predicted": float(p_err.mean())},
           "routing": routing,
           "routing_calibration_deciles": [{"predicted": float(a), "actual": float(b)} for a, b in zip(cal.predicted, cal.actual)],
           "downstream_crowd_query_lh": down}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "graph_predict.json").write_text(json.dumps(out, indent=1))
    # per-post errors and uncertainty (no text), for post_perplexity.py
    preds = ROOT / "outputs" / "preds"
    preds.mkdir(parents=True, exist_ok=True)
    np.savez(preds / "graph_predict_posts.npz", ids=G.index.to_numpy().astype(str), domain=dom, err=err, p_err=p_err,
             n_hostile=Y[:, feats.index(count)], overtness_none=Y[:, feats.index("overtness:none")])


if __name__ == "__main__":
    main()
