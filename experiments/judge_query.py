"""Step 0 of the judge models: fit the Latent Hatred crowd as a query over the v8 graphs.

P(crowd says implicit hate | post i) = Phi(w . g_i + b), with g_i from ihl.graph_features and an L2 penalty.
Latent Hatred releases only the majority label, so the crowd is one judge here; per-rater queries come from
Measuring Hate Speech. A gradient-boosted model on the same features bounds what a nonlinear query adds.
Stratified 5-fold cross-validation over the graphed test posts; the ModernBERT baseline
(results/exp2/baseline.json) is the text-only bar. Writes results/exp2/crowd_query.json (aggregates and
weights only).

    uv run python experiments/judge_query.py --campaign graph_v8_test
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from ihl import graph_features, latent

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "exp2"
OUT = ROOT / "results" / "exp2"


def fit_probit(X, y, lam=1.0):
    """L2-penalized probit; the intercept is unpenalized. Returns (w, b)."""
    Xb = np.hstack([X, np.ones((len(X), 1))])
    s = 2 * y - 1

    def loss(theta):
        z = s * (Xb @ theta)
        nll = -norm.logcdf(z).sum()
        ratio = np.exp(norm.logpdf(z) - norm.logcdf(z))
        grad = -Xb.T @ (s * ratio)
        pen = theta.copy()
        pen[-1] = 0
        return nll + lam / 2 * pen @ pen, grad + lam * pen

    theta = minimize(loss, np.zeros(Xb.shape[1]), jac=True, method="L-BFGS-B").x
    return theta[:-1], theta[-1]


def ece(p, y, bins=10):
    idx = np.clip((p * bins).astype(int), 0, bins - 1)
    return float(sum(abs(p[idx == b].mean() - y[idx == b].mean()) * (idx == b).mean()
                     for b in range(bins) if (idx == b).any()))


def score(p, y):
    return {"auc": roc_auc_score(y, p), "f1": f1_score(y, p >= 0.5), "ece": ece(p, y)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign", default="graph_v8_test")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--lam", type=float, default=1.0)
    args = ap.parse_args()

    X = graph_features.load(DATA / args.campaign)
    y = latent.load_binary().set_index("id").y.loc[X.index].to_numpy()
    A = X.to_numpy(float)

    oof = {"probit": np.empty(len(y)), "boosted": np.empty(len(y))}
    for tr, te in StratifiedKFold(args.folds, shuffle=True, random_state=0).split(A, y):
        w, b = fit_probit(A[tr], y[tr], args.lam)
        oof["probit"][te] = norm.cdf(A[te] @ w + b)
        gb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, early_stopping=True, random_state=0)
        oof["boosted"][te] = gb.fit(A[tr], y[tr]).predict_proba(A[te])[:, 1]

    w, b = fit_probit(A, y, args.lam)
    weights = dict(sorted(zip(X.columns, w.round(3).tolist()), key=lambda kv: -abs(kv[1])))
    counts = {k: int(v) for k, v in (X > 0).sum().items()}
    out = {"campaign": args.campaign, "n": len(y), "base_rate": float(y.mean()), "folds": args.folds,
           "lam": args.lam, "cv": {k: score(p, y) for k, p in oof.items()},
           "probit_intercept": round(float(b), 3),
           "probit_weights": {k: {"w": v, "n_posts": counts[k]} for k, v in weights.items()}}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "crowd_query.json").write_text(json.dumps(out, indent=1))
    for k, s in out["cv"].items():
        print(f"{k:8} auc {s['auc']:.3f}  f1 {s['f1']:.3f}  ece {s['ece']:.3f}")
    for k, v in list(weights.items())[:20]:
        print(f"  {v:+.3f}  {k}  (n={counts[k]})")


if __name__ == "__main__":
    main()
