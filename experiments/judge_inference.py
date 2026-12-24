"""Reading a judge from their ratings: how many graphed comments identify a rater's type, and what a pool's type
shares cost to learn when raters are linked.

The rater types (ihl.judge_mixture, K edge-weight probit queries over the 13 compact graph features) are fitted on
the ratings of the training raters only. Each held-out rater's ratings are then revealed one at a time, in a
random order, and after each one the posterior over types is updated and the next rating predicted:

    NLL by n revealed     each held-out rater's last five ratings (random order) are the evaluation set; the rest
                          are revealed one at a time and the evaluation NLL is taken after each, from the pool
                          prior (0 revealed) to all; against one shared query (K=1, no rater information)
    sharpness by n        the mean largest posterior probability after n ratings, and the share of raters whose
                          most likely type after n ratings is the one they end at
    comment term          the same with the shared comment latent u_i ~ N(0, sigma^2) (ihl.pool_mixture): a vote
                          that the comment's other raters explain carries less about the rater. The posterior of
                          u_i comes from the comment's other ratings under the pool; sigma from type_recovery

The Dirichlet part: a pool's shares pi from a sample of n of its raters, p(pi | ratings) proportional to
Dir(pi; 1, 1, 1) times prod_j sum_t pi_t P(ratings_j | t), sampled by Gibbs over the raters' latent types so that
an uncertain type widens the posterior rather than counting as an observed one. Its spread by n says what a pool
survey costs when judges are identifiable, the opposite case to Latent Hatred, where report/lh-type-pool.md found
pi unidentifiable from majority labels.

    uv run python experiments/judge_inference.py [--k 3] [--seeds 3] [--lam 100]
    -> results/exp3/judge_inference.json, aggregates only
"""

import argparse
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logsumexp
from scipy.stats import norm

from ihl import graph_features, judge_mixture, mhs, pool_mixture

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mhs_graph_heads import mhs_graphs  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "exp3"
SIGMA_DEFAULT = 1.26          # type_recovery.py's comment term, mean over folds
N_SHOW = (0, 1, 2, 3, 5, 8, 12, 16, 20, 25)


def type_loglik(eta, y):
    """log P(y | type) per row: (rows, K); eta = X W^T + b."""
    s = 2 * y[:, None] - 1
    return norm.logcdf(s * eta)


def type_loglik_u(eta, y, logpost_u, sigma):
    """log P(y | type, the comment's other ratings) with the comment latent integrated over its posterior
    logpost_u (rows, nodes)."""
    P = pool_mixture.yes_given_u(eta, 0.0, sigma)                 # (rows, K, nodes)
    L = np.where(y[:, None, None] == 1, P, 1 - P)
    return np.log(np.clip(np.einsum("rkg,rg->rk", L, np.exp(logpost_u)), 1e-300, None))


def u_posterior(eta, y, comment, pi, sigma, exclude_row=True):
    """log posterior over the comment latent's quadrature nodes for each row, from the comment's OTHER ratings
    under the pool mixture: (rows, nodes). Rows of comments with no other rating keep the prior."""
    P = pool_mixture.yes_given_u(eta, 0.0, sigma)
    lik = np.log(np.clip(np.einsum("rkg,k->rg", np.where(y[:, None, None] == 1, P, 1 - P), pi), 1e-300, None))
    S = np.zeros((comment.max() + 1, len(pool_mixture.NODES)))
    np.add.at(S, comment, lik)
    tot = S[comment] - (lik if exclude_row else 0.0) + np.log(pool_mixture.WEIGHTS)
    return tot - logsumexp(tot, axis=1, keepdims=True)


H_EVAL = 5


def sequential(L, log_pi, rng, h=H_EVAL):
    """For one rater: per-type log-likelihoods L (n, K) of their ratings. The last h in a random order are the
    evaluation set; the others are revealed one at a time. Returns the evaluation set's mean NLL after each
    reveal (n - h + 1 values, from 0 reveals to all), the max posterior after each reveal, and the argmax path."""
    order = rng.permutation(len(L))
    L = L[order]
    n = len(L)
    h = min(h, n - 1)
    reveal, ev = L[: n - h], L[n - h:]
    cum = np.vstack([np.zeros(L.shape[1]), np.cumsum(reveal, axis=0)])      # (n - h + 1, K)
    logpost = cum + log_pi
    logpost -= logsumexp(logpost, axis=1, keepdims=True)
    nll_eval = -logsumexp(logpost[:, None, :] + ev[None, :, :], axis=2).mean(1)   # (n - h + 1,)
    return nll_eval, np.exp(logpost).max(1), logpost.argmax(1)


def pool_share_posterior(logL, alpha0, rng, sweeps=600, burn=200):
    """Draws of the pool shares pi given each rater's per-type log-likelihood logL (raters, K), marginalizing the
    raters' latent types by Gibbs sampling: z_j ~ Cat(pi_t P(ratings_j | t)), pi ~ Dir(alpha0 + counts(z)).
    Uninformative ratings leave pi at its prior; sharp ones reduce it to the Dirichlet-multinomial on the types."""
    K = len(alpha0)
    pi = rng.dirichlet(alpha0)
    draws = np.empty((sweeps - burn, K))
    for it in range(sweeps):
        lp = logL + np.log(pi)
        P = np.exp(lp - logsumexp(lp, axis=1, keepdims=True))
        z = (P.cumsum(1) > rng.random((len(P), 1))).argmax(1)
        pi = rng.dirichlet(alpha0 + np.bincount(z, minlength=K))
        if it >= burn:
            draws[it - burn] = pi
    return draws


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--lam", type=float, default=100.0)
    ap.add_argument("--sigma", type=float, default=SIGMA_DEFAULT)
    ap.add_argument("--holdout-raters", type=float, default=0.2)
    ap.add_argument("--restarts", type=int, default=2)
    args = ap.parse_args()
    t0 = time.time()

    r = mhs.load_ratings()
    X = graph_features.compact(mhs_graphs())
    r = r[r.comment_id.astype(str).isin(X.index)].reset_index(drop=True)
    A = X.loc[r.comment_id.astype(str)].to_numpy(float)
    y = (r.hatespeech == 2).to_numpy(float)
    raters, rater = np.unique(r.annotator_id, return_inverse=True)
    _, comment = np.unique(r.comment_id, return_inverse=True)
    n_per = np.bincount(rater)
    print(f"{len(X)} comments, {len(r)} ratings, {len(raters)} raters ({n_per.min()}-{n_per.max()} ratings each), "
          f"{time.time() - t0:.0f}s", flush=True)

    res = {"k": args.k, "lam": args.lam, "sigma": args.sigma, "n_raters": int(len(raters)), "n_ratings": int(len(r)),
           "holdout_raters": args.holdout_raters, "seeds": []}
    for seed in range(args.seeds):
        rng = np.random.default_rng(seed)
        held = rng.random(len(raters)) < args.holdout_raters
        tr = ~held[rater]
        t1 = time.time()
        one = judge_mixture.best_of(A[tr], y[tr], rater[tr], 1, restarts=1, lam=args.lam, n_raters=len(raters))
        mix = judge_mixture.best_of(A[tr], y[tr], rater[tr], args.k, restarts=args.restarts, lam=args.lam,
                                    n_raters=len(raters))
        order = np.argsort(mix["b"])                                   # types from least to most ready to say hate
        W, b, pi = mix["W"][order], mix["b"][order], mix["pi"][order]
        print(f"seed {seed}: types fitted on {int(tr.sum())} ratings of {int((~held).sum())} raters in "
              f"{(time.time() - t1) / 60:.1f} min; b {np.round(b, 2).tolist()} pi {np.round(pi, 3).tolist()}", flush=True)
        eta = A @ W.T + b
        eta1 = A @ one["W"].T + one["b"]
        log_pi = np.log(pi)
        ll_ind = type_loglik(eta, y)
        logpost_u = u_posterior(eta, y, comment, pi, args.sigma)
        ll_u = type_loglik_u(eta, y, logpost_u, args.sigma)
        # one shared query, with and without the comment latent (its u posterior from the pool as well)
        ll_one = {"independent": type_loglik(eta1, y), "comment_term": type_loglik_u(eta1, y, logpost_u, args.sigma)}

        rows_of = pd.Series(np.arange(len(r))).groupby(rater).apply(lambda s: s.to_numpy())
        held_ids = np.flatnonzero(held)
        maxn = n_per[held_ids].max()
        acc = {name: {"nll": np.zeros(maxn + 1), "n": np.zeros(maxn + 1), "sharp": np.zeros(maxn + 1),
                      "agree": np.zeros(maxn + 1), "one": [], "final_type": [], "nll_full": [], "nll_prior": []}
               for name in ("independent", "comment_term")}
        for j in held_ids:
            rows = rows_of[j]
            perm_seed = rng.integers(1 << 31)
            for name, ll in (("independent", ll_ind), ("comment_term", ll_u)):
                a = acc[name]
                nll_eval, sharp, path = sequential(ll[rows], log_pi, np.random.default_rng(perm_seed))
                k = len(nll_eval)
                a["nll"][:k] += nll_eval
                a["n"][:k] += 1
                a["sharp"][:k] += sharp
                a["agree"][:k] += path == path[-1]
                a["nll_prior"].append(float(nll_eval[0]))
                a["nll_full"].append(float(nll_eval[-1]))
                # the one-query baseline on the same evaluation ratings (the last h of the same permutation)
                order = np.random.default_rng(perm_seed).permutation(len(rows))
                ev = rows[order][len(rows) - min(H_EVAL, len(rows) - 1):]
                a["one"].append(float(-ll_one[name][ev, 0].mean()))
                a["final_type"].append(int(path[-1]))
        out = {"n_held_raters": int(len(held_ids)), "b": b.tolist(), "pi": pi.tolist(), "types": {}}
        for name, a in acc.items():
            curve = {str(n): {"nll_eval": float(a["nll"][n] / a["n"][n]), "raters": int(a["n"][n])}
                     for n in range(maxn + 1) if a["n"][n] > 0}
            sharp = {str(n): {"max_posterior": float(a["sharp"][n] / a["n"][n]),
                              "agrees_with_final": float(a["agree"][n] / a["n"][n])}
                     for n in range(maxn + 1) if a["n"][n] > 0}
            out[name] = {"nll_eval_by_n_revealed": curve, "sharpness_by_n": sharp,
                         "nll_one_query": float(np.mean(a["one"])), "nll_prior_mixture": float(np.mean(a["nll_prior"])),
                         "nll_all_revealed": float(np.mean(a["nll_full"])),
                         "final_type_shares": np.bincount(a["final_type"], minlength=args.k).tolist()}
            shown = ", ".join(f"n={n}: {curve[str(n)]['nll_eval']:.4f}" for n in N_SHOW if str(n) in curve)
            print(f"  {name:13s} one query {out[name]['nll_one_query']:.4f}  mixture, no ratings seen "
                  f"{out[name]['nll_prior_mixture']:.4f}  all revealed {out[name]['nll_all_revealed']:.4f}  by n: {shown}", flush=True)
            print(f"  {'':13s} max posterior by n: " + ", ".join(f"{n}: {sharp[str(n)]['max_posterior']:.2f}" for n in N_SHOW if str(n) in sharp), flush=True)
        # Posterior over the pool's shares from n sampled held-out raters, with each rater's type latent:
        # p(pi | ratings) ~ Dir(pi; alpha0) prod_j sum_t pi_t P(ratings_j | t), sampled by Gibbs over the types.
        # (Adding soft posteriors as Dirichlet counts would treat uncertain types as observed and understate the sd.)
        logL = np.stack([ll_ind[rows_of[j]].sum(0) for j in held_ids])          # (raters, K) log P(ratings | type)
        alpha0 = np.ones(args.k)
        dirichlet = {}
        for n in (10, 30, 100, 300, 1000, len(held_ids)):
            if n > len(held_ids):
                continue
            sds, means = [], []
            for _ in range(40):
                pick = rng.choice(len(held_ids), n, replace=False)
                draws = pool_share_posterior(logL[pick], alpha0, rng)
                sds.append(draws.std(0))
                means.append(draws.mean(0))
            dirichlet[str(n)] = {"share_sd": np.mean(sds, 0).tolist(), "share_mean": np.mean(means, 0).tolist()}
        out["pool_share_posterior"] = dirichlet
        out["held_raters_soft_shares"] = np.exp(logL + log_pi - logsumexp(logL + log_pi, axis=1, keepdims=True)).mean(0).tolist()
        print("  pool share sd by raters sampled: " + "; ".join(f"{n}: {np.round(v['share_sd'], 3).tolist()}" for n, v in dirichlet.items()), flush=True)
        res["seeds"].append(out)
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "judge_inference.json").write_text(json.dumps(res, indent=1))
    print(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
