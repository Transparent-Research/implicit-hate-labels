"""Can a Latent Hatred-style label recover the shares of rater types? A recovery test on MHS.

The Latent Hatred plan (NEXT.md) borrows the rater types' queries from MHS and fits only the pool's type shares pi
and a threshold shift delta on Latent Hatred (ihl.pool_mixture). A post's label is the majority of three anonymous
workers, so without rater IDs pi is identified only through how pbar moves with the graph across posts, and it
trades off against delta.

This tests that on MHS, where the answer is known. Comments with three or more ratings (not the linking ones) are
split in two folds; for each fold the types (ihl.judge_mixture, edge-weight types) are fitted on every rating of
the other comments, linking comments included, and each rater's posterior over types comes from those ratings
(cached under outputs/type_recovery/). Then, on the fold's comments:

  comment term   sigma of the shared comment term, fitted on every rating of the fold's comments with each
                 rater's type posterior (pool_mixture.fit_sigma), and the vote counts of three raters observed
                 against those predicted with and without it.
  real arm       draw three of each comment's ratings, keep the majority and drop the raters, fit pi and delta.
                 The truth is the mean type posterior of the raters drawn, and delta should come back near 0 (the
                 task is the same). Repeated over draws.
  simulated arm  labels drawn from the model itself (pool_mixture.simulate), with and without the comment term,
                 on the fold's graphs and, with --lh, on Latent Hatred's binary-task graphs resampled to the size
                 of its train split. It separates identification from misfit, and the spread over repeats is the
                 sampling error in pi at that size.

Fits: the plain link P(label = 1) = pbar (the plan as first written), the majority-of-three link without and with
the comment term, each with delta free and (real arm only) fixed at 0. Types are ordered by threshold b, least
ready to say yes first, as in judge_clusters.py. Aggregates only, no comment text:

    uv run python experiments/type_recovery.py --lh
"""

import argparse
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ihl import graph_features, judge_mixture, latent, mhs, pool_mixture

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "exp3"
CACHE = ROOT / "outputs" / "type_recovery"
VARIANTS = {  # name: (link, comment term, delta free, also in the simulated arm)
    "plain, shift free": ("plain", False, True, True),
    "majority, shift free": ("majority", False, True, True),
    "majority, shift 0": ("majority", False, False, False),
    "majority + comment term, shift free": ("majority", True, True, True),
    "majority + comment term, shift 0": ("majority", True, False, False),
}


def graphs(d: Path, prefix: str, compact=True) -> pd.DataFrame:
    """Every graph of the campaigns under d named prefix*, one row per post (the first campaign's if several), in
    the compact columns the rater types use unless compact is False."""
    frames = [graph_features.load(c) for c in sorted(d.glob(f"{prefix}*"))
              if c.is_dir() and not c.name.endswith("_packs")]
    X = pd.concat([f for f in frames if len(f)])
    X = X[~X.index.duplicated(keep="first")]
    return graph_features.compact(X) if compact else X


def fold_types(A, y, rater, n_raters, k, lam, restarts, key):
    """Edge-weight types fitted on these rows, ordered by b; cached by key."""
    path = CACHE / f"types_{key}.npz"
    if path.exists():
        return dict(np.load(path))
    m = judge_mixture.best_of(A, y, rater, k, restarts=restarts, lam=lam, n_raters=n_raters)
    o = np.argsort(m["b"])
    out = {"W": m["W"][o], "b": m["b"][o], "pi": m["pi"][o], "Q": m["Q"][:, o]}
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(path, **out)
    return out


def fits(eta, z, sigma, names, seed):
    return {v: pool_mixture.fit(eta, z, sigma if VARIANTS[v][1] else 0.0, link=VARIANTS[v][0], shift=VARIANTS[v][2],
                                starts=2, seed=seed) for v in names}


def summarize(results, truth_pi, truth_delta):
    pis = np.array([f["pi"] for f in results])
    ds = np.array([f["delta"] for f in results])
    out = {"pi_mean": pis.mean(0).round(3).tolist(), "pi_sd": pis.std(0).round(3).tolist(),
           "pi_rmse": np.sqrt(((pis - truth_pi) ** 2).mean(0)).round(3).tolist(),
           "delta_mean": round(float(ds.mean()), 3), "delta_sd": round(float(ds.std()), 3),
           "delta_bias": round(float(ds.mean() - truth_delta), 3)}
    if ds.std() > 0:  # does the readiest type's share move with the shift?
        out["corr_pi_last_delta"] = round(float(np.corrcoef(pis[:, -1], ds)[0, 1]), 3)
    return out


def show(block, names):
    for v in names:
        s = block[v]
        print(f"    {v:36} pi {s['pi_mean']} (sd {s['pi_sd']}, rmse {s['pi_rmse']})  delta {s['delta_mean']:+.3f} "
              f"(sd {s['delta_sd']})", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=3, help="edge-weight types, as chosen in report/rater-types.md")
    ap.add_argument("--lam", type=float, default=100.0, help="L2 penalty, as chosen there on held-out comments")
    ap.add_argument("--restarts", type=int, default=3)
    ap.add_argument("--draws", type=int, default=20, help="real arm: draws of three ratings per comment")
    ap.add_argument("--sims", type=int, default=30, help="simulated arm: repeats per truth")
    ap.add_argument("--lh", action="store_true", help="also simulate on Latent Hatred's binary-task graphs")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    X = graphs(ROOT / "data" / "mhs", "mhs_v8_")
    r = mhs.load_ratings()
    r = r[r.comment_id.astype(str).isin(X.index)].reset_index(drop=True)
    cid = r.comment_id.astype(str).to_numpy()
    n_by = pd.Series(cid).value_counts()
    raters, rater = np.unique(r.annotator_id, return_inverse=True)
    y = (r.hatespeech == 2).to_numpy(float)
    A = X.loc[cid].to_numpy(float)
    pool = rng.permutation(sorted(set(n_by[(n_by >= 3) & (n_by < mhs.LINKING_MIN_RATERS)].index)))
    folds = [set(pool[: len(pool) // 2]), set(pool[len(pool) // 2:])]
    print(f"{len(X)} comments, {len(r)} ratings, {len(raters)} raters; {len(pool)} comments with 3 or more "
          f"ratings in two folds", flush=True)

    G_lh = None
    if args.lh:
        binary = latent.load_binary()
        G_lh = graphs(ROOT / "data" / "exp2", "graph_v8_")
        G_lh = G_lh[G_lh.index.isin(binary.id)][X.columns]
        n_lh = round(0.6 * len(binary))  # the 60/20/20 split's train size
        print(f"Latent Hatred: {len(G_lh)} of {len(binary)} binary-task posts graphed; simulated at {n_lh}", flush=True)

    out = {"n_comments": len(X), "n_ratings": len(r), "n_raters": len(raters), "k": args.k, "lam": args.lam,
           "features": list(X.columns), "folds": []}
    for f, fold in enumerate(folds):
        held = np.isin(cid, list(fold))
        T = fold_types(A[~held], y[~held], rater[~held], len(raters), args.k, args.lam, args.restarts,
                       f"k{args.k}_lam{args.lam:g}_seed{args.seed}_fold{f}_n{len(r)}")
        W, b, Q = T["W"], T["b"], T["Q"]
        print(f"fold {f}: types fitted on {(~held).sum()} ratings; pi {T['pi'].round(3)}, b {b.round(2)}", flush=True)

        # the comment term, from every rating of the fold's comments with the raters' type posteriors
        eta_rows = A[held] @ W.T + b
        _, comment = np.unique(cid[held], return_inverse=True)
        sigma, nll_sigma = pool_mixture.fit_sigma(eta_rows, y[held], comment, Q[rater[held]])
        nll_0 = pool_mixture.sigma_nll(eta_rows, y[held], comment, Q[rater[held]], 0.0)
        print(f"  comment term on {held.sum()} ratings: sigma {sigma:.3f} (latent correlation "
              f"{sigma ** 2 / (1 + sigma ** 2):.3f}); nll per comment {nll_0:.4f} at 0, {nll_sigma:.4f} fitted",
              flush=True)

        # real arm: three ratings per comment, majority kept, raters dropped
        rows = pd.DataFrame({"cid": cid[held], "row": np.flatnonzero(held)})
        real = {v: [] for v in VARIANTS}
        truths, counts = [], []
        for d in range(args.draws):
            rows["key"] = rng.random(len(rows))
            pick = rows[rows.groupby("cid").key.rank(method="first") <= 3]
            per = pick.groupby("cid").row.apply(np.array)
            k_yes = np.array([y[ix].sum() for ix in per])
            z = (k_yes >= 2).astype(float)
            eta = X.loc[per.index].to_numpy(float) @ W.T + b
            truths.append(Q[rater[pick.row.to_numpy()]].mean(0))
            counts.append(np.bincount(k_yes.astype(int), minlength=4) / len(k_yes))
            for v, m in fits(eta, z, sigma, VARIANTS, d).items():
                real[v].append(m)
        truth = np.mean(truths, 0)
        P = pool_mixture.profile(eta, truth, 0.0, sigma)
        spread = {"mean_between_type_var": round(float(P["between_type_var"].mean()), 4),
                  "mean_bernoulli_var": round(float((P["pbar"] * (1 - P["pbar"])).mean()), 4),
                  "corr_types": np.corrcoef(P["P_type"].T).round(3).tolist(), "label_rate": round(float(z.mean()), 3)}
        votes = {"observed": np.mean(counts, 0).round(4).tolist(),
                 "predicted, no comment term": pool_mixture.vote_dist(eta, truth, 0.0, 0.0).mean(0).round(4).tolist(),
                 "predicted, comment term": P["votes"].mean(0).round(4).tolist()}
        fold_out = {"fold": f, "n_comments": len(per), "type_b": b.round(3).tolist(),
                    "pi_em": T["pi"].round(3).tolist(),
                    "weights": [dict(zip(X.columns, w.round(3).tolist())) for w in W],
                    "comment_term": {"sigma": round(sigma, 3), "latent_corr": round(sigma ** 2 / (1 + sigma ** 2), 3),
                                     "n_ratings": int(held.sum()), "nll_per_comment_at_0": round(nll_0, 4),
                                     "nll_per_comment_fitted": round(nll_sigma, 4)},
                    "votes_of_three": votes, "spread": spread,
                    "real": {"truth_pi": truth.round(3).tolist(),
                             **{v: summarize(ms, truth, 0.0) for v, ms in real.items()}}}
        print(f"  yes votes of three, P(0..3): observed {votes['observed']}; predicted without the comment term "
              f"{votes['predicted, no comment term']}, with it {votes['predicted, comment term']}", flush=True)
        print(f"  real arm, {len(per)} comments x {args.draws} draws: truth pi {truth.round(3)}; between-type var "
              f"{spread['mean_between_type_var']} against Bernoulli var {spread['mean_bernoulli_var']}", flush=True)
        show(fold_out["real"], VARIANTS)

        # simulated arm: labels from the model, on this fold's graphs and on Latent Hatred's
        sets = {"MHS fold": X.loc[per.index].to_numpy(float) @ W.T + b}
        if G_lh is not None:
            sets["Latent Hatred"] = G_lh.to_numpy(float) @ W.T + b
        even = np.full(args.k, 1 / args.k)
        known = {"pool as fitted, delta 0, no comment term": (truth, 0.0, 0.0),
                 "even pool, delta +0.3, no comment term": (even, 0.3, 0.0),
                 "pool as fitted, delta 0, comment term": (truth, 0.0, sigma),
                 "even pool, delta +0.3, comment term": (even, 0.3, sigma)}
        sim_names = [v for v in VARIANTS if VARIANTS[v][3]]
        fold_out["simulated"] = {}
        for sname, eta_all in sets.items():
            n = len(eta_all) if sname == "MHS fold" else n_lh
            for kname, (tpi, tdelta, tsigma) in known.items():
                sims = {v: [] for v in sim_names}
                for s in range(args.sims):
                    eta = eta_all if sname == "MHS fold" else eta_all[rng.integers(0, len(eta_all), n)]
                    z = pool_mixture.simulate(eta, tpi, tdelta, tsigma, rng)
                    for v, m in fits(eta, z, sigma, sim_names, s).items():
                        sims[v].append(m)
                key = f"{sname}: {kname}"
                fold_out["simulated"][key] = {"n": n, "truth_pi": np.round(tpi, 3).tolist(), "truth_delta": tdelta,
                                              "truth_sigma": round(tsigma, 3),
                                              **{v: summarize(ms, tpi, tdelta) for v, ms in sims.items()}}
                print(f"  simulated, {key} (n {n}, truth pi {np.round(tpi, 3)})", flush=True)
                show(fold_out["simulated"][key], sim_names)
        out["folds"].append(fold_out)

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"type_recovery_k{args.k}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
