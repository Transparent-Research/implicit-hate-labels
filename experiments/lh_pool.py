"""Latent Hatred's annotator pool as a mixture of MHS rater types: its shares, its threshold, each post's reading.

The plan in NEXT.md: Latent Hatred releases one label per post, the majority of three anonymous workers, so the
rater types come from MHS (edge-weight types, ihl.judge_mixture, fitted on every MHS rating of a graphed comment)
and Latent Hatred contributes only its pool's shares pi and a threshold shift delta for its own question ("implicit
hate" is not MHS's "hate speech"), with the shared comment term sigma carried over from MHS (ihl.pool_mixture).
sigma is the mean over folds of experiments/type_recovery.py's estimate unless --sigma is given; that script is
also the evidence that pi is identified at this size with the comment term and is not without it.

On each seed's split of the binary task (ihl.latent.split, 60/20/20; every post is graphed), fitted on train and
validation (the direct queries' L2 penalty chosen on validation first):

    pool                   pi and delta, majority-of-three link with the comment term: the plan, 3 parameters
    pool, no comment term  the same with sigma 0
    pool, plain link       P(label = 1) = pbar, the plan as first written
    MHS pool               pi held at MHS's shares, delta alone: does the Latent Hatred pool differ from MHS's?
    direct query           probit on the same 13 graph features, L2 chosen on validation: the crowd's own query
    direct query, full     probit on every graph feature: what the 13 leave out

Scored on test (NLL, AUC, ECE, Brier), with a paired bootstrap against the direct query. A bootstrap over train
posts gives the sampling spread of pi and delta (epistemic, apart from the spread between types), and the pool is
refitted with sigma halved and raised by half. Each test post's reading (pool_mixture.profile: each type's P(yes),
pbar, the between-type variance, P(k of 3 say yes), P(majority yes)) is taken under the fitted pool and under the
MHS pool (MHS's shares with Latent Hatred's shift), since type-recovery shows pi is not identified from majority
labels; it goes to outputs/preds/ with post ids and no text. Aggregates to results/exp2/lh_pool.json, by stage-2
implicit class among them: how much of a worker's vote variance pbar (1 - pbar) comes from which type the worker
is, and how much the post's workers share through the comment term (their votes' correlation). The raw spread
between types is largest near pbar = 0.5 whatever the post, so the shares are the fair comparison across classes.

    uv run python experiments/lh_pool.py
"""

import argparse
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import json
from pathlib import Path

import numpy as np
import pandas as pd
from judge_query import ece, fit_probit
from scipy.stats import norm
from sklearn.metrics import roc_auc_score
from type_recovery import fold_types, graphs

from ihl import graph_features, latent, mhs, pool_mixture

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "exp2"
PREDS = ROOT / "outputs" / "preds"
LAMS = (0.01, 0.1, 1, 10, 100)


def nll(p, y):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def score(p, y):
    return {"nll": round(nll(p, y), 4), "auc": round(float(roc_auc_score(y, p)), 4), "ece": round(ece(p, y), 4),
            "brier": round(float(((p - y) ** 2).mean()), 4)}


def paired_bootstrap(pa, pb, y, n=2000, seed=0):
    """Differences (b - a) in nll and auc with 95% intervals, resampling test posts."""
    rng = np.random.default_rng(seed)
    d = {"nll": [], "auc": []}
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        d["nll"].append(nll(pb[i], y[i]) - nll(pa[i], y[i]))
        d["auc"].append(roc_auc_score(y[i], pb[i]) - roc_auc_score(y[i], pa[i]))
    return {k: {"mean": round(float(np.mean(v)), 4), "lo": round(float(np.percentile(v, 2.5)), 4),
                "hi": round(float(np.percentile(v, 97.5)), 4)} for k, v in d.items()}


def direct(X, y, tr, va):
    """Probit with the L2 penalty chosen on validation, refitted on train + validation."""
    val = {}
    for lam in LAMS:
        w, b = fit_probit(X[tr], y[tr], lam)
        val[lam] = nll(norm.cdf(X[va] @ w + b), y[va])
    lam = min(val, key=val.get)
    w, b = fit_probit(X[np.concatenate([tr, va])], y[np.concatenate([tr, va])], lam)
    return lambda Z: norm.cdf(Z @ w + b), lam


def reading(eta, pi, delta, sigma, stage2):
    """Each test post's profile under this pool, and its summary: how much of a worker's vote variance
    pbar (1 - pbar) comes from which type the worker is and how much the post's workers share through the comment
    term, overall and by stage-2 class, with each type's mean P(yes)."""
    P = pool_mixture.profile(eta, pi, delta, sigma)
    vv = P["pbar"] * (1 - P["pbar"])
    type_share, shared_share = P["between_type_var"] / vv, P["shared_var"] / vv
    sd = np.sqrt(P["between_type_var"])
    by_class = {c: {"n": int(m.sum()), "pbar": round(float(P["pbar"][m].mean()), 4),
                    "P_type": P["P_type"][m].mean(0).round(3).tolist(),
                    "between_type_sd": round(float(sd[m].mean()), 4),
                    "type_share": round(float(type_share[m].mean()), 4),
                    "shared_share": round(float(shared_share[m].mean()), 4)}
                for c in pd.unique(stage2) if (m := stage2 == c).sum() >= 20}
    quantiles = dict(zip(("10", "50", "90"), np.percentile(sd, [10, 50, 90]).round(4).tolist()))
    return P, {"between_type_sd_quantiles": quantiles,
               "type_share_mean": round(float(type_share.mean()), 4),
               "shared_share_mean": round(float(shared_share.mean()), 4),
               "mean_votes_of_three": P["votes"].mean(0).round(4).tolist(), "by_stage2_class": by_class}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--lam", type=float, default=100.0)
    ap.add_argument("--restarts", type=int, default=3)
    ap.add_argument("--sigma", type=float, default=None, help="default: type_recovery's mean over folds")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--boot", type=int, default=30, help="bootstrap refits of the pool on resampled train posts")
    args = ap.parse_args()

    if args.sigma is None:
        rec = json.loads((ROOT / "results" / "exp3" / f"type_recovery_k{args.k}.json").read_text())
        args.sigma = float(np.mean([f["comment_term"]["sigma"] for f in rec["folds"]]))
    sigma = args.sigma

    # rater types on every MHS rating of a graphed comment
    X_mhs = graphs(ROOT / "data" / "mhs", "mhs_v8_")
    r = mhs.load_ratings()
    r = r[r.comment_id.astype(str).isin(X_mhs.index)].reset_index(drop=True)
    raters, rater = np.unique(r.annotator_id, return_inverse=True)
    T = fold_types(X_mhs.loc[r.comment_id.astype(str)].to_numpy(float), (r.hatespeech == 2).to_numpy(float), rater,
                   len(raters), args.k, args.lam, args.restarts, f"k{args.k}_lam{args.lam:g}_all_n{len(r)}")
    W, b, pi_mhs = T["W"], T["b"], T["pi"]
    print(f"MHS types on {len(r)} ratings: pi {pi_mhs.round(3)}, b {b.round(2)}; sigma {sigma:.3f}", flush=True)

    df = latent.load_binary()
    full = graphs(ROOT / "data" / "exp2", "graph_v8_", compact=False)
    full = full.reindex(df.id)
    if full.isna().any(axis=None):
        raise SystemExit(f"{full.isna().any(axis=1).sum()} binary-task posts have no v8 graph")
    G = graph_features.compact(full)[X_mhs.columns].to_numpy(float)
    F = full.to_numpy(float)
    y = df.y.to_numpy(float)
    eta = G @ W.T + b
    stage2 = latent.load_stage2().reindex(df.id).fillna("not_hate").to_numpy()
    print(f"Latent Hatred: {len(df)} posts, base rate {y.mean():.3f}", flush=True)

    out = {"k": args.k, "lam": args.lam, "sigma": round(sigma, 4), "mhs": {"pi": pi_mhs.round(3).tolist(),
           "b": b.round(3).tolist(), "n_ratings": len(r)}, "features": list(X_mhs.columns), "seeds": {}}
    PREDS.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        tr, va, te = latent.split(df.y.to_numpy(), seed)
        fit_rows = np.concatenate([tr, va])  # the pool has no penalty to choose; it fits on train + validation
        e, z = eta[fit_rows], y[fit_rows]
        pools = {"pool": pool_mixture.fit(e, z, sigma, seed=seed),
                 "pool, no comment term": pool_mixture.fit(e, z, 0.0, seed=seed),
                 "pool, plain link": pool_mixture.fit(e, z, 0.0, link="plain", seed=seed),
                 "MHS pool": pool_mixture.fit(e, z, sigma, pi=pi_mhs)}
        sens = {f"sigma x {f}": pool_mixture.fit(e, z, f * sigma, seed=seed) for f in (0.5, 1.5)}
        preds = {name: (norm.cdf(eta[te] + m["delta"]) @ m["pi"] if name == "pool, plain link" else
                        pool_mixture.majority(eta[te], m["pi"], m["delta"],
                                              0.0 if name == "pool, no comment term" else sigma))
                 for name, m in pools.items()}
        f13, lam13 = direct(G, y, tr, va)
        f45, lam45 = direct(F, y, tr, va)
        preds["direct query"], preds["direct query, full"] = f13(G[te]), f45(F[te])
        yt = y[te]
        scores = {k: score(p, yt) for k, p in preds.items()}

        rng = np.random.default_rng(seed)
        boot = [pool_mixture.fit(e[i], z[i], sigma, starts=1, seed=seed)
                for i in (rng.integers(0, len(z), len(z)) for _ in range(args.boot))]
        bp, bd = np.array([m["pi"] for m in boot]), np.array([m["delta"] for m in boot])

        readings = {name: reading(eta[te], pools[name]["pi"], pools[name]["delta"], sigma, stage2[te])
                    for name in ("pool", "MHS pool")}
        profiles = {("mhs_" if name == "MHS pool" else "") + k: v
                    for name, (P, _) in readings.items() for k, v in P.items()}
        np.savez(PREDS / f"lh_pool_seed{seed}.npz", ids=df.id.iloc[te].to_numpy(), y=yt, **{
            k.replace(" ", "_").replace(",", ""): v for k, v in preds.items()}, **profiles)

        res = {"n_fit": len(fit_rows), "n_test": len(te), "lam_direct": lam13, "lam_direct_full": lam45,
               "fits": {k: {"pi": np.round(m["pi"], 3).tolist(), "delta": round(m["delta"], 3),
                            "train_nll": round(m["nll"], 4)} for k, m in {**pools, **sens}.items()},
               "pool_bootstrap": {"pi_sd": bp.std(0).round(3).tolist(), "delta_sd": round(float(bd.std()), 3),
                                  "pi_lo": np.percentile(bp, 2.5, 0).round(3).tolist(),
                                  "pi_hi": np.percentile(bp, 97.5, 0).round(3).tolist()},
               "test": scores,
               "paired_vs_direct": {k: paired_bootstrap(preds["direct query"], preds[k], yt, seed=seed)
                                    for k in ("pool", "MHS pool", "direct query, full")},
               "reading": {name: summary for name, (_, summary) in readings.items()}}
        out["seeds"][seed] = res
        print(f"seed {seed}: fit on {len(fit_rows)}, test {len(te)}", flush=True)
        for k, m in {**pools, **sens}.items():
            print(f"  {k:22} pi {np.round(m['pi'], 3)}  delta {m['delta']:+.3f}  train nll {m['nll']:.4f}", flush=True)
        print(f"  pool bootstrap: pi sd {res['pool_bootstrap']['pi_sd']}, delta sd {res['pool_bootstrap']['delta_sd']}")
        for k, s in scores.items():
            print(f"  {k:22} test nll {s['nll']:.4f}  auc {s['auc']:.4f}  ece {s['ece']:.4f}  brier {s['brier']:.4f}")
        for k, d in res["paired_vs_direct"].items():
            print(f"  {k} - direct query: nll {d['nll']['mean']:+.4f} [{d['nll']['lo']:+.4f}, {d['nll']['hi']:+.4f}]  "
                  f"auc {d['auc']['mean']:+.4f} [{d['auc']['lo']:+.4f}, {d['auc']['hi']:+.4f}]", flush=True)
        for name, (_, rd) in readings.items():
            print(f"  reading under the {name} (pi {np.round(pools[name]['pi'], 3)}): a worker's vote variance is "
                  f"{rd['type_share_mean']:.3f} which type, {rd['shared_share_mean']:.3f} shared with the post's other "
                  f"workers; by stage-2 class, type share, shared share, pbar, each type's P(yes):")
            for c, v in sorted(rd["by_stage2_class"].items(), key=lambda kv: -kv[1]["type_share"]):
                print(f"    {c:18} {v['type_share']:.3f}  {v['shared_share']:.3f}  {v['pbar']:.2f}  {v['P_type']}  "
                      f"(n {v['n']})", flush=True)

    seeds = list(out["seeds"].values())
    out["mean_over_seeds"] = {
        "test": {k: {m: round(float(np.mean([s["test"][k][m] for s in seeds])), 4) for m in seeds[0]["test"][k]}
                 for k in seeds[0]["test"]},
        "fits": {k: {"pi": np.mean([s["fits"][k]["pi"] for s in seeds], 0).round(3).tolist(),
                     "pi_sd_over_seeds": np.std([s["fits"][k]["pi"] for s in seeds], 0).round(3).tolist(),
                     "delta": round(float(np.mean([s["fits"][k]["delta"] for s in seeds])), 3)}
                 for k in seeds[0]["fits"]}}
    print("mean over seeds:")
    for k, s in out["mean_over_seeds"]["test"].items():
        print(f"  {k:22} test nll {s['nll']:.4f}  auc {s['auc']:.4f}  ece {s['ece']:.4f}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "lh_pool.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
