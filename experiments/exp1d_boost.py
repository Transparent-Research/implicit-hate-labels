"""Experiment 1d: gradient boosting with the same likelihoods (ihl.boost).

Features are the frozen ModernBERT-large embeddings of exp1_disagreement.py; same comments, splits,
coding and test set.

    comment level  XGBoost with each head's loss as its objective (majority, soft, betabin, probit)
    rating level   XGBoost probit on rating rows: features = comment embedding + rater severity
                   (leak-free, ihl.raters.residual_severity), so mu and sigma can depend on the rater

Writes results/exp1/boost.json (aggregates only).

    uv run python experiments/exp1d_boost.py --seeds 1 [--heads soft probit] [--no-ratings]
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from ihl import boost, heads, mhs, raters
from ihl.device import describe, pick_device, seed_everything
from ihl.embed import embed

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp1_disagreement import MIN_RATERS, score  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "results" / "exp1"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--heads", nargs="+", default=list(heads.KINDS))
    ap.add_argument("--no-ratings", action="store_true", help="skip the rating-level probit booster")
    ap.add_argument("--coding", default="unclear_is_no", choices=mhs.CODINGS)
    ap.add_argument("--encoder", default="answerdotai/ModernBERT-large")
    args = ap.parse_args()

    device = pick_device()
    xdev = "cuda" if device.type == "cuda" else "cpu"
    ratings = mhs.load_ratings()
    c = mhs.comments(ratings)
    X = embed(c.text.tolist(), args.encoder)
    groups = {g: c[g].to_numpy() for g in mhs.FOCUS_GROUPS}
    k_all, m_all = mhs.votes(c, args.coding)
    rt = raters.ratings_table(ratings, c.index, args.coding)
    r_c = rt.c.to_numpy()

    out_path = OUT / "boost.json"
    runs = json.loads(out_path.read_text())["runs"] if out_path.exists() else []
    for seed in range(args.seeds):
        seed_everything(seed)
        tr, va, te = mhs.split(len(c), seed)
        tr, va, te = (s[m_all[s] >= 1] for s in (tr, va, te))
        te = te[m_all[te] >= MIN_RATERS]
        frac = k_all / np.maximum(m_all, 1)
        tie = np.random.default_rng(seed).random(len(c)) < 0.5
        y_major = np.where(frac == 0.5, tie, frac > 0.5).astype(float)
        kt, mt = k_all[te], m_all[te]

        def record(kind, pred, extra):
            row = {"coding": args.coding, "seed": seed, "head": kind, **extra, "all": score(pred, kt, mt)}
            for g, flag in groups.items():
                sel = flag[te]
                row[g] = score({n: v[sel] for n, v in pred.items()}, kt[sel], mt[sel])
            nonlocal runs
            runs = [r for r in runs if (r["coding"], r["seed"], r["head"]) != (args.coding, seed, kind)]
            runs.append(row)
            a = row["all"]
            print(f"{args.coding} seed {seed} xgb {kind:12s} nll {a['nll']:.4f}  ece {a['ece']:.4f}  "
                  f"split_auc {a['split_auc']:.3f}  rho {a['spread_rho']:.3f}  {extra}", flush=True)

        for kind in args.heads:
            t0 = time.time()
            b = boost.fit_comments(kind, X, k_all, m_all, y_major, tr, va, device=xdev)
            raw = boost.margins(b, X[te])
            m_te = torch.tensor(mt, dtype=torch.float64)
            pred = heads.predict(kind, raw, m_te)
            pred["nll"] = heads.vote_nll(kind, raw, torch.tensor(kt, dtype=torch.float64), m_te) / m_te
            record(kind, {n: v.numpy() for n, v in pred.items()},
                   {"rounds": b.best_iteration + 1, "minutes": round((time.time() - t0) / 60, 1)})

        if not args.no_ratings:
            t0 = time.time()
            sev = raters.residual_severity(rt, tr)
            F = np.hstack([X[r_c], sev[:, None]]).astype(np.float32)
            rows = {n: np.flatnonzero(np.isin(r_c, s)) for n, s in (("tr", tr), ("va", va), ("te", te))}
            b = boost.fit_ratings(F, rt.y.to_numpy(), r_c, rows["tr"], rows["va"], device=xdev)
            raw = boost.margins(b, F[rows["te"]])
            # rows["te"] is in rating order; map each rating to its comment's position in te
            pos = np.searchsorted(te, r_c[rows["te"]], sorter=np.argsort(te))
            rc = torch.tensor(np.argsort(te)[pos])
            y = torch.tensor(rt.y.to_numpy()[rows["te"]], dtype=torch.float64)
            with torch.no_grad():
                nll, p_split, D = raters.rating_terms("probit", raw, 0.0, rc, y, len(te))
            Ep = heads.predict("probit", raw, torch.ones(len(raw), dtype=torch.float64))["Ep"]
            Ep_c = torch.zeros(len(te), dtype=torch.float64).index_add_(0, rc, Ep) / torch.tensor(mt)
            record("probit+sev", {"nll": nll.numpy(), "P_split": p_split.numpy(), "D": D.numpy(),
                                  "Ep": Ep_c.numpy()},
                   {"rounds": b.best_iteration + 1, "minutes": round((time.time() - t0) / 60, 1)})

        OUT.mkdir(parents=True, exist_ok=True)
        meta = {"features": f"{args.encoder} frozen mean-pooled embeddings", **describe(device)}
        out_path.write_text(json.dumps({"meta": meta, "runs": runs}, indent=1))


if __name__ == "__main__":
    main()
