"""Experiment 1: can a model predict when people will disagree about hate speech?

Measuring Hate Speech, frozen ModernBERT-large embeddings, four heads (ihl.heads), five comment-level
splits, two codings of the "unclear" answer (ihl.mhs). Scored on test comments with three or more raters:

    nll        held-out vote NLL per vote, averaged over comments (lower is better)
    ece        calibration of the predicted vote fraction, 10 equal-count bins
    split_auc  AUC of P(not unanimous | m) for comments where raters split
    spread_auc AUC of D, the predicted chance two raters disagree (ignores m)
    spread_rho Spearman between D and the observed pairwise disagreement 2k(m-k)/(m(m-1))

Writes results/exp1/results.json (aggregates only; no comment text).

    uv run python experiments/exp1_disagreement.py [--seeds 5] [--encoder answerdotai/ModernBERT-large]
    uv run python experiments/exp1_disagreement.py --width 0   # linear heads -> results_linear.json
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from ihl import heads, mhs
from ihl.device import describe, pick_device, seed_everything
from ihl.embed import embed

OUT = Path(__file__).resolve().parents[1] / "results" / "exp1"
MIN_RATERS = 3


def ece(p, y, bins=10):
    order = np.argsort(p)
    return sum(len(b) * abs(p[b].mean() - y[b].mean()) for b in np.array_split(order, bins)) / len(p)


def score(pred, k, m):
    frac = k / m
    split = (k > 0) & (k < m)
    pair = 2 * k * (m - k) / (m * (m - 1))
    out = {
        "n": int(len(k)),
        "nll": float(pred["nll"].mean()),
        "ece": float(ece(pred["Ep"], frac)),
        "spread_rho": float(spearmanr(pred["D"], pair).statistic),
    }
    if 0 < split.sum() < len(split):
        out["split_auc"] = float(roc_auc_score(split, pred["P_split"]))
        out["spread_auc"] = float(roc_auc_score(split, pred["D"]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--encoder", default="answerdotai/ModernBERT-large")
    ap.add_argument("--width", type=int, default=256, help="hidden width of each head; 0 = linear")
    args = ap.parse_args()

    device = pick_device()
    t0 = time.time()
    c = mhs.comments(mhs.load_ratings())
    X = embed(c.text.tolist(), args.encoder)
    print(f"{len(c)} comments, embeddings {X.shape}, {time.time() - t0:.0f}s")
    Xt = torch.tensor(X, device=device)
    groups = {g: c[g].to_numpy() for g in mhs.FOCUS_GROUPS}

    runs = []
    for coding in mhs.CODINGS:
        k_all, m_all = mhs.votes(c, coding)
        for seed in range(args.seeds):
            seed_everything(seed)
            tr, va, te = mhs.split(len(c), seed)
            tr, va, te = (s[m_all[s] >= 1] for s in (tr, va, te))  # all-"unclear" comments have no votes
            te = te[m_all[te] >= MIN_RATERS]

            mean, std = X[tr].mean(0), X[tr].std(0) + 1e-6
            Xs = (Xt - torch.tensor(mean, device=device)) / torch.tensor(std, device=device)
            k = torch.tensor(k_all, dtype=torch.float32, device=device)
            m = torch.tensor(m_all, dtype=torch.float32, device=device)
            frac = k / m.clamp(min=1)
            tie = torch.rand(len(c), device=device) < 0.5
            y_major = torch.where(frac == 0.5, tie.float(), (frac > 0.5).float())
            idx = {n: torch.tensor(s, device=device) for n, s in (("tr", tr), ("va", va), ("te", te))}

            for kind in heads.KINDS:
                net = heads.fit(kind, Xs, k, m, y_major, idx["tr"], idx["va"], width=args.width)
                with torch.no_grad():
                    raw = net(Xs[idx["te"]])
                    pred = heads.predict(kind, raw, m[idx["te"]])
                    pred["nll"] = heads.vote_nll(kind, raw, k[idx["te"]], m[idx["te"]]) / m[idx["te"]]
                pred = {n: v.double().cpu().numpy() for n, v in pred.items()}
                kt, mt = k_all[te], m_all[te]
                row = {"coding": coding, "seed": seed, "head": kind, "all": score(pred, kt, mt)}
                for g, flag in groups.items():
                    sel = flag[te]
                    row[g] = score({n: v[sel] for n, v in pred.items()}, kt[sel], mt[sel])
                runs.append(row)
                a = row["all"]
                print(f"{coding:16s} seed {seed} {kind:9s} nll {a['nll']:.4f}  ece {a['ece']:.4f}  "
                      f"split_auc {a['split_auc']:.3f}  spread_auc {a['spread_auc']:.3f}  "
                      f"rho {a['spread_rho']:.3f}")

    OUT.mkdir(parents=True, exist_ok=True)
    meta = {"encoder": args.encoder, "pooling": "masked mean, frozen", "width": args.width, "min_raters": MIN_RATERS,
            "split": "70/10/20 by comment_id", "seconds": round(time.time() - t0), **describe(device)}
    path = OUT / ("results_linear.json" if args.width == 0 else "results.json")
    path.write_text(json.dumps({"meta": meta, "runs": runs}, indent=1))
    print("wrote", path)


if __name__ == "__main__":
    main()
