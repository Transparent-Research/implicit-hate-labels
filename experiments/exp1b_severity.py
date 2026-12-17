"""Experiment 1b: how much of the disagreement comes from who the raters were?

Same data, embeddings, splits and test comments as exp1_disagreement.py. Each vote now depends on the
comment and on its rater's severity (ihl.raters), scored given the comment's actual raters:

    severity  none         the exp1 soft and probit heads (beta = 0)
              dataset      the dataset's annotator_severity (its authors' IRT fit to all ratings,
                           test comments included, so slightly optimistic)
              train_resid  leak-free: from training comments only (ihl.raters.residual_severity)
    text      True / False (False = raters only: one shared comment score plus each rater's shift)

Writes results/exp1/severity.json and severity.md.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from ihl import mhs, raters
from ihl.device import describe, pick_device, seed_everything
from ihl.embed import embed

OUT = Path(__file__).resolve().parents[1] / "results" / "exp1"
MIN_RATERS = 3
VARIANTS = [  # (kind, severity, text)
    ("soft", "none", True), ("probit", "none", True),
    ("soft", "dataset", True), ("probit", "dataset", True),
    ("soft", "train_resid", True), ("probit", "train_resid", True),
    ("soft", "dataset", False), ("soft", "train_resid", False),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--encoder", default="answerdotai/ModernBERT-large")
    ap.add_argument("--width", type=int, default=256, help="hidden width of each head; 0 = linear")
    args = ap.parse_args()
    stem = "severity_linear" if args.width == 0 else "severity"

    device = pick_device()
    t0 = time.time()
    ratings = mhs.load_ratings()
    c = mhs.comments(ratings)
    X = embed(c.text.tolist(), args.encoder)

    runs = []
    for coding in mhs.CODINGS:
        rt = raters.ratings_table(ratings, c.index, coding)
        k_all, m_all = mhs.votes(c, coding)
        r_c = torch.tensor(rt.c.to_numpy(), device=device)
        r_y = torch.tensor(rt.y.to_numpy(), dtype=torch.float32, device=device)
        for seed in range(args.seeds):
            tr, va, te = mhs.split(len(c), seed)
            tr, va, te = (s[m_all[s] >= 1] for s in (tr, va, te))
            te = te[m_all[te] >= MIN_RATERS]
            mean, std = X[tr].mean(0), X[tr].std(0) + 1e-6
            Xs = torch.tensor((X - mean) / std, device=device)
            sev = {"none": np.zeros(len(rt)), "dataset": rt.s_dataset.to_numpy(),
                   "train_resid": raters.residual_severity(rt, tr)}
            idx = {n: torch.tensor(s, device=device) for n, s in (("tr", tr), ("va", va), ("te", te))}
            ri_te, rc_te = raters.gather(r_c, idx["te"])
            k, m = k_all[te], m_all[te]
            split = (k > 0) & (k < m)
            pair = 2 * k * (m - k) / (m * (m - 1))

            for kind, sname, text in VARIANTS:
                seed_everything(seed)
                r_s = torch.tensor(sev[sname], dtype=torch.float32, device=device)
                model = raters.fit(kind, Xs, r_c, r_y, r_s, idx["tr"], idx["va"], use_text=text, width=args.width)
                with torch.no_grad():
                    nll, p_split, D = (v.double().cpu().numpy() for v in raters.comment_terms(
                        model, Xs, rc_te, r_y[ri_te], r_s[ri_te], idx["te"]))
                row = {"coding": coding, "seed": seed, "head": kind, "severity": sname, "text": text,
                       "beta": float(model.beta), "n": int(len(te)), "nll": float(nll.mean()),
                       "split_auc": float(roc_auc_score(split, p_split)),
                       "spread_rho": float(spearmanr(D, pair).statistic)}
                runs.append(row)
                print(f"{coding:16s} seed {seed} {kind:6s} {sname:11s} text={text!s:5s} beta {row['beta']:+.2f}  "
                      f"nll {row['nll']:.4f}  split_auc {row['split_auc']:.3f}  rho {row['spread_rho']:.3f}")

    OUT.mkdir(parents=True, exist_ok=True)
    meta = {"encoder": args.encoder, "width": args.width, "min_raters": MIN_RATERS, "seconds": round(time.time() - t0),
            **describe(device)}
    (OUT / f"{stem}.json").write_text(json.dumps({"meta": meta, "runs": runs}, indent=1))

    df = pd.DataFrame(runs)
    lines = ["# Experiment 1b: rater severity", "", f"Run metadata: `{json.dumps(meta)}`", "",
             "Test comments with three or more raters, scored given each comment's actual raters; "
             f"{args.seeds} seeds. beta is the learned weight on severity.", ""]
    for coding, d in df.groupby("coding", sort=False):
        lines += [f"## {coding}", "", "| head | severity | text | β | NLL per vote ↓ | split AUC ↑ | spread ρ ↑ |",
                  "|---|---|---|---|---|---|---|"]
        for (kind, sname, text), g in d.groupby(["head", "severity", "text"], sort=False):
            lines.append(f"| {kind} | {sname} | {'yes' if text else 'no'} | {g.beta.mean():+.2f} | "
                         + " | ".join(f"{g[x].mean():.3f} ± {g[x].std():.3f}"
                                      for x in ("nll", "split_auc", "spread_rho")) + " |")
        lines.append("")
    (OUT / f"{stem}.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
