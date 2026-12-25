"""The rating-level boosted probit with the rater's leak-free severity (experiments/mhs_graph_heads.py, head
probit+sev), rerun to keep its per-comment test NLL, so the joint model (joint_rater_edges.py) can be compared
with it comment by comment. Same splits, features, booster and scoring as mhs_graph_heads.py; writes
outputs/joint/baseline/<features>_seed<k>.npz (test comment indices and per-comment vote NLL, the comment's votes scored
together as the booster's probit does, and each vote scored alone), git-ignored.

    uv run python experiments/joint_baseline_percomment.py --seeds 5
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

from ihl import boost, mhs, raters
from ihl.device import pick_device, seed_everything
from ihl.embed import embed

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
from exp1_disagreement import MIN_RATERS  # noqa: E402
from mhs_graph_heads import mhs_graphs  # noqa: E402

OUT = ROOT / "outputs" / "joint" / "baseline"


def marginal_nll(raw, y, rc, n):
    """Each vote scored alone: P(yes) = Phi(mu / sqrt(1 + sigma^2)), the booster's probit averaged over the comment's
    shared draw; per-comment mean of the Bernoulli NLL."""
    from ihl.heads import _probit_params
    mu, sigma = _probit_params(raw)
    p = torch.special.ndtr(mu / torch.sqrt(1 + sigma ** 2)).clamp(1e-7, 1 - 1e-7)
    v = -(y * torch.log(p) + (1 - y) * torch.log(1 - p))
    m = torch.zeros(n, dtype=v.dtype).index_add_(0, rc, torch.ones_like(v))
    return (torch.zeros(n, dtype=v.dtype).index_add_(0, rc, v) / m).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--sets", default="graph,emb+graph")
    args = ap.parse_args()
    device = pick_device()
    xdev = "cuda" if device.type == "cuda" else "cpu"
    ratings = mhs.load_ratings()
    c = mhs.comments(ratings)
    G = mhs_graphs().reindex(c.index.astype(str))
    feats = {"graph": G.to_numpy(np.float32)}
    if "emb+graph" in args.sets:
        feats["emb+graph"] = np.hstack([embed(c.text.tolist(), "answerdotai/ModernBERT-large"), feats["graph"]])
    k_all, m_all = mhs.votes(c, "unclear_is_no")
    rt = raters.ratings_table(ratings, c.index, "unclear_is_no")
    r_c = rt.c.to_numpy()
    OUT.mkdir(parents=True, exist_ok=True)
    for seed in range(args.seeds):
        seed_everything(seed)
        tr, va, te = mhs.split(len(c), seed)
        tr, va, te = (s[m_all[s] >= 1] for s in (tr, va, te))
        te = te[m_all[te] >= MIN_RATERS]
        mt = m_all[te]
        sev = raters.residual_severity(rt, tr)
        for fs in args.sets.split(","):
            X = feats[fs]
            Fr = np.hstack([X[r_c], sev[:, None]]).astype(np.float32)
            rows = {n: np.flatnonzero(np.isin(r_c, s)) for n, s in (("tr", tr), ("va", va), ("te", te))}
            b = boost.fit_ratings(Fr, rt.y.to_numpy(), r_c, rows["tr"], rows["va"], device=xdev)
            raw = boost.margins(b, Fr[rows["te"]])
            pos = np.searchsorted(te, r_c[rows["te"]], sorter=np.argsort(te))
            rc = torch.tensor(np.argsort(te)[pos])
            yv = torch.tensor(rt.y.to_numpy()[rows["te"]], dtype=torch.float64)
            with torch.no_grad():
                nll, _, _ = raters.rating_terms("probit", raw, 0.0, rc, yv, len(te))
            nll = nll.numpy()
            marg = marginal_nll(raw, yv, rc, len(te))
            np.savez(OUT / f"{fs.replace('+', '_')}_seed{seed}.npz", te=te, nll=nll, nll_marginal=marg)
            print(f"seed {seed} {fs:10s} vote nll {nll.mean():.4f}, each vote alone {marg.mean():.4f}, on {len(te)} comments (mean ratings {mt.mean():.1f})", flush=True)


if __name__ == "__main__":
    main()
