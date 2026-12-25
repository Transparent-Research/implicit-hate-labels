"""The LLM against itself on training posts: the v8 graph of record against a second v8 graph of the same post
(data/exp2/regraph_v8_train, step 4 of report/small-graph-model.md). Per feature and per kind, the share of posts
where the two graphs differ, which is the noise floor a small model's error should be read against, and the
target's reliability by feature. Writes results/exp2/regraph_agreement.json (aggregates only).

    uv run python experiments/regraph_agreement.py [--campaign regraph_v8_train]
"""

import argparse
import json
from pathlib import Path

import numpy as np
from soft_graph_stack import specs_of, targets_of
from graph_predict_curve import kinds
from stack_lib import OUT, corpus

from ihl import graph_features

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign", default="regraph_v8_train")
    args = ap.parse_args()
    df, Xh, feats, has_graph = corpus()
    G2 = graph_features.load(ROOT / "data" / "exp2" / args.campaign)
    ids = df.id[has_graph]
    G2 = G2.loc[G2.index.intersection(ids)]
    pos = {i: k for k, i in enumerate(df.id)}
    r = np.array([pos[i] for i in G2.index])
    specs = specs_of(feats)
    T1 = targets_of(np.nan_to_num(Xh[r]), feats, specs)
    T2 = targets_of(np.nan_to_num(G2[feats].to_numpy(float)), feats, specs)
    diff = T1 != T2
    kind = kinds(feats)
    y = df.y.to_numpy()[r]
    per_feature = {f: float(diff[:, j].mean()) for j, f in enumerate(feats)}
    by_kind = {k: float(diff[:, [j for j, f in enumerate(feats) if kind[f] == k]].sum(1).mean()) for k in set(kind.values())}
    rate1 = {f: float((T1[:, j] > 0).mean()) for j, f in enumerate(feats)}
    # agreement conditional on either graph having the feature (for binary features): how stable is a positive?
    pos_stable = {f: float(((T1[:, j] > 0) & (T2[:, j] > 0)).sum() / max(((T1[:, j] > 0) | (T2[:, j] > 0)).sum(), 1))
                  for j, (f, w) in enumerate(specs) if w == 1}
    out = {"campaign": args.campaign, "n_posts": int(len(r)), "share_hate": float(y.mean()),
           "features_differing_per_post": float(diff.sum(1).mean()), "by_class": {"hate": float(diff[y == 1].sum(1).mean()), "not": float(diff[y == 0].sum(1).mean())},
           "by_kind": by_kind, "per_feature_differ": per_feature, "per_feature_rate": rate1, "positive_jaccard": pos_stable,
           "posts_identical": float((~diff).all(1).mean())}
    (OUT / "regraph_agreement.json").write_text(json.dumps(out, indent=1))
    print(f"{len(r)} training posts graphed twice ({100 * y.mean():.0f}% hate): the two graphs differ on {diff.sum(1).mean():.2f} of {len(feats)} features "
          f"(hate {out['by_class']['hate']:.2f}, not {out['by_class']['not']:.2f}); {100 * out['posts_identical']:.1f}% identical")
    print("  by kind: " + ", ".join(f"{k} {v:.2f}" for k, v in sorted(by_kind.items())))
    worst = sorted(per_feature.items(), key=lambda kv: -kv[1])[:8]
    print("  least stable features: " + ", ".join(f"{f} {v:.2f}" for f, v in worst))
    rare = sorted(pos_stable.items(), key=lambda kv: kv[1])[:8]
    print("  least stable positives (jaccard): " + ", ".join(f"{f} {v:.2f}" for f, v in rare))


if __name__ == "__main__":
    main()
