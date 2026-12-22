"""The pilot on the 96 posts of graph_v8_train_r1: the LLM's noise floor, cheaper arms, and patch mode.

Reference: the campaign's Opus 5.5 Batch graphs. Each arm re-graphs the same posts on the subscription lane
(graph_campaign.py, graph_patch.py) and is scored like the local predictor: wrong features of 45 against the
reference, by feature kind, with a bootstrap interval over posts; tokens, seconds and notional cost per post
from the pack records. Patch arms with injected errors add the survival rate: the share of injected draft
errors still present in the output, which is what anchoring would look like. The local predictor's own
wrong count on the same posts (outputs/preds/graph_predict_holdout.parquet; it never saw them) sits in the
same table. Writes results/exp2/pilot_floor.json; arms without output yet are skipped.

    uv run python experiments/pilot_floor.py
"""

import json
from pathlib import Path

import graph_local
import numpy as np
import pandas as pd
from graph_patch import CATEGORICAL, levels_from_features
from graph_predict_curve import kinds

from ihl import graph_features as gf

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "exp2"
REFERENCE = "graph_v8_train_r1"
ARMS = {
    "pilot_floor_opus": "Opus 5.5 from scratch (noise floor)",
    "pilot_floor_sonnet": "Sonnet 5.5 from scratch",
    "pilot_floor_opus_low": "Opus 5.5, effort low, from scratch",
    "pilot_patch_local": "Opus patch mode, local model's draft",
    "pilot_patch_inj10": "Opus patch mode, reference with 10% injected errors",
    "pilot_patch_inj25": "Opus patch mode, reference with 25% injected errors",
}


def wrong_matrix(X: pd.DataFrame, R: pd.DataFrame) -> pd.DataFrame:
    """Post x feature: 1 where the arm disagrees with the reference, on the predictor's comparison."""
    W = {}
    for f in R.columns:
        a, b = X[f].to_numpy(float), R[f].to_numpy(float)
        if f == "n_hostile_edges":
            a, b = np.minimum(a, 4), np.minimum(b, 4)
        W[f] = (~np.isclose(a, b, atol=1e-6)).astype(int)
    return pd.DataFrame(W, index=R.index)


def boot_mean(x, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    m = [rng.choice(x, len(x), replace=True).mean() for _ in range(n)]
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def main():
    R = gf.load(DATA / REFERENCE)
    kind = kinds(list(R.columns))
    rows = []
    hold = ROOT / "outputs" / "preds" / "graph_predict_holdout.parquet"
    if hold.exists():
        H = pd.read_parquet(hold)
        H = H[H.index.isin(R.index)]
        if len(H):
            rows.append({"arm": "local predictor (fine-tuned ModernBERT-large), no LLM", "n": int(len(H)),
                         "wrong_of_45": float(H.actual_wrong.mean()), "ci95": boot_mean(H.actual_wrong.to_numpy()),
                         "output_tokens_per_post": 0.0, "cost_usd_notional_per_1000": 0.0})
    for arm, label in ARMS.items():
        d = DATA / arm
        if not d.exists() or not any(d.glob("*.json")):
            continue
        X = gf.load(d)
        ids = X.index.intersection(R.index)
        X, Rr = X.loc[ids], R.loc[ids]
        W = wrong_matrix(X, Rr)
        per_post = W.sum(1).to_numpy()
        by_kind = W.T.groupby(pd.Series(kind)).sum().T.mean().to_dict()
        row = {"arm": label, "campaign": arm, "n": int(len(ids)), "wrong_of_45": float(per_post.mean()),
               "ci95": boot_mean(per_post), "wrong_by_kind": {k: float(v) for k, v in by_kind.items()},
               "worst_features": W.mean().sort_values(ascending=False).head(8).round(3).to_dict()}
        u = graph_local.usage(d)
        row.update({k: u.get(k) for k in ("output_tokens_per_post", "cost_usd_notional_per_1000")})
        if u.get("posts"):
            row["thinking_tokens_per_post"] = u["thinking_tokens"] / u["posts"]
            row["seconds_per_post"] = u["seconds"] / u["posts"]
        recs = {p.stem: json.loads(p.read_text()) for p in d.glob("*.json")}
        inj = {pid: r["_patch"]["injected"] for pid, r in recs.items() if r.get("_patch", {}).get("injected")}
        if inj:
            surv, by = [], {"edge": [], "dimension": [], "other": []}
            def columns_of(unit):   # a flipped unit's feature columns: form/overtness are one-hot groups
                return [c for c in W.columns if c == unit or c.startswith(unit + ":")] if unit in CATEGORICAL else [unit]
            touched = {pid: {c for u_ in fl for c in columns_of(u_)} for pid, fl in inj.items()}
            for pid, flips in inj.items():
                out = levels_from_features(X.loc[pid].to_dict())
                for u_, fl in flips.items():
                    s = int(out[u_] == fl["to"])
                    surv.append(s)
                    by["edge" if u_.startswith("edge:") else "dimension" if u_ in gf.ORDINAL or u_ == "overtness" else "other"].append(s)
            # wrong on units the injection did not touch, against the from-scratch arm's wrong on the same units
            untouched = np.mean([W.loc[pid, [f for f in W.columns if f not in touched[pid]]].sum() for pid in inj])
            row["injected"] = {"n_flips": len(surv), "survival": float(np.mean(surv)),
                               "survival_by_kind": {k: (float(np.mean(v)) if v else None) for k, v in by.items()},
                               "wrong_on_untouched_features": float(untouched)}
        rows.append(row)
    out = {"reference": REFERENCE, "n_reference": int(len(R)), "arms": rows}
    (ROOT / "results" / "exp2" / "pilot_floor.json").write_text(json.dumps(out, indent=1))
    print(f"| arm | n | wrong of 45 | 95% CI | output tokens / post | notional $ / 1000 | injected-error survival |")
    print("|---|---|---|---|---|---|---|")
    for r in rows:
        s = r.get("injected", {}).get("survival")
        print(f"| {r['arm']} | {r['n']} | {r['wrong_of_45']:.2f} | [{r['ci95'][0]:.2f}, {r['ci95'][1]:.2f}] | "
              f"{r.get('output_tokens_per_post') or 0:.0f} | {r.get('cost_usd_notional_per_1000') or 0:.1f} | "
              f"{'' if s is None else f'{s:.0%}'} |")
    for r in rows:
        if "wrong_by_kind" in r:
            print(r["campaign"], {k: round(v, 2) for k, v in r["wrong_by_kind"].items()})


if __name__ == "__main__":
    main()
