"""Audit a small model's graphs against the LLM's with dqp (step 6 of the small-model plan).

A seeded stratified draw (dqp draw, by class) of the seed's test posts, which the model never saw; each drawn
(post, feature) is a question with the model's most probable value and its confidence as the verdict and the value
in the LLM's graph of record as the reference, labeled with the LLM's model id so dqp reports agreement, never
accuracy (dqp calibrate, as dqp_calibrate.py did for the routing predictor). Beside dqp's table: wrong features per
post weighted by inverse inclusion probability, with a bootstrap interval, overall and by class, and by feature kind.
Writes results/exp2/graph_audit.json; verdict files stay under outputs/preds/dqp/ (git-ignored).

    uv run python experiments/graph_audit.py --model multitask_80_10_10_seed0 [--n hate=200,not=200]
"""

import argparse
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from graph_predict import ORDINAL, levels_of
from graph_predict_curve import kinds
from stack_lib import OUT, PREDS, corpus, splits

ROOT = Path(__file__).resolve().parents[1]
DQP = os.environ.get("DQP_BIN", str(Path.home() / "Documents/solo/data-quality-pipeline/target/release/dqp"))
FAMILY = "addresshate.graph.feature"
REFERENCE = "claude-opus-5-5"


def llm_levels(X, feats):
    """The LLM's features as level indices / 0-1 ints, matching the model's pred:<f> coding."""
    out = {}
    for j, f in enumerate(feats):
        v = X[:, j]
        out[f] = np.minimum(v, 4).astype(int) if f == "n_hostile_edges" else (levels_of(f, v) if f in ORDINAL else v.astype(int))
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="multitask_80_10_10_seed0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--frac", default="0.8,0.1,0.1")
    ap.add_argument("--n", default="hate=200,not=200")
    ap.add_argument("--draw-seed", type=int, default=0)
    ap.add_argument("--boot", type=int, default=2000)
    args = ap.parse_args()
    frac = tuple(float(x) for x in args.frac.split(","))
    df, Xh, feats, has_graph = corpus()
    y = df.y.to_numpy()
    from ihl import latent
    _, _, te = latent.split(y, args.seed, frac)
    te = te[has_graph[te]]
    d = PREDS / "dqp"
    d.mkdir(parents=True, exist_ok=True)
    tag = f"{args.model}_audit"
    pop = d / f"{tag}_population.jsonl"
    with pop.open("w") as f:
        for i in te:
            f.write(json.dumps({"key": str(df.id.iloc[i]), "stratum": "hate" if y[i] == 1 else "not"}) + "\n")
    draw_path = d / f"{tag}_draw.json"
    cmd = [DQP, "draw", "--population", str(pop), "--key", "key", "--stratum", "stratum", "--seed", str(args.draw_seed), "--id", tag,
           "--out", str(draw_path)]
    for spec in args.n.split(","):
        cmd += ["--n", spec]
    r = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if r.returncode:
        raise SystemExit(f"dqp draw failed: {r.stderr[-500:]}")
    D = pd.DataFrame(json.loads(draw_path.read_text())["rows"]).set_index("key")
    pos = pd.Series(np.arange(len(df)), index=df.id)
    idx = pos[D.index].to_numpy()
    P = pd.read_parquet(PREDS / f"{args.model}.parquet").reindex(D.index)
    T = llm_levels(np.nan_to_num(Xh[idx]), feats)
    T.index = D.index
    kind = kinds(feats)
    model_name = args.model
    with (d / f"{tag}_verdicts.jsonl").open("w") as fp, (d / f"{tag}_reference.jsonl").open("w") as fr:
        for pid in D.index:
            for f in feats:
                q = f"{pid}:{f}"
                fp.write(json.dumps({"question_id": q, "choice": str(int(P.loc[pid, f"pred:{f}"])),
                                     "confidence": round(float(P.loc[pid, f"p:{f}"]), 4), "model": model_name}) + "\n")
                fr.write(json.dumps({"question_id": q, "choice": str(int(T.loc[pid, f])), "model": REFERENCE}) + "\n")
    cal_path = d / f"{tag}_calibration.json"
    r = subprocess.run([DQP, "calibrate", "--verdicts", str(d / f"{tag}_verdicts.jsonl"), "--model", model_name,
                        "--ref-verdicts", str(d / f"{tag}_reference.jsonl"), "--ref-model", REFERENCE, "--family", FAMILY,
                        "--out", str(cal_path)], capture_output=True, text=True, check=False)
    if r.returncode:
        raise SystemExit(f"dqp calibrate failed: {r.stderr[-800:]}")
    cal = json.loads(cal_path.read_text())

    wrong = np.stack([(P[f"pred:{f}"].to_numpy().astype(int) != T[f].to_numpy()) for f in feats], 1)   # posts x features
    w = (1 / D.inclusion_p).to_numpy()
    strata = D.stratum.to_numpy()
    per_post = wrong.sum(1)
    rng = np.random.default_rng(0)

    def weighted(vals, mask):
        return float(np.sum(w[mask] * vals[mask]) / np.sum(w[mask]))

    def boot(vals, mask):
        est = []
        for _ in range(args.boot):
            # resample within each stratum
            take = np.concatenate([rng.choice(np.flatnonzero(mask & (strata == s)), int((mask & (strata == s)).sum()), replace=True)
                                   for s in np.unique(strata[mask])])
            est.append(np.sum(w[take] * vals[take]) / np.sum(w[take]))
        return [float(np.percentile(est, 2.5)), float(np.percentile(est, 97.5))]

    allm = np.ones(len(D), bool)
    res = {"model": args.model, "seed": args.seed, "frac": list(frac), "draw": {"n": int(len(D)), "population": int(len(te)),
           "strata": D.stratum.value_counts().to_dict(), "seed": args.draw_seed}, "reference": REFERENCE,
           "note": "the reference is a model: agreement with the LLM's graph, not accuracy",
           "wrong_per_post": {"all": weighted(per_post, allm), "all_ci": boot(per_post, allm),
                              **{s: weighted(per_post, strata == s) for s in ("hate", "not")},
                              **{f"{s}_ci": boot(per_post, strata == s) for s in ("hate", "not")}},
           "wrong_by_kind": {k: weighted(wrong[:, [j for j, f in enumerate(feats) if kind[f] == k]].sum(1), allm) for k in set(kind.values())},
           "posts_fully_agreeing": weighted((per_post == 0).astype(float), allm),
           "predicted_wrong_mean": float(P.predicted_wrong.mean()) if "predicted_wrong" in P else float((1 - P[[f"p:{f}" for f in feats]]).sum(axis=1).mean()),
           "dqp": cal}
    out_path = OUT / "graph_audit.json"
    prev = json.loads(out_path.read_text()) if out_path.exists() else {}
    prev[args.model] = res
    out_path.write_text(json.dumps(prev, indent=1))
    wp = res["wrong_per_post"]
    print(f"{args.model}: {len(D)} drawn test posts; wrong features per post (weighted to the test split) {wp['all']:.2f} "
          f"[{wp['all_ci'][0]:.2f}, {wp['all_ci'][1]:.2f}]; hate {wp['hate']:.2f} [{wp['hate_ci'][0]:.2f}, {wp['hate_ci'][1]:.2f}], "
          f"not {wp['not']:.2f} [{wp['not_ci'][0]:.2f}, {wp['not_ci'][1]:.2f}]; fully agreeing posts {100 * res['posts_fully_agreeing']:.1f}%")
    print("  by kind: " + ", ".join(f"{k} {v:.2f}" for k, v in sorted(res["wrong_by_kind"].items())))
    bins = cal.get("bins") or cal.get("by_confidence") or []
    if bins:
        print("  dqp calibration by confidence bin:")
        for b in bins:
            print("    " + ", ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}" for k, v in b.items()))


if __name__ == "__main__":
    main()
