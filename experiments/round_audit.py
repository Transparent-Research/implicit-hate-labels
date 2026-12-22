"""Audit a routed round: the predictor's error on the drawn posts, by stratum and for the whole population.

The LLM's graphs of the round's posts are the reference; the predictor's wrong features of 45 per post are
scored as graph_predict_model.py and dqp_calibrate.py score them (one question per feature, 45 per post). Per stratum: mean actual wrong against the
mean the predictor predicted. For the population: each drawn post weighted by
1 / inclusion probability (Hajek form, normalized by the graphed posts' weights so drawn-but-ungraphed posts do not
bias it), which is what the recorded draw buys. dqp's own view: `dqp calibrate --strata`
over the predictor's feature verdicts, binned by the stratum each post was drawn from. Writes
results/exp2/<round>_audit.json.

    uv run python experiments/round_audit.py --round round1 --source lh
"""

import argparse
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from graph_predict import ORDINAL, levels_of

from ihl import graph_features as gf

ROOT = Path(__file__).resolve().parents[1]
PREDS = ROOT / "outputs" / "preds"
DQP = os.environ.get("DQP_BIN", str(Path.home() / "Documents/solo/data-quality-pipeline/target/release/dqp"))


def levels(row: dict, specs) -> dict:
    """A graph's 45 features (ihl.graph_features scale) as the predictor's class levels, as graph_predict_model stores them."""
    out = {}
    for f, w in specs:
        v = row[f]
        out[f] = int(round(v)) if w == 1 else (min(int(round(v)), 4) if f == "n_hostile_edges" else int(levels_of(f, np.array([v]))[0]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--round", required=True)
    ap.add_argument("--source", choices=("lh", "mhs"), default="lh")
    args = ap.parse_args()
    data = ROOT / "data" / ("exp2" if args.source == "lh" else "mhs")
    campaign = f"graph_v8_{args.round}" if args.source == "lh" else f"mhs_v8_{args.round}"
    draw = json.loads((data / f"{args.round}_draw.json").read_text())
    rows = pd.DataFrame(draw["rows"]).set_index("key")
    saved = data / f"{args.round}_predictions.parquet"   # the predictions that drew the round (route_round.py)
    P = pd.read_parquet(saved if saved.exists() else PREDS / f"graph_predict_{args.source}.parquet")
    print(f"predictions: {'the draw\'s own' if saved.exists() else 'current model (the draw predates saved predictions)'}")
    G = gf.load(data / campaign)
    ids = [k for k in rows.index if k in G.index and k in P.index]
    rows = rows.loc[ids]
    specs = [tuple(x) for x in json.loads((ROOT / "outputs" / "models" / "graph_predict" / "spec.json").read_text())["specs"]]
    UNITS = [f for f, _ in specs]
    wrong, verd_p, verd_r = [], [], []
    for pid in ids:
        pred = {f: int(P.loc[pid, f"pred:{f}"]) for f in UNITS}
        truth = levels(G.loc[pid].to_dict(), specs)
        wrong.append(sum(pred[u] != truth[u] for u in UNITS))
        for u in UNITS:
            verd_p.append({"question_id": f"{pid}:{u}", "choice": str(pred[u]), "model": "modernbert-large-graph-predictor"})
            verd_r.append({"question_id": f"{pid}:{u}", "choice": str(truth[u]), "model": "claude-opus-5-5"})
    rows["actual_wrong"] = wrong
    rows["predicted_wrong"] = P.loc[ids, "predicted_wrong"].to_numpy()
    by = rows.groupby("stratum").agg(n=("actual_wrong", "size"), predicted=("predicted_wrong", "mean"),
                                     actual=("actual_wrong", "mean"), inclusion_p=("inclusion_p", "first"),
                                     stratum_size=("stratum_size", "first"))
    N = draw["population"]
    # Hajek form: the weights of the graphed posts, not N, in the denominator, so drawn posts the campaign did not
    # graph (refusals, a mid-round audit) leave the estimate unbiased instead of scaling it by graphed / drawn
    w = 1 / rows.inclusion_p
    ht = float((rows.actual_wrong * w).sum() / w.sum())
    ht_pred = float((rows.predicted_wrong * w).sum() / w.sum())
    # dqp: agreement per feature question, binned by the stratum each post was drawn from
    d = PREDS / "dqp"
    d.mkdir(parents=True, exist_ok=True)
    stem = f"{args.source}_{args.round}"
    for name, v in ((f"{stem}_predictor.jsonl", verd_p), (f"{stem}_reference.jsonl", verd_r)):
        (d / name).write_text("".join(json.dumps(x) + "\n" for x in v))
    strata = d / f"{stem}_strata.jsonl"
    with strata.open("w") as f:
        for pid in ids:
            for u in UNITS:
                f.write(json.dumps({"key": f"{pid}:{u}", "stratum": rows.loc[pid, "stratum"], "draw": args.round}) + "\n")
    cal = d / f"{stem}_calibration.json"
    cal.unlink(missing_ok=True)   # a stale file from an earlier run must not pass for this run's result
    r = subprocess.run([DQP, "calibrate", "--verdicts", str(d / f"{stem}_predictor.jsonl"), "--model", "modernbert-large-graph-predictor",
                        "--ref-verdicts", str(d / f"{stem}_reference.jsonl"), "--ref-model", "claude-opus-5-5",
                        "--family", "addresshate.graph.feature", "--strata", str(strata), "--strata-where", f"draw={args.round}",
                        "--out", str(cal)], capture_output=True, text=True, check=False)
    print(r.stdout[-1500:], r.stderr[-500:])
    if r.returncode:
        print(f"dqp calibrate failed ({r.returncode}); the audit is written without its view")
    out = {"round": args.round, "source": args.source, "campaign": campaign, "n_drawn": len(draw["rows"]), "n_graphed": len(ids),
           "population": N, "by_stratum": {s: {k: float(v) for k, v in rr.items()} for s, rr in by.iterrows()},
           "population_estimate": {"actual_wrong": ht, "predicted_wrong": ht_pred},
           "dqp": json.loads(cal.read_text()) if cal.exists() else None}
    (ROOT / "results" / "exp2" / f"{args.round}_{args.source}_audit.json").write_text(json.dumps(out, indent=1))
    print(by.round(2).to_string())
    print(f"population estimate (Hajek-weighted): actual wrong {ht:.2f}, predicted {ht_pred:.2f}; drawn {len(ids)} of {N}")


if __name__ == "__main__":
    main()
