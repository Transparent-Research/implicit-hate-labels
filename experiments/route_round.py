"""One routed round: draw the posts the LLM should graph next, by the local predictor's predicted error.

The population is every ungraphed post the predictor has scored (outputs/preds/graph_predict_{lh,mhs}.parquet;
for MHS, comments with at least --min-raters ratings). Strata are quintiles of the predicted number of
wrong features, q5 the most uncertain. `dqp draw` takes a seeded sample per stratum and records every drawn
post's inclusion probability, so the round is also an audit of the predictor on each stratum: the LLM's
graphs of the drawn posts, weighted by 1 / inclusion probability, estimate the predictor's error over the
whole population. The allocation leans to the uncertain strata but samples every stratum.

Writes data/exp2/<round>_population.jsonl and data/exp2/<round>_draw.json (git-ignored, ids only) and
prints the campaign command; --run graphs the draw on the subscription lane.

    uv run python experiments/route_round.py --round round1 --source lh --n q5=500,q4=250,q3=125,q2=75,q1=50
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PREDS = ROOT / "outputs" / "preds"
DQP = os.environ.get("DQP_BIN", str(Path.home() / "Documents/solo/data-quality-pipeline/target/release/dqp"))


GRAPHED_PREFIXES = ("graph_v8_", "mhs_v8_", "pilot_floor_", "pilot_patch_")
EMPTY = 4   # exit code when nothing is left to draw


def population(source, min_raters=3, max_raters=None, exclude_rounds=()):
    """Every ungraphed post the predictor has scored, with its predicted wrong count (MHS: filtered by rater count)."""
    data = ROOT / "data" / ("exp2" if source == "lh" else "mhs")
    P = pd.read_parquet(PREDS / f"graph_predict_{source}.parquet")
    if source == "mhs":
        P = P[P.n_raters >= min_raters]
        if max_raters is not None:
            P = P[P.n_raters <= max_raters]
    # v8 graphs only: older prompt versions and the label pilots under data/ are not graphs of record
    graphed = {p.stem for c in data.iterdir() if c.is_dir() and not c.name.endswith("_packs")
               and c.name.startswith(GRAPHED_PREFIXES) for p in c.glob("*.json")}
    drawn = {r["key"] for x in exclude_rounds for r in json.loads((data / f"{x}_draw.json").read_text())["rows"]}
    return P[~P.index.isin(graphed | drawn)]


def strata(P):
    """Quintiles of predicted wrong, q5 the most uncertain; a pool too small or too tied for five bins is one stratum."""
    labels = [f"q{i}" for i in range(1, 6)]
    if len(P) >= 50:
        try:
            return pd.qcut(P.predicted_wrong, 5, labels=labels)
        except ValueError:
            pass
    return pd.Series(pd.Categorical(["q5"] * len(P), categories=labels), index=P.index)


def allocation(size, shares=(("q5", 0.5), ("q4", 0.25), ("q3", 0.125), ("q2", 0.075), ("q1", 0.05))):
    """The standard allocation scaled to a round of `size` posts, as the --n string."""
    n = {q: int(round(size * f)) for q, f in shares}
    n["q5"] += size - sum(n.values())
    return ",".join(f"{q}={k}" for q, k in n.items())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--round", required=True)
    ap.add_argument("--source", choices=("lh", "mhs"), default="lh")
    ap.add_argument("--min-raters", type=int, default=3, help="MHS: comments with at least this many ratings")
    ap.add_argument("--max-raters", type=int, default=None, help="MHS: comments with at most this many ratings")
    ap.add_argument("--n", default="q5=500,q4=250,q3=125,q2=75,q1=50", help="per-stratum sizes; 'all' draws every post left")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--exclude-round", action="append", default=[], help="earlier round whose draw leaves the population")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    data = ROOT / "data" / ("exp2" if args.source == "lh" else "mhs")
    P = population(args.source, args.min_raters, args.max_raters, args.exclude_round)
    if P.empty:
        print(f"population empty: every scored {args.source} post is graphed")
        raise SystemExit(EMPTY)
    q = strata(P)
    present = [s for s in q.cat.categories if (q == s).any()]
    if args.n == "all":
        args.n = ",".join(f"{s}={len(P)}" for s in present)
    elif len(present) == 1:   # a pool too small or tied for quintiles is one stratum: ask it for the whole round
        total = sum(int(kv.split("=")[1]) for kv in args.n.split(","))
        args.n = f"{present[0]}={min(total, len(P))}"
    # the audits' correction of the predictor's level (audit_calibration.py), for pricing; the draw uses the raw ranking
    cal_path = ROOT / "results" / "exp2" / "audit_calibration.json"
    cal = json.loads(cal_path.read_text()).get(args.source) if cal_path.exists() else None

    def corrected(pid, raw):
        if cal is None:
            return None
        if cal["rule"] == "ratio" and len(present) > 1:
            return round(raw * cal["ratio_by_stratum"].get(str(q[pid]), 1.0), 3)
        # the linear map has no stratum, so it also prices a pool collapsed to one stratum, whose ratio would be q5's
        if cal["rule"] == "linear" or cal["rule"] == "ratio":
            return round(cal["linear"]["a"] + cal["linear"]["b"] * raw, 3)
        return round(raw, 3)

    pop = data / f"{args.round}_population.jsonl"
    with pop.open("w") as f:
        for pid, row in P.iterrows():
            rec = {"key": str(pid), "stratum": str(q[pid]), "predicted_wrong": round(float(row.predicted_wrong), 3),
                   **({"split": row.split} if "split" in row else {"n_raters": int(row.n_raters)})}
            if cal is not None:
                rec["predicted_wrong_corrected"] = corrected(pid, float(row.predicted_wrong))
            f.write(json.dumps(rec) + "\n")
    if cal is not None:
        print(f"audit calibration ({cal['rule']}, {cal['rounds']} rounds) written as predicted_wrong_corrected")
    print(f"population {len(P)} ungraphed posts; predicted wrong by stratum:")
    print(P.groupby(q, observed=True).predicted_wrong.agg(["size", "mean", "min", "max"]).round(2).to_string())
    draw = data / f"{args.round}_draw.json"
    cmd = [DQP, "draw", "--population", str(pop), "--key", "key", "--stratum", "stratum", "--seed", str(args.seed),
           "--id", args.round, "--out", str(draw)]
    for spec in args.n.split(","):
        cmd += ["--n", spec]
    r = subprocess.run(cmd, capture_output=True, text=True, check=False)
    print(r.stdout, r.stderr)
    if r.returncode:
        raise SystemExit("dqp draw failed")
    # keep the predictions that drew these posts, so the audit scores the model that chose them, not a later refit
    drawn = [r["key"] for r in json.loads(draw.read_text())["rows"]]
    P.loc[[k for k in drawn if k in P.index]].to_parquet(data / f"{args.round}_predictions.parquet")
    campaign = f"graph_v8_{args.round}" if args.source == "lh" else f"mhs_v8_{args.round}"
    run = [sys.executable, str(ROOT / "experiments" / "graph_campaign.py"), "--campaign", campaign, "--source", args.source,
           "--ids", str(draw), "--workers", str(args.workers)]
    print("campaign:", " ".join(run[1:]))
    if args.run:
        subprocess.run(run, check=False)


if __name__ == "__main__":
    main()
