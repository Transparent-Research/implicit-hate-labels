"""A second calibration layer for the predictor, keyed by draw stratum and fitted on the routed audits.

dqp_calibrate.py calibrates the predictor's feature confidences on a holdout drawn from graphed posts. The
routed audits (round_audit.py) showed that on ungraphed posts the predictor's level is low in every round:
population actual wrong above predicted by 0.2 to 0.7 features. The holdout cannot see that because it is not the
population. This script pools the audits per source, fits the map from predicted to actual error over the
(round, stratum) cells, and checks three rules by leave-one-round-out: no correction, a multiplicative ratio per
stratum, and one linear map actual = a + b * predicted. The best rule is applied to the current ungraphed pool
(outputs/preds/graph_predict_<source>.parquet) to give the corrected population error and the corrected cost of
routing a share of the pool to the LLM, which is what a budget decision should be priced on. route_round.py
writes the corrected value beside the raw one in its population file when this script's output exists. Writes
results/exp2/audit_calibration.json.

    uv run python experiments/audit_calibration.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

import route_round

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "exp2"
PREDS = ROOT / "outputs" / "preds"
STRATA = ("q1", "q2", "q3", "q4", "q5")


def cells(source):
    rows = []
    for p in sorted(RES.glob(f"round*_{source}_audit.json")):
        a = json.loads(p.read_text())
        k = int(a["round"][5:])
        for q, s in a["by_stratum"].items():
            rows.append({"round": k, "stratum": q, "n": s["n"], "predicted": s["predicted"], "actual": s["actual"],
                         "stratum_size": s.get("stratum_size")})
    return pd.DataFrame(rows).sort_values(["round", "stratum"]).reset_index(drop=True)


def fit_ratio(c):
    g = c.groupby("stratum")
    return {q: float((d.actual * d.n).sum() / (d.predicted * d.n).sum()) for q, d in g}


def fit_linear(c):
    w = c.n.to_numpy(float)
    X = np.column_stack([np.ones(len(c)), c.predicted.to_numpy(float)])
    beta = np.linalg.solve(X.T @ (X * w[:, None]), X.T @ (w * c.actual.to_numpy(float)))
    return {"a": float(beta[0]), "b": float(beta[1])}


def apply(rule, params, pred, stratum=None):
    pred = np.asarray(pred, float)
    if rule == "none":
        return pred
    if rule == "ratio":
        return pred * np.array([params.get(q, 1.0) for q in stratum])   # a stratum no audit saw is left as predicted
    return params["a"] + params["b"] * pred


def loro(c):
    """Leave-one-round-out: each round's stratum means predicted from the other rounds' fit; weighted RMSE."""
    out = {}
    for rule in ("none", "ratio", "linear"):
        se, wsum = 0.0, 0.0
        for k in c["round"].unique():
            train, test = c[c["round"] != k], c[c["round"] == k]
            params = None if rule == "none" else (fit_ratio(train) if rule == "ratio" else fit_linear(train))
            est = apply(rule, params, test.predicted, test.stratum)
            se += float((test.n * (est - test.actual) ** 2).sum())
            wsum += float(test.n.sum())
        out[rule] = float(np.sqrt(se / wsum))
    return out


def main():
    result = {}
    for source in ("lh", "mhs"):
        c = cells(source)
        if c.empty:
            continue
        ratio, linear, cv = fit_ratio(c), fit_linear(c), loro(c)
        best = min(cv, key=cv.get)
        by_round = c.groupby("round").apply(lambda d: float((d.actual * d.n).sum() / d.n.sum() - (d.predicted * d.n).sum() / d.n.sum()),
                                            include_groups=False)
        P = pd.read_parquet(PREDS / f"graph_predict_{source}.parquet")
        if P.empty:   # the pool is exhausted: keep the fitted maps, there is nothing left to price
            result[source] = {"rounds": int(c["round"].nunique()), "cells": int(len(c)),
                              "gap_by_round": {int(k): round(v, 3) for k, v in by_round.items()},
                              "ratio_by_stratum": {k: round(v, 4) for k, v in ratio.items()}, "linear": {k: round(v, 4) for k, v in linear.items()},
                              "leave_one_round_out_rmse": {k: round(v, 4) for k, v in cv.items()}, "rule": best, "pool": {"n": 0}, "routing": []}
            print(f"{source}: {c['round'].nunique()} rounds; pool exhausted, maps kept (rule {best})")
            continue
        q = route_round.strata(P).astype(str).to_numpy()   # the draw's own rule: one stratum for a small or tied pool
        raw = P.predicted_wrong.to_numpy(float)
        corrected = apply(best, {"ratio": ratio, "linear": linear, "none": None}[best], raw, q)
        order = np.argsort(-raw)   # route the least confident first, by the raw ranking (the correction is monotone)
        routing = []
        for share in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
            k = int(round(share * len(raw)))
            keep = order[k:]
            routing.append({"llm_share": share, "wrong_left_raw": float(raw[keep].sum() / len(raw)),
                            "wrong_left_corrected": float(corrected[keep].sum() / len(raw))})
        result[source] = {
            "rounds": int(c["round"].nunique()), "cells": int(len(c)),
            "gap_by_round": {int(k): round(v, 3) for k, v in by_round.items()},
            "ratio_by_stratum": {k: round(v, 4) for k, v in ratio.items()}, "linear": {k: round(v, 4) for k, v in linear.items()},
            "leave_one_round_out_rmse": {k: round(v, 4) for k, v in cv.items()}, "rule": best,
            "pool": {"n": int(len(raw)), "mean_predicted_raw": float(raw.mean()), "mean_predicted_corrected": float(corrected.mean()),
                     "by_stratum": {s: {"raw": float(raw[q == s].mean()), "corrected": float(corrected[q == s].mean())} for s in STRATA}},
            "routing": routing}
        print(f"{source}: {c['round'].nunique()} rounds, gap by round " + ", ".join(f"{k}:{v:+.2f}" for k, v in by_round.items()))
        print(f"  ratio by stratum " + ", ".join(f"{k} {v:.3f}" for k, v in ratio.items()) + f"; linear a {linear['a']:.3f} b {linear['b']:.3f}")
        print(f"  leave-one-round-out rmse: " + ", ".join(f"{k} {v:.3f}" for k, v in cv.items()) + f" -> {best}")
        print(f"  pool of {len(raw)}: predicted {raw.mean():.2f} raw, {corrected.mean():.2f} corrected; "
              f"50% routed leaves {routing[5]['wrong_left_raw']:.2f} raw, {routing[5]['wrong_left_corrected']:.2f} corrected")
    (RES / "audit_calibration.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
