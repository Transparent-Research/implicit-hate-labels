"""Which calibration of the predictor's error prices the population best? Fit on earlier audited rounds, score later ones.

Every routed round with saved predictions is a population sample with inclusion weights: the predictor's feature
probabilities when it drew the posts, and the LLM's graphs of them. Four ways to turn the predictor's confidences
into an expected number of wrong features per post:

    raw        sum over features of 1 - p (what the draws have used)
    ratio      raw times the per-stratum actual / predicted ratio of earlier rounds (audit_calibration.py)
    platt      per-feature logistic recalibration of p, fitted on earlier rounds with inclusion weights, then summed
    isotonic   a monotone map from raw to actual, fitted on earlier rounds' posts with inclusion weights
    direct     gradient boosting from the 45 probabilities to the actual count, fitted on earlier rounds, weighted

For each source and each round from the third audited one on, the maps are fitted on all earlier rounds and scored
on that round: weighted bias of the population estimate (predicted minus actual, Hajek), weighted RMSE per post,
Spearman rank correlation with actual (the routing order must survive), and the bias in the most confident fifth.
Writes results/exp2/calibration_test.json.

    uv run python experiments/calibration_test.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from round_audit import levels
from scipy.special import expit, logit
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from ihl import graph_features as gf

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "exp2"
SPECS = [tuple(x) for x in json.loads((ROOT / "outputs" / "models" / "graph_predict" / "spec.json").read_text())["specs"]]
UNITS = [f for f, _ in SPECS]


def load_round(source, rnd):
    data = ROOT / "data" / ("exp2" if source == "lh" else "mhs")
    pred = data / f"{rnd}_predictions.parquet"
    camp = data / (f"graph_v8_{rnd}" if source == "lh" else f"mhs_v8_{rnd}")
    if not pred.exists() or not camp.exists():
        return None
    P = pd.read_parquet(pred)
    rows = pd.DataFrame(json.loads((data / f"{rnd}_draw.json").read_text())["rows"]).set_index("key")
    G = gf.load(camp)
    ids = [k for k in rows.index if k in G.index and k in P.index]
    if len(ids) < 100:
        return None
    correct = np.zeros((len(ids), len(UNITS)), bool)
    for i, pid in enumerate(ids):
        truth = levels(G.loc[pid].to_dict(), SPECS)
        correct[i] = [int(P.loc[pid, f"pred:{u}"]) == truth[u] for u in UNITS]
    return {"round": int(rnd[5:]), "ids": ids, "p": P.loc[ids, [f"p:{u}" for u in UNITS]].to_numpy(float),
            "raw": P.loc[ids, "predicted_wrong"].to_numpy(float), "actual": (~correct).sum(1).astype(float),
            "correct": correct, "w": (1 / rows.loc[ids, "inclusion_p"]).to_numpy(float), "stratum": rows.loc[ids, "stratum"].to_numpy()}


def fit_platt(train):
    maps = []
    for j in range(len(UNITS)):
        x = logit(np.clip(np.concatenate([t["p"][:, j] for t in train]), 1e-4, 1 - 1e-4))[:, None]
        y = np.concatenate([t["correct"][:, j] for t in train]).astype(int)
        w = np.concatenate([t["w"] for t in train])
        if y.min() == y.max():
            maps.append(None)
            continue
        maps.append(LogisticRegression(C=10.0).fit(x, y, sample_weight=w))
    return maps


def apply_platt(maps, p):
    out = np.zeros(len(p))
    for j, m in enumerate(maps):
        x = logit(np.clip(p[:, j], 1e-4, 1 - 1e-4))[:, None]
        pj = p[:, j] if m is None else m.predict_proba(x)[:, 1]
        out += 1 - pj
    return out


def fit_ratio(train):
    cells = {}
    for t in train:
        for s in np.unique(t["stratum"]):
            m = t["stratum"] == s
            a, p = cells.get(s, (0.0, 0.0))
            cells[s] = (a + (t["actual"][m] * t["w"][m]).sum(), p + (t["raw"][m] * t["w"][m]).sum())
    return {s: a / p for s, (a, p) in cells.items()}


def score(est, t):
    w = t["w"]
    bias = float(((est - t["actual"]) * w).sum() / w.sum())
    rmse = float(np.sqrt((((est - t["actual"]) ** 2) * w).sum() / w.sum()))
    rho = float(spearmanr(est, t["actual"]).correlation)
    q1 = t["stratum"] == "q1"
    bias_q1 = float((est[q1] - t["actual"][q1]).mean()) if q1.any() else None
    return {"bias": bias, "rmse": rmse, "spearman": rho, "bias_q1": bias_q1}


def main():
    out = {}
    for source in ("lh", "mhs"):
        data = ROOT / "data" / ("exp2" if source == "lh" else "mhs")
        rounds = sorted(int(p.stem.split("_")[0][5:]) for p in data.glob("round*_predictions.parquet"))
        R = [r for r in (load_round(source, f"round{k}") for k in rounds) if r is not None]
        print(f"{source}: rounds with predictions and graphs: {[r['round'] for r in R]}", flush=True)
        results = []
        for i in range(2, len(R)):
            train, test = R[:i], R[i]
            ratio = fit_ratio(train)
            platt = fit_platt(train)
            iso = IsotonicRegression(out_of_bounds="clip").fit(np.concatenate([t["raw"] for t in train]),
                                                                np.concatenate([t["actual"] for t in train]),
                                                                sample_weight=np.concatenate([t["w"] for t in train]))
            gb = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, random_state=0).fit(
                np.vstack([t["p"] for t in train]), np.concatenate([t["actual"] for t in train]),
                sample_weight=np.concatenate([t["w"] for t in train]))
            ests = {"raw": test["raw"],
                    "ratio": test["raw"] * np.array([ratio.get(s, 1.0) for s in test["stratum"]]),
                    "platt": apply_platt(platt, test["p"]),
                    "isotonic": iso.predict(test["raw"]),
                    "direct": gb.predict(test["p"])}
            row = {"test_round": test["round"], "trained_on": [t["round"] for t in train], "n": len(test["ids"]),
                   "actual_mean": float((test["actual"] * test["w"]).sum() / test["w"].sum()),
                   "methods": {k: score(v, test) for k, v in ests.items()}}
            results.append(row)
            print(f"  test round {test['round']} (n {row['n']}, actual {row['actual_mean']:.2f}): " +
                  "  ".join(f"{k} bias {s['bias']:+.2f} rmse {s['rmse']:.2f} rho {s['spearman']:.2f}" for k, s in row["methods"].items()), flush=True)
        def mean_over(k, m):   # a test round without a q1 stratum has no q1 bias; average over those that do
            v = [r["methods"][k][m] for r in results if r["methods"][k][m] is not None]
            return float(np.mean([abs(x) if m.startswith("bias") else x for x in v])) if v else float("nan")
        summary = {k: {m: mean_over(k, m) for m in ("bias", "rmse", "spearman", "bias_q1")}
                   for k in ("raw", "ratio", "platt", "isotonic", "direct")} if results else {}
        out[source] = {"rounds": [r["round"] for r in R], "tests": results, "mean_over_tests (abs bias)": summary}
        for k, s in summary.items():
            print(f"  {source} mean over tests: {k:9} |bias| {s['bias']:.3f}  rmse {s['rmse']:.3f}  rho {s['spearman']:.3f}  |bias q1| {s['bias_q1']:.3f}")
    (RES / "calibration_test.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
