"""Calibrate the local graph predictor against the LLM's graphs with dqp, on the holdout it never saw.

Each (post, feature) is one question. The predictor's verdict is its most probable value with that
probability as a numeric confidence (dqp bins numbers by decile); the reference verdict is the value in the
LLM's graph, labeled with the LLM's model id, so dqp reports agreement, never accuracy. Beside dqp's
per-bin table, the producer-side summary a router needs: actual wrong features per post by decile of the
predictor's predicted wrong count, and the wrong features left at each LLM budget when posts are routed by
predicted error against random. Writes results/exp2/dqp_calibration.json (aggregates only); the verdict
files stay under outputs/preds/dqp/ (git-ignored).

    uv run python experiments/dqp_calibrate.py
"""

import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PREDS = ROOT / "outputs" / "preds"
OUT = ROOT / "results" / "exp2"
DQP = os.environ.get("DQP_BIN", str(Path.home() / "Documents/solo/data-quality-pipeline/target/release/dqp"))
FAMILY = "addresshate.graph.feature"
PREDICTOR = "modernbert-large-graph-predictor"
REFERENCE = "claude-opus-5-5"


def main():
    H = pd.read_parquet(PREDS / "graph_predict_holdout.parquet")
    spec = json.loads((ROOT / "outputs" / "models" / "graph_predict" / "spec.json").read_text())
    feats = [f for f, _ in spec["specs"]]
    C = H[H.in_curve_holdout]
    d = PREDS / "dqp"
    d.mkdir(parents=True, exist_ok=True)
    with (d / "predictor_verdicts.jsonl").open("w") as fp, (d / "reference_verdicts.jsonl").open("w") as fr:
        for pid, row in C.iterrows():
            for f in feats:
                q = f"{pid}:{f}"
                fp.write(json.dumps({"question_id": q, "choice": str(int(row[f"pred:{f}"])),
                                     "confidence": round(float(row[f"p:{f}"]), 4), "model": PREDICTOR}) + "\n")
                fr.write(json.dumps({"question_id": q, "choice": str(int(row[f"true:{f}"])), "model": REFERENCE}) + "\n")
    cal_path = d / "calibration.json"
    r = subprocess.run([DQP, "calibrate", "--verdicts", str(d / "predictor_verdicts.jsonl"), "--model", PREDICTOR,
                        "--ref-verdicts", str(d / "reference_verdicts.jsonl"), "--ref-model", REFERENCE,
                        "--family", FAMILY, "--out", str(cal_path)], capture_output=True, text=True, check=False)
    print(r.stdout[-2000:], r.stderr[-2000:])
    if r.returncode:
        raise SystemExit(f"dqp calibrate failed ({r.returncode})")
    cal = json.loads(cal_path.read_text())

    # producer side: per post, by decile of predicted wrong; and the routing curve
    dec = pd.qcut(C.predicted_wrong, 10, labels=False, duplicates="drop")
    by_decile = C.groupby(dec).agg(n=("actual_wrong", "size"), predicted_wrong=("predicted_wrong", "mean"),
                                   actual_wrong=("actual_wrong", "mean"))
    order = np.argsort(-C.predicted_wrong.to_numpy())
    actual = C.actual_wrong.to_numpy()
    rng = np.random.default_rng(0)
    routing = []
    for share in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
        k = int(round(share * len(C)))
        routed = actual.copy(); routed[order[:k]] = 0
        rand = np.mean([np.sort(actual)[::-1].mean() * 0 + np.delete(actual, rng.choice(len(C), k, replace=False)).sum() / len(C)
                        for _ in range(50)])
        routing.append({"llm_share": share, "wrong_left_routed": float(routed.mean()), "wrong_left_random": float(rand)})
    out = {"family": FAMILY, "predictor": PREDICTOR, "reference": REFERENCE, "n_posts": int(len(C)),
           "n_questions": int(len(C) * len(feats)), "note": "the reference is a model: agreement, not accuracy",
           "dqp": cal,
           "wrong_per_post": {"actual": float(actual.mean()), "predicted": float(C.predicted_wrong.mean()),
                              "spearman_predicted_actual": float(C[["predicted_wrong", "actual_wrong"]].corr("spearman").iloc[0, 1])},
           "by_predicted_decile": [{"decile": int(i), **{k: float(v) for k, v in r.items()}} for i, r in by_decile.iterrows()],
           "routing": routing}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "dqp_calibration.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("wrong_per_post",)}, indent=1))
    print(by_decile.round(2).to_string())
    print(pd.DataFrame(routing).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
