"""One table for report/edge-weights.md: the four edge-weight arms against the benchmark's text model and stack on the
80/10/10 protocol, and the cross-run comparison the single scripts cannot make, the stack on the multi-task model's
label head against the stack on the fine-tune (both from soft_graph_stack.py's saved predictions).

    OMP_NUM_THREADS=1 uv run python experiments/edge_weights_summary.py
"""

import json
from pathlib import Path

import numpy as np
from graph_vs_text import paired_bootstrap, score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "exp2"
PREDS = ROOT / "outputs" / "preds"


def main():
    soft = json.loads((OUT / "soft_graph.json").read_text())["sources"]
    rel = json.loads((OUT / "relation_text.json").read_text())["summary"]
    mt = json.loads((OUT / "multitask.json").read_text())["runs"]
    rows = {}

    def put(name, s):
        rows[name] = {"macro_f1": 100 * s["macro_f1"]["mean"], "sd": 100 * (s["macro_f1"]["sd"] or 0), "auc": s["auc"]["mean"], "nll": s["nll"]["mean"]}

    fz = soft["frozen"]["summary"]
    for k in ("text", "graph_xgb", "stack"):
        put(k, fz[k])
    put("soft_xgb (frozen probe)", fz["soft_xgb"])
    put("both_xgb (LLM + frozen soft)", fz["both_xgb"])
    put("stack_3 (text + graph_xgb + soft_xgb)", fz["stack_3"])
    put("stack_soft (text + soft_xgb)", fz["stack_soft"])
    put("rel64_xgb (45 + relation text)", rel["rel64_xgb"])
    put("stack_rel64", rel["stack_rel64"])
    if "multitask" in soft:
        ms = soft["multitask"]["summary"]
        put("graph_xgb, OOF over val+test", ms["graph_xgb"])
        put("soft_xgb (multi-task heads), OOF", ms["soft_xgb"])
        put("both_xgb (LLM + multi-task soft), OOF", ms["both_xgb"])
        put("stack, OOF graph model", ms["stack"])
        put("stack_3, OOF (text + graph + multi-task soft)", ms["stack_3"])
    mt_runs = [mt[f"multitask_80_10_10_seed{s}"] for s in range(3) if f"multitask_80_10_10_seed{s}" in mt]
    cross = {}
    if mt_runs:
        v = [r["test"]["multitask"] for r in mt_runs]
        rows["multi-task label head"] = {"macro_f1": 100 * np.mean([x["macro_f1"] for x in v]), "sd": 100 * np.std([x["macro_f1"] for x in v], ddof=1),
                                         "auc": float(np.mean([x["auc"] for x in v])), "nll": float(np.mean([x["nll"] for x in v]))}
        rows["multi-task label head"]["paired_vs_finetune_auc"] = [r["paired_bootstrap"]["multitask - finetune"]["auc"] for r in mt_runs]
    key = "frozen+text=multitask"
    if key in soft:
        put("stack on the multi-task head (+ graph_xgb)", soft[key]["summary"]["stack"])
        # cross-run paired bootstrap on the saved test predictions, seed by seed
        diffs = []
        for s in range(3):
            a = np.load(PREDS / f"soft_graph_frozen_seed{s}.npz", allow_pickle=True)
            b = np.load(PREDS / f"soft_graph_frozen+text=multitask_seed{s}.npz", allow_pickle=True)
            assert (a["ids"] == b["ids"]).all()
            y = a["y"]
            diffs.append({"stack(multitask) - stack(finetune)": paired_bootstrap(a["stack"], b["stack"], y),
                          "multitask - finetune": paired_bootstrap(a["text"], b["text"], y),
                          "stack(finetune) - multitask": paired_bootstrap(b["text"], a["stack"], y)})
        cross = {k: {m: {"mean": float(np.mean([d[k][m]["mean"] for d in diffs])),
                         "per_seed": [[d[k][m]["mean"], d[k][m]["lo"], d[k][m]["hi"]] for d in diffs]} for m in ("auc", "nll")}
                 for k in diffs[0]}
    print(f"{'model':48} {'macro-F1 (sd)':>16} {'AUC':>8} {'NLL':>8}")
    for k, r in rows.items():
        print(f"{k:48} {r['macro_f1']:10.2f} ({r['sd']:.2f}) {r['auc']:8.4f} {r['nll']:8.4f}")
    for k, d in cross.items():
        per = "  ".join(f"[{lo:+.4f}, {hi:+.4f}]" for _, lo, hi in d["auc"]["per_seed"])
        print(f"{k:48} auc {d['auc']['mean']:+.4f}  nll {d['nll']['mean']:+.4f}   {per}")
    (OUT / "edge_weights_summary.json").write_text(json.dumps({"rows": rows, "cross_run_paired": cross}, indent=1))


if __name__ == "__main__":
    main()
