"""Named edges: the small model's node-edge set against the LLM's, and the LLM against itself (step 3 of
report/small-graph-model.md). An edge is (post, inventory node) with its carriage (stated; implied at deniability
none, plausible, high), from the hostile own edges whose target string the inventory maps to a node; strings the
inventory never saw are dropped on both sides. Set precision, recall and F1 overall, by target type and by node
frequency tier (the top 20, 21-100, the rest), for the multi-task node-head model on the seed's test posts, and
for the second v8 graph of the 3,000 re-graphed train posts against the graph of record (the floor). Writes
results/exp2/node_edges.json.

    uv run python experiments/node_edges_eval.py --model multitask_80_10_10_seed0_nodes
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from stack_lib import OUT, PREDS, corpus

from ihl import latent
from ihl.graph_features import own_edges

ROOT = Path(__file__).resolve().parents[1]
INV = ROOT / "outputs" / "inventory"
MAP_DIR = ROOT / "data" / "exp2" / "node_inventory_map"
CARRIAGE = {"none": 2, "plausible": 3, "high": 4}


def node_map():
    prop = json.loads((INV / "proposed.json").read_text())
    node_of, inventory = {}, {}
    for typ, nodes in prop.items():
        inventory[typ] = {n["name"] for n in nodes}
        for n in nodes:
            for m in n["members"]:
                node_of[(typ, m)] = n["name"]
    for p in MAP_DIR.glob("*.json"):
        d = json.loads(p.read_text())
        typ = d["id"].rsplit("_", 1)[0]
        for a in d["assignments"]:
            node = a["node"].strip().lower()
            if node in inventory.get(typ, set()):
                node_of[(typ, a["name"].strip().lower())] = node
    return node_of


def clean(t):
    return str(t).lower().strip().strip("\"'.,;:!?()[]")


def edge_set(g, node_of):
    """{(type, node): carriage} for a graph, strongest carriage per node."""
    out = {}
    for e in own_edges(g):
        if e.get("valence") != "hostile":
            continue
        key = (e.get("target_type"), clean(e.get("target", "")))
        if key not in node_of:
            continue
        c = 1 if e.get("stated") else CARRIAGE.get(e.get("deniability"), 3)
        k = (key[0], node_of[key])
        out[k] = min(out.get(k, 9), c)
    return out


def prf(tp, fp, fn):
    p = tp / max(tp + fp, 1); r = tp / max(tp + fn, 1)
    return {"tp": int(tp), "fp": int(fp), "fn": int(fn), "precision": float(p), "recall": float(r), "f1": float(2 * p * r / max(p + r, 1e-9))}


def compare(sets_a, sets_b, tiers, types):
    """a against b (b the reference): overall, by type, by tier, and carriage-exact among matched edges."""
    tot = np.zeros(3); by_type = {t: np.zeros(3) for t in types}; by_tier = {t: np.zeros(3) for t in ("top20", "21-100", "rest")}
    exact = matched = 0
    for a, b in zip(sets_a, sets_b):
        for k in set(a) | set(b):
            ia, ib = k in a, k in b
            v = np.array([ia and ib, ia and not ib, ib and not ia], float)
            tot += v; by_type[k[0]] += v; by_tier[tiers.get(k, "rest")] += v
            if ia and ib:
                matched += 1; exact += a[k] == b[k]
    return {"all": prf(*tot), "by_type": {t: prf(*v) for t, v in by_type.items()}, "by_tier": {t: prf(*v) for t, v in by_tier.items()},
            "carriage_exact_of_matched": float(exact / max(matched, 1)), "edges_ref": int(tot[0] + tot[2]), "edges_pred": int(tot[0] + tot[1])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="multitask_80_10_10_seed0_nodes")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--frac", default="0.8,0.1,0.1")
    ap.add_argument("--regraph", default="regraph_v8_train")
    args = ap.parse_args()
    frac = tuple(float(x) for x in args.frac.split(","))
    node_of = node_map()
    df, Xh, feats, has_graph = corpus()
    y = df.y.to_numpy()
    tr, va, te = latent.split(y, args.seed, frac)
    # graphs of record for the test posts and the re-graphed train posts
    record = {}
    for d in sorted((ROOT / "data" / "exp2").glob("graph_v8_*")):
        if d.is_dir() and not d.name.endswith("_packs"):
            for p in d.glob("*.json"):
                record.setdefault(p.stem, p)
    def load(p):
        return json.loads(p.read_text())
    types = sorted({t for t, _ in node_of})
    # frequency tiers from the training posts' graphs of record
    cnt = {}
    for i in tr:
        p = record.get(df.id.iloc[i])
        if p:
            for k in edge_set(load(p), node_of):
                cnt[k] = cnt.get(k, 0) + 1
    order = sorted(cnt, key=lambda k: -cnt[k])
    tiers = {k: ("top20" if j < 20 else "21-100" if j < 100 else "rest") for j, k in enumerate(order)}
    # the small model on the test posts
    spec = json.loads((ROOT / "outputs" / "models" / args.model / "spec.json").read_text())
    nodes = spec["nodes"]
    P = pd.read_parquet(PREDS / f"{args.model}.parquet")
    EN = pd.read_parquet(ROOT / "outputs" / "graphs" / "edges_nodes.parquet")
    type_of_node = EN[~EN.node.str.startswith("other:")].groupby("node").target_type.agg(lambda s: s.value_counts().index[0]).to_dict()
    pred_sets, ref_sets = [], []
    for i in te:
        pid = df.id.iloc[i]
        if pid not in P.index or pid not in record:
            continue
        row = P.loc[pid]
        ps = {}
        for n in nodes:
            c = int(row[f"pred:node:{n}"])
            if c > 0:
                ps[(type_of_node.get(n), n)] = c
        pred_sets.append(ps); ref_sets.append(edge_set(load(record[pid]), node_of))
    model_res = compare(pred_sets, ref_sets, tiers, types)
    # the LLM against itself
    a_sets, b_sets = [], []
    for p in sorted((ROOT / "data" / "exp2" / args.regraph).glob("*.json")):
        if p.stem in record:
            a_sets.append(edge_set(load(p), node_of)); b_sets.append(edge_set(load(record[p.stem]), node_of))
    llm_res = compare(a_sets, b_sets, tiers, types)
    out = {"model": args.model, "n_test_posts": len(pred_sets), "n_regraph_posts": len(a_sets), "n_nodes": len(nodes),
           "model_vs_llm": model_res, "llm_vs_llm": llm_res,
           "tier_sizes": {t: sum(1 for v in tiers.values() if v == t) for t in ("top20", "21-100", "rest")}}
    (OUT / "node_edges.json").write_text(json.dumps(out, indent=1))
    for name, r in (("small model vs LLM (test)", model_res), ("LLM vs LLM (re-graphed train)", llm_res)):
        a = r["all"]
        print(f"{name}: edges ref {r['edges_ref']}, pred {r['edges_pred']}; precision {a['precision']:.3f} recall {a['recall']:.3f} f1 {a['f1']:.3f}; "
              f"carriage exact of matched {r['carriage_exact_of_matched']:.3f}")
        print("   by tier: " + "; ".join(f"{t} P {v['precision']:.2f} R {v['recall']:.2f} F1 {v['f1']:.2f} (ref {v['tp'] + v['fn']})" for t, v in r["by_tier"].items()))
        print("   by type: " + "; ".join(f"{t} F1 {v['f1']:.2f} (ref {v['tp'] + v['fn']})" for t, v in r["by_type"].items() if v["tp"] + v["fn"] > 0))


if __name__ == "__main__":
    main()
