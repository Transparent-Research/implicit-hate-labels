"""What the 45 graph columns drop, put back as columns (experiment 0 of NEXT.md's relation-embeddings plan).

ihl.graph_features keeps one indicator per (target type x carriage) over a post's hostile own edges, their count and
the dimensions. Each arm here adds one thing it drops, read from the same graphs of record (edges_all.parquet,
relation_inventory.py), and is scored as the benchmark's graph models are:

  sup        supportive own edges by target type x carriage (28 indicators)
  neu        neutral own edges, the same (28)
  counts     hostile own edges counted per edge type, not only present (28)
  nodes      hostile own edges at each of the 100 inventory nodes most frequent on the train split (100)
  quoted     hostile edges a quoted speaker makes, by target type (7)
  canon      hostile own edges by canonical relation family and the 100 most frequent canonical relations
             (relation_inventory.py export; skipped until it exists)
  all        every arm above

Per seed of the 80/10/10 protocol, with the cached fine-tune as the text model: probit and XGBoost on the 45
columns and on each arm, the stack (text + XGBoost) for the base and for `all`, and paired bootstraps against the
base. Writes results/exp6/histogram_losses.json.

    OMP_NUM_THREADS=1 uv run python experiments/histogram_losses.py [--seeds 3]
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from stack_lib import (combine, corpus, pairs, print_pairs, print_part, probit_all, scores, splits, summarize,  # noqa: E402
                       summarize_pairs, text_preds, xgb_all)

from ihl.device import describe, pick_device  # noqa: E402
from ihl.graph_features import CARRIED, TARGET_TYPES  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "exp6" / "histogram_losses.json"
EDGES_ALL = ROOT / "outputs" / "graphs" / "edges_all.parquet"
EDGES_REL = ROOT / "outputs" / "graphs" / "edges_relations.parquet"


def carried(stated, deniability):
    return np.where(stated, "stated", "implied_" + deniability.astype(str))


def lh_edges():
    path = EDGES_REL if EDGES_REL.exists() else EDGES_ALL
    E = pd.read_parquet(path)
    E = E[E.domain == "lh"].copy()
    E["typ"] = E.target_type.where(E.target_type.isin(TARGET_TYPES), "none")
    E["car"] = carried(E.stated.to_numpy(), E.deniability)
    E["car"] = E.car.where(E.car.isin(CARRIED), "implied_plausible")
    return E


def nodes_of(E):
    import joint_rater_edges as J
    node_of = J.node_map()
    return [node_of.get((t, J.clean(x)), f"other:{t}") for t, x in zip(E.typ, E.target)]


def indicator(E, ids, key, prefix, values=None, count=False):
    """Posts x values of `key` over the rows of E: 1 if any edge (or the count, with count=True)."""
    t = E.groupby(["id", key]).size().unstack(fill_value=0)
    if values is not None:
        t = t.reindex(columns=values, fill_value=0)
    t = t.reindex(ids, fill_value=0).astype(np.float32)
    if not count:
        t = (t > 0).astype(np.float32)
    t.columns = [f"{prefix}:{c}" for c in t.columns]
    return t


def arms(df, tr_ids):
    E = lh_edges()
    ids = df.id.tolist()
    etype = [f"{t}:{c}" for t in TARGET_TYPES for c in CARRIED]
    E["etype"] = E.typ + ":" + E.car
    own, hostile = E[E.own], E.valence == "hostile"
    out = {"sup": indicator(own[own.valence == "supportive"], ids, "etype", "sup", etype),
           "neu": indicator(own[own.valence == "neutral"], ids, "etype", "neu", etype),
           "counts": indicator(E[E.own & hostile], ids, "etype", "cnt", etype, count=True),
           "quoted": indicator(E[~E.own & hostile], ids, "typ", "quoted", list(TARGET_TYPES))}
    H = E[E.own & hostile].copy()
    H["node"] = nodes_of(H)
    top = H[H.id.isin(tr_ids) & ~H.node.str.startswith("other:")].node.value_counts().head(100).index.tolist()
    out["nodes"] = indicator(H, ids, "node", "node", top)
    if "rel_canon" in H:
        fams = sorted(f for f in H.rel_family.unique() if not f.startswith("other:"))
        rels = H[H.id.isin(tr_ids) & ~H.rel_canon.str.startswith("other:")].rel_canon.value_counts().head(100).index.tolist()
        out["canon"] = pd.concat([indicator(H, ids, "rel_family", "fam", fams), indicator(H, ids, "rel_canon", "rel", rels)], axis=1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    args = ap.parse_args()
    device = pick_device()
    xdev = "cuda" if device.type == "cuda" else "cpu"
    df, Xh, feats, has_graph = corpus()
    y = df.y.to_numpy()
    runs = []
    for seed in range(args.seeds):
        t0 = time.time()
        tr, va, te = splits(y, seed)
        trg, vag, teg = tr[has_graph[tr]], va[has_graph[va]], te[has_graph[te]]
        A = arms(df, set(df.id.to_numpy()[trg]))
        A["all"] = pd.concat(list(A.values()), axis=1)
        p_text = text_preds(seed)
        models = {"text": p_text}
        models["graph_probit"], _, _ = probit_all(Xh[trg], y[trg], Xh)
        models["graph_xgb"], _ = xgb_all(Xh[trg], y[trg], Xh[vag], y[vag], Xh, seed, xdev)
        weights = {}
        models["text_recal"], weights["text_recal"] = combine([p_text], vag, y)
        models["stack"], weights["stack"] = combine([p_text, models["graph_xgb"]], vag, y)
        pair_list = [("text_recal", "stack")]
        for name, F in A.items():
            X = np.hstack([Xh, np.where(has_graph[:, None], F.to_numpy(), np.nan)])
            models[f"{name}_probit"], _, _ = probit_all(X[trg], y[trg], X)
            models[f"{name}_xgb"], _ = xgb_all(X[trg], y[trg], X[vag], y[vag], X, seed, xdev)
            pair_list += [("graph_probit", f"{name}_probit"), ("graph_xgb", f"{name}_xgb")]
        for name in ("all",) + (("canon",) if "canon" in A else ()):
            models[f"stack_{name}"], weights[f"stack_{name}"] = combine([p_text, models[f"{name}_xgb"]], vag, y)
            pair_list.append(("stack", f"stack_{name}"))
        run = {"seed": seed, "n": {"train_graphed": int(len(trg)), "val_graphed": int(len(vag)), "test_graphed": int(len(teg))},
               "columns": {k: int(F.shape[1]) for k, F in A.items()}, "graphed_test": scores(models, teg, y),
               "paired_bootstrap_graphed": pairs(models, pair_list, teg, y), "combiner_weights": weights,
               "minutes": round((time.time() - t0) / 60, 1)}
        runs.append(run)
        print(f"\nseed {seed} ({run['minutes']} min): columns {run['columns']}", flush=True)
        for k, d in run["paired_bootstrap_graphed"].items():
            print(f"  {k:30} auc {d['auc']['mean']:+.4f} [{d['auc']['lo']:+.4f}, {d['auc']['hi']:+.4f}]  "
                  f"nll {d['nll']['mean']:+.4f}", flush=True)
    summary, psum = summarize(runs, "graphed_test"), summarize_pairs(runs, "paired_bootstrap_graphed")
    out = {"protocol": "Latent Hatred implicit_hate vs not_hate, 80/10/10 by seed (graph_benchmark.py); the 45 columns plus "
                       "what they drop, from the graphs of record", "edges": str(EDGES_REL if EDGES_REL.exists() else EDGES_ALL),
           **describe(device), "summary": summary, "paired": psum, "runs": runs}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1))
    print_part("graphed test", summary)
    print_pairs("graphed test", psum)


if __name__ == "__main__":
    main()
