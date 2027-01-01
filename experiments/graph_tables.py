"""The flat tables every downstream reader of the v8 graphs starts from: one pass over every graph of record of Latent
Hatred and MHS (the graph_v8_* and mhs_v8_* campaigns, the first graph of an id kept).

    outputs/graphs/edges.parquet           every edge: id, domain, own, source, relation, target, target_type, stated,
                                           deniability, valence (own as ihl.graph_features.own_edges)
    outputs/graphs/context_notes.parquet   every context note: id, domain, term, means

Read by joint_rater_edges.py (cmd_data), node_inventory.py, relation_inventory.py, notes_lexicon.py, residuals.py and
multitask_finetune.py. The tables were first written on 2026-12-24 by this same pass run inline; `check` rebuilds
them into a scratch folder and compares them with the tables on disk.

    uv run python experiments/graph_tables.py build
    uv run python experiments/graph_tables.py check --out /tmp/graph_tables
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from graph_predict import LH, MHS  # noqa: E402
from ihl import graph_features  # noqa: E402

GRAPHS = ROOT / "outputs" / "graphs"


def tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    notes, edges, seen = [], [], set()
    for dom, camps in (("lh", LH), ("mhs", MHS)):
        for c in camps:
            for p in sorted((ROOT / "data" / ("exp2" if dom == "lh" else "mhs") / c).glob("*.json")):
                g = json.loads(p.read_text())
                if g["id"] in seen:
                    continue
                seen.add(g["id"])
                for cn in g["context_notes"]:
                    notes.append({"id": g["id"], "domain": dom, "term": cn["term"], "means": cn["means"]})
                own = {id(e) for e in graph_features.own_edges(g)}
                for e in g["edges"]:
                    edges.append({"id": g["id"], "domain": dom, "own": id(e) in own, "source": e["source"], "relation": e["relation"],
                                  "target": e["target"], "target_type": e["target_type"], "stated": e["stated"],
                                  "deniability": e["deniability"], "valence": e["valence"]})
    return pd.DataFrame(edges), pd.DataFrame(notes)


def cmd_build(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    E, N = tables()
    E.to_parquet(out / "edges.parquet")
    N.to_parquet(out / "context_notes.parquet")
    print(f"{E.id.nunique()} graphs; {len(N)} notes; {len(E)} edges -> {out}")


def cmd_check(args):
    """Rebuild into --out and compare with the tables in outputs/graphs, row for row."""
    cmd_build(args)
    for name in ("edges.parquet", "context_notes.parquet"):
        old, new = pd.read_parquet(GRAPHS / name), pd.read_parquet(Path(args.out) / name)
        same = old.shape == new.shape and old.reset_index(drop=True).equals(new.reset_index(drop=True))
        print(f"{name}: on disk {old.shape}, rebuilt {new.shape}, identical {same}")
        if not same:
            for dom in sorted(set(old.domain) | set(new.domain)):
                o, n = old[old.domain == dom], new[new.domain == dom]
                print(f"  {dom}: ids on disk {o.id.nunique()}, rebuilt {n.id.nunique()}; only on disk {len(set(o.id) - set(n.id))}, "
                      f"only rebuilt {len(set(n.id) - set(o.id))}; rows {len(o)} against {len(n)}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("build"); p.add_argument("--out", default=str(GRAPHS)); p.set_defaults(fn=cmd_build)
    p = sub.add_parser("check"); p.add_argument("--out", required=True); p.set_defaults(fn=cmd_check)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
