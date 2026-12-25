"""A canonical node inventory for the graph's targets (step 1 of the small-model plan, report/small-graph-model.md).

The LLM names an edge's target in free text ("jewish people", "the jews", "jews in media"); the 45 features keep
only its type. A small model that predicts edges to named targets needs a fixed inventory. Embedding clustering of
the strings was tried first and grouped by surface form ("black people" with "gay people", "women" with "men"), so
the inventory is the LLM's, in two passes on the subscription lane:

  propose   per target type, Opus reads the most frequent target strings (with edge counts) and proposes the
            inventory: canonical node names, each with the strings it covers. Writes outputs/inventory/proposed.json.
  map       every remaining target string (all strings for the group-like types, strings with two or more edges
            for individuals, ideas and none), in chunks of 40 of one type, is assigned to a proposed node or to
            "other". Writes data/exp2/node_inventory_map/<chunk>.json.
  export    the inventory: node -> type, edges, members; and edges.parquet gains a `node` column
            (outputs/graphs/edges_nodes.parquet, outputs/inventory/nodes.json).

    uv run python experiments/node_inventory.py propose [--dry-run]
    uv run python experiments/node_inventory.py map [--dry-run] [--limit N]
    uv run python experiments/node_inventory.py export
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EDGES = ROOT / "outputs" / "graphs" / "edges.parquet"
INV = ROOT / "outputs" / "inventory"
PROPOSE_DIR = ROOT / "data" / "exp2" / "node_inventory_propose"
MAP_DIR = ROOT / "data" / "exp2" / "node_inventory_map"
PROMPT_VERSION = "v1-node-inventory"
GROUP_TYPES = ("protected_group", "political_group", "criminal_category", "institution")
TOP = {"protected_group": 300, "political_group": 250, "criminal_category": 150, "institution": 250, "individual": 200,
       "abstract_idea": 200, "none": 100}

PROPOSE_SYSTEM = """You curate the node inventory of a study of implicit hate speech. Annotators described each post as
a graph of edges from the speaker to targets, naming the target in their own words. Each item is one target type with
the most frequent target names and how many edges used each. Propose the inventory of canonical nodes for that type:
the distinct targets these names refer to, each with one canonical plain-English name, lower case, in the study's
form ("jewish people", "muslims", "undocumented immigrants", "democrats", "mainstream media", "israel"), and the
member names it covers. Rules:
- Every given name goes to exactly one node, or to none if it is too vague or unique to be a node.
- Keep people apart when the posts treat them as different targets ("black people" and "black women" are separate
  nodes if both are frequent; "the jews" and "jewish people" are one node). Prefer fewer, broader nodes, but never
  merge different groups, different institutions or different people.
- For a protected group, name the people, not the religion or trait ("muslims", not "islam").
- For individuals, a node is one person; for institutions one organization, country or body; for abstract ideas one
  idea or practice; for criminal categories one category of conduct.

Return JSON: {"items": [{"id": "<id>", "nodes": [{"name": "...", "members": ["...", ...]}, ...]}]}."""
PROPOSE_SCHEMA = {"type": "object", "properties": {"items": {"type": "array", "items": {
    "type": "object", "properties": {"id": {"type": "string"}, "nodes": {"type": "array", "items": {
        "type": "object", "properties": {"name": {"type": "string"}, "members": {"type": "array", "items": {"type": "string"}}},
        "required": ["name", "members"], "additionalProperties": False}}},
    "required": ["id", "nodes"], "additionalProperties": False}}},
    "required": ["items"], "additionalProperties": False}

MAP_SYSTEM = """You assign target names to the node inventory of a study of implicit hate speech. Each item gives a
target type, the inventory of canonical nodes for that type, and a list of target names annotators wrote. Assign each
name to the one inventory node it refers to, or to "other" when no node fits (a different group, person or idea, or a
name too vague to place). Do not invent nodes. A name that is a sub-group of a node belongs to that node unless the
inventory has the sub-group itself.

Return JSON: {"items": [{"id": "<id>", "assignments": [{"name": "...", "node": "..."}, ...]}]}, one assignment per
given name, in the order given."""
MAP_SCHEMA = {"type": "object", "properties": {"items": {"type": "array", "items": {
    "type": "object", "properties": {"id": {"type": "string"}, "assignments": {"type": "array", "items": {
        "type": "object", "properties": {"name": {"type": "string"}, "node": {"type": "string"}},
        "required": ["name", "node"], "additionalProperties": False}}},
    "required": ["id", "assignments"], "additionalProperties": False}}},
    "required": ["items"], "additionalProperties": False}


def targets():
    E = pd.read_parquet(EDGES)
    E = E[E.own & (E.valence == "hostile")].copy()
    E["t"] = E.target.str.lower().str.strip().str.strip("\"'.,;:!?()[]")
    E = E[E.t.str.len() > 0]
    return E


def counts():
    return targets().groupby(["target_type", "t"]).size().rename("n").reset_index().sort_values("n", ascending=False)


def lane(items, out_dir, system, schema, render, keep, args, pack):
    import graph_local
    meta = {"model_id": args.model, "prompt_version": PROMPT_VERSION, "effort": args.effort or "default", "lane": "cli"}
    stats = graph_local.run(items, out_dir, system=system, schema=schema, render=render, keep=keep, meta=meta, pack=pack,
                            workers=args.workers, model=args.model, extra_args=("--effort", args.effort) if args.effort else (),
                            limit=args.limit, dry_run=args.dry_run)
    print(json.dumps({**stats, "usage": graph_local.usage(out_dir)}, indent=1))
    return stats


def cmd_propose(args):
    C = counts()
    its = []
    for typ, g in C.groupby("target_type"):
        g = g.head(TOP[typ])
        its.append({"id": typ, "target_type": typ, "names": list(zip(g.t, g.n))})
    render = lambda it: f"target type: {it['target_type']}\nnames (edges):\n" + "\n".join(f"- {t} ({n})" for t, n in it["names"])  # noqa: E731
    stats = lane(its, PROPOSE_DIR, PROPOSE_SYSTEM, PROPOSE_SCHEMA, render, ("id", "nodes"), args, pack=1)
    if not args.dry_run and stats["exit"] == 0:
        export_proposed()
    sys.exit(stats["exit"])


def export_proposed():
    prop = {}
    for p in PROPOSE_DIR.glob("*.json"):
        d = json.loads(p.read_text())
        prop[d["id"]] = [{"name": n["name"].strip().lower(), "members": [m.strip().lower() for m in n["members"]]} for n in d["nodes"]]
    INV.mkdir(parents=True, exist_ok=True)
    (INV / "proposed.json").write_text(json.dumps(prop, indent=1))
    for typ, nodes in prop.items():
        print(f"  {typ:18} {len(nodes):4d} nodes; " + ", ".join(n["name"] for n in nodes[:8]))
    return prop


def map_items():
    prop = json.loads((INV / "proposed.json").read_text())
    C = counts()
    its = []
    for typ, g in C.groupby("target_type"):
        assigned = {m for n in prop.get(typ, []) for m in n["members"]}
        g = g[~g.t.isin(assigned)]
        if typ not in GROUP_TYPES:
            g = g[g.n >= 2]
        names = g.t.tolist()
        inventory = [n["name"] for n in prop.get(typ, [])]
        for i in range(0, len(names), 40):
            chunk = names[i:i + 40]
            key = hashlib.sha1(("\x00".join(chunk) + typ).encode()).hexdigest()[:16]
            its.append({"id": f"{typ}_{key}", "target_type": typ, "inventory": inventory, "names": chunk})
    return its


def cmd_map(args):
    its = map_items()
    print(f"{len(its)} chunks, {sum(len(it['names']) for it in its)} names to assign")
    render = lambda it: (f"target type: {it['target_type']}\ninventory: " + "; ".join(it["inventory"])  # noqa: E731
                         + "\nnames to assign:\n" + "\n".join(f"- {t}" for t in it["names"]))
    stats = lane(its, MAP_DIR, MAP_SYSTEM, MAP_SCHEMA, render, ("id", "assignments"), args, pack=1)
    sys.exit(stats["exit"])


def cmd_export(args):
    prop = json.loads((INV / "proposed.json").read_text())
    node_of = {}
    for typ, nodes in prop.items():
        for n in nodes:
            for m in n["members"]:
                node_of[(typ, m)] = n["name"]
    inventory = {typ: {n["name"] for n in nodes} for typ, nodes in prop.items()}
    n_map = 0
    for p in MAP_DIR.glob("*.json"):
        d = json.loads(p.read_text())
        typ = d["id"].rsplit("_", 1)[0]
        for a in d["assignments"]:
            node = a["node"].strip().lower()
            if node in inventory.get(typ, set()):
                node_of[(typ, a["name"].strip().lower())] = node
                n_map += 1
    E = targets()
    E["node"] = [node_of.get((typ, t), f"other:{typ}") for typ, t in zip(E.target_type, E.t)]
    E.drop(columns="t").to_parquet(ROOT / "outputs" / "graphs" / "edges_nodes.parquet")
    nodes = E.groupby(["target_type", "node"]).size().rename("edges").reset_index().sort_values("edges", ascending=False)
    members = E.groupby(["target_type", "node"]).t.agg(lambda s: s.value_counts().head(30).index.tolist())
    out = [{"node": n, "target_type": typ, "edges": int(k), "members": members[(typ, n)]} for typ, n, k in zip(nodes.target_type, nodes.node, nodes.edges)]
    (INV / "nodes.json").write_text(json.dumps({"prompt_version": PROMPT_VERSION, "n_nodes": len(out), "mapped_names": n_map, "nodes": out}, indent=1))
    other = E.node.str.startswith("other:")
    print(f"{len(out)} nodes cover {len(E)} hostile own edges; {int(other.sum())} edges ({100 * other.mean():.1f}%) in other:<type>; "
          f"{n_map} names assigned by the map pass")
    for typ, g in nodes.groupby("target_type"):
        o = g[g.node.str.startswith("other:")].edges.sum()
        print(f"  {typ:18} {len(g):4d} nodes, other {o:5d} edges; top: " + ", ".join(f"{n} ({k})" for n, k in zip(g.node.head(6), g.edges.head(6))))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in (("propose", cmd_propose), ("map", cmd_map), ("export", cmd_export)):
        p = sub.add_parser(name)
        if name != "export":
            p.add_argument("--model", default="claude-opus-5-5")
            p.add_argument("--effort", choices=("low", "medium", "high"))
            p.add_argument("--workers", type=int, default=4)
            p.add_argument("--limit", type=int, default=0)
            p.add_argument("--dry-run", action="store_true")
        p.set_defaults(fn=fn)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
