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

The passes above saw hostile own edges only; the targets of supportive and neutral edges, quoted speakers' edges,
D3CODE beyond its hostile map and the re-graphs were never placed (30 to 46% of each corpus's edges in other:<type>,
report/relation-embeddings.md). Two more passes (relation-embeddings and word-to-graph plans, NEXT.md):

  map_all   every target string of every edge of the three corpora and the re-graphs (relation_inventory.all_edges)
            that no node holds and no map pass has seen, in chunks of 40 of one type, against the inventory.
            Writes data/exp2/node_inventory_map_all/<chunk>.json.
  extend    per type, the names still on no node with five or more edges: Opus places them on an existing node or
            proposes new nodes for them. Writes outputs/inventory/extended.json; new nodes come after the proposed
            ones in edge_data.nodes(), so no existing node's index moves.

    uv run python experiments/node_inventory.py propose [--dry-run]
    uv run python experiments/node_inventory.py map [--dry-run] [--limit N]
    uv run python experiments/node_inventory.py export
    uv run --extra llm python experiments/node_inventory.py map_all [--dry-run] [--limit N]
    uv run --extra llm python experiments/node_inventory.py extend [--dry-run]
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EDGES = ROOT / "outputs" / "graphs" / "edges.parquet"
INV = ROOT / "outputs" / "inventory"
PROPOSE_DIR = ROOT / "data" / "exp2" / "node_inventory_propose"
MAP_DIR = ROOT / "data" / "exp2" / "node_inventory_map"
MAP_ALL_DIR = ROOT / "data" / "exp2" / "node_inventory_map_all"
EXTEND_DIR = ROOT / "data" / "exp2" / "node_inventory_extend"
D3CODE_MAP_DIR = ROOT / "data" / "d3code" / "node_inventory_map"
EXTEND_MIN_EDGES = 5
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


EXTEND_SYSTEM = """You extend the node inventory of a study of implicit hate speech. Annotators described each post as a
graph of edges from the speaker to targets, naming the target in their own words. Each item is one target type with
its existing inventory and the frequent target names (with edge counts) that no existing node holds. For each name:
if it refers to an existing node, place it there (use the existing node's exact name); if several names refer to
one distinct target that the inventory lacks, propose a new node for them, with one canonical plain-English name,
lower case, in the inventory's form; leave out a name that is too vague or too unique to be a node. Keep different
groups, institutions, people and ideas apart. For a protected group, name the people, not the religion or trait.

Return JSON: {"items": [{"id": "<id>", "nodes": [{"name": "...", "members": ["...", ...]}, ...]}]}: one entry per
node used, existing or new, with the names placed on it."""


def all_counts() -> pd.DataFrame:
    """(target_type, cleaned target, edges) over every edge of the three corpora and the re-graphs, any valence."""
    from relation_inventory import all_edges
    E = all_edges()
    E = E.assign(t=E.target.str.lower().str.strip().str.strip("\"'.,;:!?()[]"))
    E = E[E.t.str.len() > 0]
    return E.groupby(["target_type", "t"]).size().rename("n").reset_index().sort_values(["n", "t"], ascending=[False, True])


def seen_names() -> set:
    """(type, name) pairs any map pass has already answered, on a node or not."""
    seen = set()
    for d in (MAP_DIR, D3CODE_MAP_DIR, MAP_ALL_DIR):
        for p in d.glob("*.json"):
            r = json.loads(p.read_text())
            typ = r["id"].rsplit("_", 1)[0]
            seen |= {(typ, a["name"].strip().lower()) for a in r["assignments"]}
    return seen


def map_all_items():
    import joint_d3code as D
    prop = json.loads((INV / "proposed.json").read_text())
    placed, seen = D.node_map(), seen_names()
    C = all_counts()
    C = C[C.target_type.isin(prop.keys()).to_numpy() & np.array([(typ, t) not in placed and (typ, t) not in seen for typ, t in zip(C.target_type, C.t)], bool)]
    its = []
    for typ, g in C.groupby("target_type"):
        names = g.t.tolist()
        inventory = [n["name"] for n in prop[typ]]
        for i in range(0, len(names), 40):
            chunk = names[i:i + 40]
            key = hashlib.sha1(("\x00".join(chunk) + typ + "all").encode()).hexdigest()[:16]
            its.append({"id": f"{typ}_{key}", "target_type": typ, "inventory": inventory, "names": chunk})
    return its, C


def cmd_map_all(args):
    its, C = map_all_items()
    print(f"{len(its)} chunks, {len(C)} names to assign ({int(C.n.sum())} edges); by type: "
          + ", ".join(f"{t} {k}" for t, k in C.target_type.value_counts().items()))
    render = lambda it: (f"target type: {it['target_type']}\ninventory: " + "; ".join(it["inventory"])  # noqa: E731
                         + "\nnames to assign:\n" + "\n".join(f"- {t}" for t in it["names"]))
    stats = lane(its, MAP_ALL_DIR, MAP_SYSTEM, MAP_SCHEMA, render, ("id", "assignments"), args, pack=1)
    sys.exit(stats["exit"])


def cmd_extend(args):
    import joint_d3code as D
    import joint_rater_edges as J
    prop = json.loads((INV / "proposed.json").read_text())
    placed = D.node_map()
    C = all_counts()
    C = C[(C.target_type.isin(prop.keys()) & (C.n >= EXTEND_MIN_EDGES)).to_numpy() & np.array([(typ, t) not in placed for typ, t in zip(C.target_type, C.t)], bool)]
    print(f"{len(C)} names with {EXTEND_MIN_EDGES}+ edges on no node ({int(C.n.sum())} edges)")
    its = [{"id": typ, "target_type": typ, "inventory": [n["name"] for n in prop[typ]], "names": list(zip(g.t, g.n))}
           for typ, g in C.groupby("target_type")]
    render = lambda it: (f"target type: {it['target_type']}\nexisting inventory: " + "; ".join(it["inventory"])  # noqa: E731
                         + "\nnames on no node (edges):\n" + "\n".join(f"- {t} ({n})" for t, n in it["names"]))
    stats = lane(its, EXTEND_DIR, EXTEND_SYSTEM, PROPOSE_SCHEMA, render, ("id", "nodes"), args, pack=1)
    if not args.dry_run and stats["exit"] == 0:
        ext = {}
        for p in EXTEND_DIR.glob("*.json"):
            r = json.loads(p.read_text())
            ext[r["id"]] = [{"name": n["name"].strip().lower(), "members": [m.strip().lower() for m in n["members"]]} for n in r["nodes"]]
        (INV / "extended.json").write_text(json.dumps(ext, indent=1))
        old = {n["name"] for v in prop.values() for n in v}
        for typ, nodes in ext.items():
            new = [n["name"] for n in nodes if n["name"] not in old]
            print(f"  {typ:18} {len(nodes)} nodes used, {len(new)} new: " + ", ".join(new[:12]))
        print(f"node map now places {len(J.node_map())} names")
    sys.exit(stats["exit"])


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in (("propose", cmd_propose), ("map", cmd_map), ("export", cmd_export), ("map_all", cmd_map_all), ("extend", cmd_extend)):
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
