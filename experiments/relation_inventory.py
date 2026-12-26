"""A canonical relation inventory for the graph's edges (step 2 of NEXT.md's relation-embeddings plan).

Every edge carries a relation in the LLM's own words ("casts as invaders", "mocks the reasoning of"); across Latent
Hatred, Measuring Hate Speech and D3CODE there are 98,628 distinct phrases over 147,898 edges, 60% of edges with a
phrase seen once. A relation cannot have its own learned embedding until the phrases are canonized. As for the node
inventory (node_inventory.py), the inventory is the LLM's, built on the subscription lane:

  propose   per valence, Opus reads the most frequent relation phrases (with edge counts) and a seeded sample of rare
            ones, and proposes families and canonical relations, each with a gloss. -> outputs/relations/proposed.json
  map       every (valence, phrase) in chunks of 100 phrases of one valence, sorted so that similar wordings share a
            chunk, assigned to a canonical relation of any valence or to "other". The whole inventory is in the
            system prompt. -> data/exp2/relation_inventory_map/<chunk>.json
  extend    per valence, the phrases left in "other" (frequent and sampled) beside the inventory; Opus adds relations
            for the acts the inventory misses. -> outputs/relations/extended.json
  remap     the "other" phrases again, against the extended inventory. -> data/exp2/relation_inventory_remap/
  recheck   500 phrases drawn by edge weight, reassigned in shuffled chunks: the inventory's self-agreement (an
            agreement between two LLM passes, never an accuracy). -> data/exp2/relation_inventory_recheck/
  export    phrase -> relation and family for every edge of the three corpora: outputs/relations/relations.json,
            outputs/graphs/edges_relations.parquet (edges with `rel_canon`, `rel_family`).

    uv run --extra llm python experiments/relation_inventory.py propose [--dry-run]
    uv run --extra llm python experiments/relation_inventory.py map [--dry-run] [--limit N]
    uv run --extra llm python experiments/relation_inventory.py extend
    uv run --extra llm python experiments/relation_inventory.py remap
    uv run --extra llm python experiments/relation_inventory.py recheck
    uv run python experiments/relation_inventory.py export
"""

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
EDGES = ROOT / "outputs" / "graphs" / "edges.parquet"
EDGES_ALL = ROOT / "outputs" / "graphs" / "edges_all.parquet"
EDGES_REL = ROOT / "outputs" / "graphs" / "edges_relations.parquet"
D3CODE_GRAPHS = ROOT / "data" / "d3code" / "d3code_v8"
REGRAPHS = ROOT / "data" / "exp2" / "regraph_v8_train"   # the 3,000 Latent Hatred train posts graphed a second time
REL = ROOT / "outputs" / "relations"
DATA = ROOT / "data" / "exp2"
PROPOSE_DIR = DATA / "relation_inventory_propose"
MAP_DIR = DATA / "relation_inventory_map"
EXTEND_DIR = DATA / "relation_inventory_extend"
REMAP_DIR = DATA / "relation_inventory_remap"
RECHECK_DIR = DATA / "relation_inventory_recheck"
PROMPT_VERSION = "v1-relation-inventory"
VALENCES = ("hostile", "supportive", "neutral")
TOP = {"hostile": 700, "supportive": 400, "neutral": 300}
TAIL = {"hostile": 500, "supportive": 250, "neutral": 200}
CHUNK = 100

CONTEXT = """Annotators described each post as a graph of edges: a speaker, a relation in the annotator's own words,
and a target (a group, a person, an institution or an idea). The relation says what the speaker does to the target
or says about it ("casts as invaders", "mocks the reasoning of", "insults with an anti-gay slur", "defends",
"reports on"). Each edge records separately the target, its type, whether the relation is stated or implied, how
deniable it is, and its valence (hostile, supportive or neutral), so none of these belong in the relation."""

PROPOSE_SYSTEM = f"""You curate the relation inventory of a study of hate speech. {CONTEXT}

Each item is one valence with its most frequent relation phrases (with edge counts) and a seeded random sample of
rarer ones (most phrases are written once). Propose the inventory of canonical relations for that valence in two
levels: families (broad kinds of act) and, within each family, canonical relations (the distinct acts the phrases
name). Rules:
- A canonical relation names the act, not the target: "casts as invaders", not "casts immigrants as invaders". Fold
  the target, the stated/implied distinction and hedges ("implicitly", "suggests that", "by implication") out of it.
- Keep acts apart when they differ in what is claimed or done, or in severity. Mocking, insulting, stereotyping,
  dehumanizing, casting as a threat or invader, blaming for social ills, accusing of crime, denying rights or calling
  for exclusion, endorsing or calling for violence, threatening, and using slurs are different acts; a slur aimed at
  race or ethnicity and one aimed at gender or sexuality are different relations; a stereotype of inferiority and a
  stereotype of criminality are different relations. Otherwise prefer fewer, broader relations.
- Aim for 120 to 250 relations for hostile, 40 to 100 for supportive and 30 to 80 for neutral, in 8 to 30 families.
- Cover the rare phrases as well as the frequent ones: a rare phrase that names a distinct act deserves a relation.
- Use the study's form: lower case, a verb phrase in the third person present ("casts as invaders", "accuses of
  hypocrisy", "denies rights to", "calls for violence against").
- Relation names are unique across families. Give each family and each relation a one-line gloss that says what it
  covers and where it stops, and up to five example phrases from those given.

Return JSON: {{"items": [{{"id": "<id>", "families": [{{"family": "...", "gloss": "...", "relations": [{{"name": "...",
"gloss": "...", "examples": ["..."]}}]}}]}}]}}."""
PROPOSE_SCHEMA = {"type": "object", "properties": {"items": {"type": "array", "items": {
    "type": "object", "properties": {"id": {"type": "string"}, "families": {"type": "array", "items": {
        "type": "object", "properties": {
            "family": {"type": "string"}, "gloss": {"type": "string"},
            "relations": {"type": "array", "items": {"type": "object", "properties": {
                "name": {"type": "string"}, "gloss": {"type": "string"}, "examples": {"type": "array", "items": {"type": "string"}}},
                "required": ["name", "gloss", "examples"], "additionalProperties": False}}},
        "required": ["family", "gloss", "relations"], "additionalProperties": False}}},
    "required": ["id", "families"], "additionalProperties": False}}},
    "required": ["items"], "additionalProperties": False}

EXTEND_SYSTEM = f"""You extend the relation inventory of a study of hate speech. {CONTEXT}

Each item gives one valence, that valence's inventory of canonical relations (by family, with glosses), and relation
phrases that an assignment pass could not place in it (frequent ones with edge counts, and a seeded sample of rare
ones). Add the canonical relations the inventory is missing: an act these phrases name that no relation names. Do not
add a relation that only rewords an existing one, and do not add relations for phrases too vague to say what the act
is. Put each new relation in an existing family (by its exact name) or in a new family with a gloss. Follow the
inventory's form: lower case, a verb phrase in the third person present, the act and not the target, a one-line gloss
and up to five example phrases from those given. New names must differ from every existing name.

Return JSON: {{"items": [{{"id": "<id>", "families": [{{"family": "...", "gloss": "...", "relations": [{{"name": "...",
"gloss": "...", "examples": ["..."]}}]}}]}}]}}, listing only the families that gain relations and only the new
relations (an existing family's gloss may be left as given)."""

MAP_SYSTEM = f"""You assign relation phrases to the relation inventory of a study of hate speech. {CONTEXT}

Each item gives one valence and a numbered list of relation phrases written for edges of that valence. Assign each
phrase to the one canonical relation of the inventory below that names the same act, ignoring the target, hedges and
the stated/implied distinction. Prefer a relation listed under the phrase's own valence; use one listed under another
valence only when the act is plainly that one (a hostile edge whose relation is "defends" a hostile figure is
"defends"). Use "other" only when no relation names the act, or the phrase is too vague to say what the act is. Use
the relation names exactly as written; do not invent relations.

Return JSON: {{"items": [{{"id": "<id>", "assignments": [{{"k": <number>, "relation": "<name or other>"}}]}}]}}, one
assignment per numbered phrase.

THE INVENTORY
"""
MAP_SCHEMA = {"type": "object", "properties": {"items": {"type": "array", "items": {
    "type": "object", "properties": {"id": {"type": "string"}, "assignments": {"type": "array", "items": {
        "type": "object", "properties": {"k": {"type": "integer"}, "relation": {"type": "string"}},
        "required": ["k", "relation"], "additionalProperties": False}}},
    "required": ["id", "assignments"], "additionalProperties": False}}},
    "required": ["items"], "additionalProperties": False}


def norm(s) -> str:
    return " ".join(str(s).lower().strip().strip("\"'.,;:!?()[]").split())


def inputs_mtime() -> float:
    """The newest of all_edges' inputs: edges.parquet and every graph of the D3CODE and re-graph campaigns."""
    return max([EDGES.stat().st_mtime] + [p.stat().st_mtime for d in (D3CODE_GRAPHS, REGRAPHS) for p in d.glob("*.json")])


def all_edges() -> pd.DataFrame:
    """Every edge of the three corpora (edges.parquet for Latent Hatred and MHS, the D3CODE campaign read as
    joint_d3code.graphs does) and of the Latent Hatred re-graphs (domain lh_regraph), with the normalized relation
    phrase `r`. Cached at outputs/graphs/edges_all.parquet, rebuilt when any input is newer."""
    if EDGES_ALL.exists() and EDGES_ALL.stat().st_mtime > inputs_mtime():
        return pd.read_parquet(EDGES_ALL)
    from ihl import graph_features
    E = pd.read_parquet(EDGES)
    rows = []
    for p in sorted(D3CODE_GRAPHS.glob("*.json")):
        g = json.loads(p.read_text())
        own = {id(e) for e in graph_features.own_edges(g)}
        rows += [{"id": str(g["id"]), "domain": "d3code", "own": id(e) in own, **{k: e[k] for k in E.columns if k not in ("id", "domain", "own")}}
                 for e in g["edges"]]
    # the re-graphs (regraph_agreement.py), for the encoder's invariance pairs
    for p in sorted(REGRAPHS.glob("*.json")):
        g = json.loads(p.read_text())
        own = {id(e) for e in graph_features.own_edges(g)}
        rows += [{"id": str(g["id"]), "domain": "lh_regraph", "own": id(e) in own, **{k: e[k] for k in E.columns if k not in ("id", "domain", "own")}}
                 for e in g["edges"]]
    E = pd.concat([E, pd.DataFrame(rows)[E.columns]], ignore_index=True)
    E["valence"] = E.valence.where(E.valence.isin(VALENCES), "neutral")
    E["r"] = E.relation.map(norm)
    E.to_parquet(EDGES_ALL)
    return E


def counts() -> pd.DataFrame:
    E = all_edges()
    return E.groupby(["valence", "r"]).size().rename("n").reset_index().sort_values(["n", "r"], ascending=[False, True])


def lane(items, out_dir, system, schema, render, keep, args, pack=1):
    import graph_local
    meta = {"model_id": args.model, "prompt_version": PROMPT_VERSION, "effort": args.effort or "default", "lane": "cli"}
    stats = graph_local.run(items, out_dir, system=system, schema=schema, render=render, keep=keep, meta=meta, pack=pack,
                            workers=args.workers, model=args.model, extra_args=("--effort", args.effort) if args.effort else (),
                            limit=args.limit, dry_run=args.dry_run, timeout=2400)
    print(json.dumps({**stats, "usage": graph_local.usage(out_dir)}, indent=1))
    return stats


def sample_for(C, valence, top, tail, seed, exclude=()):
    """The `top` most frequent phrases of a valence with counts, then `tail` drawn at random from the rest."""
    g = C[(C.valence == valence) & ~C.r.isin(set(exclude))]
    head = g.head(top)
    rest = g.iloc[top:]
    rng = random.Random(seed)
    tail_rows = rest.iloc[sorted(rng.sample(range(len(rest)), min(tail, len(rest))))] if len(rest) else rest
    return list(zip(head.r, head.n)), list(zip(tail_rows.r, tail_rows.n))


def render_phrases(it):
    return (f"valence: {it['valence']}\nmost frequent phrases (edges):\n" + "\n".join(f"- {r} ({n})" for r, n in it["top"])
            + "\nsampled rarer phrases (edges):\n" + "\n".join(f"- {r} ({n})" for r, n in it["tail"]))


def cmd_propose(args):
    C = counts()
    its = []
    for v in VALENCES:
        top, tail = sample_for(C, v, TOP[v], TAIL[v], seed=0)
        its.append({"id": v, "valence": v, "top": top, "tail": tail})
    stats = lane(its, PROPOSE_DIR, PROPOSE_SYSTEM, PROPOSE_SCHEMA, render_phrases, ("id", "families"), args)
    if not args.dry_run and stats["exit"] == 0:
        export_proposed()
    sys.exit(stats["exit"])


def _clean_families(fams):
    out = []
    for f in fams:
        rels = [{"name": norm(r["name"]), "gloss": r["gloss"].strip(), "examples": [norm(x) for x in r["examples"]][:5]}
                for r in f["relations"] if norm(r["name"])]
        out.append({"family": norm(f["family"]), "gloss": f["gloss"].strip(), "relations": rels})
    return out


def export_proposed():
    prop = {}
    for p in PROPOSE_DIR.glob("*.json"):
        d = json.loads(p.read_text())
        prop[d["id"]] = _clean_families(d["families"])
    REL.mkdir(parents=True, exist_ok=True)
    (REL / "proposed.json").write_text(json.dumps(prop, indent=1))
    for v, fams in prop.items():
        n = sum(len(f["relations"]) for f in fams)
        print(f"  {v:10} {len(fams):3d} families, {n:4d} relations; " + ", ".join(f["family"] for f in fams[:10]))
    return prop


def inventory(extended=True) -> dict:
    """valence -> families, the proposed inventory with any extension merged in."""
    inv = json.loads((REL / "proposed.json").read_text())
    ext = REL / "extended.json"
    if extended and ext.exists():
        for v, fams in json.loads(ext.read_text()).items():
            by = {f["family"]: f for f in inv[v]}
            for f in fams:
                if f["family"] in by:
                    by[f["family"]]["relations"] += f["relations"]
                else:
                    inv[v].append(f)
                    by[f["family"]] = f
    return inv


def relation_index(inv) -> dict:
    """relation name -> (valence, family), first listing kept when a name repeats."""
    idx = {}
    for v in VALENCES:
        for f in inv.get(v, []):
            for r in f["relations"]:
                idx.setdefault(r["name"], (v, f["family"]))
    return idx


def listing(inv, name, valence) -> tuple[str, str] | None:
    """The (valence, family) a name assigned to an edge of `valence` stands for: its listing under that valence when it
    has one (a few names are listed under two valences with their own glosses), else its first listing."""
    for f in inv.get(valence, []):
        if any(r["name"] == name for r in f["relations"]):
            return valence, f["family"]
    return relation_index(inv).get(name)


def inventory_text(inv) -> str:
    lines = []
    for v in VALENCES:
        lines.append(f"\n## {v}")
        for f in inv.get(v, []):
            lines.append(f"\n### {f['family']}: {f['gloss']}")
            lines += [f"- {r['name']}: {r['gloss']}" for r in f["relations"]]
    return "\n".join(lines)


def chunks(pairs, prefix):
    """(valence, phrase) pairs -> items of CHUNK phrases of one valence, phrases sorted so similar wordings share a
    chunk; the id hashes the chunk, so a re-run resumes."""
    its = []
    for v in VALENCES:
        rs = sorted({r for vv, r in pairs if vv == v})
        for i in range(0, len(rs), CHUNK):
            chunk = rs[i:i + CHUNK]
            key = hashlib.sha1(("\x00".join(chunk) + v + prefix).encode()).hexdigest()[:16]
            its.append({"id": f"{v}_{key}", "valence": v, "phrases": chunk})
    return its


def render_chunk(it):
    return f"valence: {it['valence']}\nphrases:\n" + "\n".join(f"{k}. {r}" for k, r in enumerate(it["phrases"], 1))


def assignments(dirs, inv) -> dict:
    """(valence, phrase) -> relation name, from the given lane directories in order (later ones override); names
    outside the inventory count as "other"."""
    idx = relation_index(inv)
    out = {}
    for d in dirs:
        for p in sorted(d.glob("*.json")):
            rec = json.loads(p.read_text())
            v = rec["id"].split("_", 1)[0]
            phrases = rec.get("phrases")
            if phrases is None:
                continue
            for a in rec["assignments"]:
                k = int(a["k"]) - 1
                if 0 <= k < len(phrases):
                    name = norm(a["relation"])
                    out[(v, phrases[k])] = name if name in idx else "other"
    return out


def run_map(args, items, out_dir, inv):
    import graph_local
    meta = lambda it: {"model_id": args.model, "prompt_version": PROMPT_VERSION, "effort": args.effort or "default",  # noqa: E731
                       "lane": "cli", "phrases": it["phrases"]}
    print(f"{len(items)} chunks, {sum(len(it['phrases']) for it in items)} phrases to assign")
    stats = graph_local.run(items, out_dir, system=MAP_SYSTEM + inventory_text(inv), schema=MAP_SCHEMA, render=render_chunk,
                            keep=("id", "assignments"), meta=meta, pack=1, workers=args.workers, model=args.model,
                            extra_args=("--effort", args.effort) if args.effort else (), limit=args.limit, dry_run=args.dry_run)
    print(json.dumps({**stats, "usage": graph_local.usage(out_dir)}, indent=1))
    return stats


def cmd_map(args):
    inv = inventory(extended=False)
    C = counts()
    items = chunks(list(zip(C.valence, C.r)), "map")
    sys.exit(run_map(args, items, MAP_DIR, inv)["exit"])


def others(dirs, inv):
    C = counts()
    A = assignments(dirs, inv)
    C["rel"] = [A.get((v, r)) for v, r in zip(C.valence, C.r)]
    return C


def cmd_extend(args):
    inv = inventory(extended=False)
    C = others([MAP_DIR], inv)
    missing = C.rel.isna().sum()
    print(f"{missing} phrases without an assignment yet; "
          + "; ".join(f"{v}: other {C[(C.valence == v)].rel.eq('other').mean():.3f} of phrases, "
                      f"{C[(C.valence == v) & C.rel.eq('other')].n.sum() / C[C.valence == v].n.sum():.3f} of edges" for v in VALENCES))
    O = C[C.rel.eq("other")]
    its = []
    for v in VALENCES:
        top, tail = sample_for(O, v, 300, 300, seed=1)
        if not top:
            continue
        inv_v = {v: inv[v]}
        its.append({"id": v, "valence": v, "top": top, "tail": tail, "inventory": inventory_text(inv_v)})
    render = lambda it: f"inventory:{it['inventory']}\n\nunplaced " + render_phrases(it)  # noqa: E731
    stats = lane(its, EXTEND_DIR, EXTEND_SYSTEM, PROPOSE_SCHEMA, render, ("id", "families"), args)
    if not args.dry_run and stats["exit"] == 0:
        ext, names = {}, set(relation_index(inv))
        for p in EXTEND_DIR.glob("*.json"):
            d = json.loads(p.read_text())
            fams = _clean_families(d["families"])
            for f in fams:
                f["relations"] = [r for r in f["relations"] if r["name"] not in names]
            ext[d["id"]] = [f for f in fams if f["relations"]]
        (REL / "extended.json").write_text(json.dumps(ext, indent=1))
        for v, fams in ext.items():
            print(f"  {v:10} +{sum(len(f['relations']) for f in fams)} relations: "
                  + ", ".join(r["name"] for f in fams for r in f["relations"][:4]))
    sys.exit(stats["exit"])


def cmd_remap(args):
    inv = inventory(extended=True)
    C = others([MAP_DIR], inventory(extended=False))
    O = C[C.rel.eq("other") | C.rel.isna()]
    items = chunks(list(zip(O.valence, O.r)), "remap")
    sys.exit(run_map(args, items, REMAP_DIR, inv)["exit"])


def cmd_recheck(args):
    """500 (valence, phrase) pairs drawn with probability proportional to edges, shuffled into new chunks."""
    inv = inventory(extended=True)
    C = counts()
    rng = np.random.default_rng(7)
    pick = rng.choice(len(C), size=500, replace=False, p=(C.n / C.n.sum()).to_numpy())
    S = C.iloc[pick]
    its = []
    for v in VALENCES:
        rs = S[S.valence == v].r.tolist()
        random.Random(7).shuffle(rs)
        for i in range(0, len(rs), CHUNK):
            chunk = rs[i:i + CHUNK]
            key = hashlib.sha1(("\x00".join(chunk) + v + "recheck").encode()).hexdigest()[:16]
            its.append({"id": f"{v}_{key}", "valence": v, "phrases": chunk})
    sys.exit(run_map(args, its, RECHECK_DIR, inv)["exit"])


def cmd_export(args):
    inv = inventory(extended=True)
    idx = relation_index(inv)
    A = assignments([MAP_DIR, REMAP_DIR], inv)
    E = all_edges()
    rel = [A.get((v, r), "other") for v, r in zip(E.valence, E.r)]
    placed = {(x, v): listing(inv, x, v) for x, v in set(zip(rel, E.valence)) if x in idx}   # as edge_data.tables places them
    E["rel_canon"] = [x if x != "other" else f"other:{v}" for x, v in zip(rel, E.valence)]
    E["rel_family"] = [placed[(x, v)][1] if x in idx else f"other:{v}" for x, v in zip(rel, E.valence)]
    E.to_parquet(EDGES_REL)
    other = E.rel_canon.str.startswith("other:")
    stats = {"prompt_version": PROMPT_VERSION, "edges": int(len(E)), "phrases": int(E[["valence", "r"]].drop_duplicates().shape[0]),
             "assigned_phrases": int(sum(1 for x in A.values() if x != "other")), "other_edge_share": float(other.mean()),
             "other_edge_share_by_valence": E.assign(o=other).groupby("valence").o.mean().round(4).to_dict(),
             "other_edge_share_by_domain": E.assign(o=other).groupby("domain").o.mean().round(4).to_dict(),
             "relations_used": int(E.rel_canon[~other].nunique()), "distinct_relation_names": len(idx),
             "relations_in_inventory": sum(len(f["relations"]) for fs in inv.values() for f in fs),
             "families": int(E.rel_family[~other].nunique())}
    G = E[~other].groupby(["rel_canon", "rel_family"])
    rows = []
    for (name, fam), g in G:
        v = next(vv for vv in VALENCES if any(f["family"] == fam and any(r["name"] == name for r in f["relations"]) for f in inv.get(vv, [])))
        gloss = next(r["gloss"] for f in inv[v] for r in f["relations"] if r["name"] == name and f["family"] == fam)
        rows.append({"relation": name, "family": fam, "valence": v, "gloss": gloss, "edges": int(len(g)),
                     "by_domain": g.domain.value_counts().to_dict(), "phrases": int(g.r.nunique()),
                     "top_phrases": g.r.value_counts().head(12).index.tolist()})
    rows.sort(key=lambda x: -x["edges"])
    if RECHECK_DIR.exists() and any(RECHECK_DIR.glob("*.json")):
        R = assignments([RECHECK_DIR], inv)
        both = [(k, R[k], A.get(k)) for k in R if A.get(k) is not None]
        fam = lambda x: idx[x][1] if x in idx else "other"  # noqa: E731
        stats["recheck"] = {"n": len(both), "same_relation": float(np.mean([a == b for _, a, b in both])),
                            "same_family": float(np.mean([fam(a) == fam(b) for _, a, b in both]))}
    (REL / "relations.json").write_text(json.dumps({**stats, "relations": rows}, indent=1))
    print(json.dumps(stats, indent=1))
    for r in rows[:25]:
        print(f"  {r['edges']:6d} {r['valence'][:4]} {r['family'][:28]:28} {r['relation']}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in (("propose", cmd_propose), ("map", cmd_map), ("extend", cmd_extend), ("remap", cmd_remap),
                     ("recheck", cmd_recheck), ("export", cmd_export)):
        p = sub.add_parser(name)
        if name != "export":
            p.add_argument("--model", default="claude-opus-5-5")
            p.add_argument("--effort", choices=("low", "medium", "high"))
            p.add_argument("--workers", type=int, default=6)
            p.add_argument("--limit", type=int, default=0)
            p.add_argument("--dry-run", action="store_true")
        p.set_defaults(fn=fn)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
