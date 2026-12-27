"""Word-marking pilot (NEXT.md, "Word-to-graph parser with a reviewer query"): Opus marks the words that carry each
edge of a post's graph, and the relations the post draws between its topics.

The word-to-graph parser (ihl.wordgraph) learns from post-level graphs by weak alignment. This pilot measures how
much of the graph is in the words, gives the weak alignment a benchmark, and decides whether to mark every post:

  pilot   500 Latent Hatred posts and 500 MHS comments with one or more own edges (seeded draw); for each own edge,
          the words that refer to its topic and the words that express its relation (verbatim, or [] when implied),
          and the post's topic-to-topic relations. The first 100 of each corpus are marked a second time (ids with
          the suffix ~r2, in other packs) for self-agreement. Writes data/exp2/word_marks_pilot/<id>.json (post text
          stays under data/).
  check   verbatim rate, the share of edges whose topic / relation is marked in words (stated and implied), topic
          relations per post, self-agreement on the repeats. Writes aggregates to results/exp6/word_marks_pilot.json.

    uv run --extra llm python experiments/word_marks.py pilot [--dry-run] [--limit N]
    uv run python experiments/word_marks.py check
"""

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))

OUT_DIR = ROOT / "data" / "exp2" / "word_marks_pilot"
RESULT = ROOT / "results" / "exp6" / "word_marks_pilot.json"
PROMPT_VERSION = "v1-word-marks"
N_PER, N_REPEAT, E_MAX = 500, 100, 10

SYSTEM = """You mark the words that carry a post's graph, for a study of implicit hate speech. Annotators described
each post as a graph of edges from the speaker to the topics it talks about (groups, people, institutions, ideas):
each edge names a topic and the speaker's relation to it, stated outright or implied. Each item gives the post and
its numbered edges.

For each edge, return:
- topic_words: the words of the post that refer to the edge's topic, copied exactly as they appear (slurs, coded
  names, pronouns and hashtags included), the shortest spans that do the referring; [] if no word in the post refers
  to it (the topic is implied).
- relation_words: the words of the post that express the relation, copied exactly; [] if no words express it (the
  relation is implied by the post as a whole).

Then topic_relations: relations the post draws between two of its topics (not the speaker), such as one group blamed
for what happens to another or two groups set against each other, each as {"a": topic, "relation": a short phrase in
the edges' style, "b": topic, "words": [the exact words expressing it] or []}, topics named as in the edges. [] when
the post relates no two topics.

Copy words exactly: do not paraphrase, correct spelling or add words that are not in the post.

Return JSON: {"items": [{"id": "<id>", "edges": [{"k": <edge number>, "topic_words": [...], "relation_words": [...]},
...], "topic_relations": [...]}]}, one entry per edge, in the order given."""
WORDS = {"type": "array", "items": {"type": "string"}}
SCHEMA = {"type": "object", "properties": {"items": {"type": "array", "items": {
    "type": "object", "properties": {
        "id": {"type": "string"},
        "edges": {"type": "array", "items": {"type": "object", "properties": {"k": {"type": "integer"}, "topic_words": WORDS, "relation_words": WORDS},
                                             "required": ["k", "topic_words", "relation_words"], "additionalProperties": False}},
        "topic_relations": {"type": "array", "items": {"type": "object", "properties": {"a": {"type": "string"}, "relation": {"type": "string"},
                                                                                       "b": {"type": "string"}, "words": WORDS},
                                                       "required": ["a", "relation", "b", "words"], "additionalProperties": False}}},
    "required": ["id", "edges", "topic_relations"], "additionalProperties": False}}},
    "required": ["items"], "additionalProperties": False}


def posts() -> list[dict]:
    """The pilot's items: post text and own edges, 500 per corpus, the first 100 of each repeated."""
    import edge_data

    from ihl import latent, mhs
    E = edge_data.edges()
    E = E[E.own & E.domain.isin(["lh", "mhs"])]
    texts = {"lh": dict(zip(latent.load_binary().id.astype(str), latent.load_binary().post)),
             "mhs": {str(k): v for k, v in mhs.comments(mhs.load_ratings()).text.items()}}
    its = []
    for dom in ("lh", "mhs"):
        g = E[E.domain == dom]
        ids = sorted(set(g.id.astype(str)) & set(texts[dom]))
        pick = np.random.default_rng(0).choice(ids, N_PER, replace=False)
        by = {str(k): v.head(E_MAX) for k, v in g.groupby(g.id.astype(str))}
        for j, pid in enumerate(pick):
            edges = [{"k": k + 1, "target": r.target, "target_type": r.target_type, "relation": r.relation, "valence": r.valence,
                      "carriage": "stated" if r.stated else f"implied, deniability {r.deniability}"}
                     for k, r in enumerate(by[pid].itertuples(index=False))]
            it = {"id": f"{dom}_{pid}", "domain": dom, "post": texts[dom][pid], "edges": edges}
            its.append(it)
            if j < N_REPEAT:
                its.append({**it, "id": f"{dom}_{pid}~r2"})
    # repeats away from their first marking: the second copies go last, in their own packs
    return [it for it in its if not it["id"].endswith("~r2")] + [it for it in its if it["id"].endswith("~r2")]


def render(it):
    return f"post: {it['post']}\nedges:\n" + "\n".join(
        f"{e['k']}. topic: {e['target']} ({e['target_type']}); relation: {e['relation']}; {e['valence']}; {e['carriage']}" for e in it["edges"])


def cmd_pilot(args):
    import graph_local
    its = posts()
    print(f"{len(its)} items ({sum(it['id'].endswith('~r2') for it in its)} repeats), {sum(len(it['edges']) for it in its)} edges")
    meta = {"model_id": args.model, "prompt_version": PROMPT_VERSION, "effort": args.effort or "default", "lane": "cli"}
    stats = graph_local.run(its, OUT_DIR, system=SYSTEM, schema=SCHEMA, render=render, keep=("id", "edges", "topic_relations"), meta=meta,
                            pack=10, workers=args.workers, model=args.model, extra_args=("--effort", args.effort) if args.effort else (),
                            limit=args.limit, dry_run=args.dry_run, timeout=1800)
    print(json.dumps({**stats, "usage": graph_local.usage(OUT_DIR)}, indent=1))
    sys.exit(stats["exit"])


def norm_words(ws):
    return {w for s in ws for w in re.findall(r"[a-z0-9']+", s.lower())}


def jaccard(a, b):
    return 1.0 if not a and not b else len(a & b) / len(a | b)


def cmd_check(args):
    items = {it["id"]: it for it in posts()}
    recs = {}
    for p in OUT_DIR.glob("*.json"):
        r = json.loads(p.read_text())
        if r.get("id") in items:
            recs[r["id"]] = r
    rows, pairs = [], []
    for iid, r in recs.items():
        it = items[iid]
        text = it["post"].lower()
        marks = {e["k"]: e for e in r["edges"]}
        for e in it["edges"]:
            m = marks.get(e["k"], {"topic_words": [], "relation_words": []})
            ws = m["topic_words"] + m["relation_words"]
            rows.append({"id": iid, "domain": it["domain"], "repeat": iid.endswith("~r2"), "stated": e["carriage"] == "stated",
                         "topic": bool(m["topic_words"]), "relation": bool(m["relation_words"]), "answered": e["k"] in marks,
                         "verbatim": float(np.mean([w.lower() in text for w in ws])) if ws else np.nan})
        if iid.endswith("~r2") and iid[:-3] in recs:
            a = {e["k"]: e for e in recs[iid[:-3]]["edges"]}
            for k, e in marks.items():
                if k in a:
                    pairs.append({"domain": it["domain"],
                                  "topic_jaccard": jaccard(norm_words(a[k]["topic_words"]), norm_words(e["topic_words"])),
                                  "relation_jaccard": jaccard(norm_words(a[k]["relation_words"]), norm_words(e["relation_words"])),
                                  "topic_implied_agree": bool(a[k]["topic_words"]) == bool(e["topic_words"]),
                                  "relation_implied_agree": bool(a[k]["relation_words"]) == bool(e["relation_words"])})
    R = pd.DataFrame(rows)
    first = R[~R.repeat]
    tr = pd.DataFrame([{"domain": items[i]["domain"], "n": len(r["topic_relations"]), "with_words": sum(bool(t["words"]) for t in r["topic_relations"])}
                       for i, r in recs.items() if not i.endswith("~r2")])
    res = {"prompt_version": PROMPT_VERSION, "posts_marked": int((~pd.Series(list(recs)).str.endswith("~r2")).sum()),
           "repeats_marked": int(pd.Series(list(recs)).str.endswith("~r2").sum()), "edges": int(len(first)),
           "answered": float(first.answered.mean()), "verbatim": float(first.verbatim.mean()), "by": {}}
    for dom, g in first.groupby("domain"):
        res["by"][dom] = {"edges": int(len(g)), "topic_in_words": float(g.topic.mean()), "relation_in_words": float(g.relation.mean()),
                          "both_in_words": float((g.topic & g.relation).mean()),
                          "stated": {"topic": float(g[g.stated].topic.mean()), "relation": float(g[g.stated].relation.mean())},
                          "implied": {"topic": float(g[~g.stated].topic.mean()), "relation": float(g[~g.stated].relation.mean())},
                          "topic_relations_per_post": float(tr[tr.domain == dom].n.mean()),
                          "posts_with_a_topic_relation": float((tr[tr.domain == dom].n > 0).mean()),
                          "topic_relations_in_words": float(tr[tr.domain == dom].with_words.sum() / max(tr[tr.domain == dom].n.sum(), 1))}
    if pairs:
        P = pd.DataFrame(pairs)
        res["self_agreement"] = {"edges": int(len(P)), **{k: float(P[k].mean()) for k in P.columns if k != "domain"}}
    print(json.dumps(res, indent=1))
    RESULT.parent.mkdir(parents=True, exist_ok=True)
    RESULT.write_text(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pilot")
    p.add_argument("--model", default="claude-opus-5-5")
    p.add_argument("--effort", choices=("low", "medium", "high"))
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--dry-run", action="store_true")
    sub.add_parser("check")
    args = ap.parse_args()
    {"pilot": cmd_pilot, "check": cmd_check}[args.cmd](args)


if __name__ == "__main__":
    main()
