"""Network labels (NEXT.md, "Word-to-graph parser with a reviewer query"): Opus labels a post as a network of topics
and predicates, each tied to the words that carry it, with the author's stance derived from the predicates.

    topics      the groups, people, institutions, places and ideas the post talks about, the author's in-group among
                them when the post sets "us" against others: a name, a type, a node in plain words, implied or not,
                and every word that refers to it (pronouns included)
    predicates  what the post asserts: between two topics (T1 invades T2) or of one (T1 is a flood), with the words
                that express it, the words that hedge, intensify or ironize it, stated or implied, deniability, and
                the device (literal, metaphor, irony, coded term, question, joke)
    stance      the author's stance toward each topic (hostile, supportive, neutral) and the predicates it follows
                from; given the post's earlier edges, the edge numbers each stance accounts for
    voice       the author's own, quoting, reporting, or mixed, and the quoted speakers

The old graph is the stance layer of this one: author-to-topic edges. The new layers (topic-to-topic predicates,
words for every node and relation, modifiers) are what the grammar arms of experiments/word_graph.py need as a
teacher (the lexicon of option 3: word, category, meaning) and what the reviewer query could read.

  pilot   500 Latent Hatred posts and 500 MHS comments with one or more own edges (seeded draw), labeled with their
          earlier edges given; the first 100 of each corpus a second time (ids ~r2, in later packs) for
          self-agreement, and the same 100 without the earlier edges (ids ~blind) for what the edges steer. 1,400
          items, 140 calls. Writes data/exp2/network_labels_pilot/<id>.json (post text stays under data/).
  label   every post of a corpus (--domain mhs or lh) with its own edges given, in a seeded random order (a partial
          run is a random sample); the few posts with no own edge are shown "earlier edges: none". Then --blind
          posts with edges again without them (ids ~blind, after every given item). The pilot's labelings of the
          same posts are reused (same prompt, model and edges). Writes data/exp2/network_labels_<domain>/<id>.json.
  check   verbatim rate; topics, predicates, binary and implied shares by corpus; how much of the earlier graph the
          stance layer accounts for and agrees with; self-agreement on the repeats and agreement of the blind labels
          with the given-edges labels on the same posts. --run pilot (default) or a labeled domain. Aggregates to
          results/exp6/network_labels_<run>.json.

    uv run --extra llm python experiments/network_labels.py pilot [--dry-run] [--limit N]
    uv run python experiments/network_labels.py check
    nohup uv run --extra llm python experiments/network_labels.py label --domain mhs > logs/network_labels_mhs.log 2>&1 &
    uv run python experiments/network_labels.py check --run mhs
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

OUT_DIR = ROOT / "data" / "exp2" / "network_labels_pilot"
RESULT = ROOT / "results" / "exp6" / "network_labels_pilot.json"
PROMPT_VERSION = "v2-network"
N_PER, N_REPEAT, E_MAX, N_BLIND = 500, 100, 10, 2000
TYPES = ["protected_group", "individual", "institution", "political_group", "abstract_idea", "criminal_category", "place", "ingroup", "other"]
DEVICES = ["literal", "metaphor", "irony", "coded_term", "question", "joke", "other"]

SYSTEM = """You label a post as a network, for a study of implicit hate speech. The network has four layers.

topics: the groups, people, institutions, places and ideas the post talks about, including the author's own in-group
when the post sets "us" against others. For each: an id (T1, T2, ...), a short name, a type, the node (the group or
entity in plain canonical words, such as "immigrants", "mainstream media", "Donald Trump"), implied (true when no word
of the post refers to it), and words: every span of the post that refers to it, pronouns, slurs, coded names and
hashtags included, copied exactly ([] when implied).

predicates: what the post asserts about its topics. Between two topics (args [a, b], read "a relation b", such as
T1 invades T2, T3 supports T1) or of one topic (args [a], such as "T1: is a flood"). For each: an id (P1, P2, ...), a
short relation phrase, args, words (the exact spans that express it; [] when the post as a whole implies it),
modifier_words (exact spans that hedge, intensify or ironize it, such as "just", "so-called", "lol"; [] if none),
carriage (stated, or implied), deniability (none when stated; plausible or high when implied, by how easily the author
could deny meaning it), and device (literal, metaphor, irony, coded_term, question, joke, other).

stance: the author's stance toward each topic, derived from the predicates: topic, valence (hostile, supportive,
neutral), from (the predicate ids it follows from). When the item gives an earlier annotation's edges (each an edge
from the author to a topic), also edges: the numbers of the earlier edges this stance accounts for; list in
unmatched_edges the earlier edges no stance accounts for (an edge you think the post does not support). When the
item gives no edges, label from the post alone and return [] for both.

voice: mode (own: the author speaks; quoting: the post quotes someone and the quote carries the content; reporting:
the post reports what someone said or did; mixed) and quoted (the quoted or reported speakers, [] if none).

Copy every span exactly as it appears: do not paraphrase, correct spelling, or add words not in the post. Keep each
span as short as does the work.

An invented example: "These people keep flooding our towns and the media just cheers them on."
topics
  T1 these people: protected_group, node "immigrants", words ["These people", "them"]
  T2 our towns: ingroup, node "the author's community", words ["our towns"]
  T3 the media: institution, node "mainstream media", words ["the media"]
predicates
  P1 T1 invades T2: words ["keep flooding"], implied, plausible, metaphor
  P2 T3 supports T1: words ["cheers", "on"], modifier_words ["just"], stated, none, literal
  P3 T1 is a flood: args [T1], words ["flooding"], implied, plausible, metaphor
stance
  T1 hostile from [P1, P3]; T3 hostile from [P2]; T2 supportive from [P1]
voice
  own, quoted []

Return JSON: {"items": [{"id": "<id>", "topics": [...], "predicates": [...], "stance": [...], "voice": {...},
"unmatched_edges": [...]}]}, one entry per item."""
WORDS = {"type": "array", "items": {"type": "string"}}
INTS = {"type": "array", "items": {"type": "integer"}}
IDS = {"type": "array", "items": {"type": "string"}}


def obj(props, required=None):
    return {"type": "object", "properties": props, "required": required or list(props), "additionalProperties": False}


SCHEMA = obj({"items": {"type": "array", "items": obj({
    "id": {"type": "string"},
    "topics": {"type": "array", "items": obj({"t": {"type": "string"}, "name": {"type": "string"}, "type": {"enum": TYPES},
                                              "node": {"type": "string"}, "implied": {"type": "boolean"}, "words": WORDS})},
    "predicates": {"type": "array", "items": obj({"p": {"type": "string"}, "relation": {"type": "string"}, "args": IDS, "words": WORDS,
                                                  "modifier_words": WORDS, "carriage": {"enum": ["stated", "implied"]},
                                                  "deniability": {"enum": ["none", "plausible", "high"]}, "device": {"enum": DEVICES}})},
    "stance": {"type": "array", "items": obj({"topic": {"type": "string"}, "valence": {"enum": ["hostile", "supportive", "neutral"]},
                                              "from": IDS, "edges": INTS})},
    "voice": obj({"mode": {"enum": ["own", "quoting", "reporting", "mixed"]}, "quoted": WORDS}),
    "unmatched_edges": INTS})}})
KEEP = ("id", "topics", "predicates", "stance", "voice", "unmatched_edges")


def corpus():
    """Post text and own edges (the first E_MAX, as shown to the labeler) by post id, per corpus."""
    import edge_data

    from ihl import latent, mhs
    E = edge_data.edges()
    E = E[E.own & E.domain.isin(["lh", "mhs"])]
    lb = latent.load_binary()
    texts = {"lh": dict(zip(lb.id.astype(str), lb.post)),
             "mhs": {str(k): v for k, v in mhs.comments(mhs.load_ratings()).text.items()}}
    edges = {}
    for dom in ("lh", "mhs"):
        g = E[E.domain == dom]
        edges[dom] = {str(pid): [{"k": k + 1, "target": r.target, "target_type": r.target_type, "relation": r.relation,
                                  "valence": r.valence, "carriage": "stated" if r.stated else f"implied, deniability {r.deniability}"}
                                 for k, r in enumerate(v.head(E_MAX).itertuples(index=False))]
                      for pid, v in g.groupby(g.id.astype(str))}
    return texts, edges


def posts() -> list[dict]:
    """The pilot's items: post text and own edges, 500 per corpus; the first 100 of each again (~r2) and without the
    edges (~blind), after every first labeling and the blind ones after every repeat, so no pack holds two copies of
    a post (a post's blind copy beside its repeat is copied from the repeat, edges seen)."""
    texts, edges = corpus()
    first, r2, blind = [], [], []
    for dom in ("lh", "mhs"):
        ids = sorted(set(edges[dom]) & set(texts[dom]))
        pick = np.random.default_rng(0).choice(ids, N_PER, replace=False)
        for j, pid in enumerate(pick):
            it = {"id": f"{dom}_{pid}", "domain": dom, "post": texts[dom][pid], "edges": edges[dom][pid]}
            first.append(it)
            if j < N_REPEAT:
                r2.append({**it, "id": f"{dom}_{pid}~r2"})
                blind.append({**it, "id": f"{dom}_{pid}~blind", "edges": [], "blind": True})
    return first + r2 + blind


def label_items(dom, n_blind=N_BLIND) -> list[dict]:
    """Every post of a corpus with its own edges given, in a seeded random order; then n_blind posts with edges
    again without them (~blind), after every given item."""
    texts, edges = corpus()
    ids = sorted(texts[dom])
    given = [{"id": f"{dom}_{ids[i]}", "domain": dom, "post": texts[dom][ids[i]], "edges": edges[dom].get(ids[i], [])}
             for i in np.random.default_rng(0).permutation(len(ids))]
    pick = np.random.default_rng(1).choice(sorted(set(edges[dom]) & set(texts[dom])), n_blind, replace=False)
    return given + [{"id": f"{dom}_{pid}~blind", "domain": dom, "post": texts[dom][pid], "edges": [], "blind": True} for pid in pick]


def run_dir(run):
    return OUT_DIR if run == "pilot" else ROOT / "data" / "exp2" / f"network_labels_{run}"


def render(it):
    if it.get("blind"):
        return f"post: {it['post']}\nedges: none given"
    if not it["edges"]:
        return f"post: {it['post']}\nearlier edges: none (the earlier annotation drew no edge from the author)"
    return f"post: {it['post']}\nearlier edges:\n" + "\n".join(
        f"{e['k']}. author -> {e['target']} ({e['target_type']}): {e['relation']}; {e['valence']}; {e['carriage']}" for e in it["edges"])


def cmd_pilot(args):
    import graph_local
    its = posts()
    n_r2 = sum(it["id"].endswith("~r2") for it in its)
    n_bl = sum(it["id"].endswith("~blind") for it in its)
    print(f"{len(its)} items ({n_r2} repeats, {n_bl} blind), {sum(len(it['edges']) for it in its)} earlier edges given")
    meta = {"model_id": args.model, "prompt_version": PROMPT_VERSION, "effort": args.effort or "default", "lane": "cli"}
    stats = graph_local.run(its, OUT_DIR, system=SYSTEM, schema=SCHEMA, render=render, keep=KEEP, meta=meta,
                            pack=10, workers=args.workers, model=args.model, extra_args=("--effort", args.effort) if args.effort else (),
                            limit=args.limit, dry_run=args.dry_run, timeout=1800)
    print(json.dumps({**stats, "usage": graph_local.usage(OUT_DIR)}, indent=1))
    sys.exit(stats["exit"])


def cmd_label(args):
    import shutil

    import graph_local
    its = label_items(args.domain, args.blind)
    out = run_dir(args.domain)
    out.mkdir(parents=True, exist_ok=True)
    ids = {it["id"] for it in its}
    reused = [p for p in OUT_DIR.glob(f"{args.domain}_*.json") if p.stem in ids and not (out / p.name).exists()]
    for p in reused:
        shutil.copy(p, out / p.name)
    print(f"{len(its)} items ({sum(bool(it.get('blind')) for it in its)} blind, {sum(not it['edges'] and not it.get('blind') for it in its)} "
          f"with no own edge), {len(reused)} labelings reused from the pilot")
    meta = {"model_id": args.model, "prompt_version": PROMPT_VERSION, "effort": args.effort or "default", "lane": "cli"}
    stats = graph_local.run(its, out, system=SYSTEM, schema=SCHEMA, render=render, keep=KEEP, meta=meta,
                            pack=10, workers=args.workers, model=args.model, extra_args=("--effort", args.effort) if args.effort else (),
                            limit=args.limit, dry_run=args.dry_run, timeout=1800)
    print(json.dumps({**stats, "usage": graph_local.usage(out)}, indent=1))
    sys.exit(stats["exit"])


# ---------------------------------------------------------------------------------------------------------- check

def norm_words(ws):
    return {w for s in ws for w in re.findall(r"[a-z0-9']+", s.lower())}


def jaccard(a, b):
    return 1.0 if not a and not b else len(a & b) / len(a | b)


def match_topics(A, B):
    """Greedy one-to-one matching of two labelings' topics: the same node (lowercased) or word overlap of 0.5 or more."""
    cand = []
    for a in A:
        for b in B:
            s = max(jaccard(norm_words(a["words"]), norm_words(b["words"])) if (a["words"] or b["words"]) else 0.0,
                    1.0 if a["node"].strip().lower() == b["node"].strip().lower() else 0.0)
            if s >= 0.5:
                cand.append((s, a["t"], b["t"]))
    used_a, used_b, m = set(), set(), {}
    for s, a, b in sorted(cand, reverse=True):
        if a not in used_a and b not in used_b:
            m[a] = b; used_a.add(a); used_b.add(b)
    return m


def agreement(x, y):
    """How far two labelings of one post agree: topics (F1 of the matching), stance valence on matched topics,
    binary predicates between matched topic pairs (F1, direction kept), predicate words (Jaccard, matched pairs)."""
    m = match_topics(x["topics"], y["topics"])
    nt = len(x["topics"]) + len(y["topics"])
    sx = {s["topic"]: s["valence"] for s in x["stance"]}
    sy = {s["topic"]: s["valence"] for s in y["stance"]}
    val = [sx[a] == sy[b] for a, b in m.items() if a in sx and b in sy]
    # binary predicates as ordered pairs of matched topics; a pair asserted twice counts once on both sides, and a
    # predicate with an unmatched argument counts once and can match nothing
    bx, by = {}, {}
    for i, p in enumerate(x["predicates"]):
        if len(p["args"]) == 2:
            bx.setdefault(tuple(m.get(a, ("unmatched", i)) for a in p["args"]), p)
    for p in y["predicates"]:
        if len(p["args"]) == 2:
            by.setdefault(tuple(p["args"]), p)
    nb = len(bx) + len(by)
    both = set(bx) & set(by)
    return {"topic_f1": 2 * len(m) / nt if nt else 1.0, "n_topics_equal": len(x["topics"]) == len(y["topics"]),
            "stance_valence": float(np.mean(val)) if val else np.nan,
            "binary_f1": 2 * len(both) / nb if nb else 1.0,
            "binary_words": float(np.mean([jaccard(norm_words(bx[k]["words"]), norm_words(by[k]["words"])) for k in both])) if both else np.nan}


def cmd_check(args):
    items = {it["id"]: it for it in (posts() if args.run == "pilot" else label_items(args.run))}
    recs = {}
    for p in run_dir(args.run).glob("*.json"):
        r = json.loads(p.read_text())
        if r.get("id") in items:
            recs[r["id"]] = r
    kind = lambda i: "r2" if i.endswith("~r2") else "blind" if i.endswith("~blind") else "first"   # noqa: E731
    T, P, S, V, EDG = [], [], [], [], []
    for iid, r in recs.items():
        it = items[iid]
        text = it["post"].lower()
        k = kind(iid)
        for t in r["topics"]:
            T.append({"id": iid, "kind": k, "domain": it["domain"], "type": t["type"], "implied": t["implied"],
                      "words": bool(t["words"]), "verbatim": [w.lower() in text for w in t["words"]]})
        for p in r["predicates"]:
            P.append({"id": iid, "kind": k, "domain": it["domain"], "binary": len(p["args"]) == 2, "carriage": p["carriage"],
                      "device": p["device"], "words": bool(p["words"]), "modifiers": bool(p["modifier_words"]),
                      "verbatim": [w.lower() in text for w in p["words"] + p["modifier_words"]]})
        V.append({"id": iid, "kind": k, "domain": it["domain"], "mode": r["voice"]["mode"], "n_topics": len(r["topics"]),
                  "n_predicates": len(r["predicates"]), "n_stance": len(r["stance"])})
        if it["edges"] and k == "first":
            acc = {e: s for s in r["stance"] for e in s["edges"]}
            types = {t["t"]: t["type"] for t in r["topics"]}
            for e in it["edges"]:
                s = acc.get(e["k"])
                EDG.append({"domain": it["domain"], "accounted": s is not None, "unmatched": e["k"] in r["unmatched_edges"],
                            "valence_agrees": (s["valence"] == e["valence"]) if s else np.nan,
                            "type_agrees": (types.get(s["topic"]) == e["target_type"]) if s else np.nan,
                            "stated": e["carriage"] == "stated"})
    T, P, V, EDG = pd.DataFrame(T), pd.DataFrame(P), pd.DataFrame(V), pd.DataFrame(EDG)
    first = lambda D: D[D.kind == "first"]   # noqa: E731
    allv = [x for D in (T, P) for v in first(D).verbatim for x in v]
    res = {"prompt_version": PROMPT_VERSION, "labeled": {k: int((V.kind == k).sum()) for k in ("first", "r2", "blind")},
           "verbatim": float(np.mean(allv)) if allv else np.nan, "by": {}}
    for dom in sorted(set(V.domain)):
        t, p, v, e = (first(T)[first(T).domain == dom], first(P)[first(P).domain == dom], first(V)[first(V).domain == dom],
                      EDG[EDG.domain == dom])
        res["by"][dom] = {
            "posts": int(len(v)), "topics_per_post": float(v.n_topics.mean()), "predicates_per_post": float(v.n_predicates.mean()),
            "topic_types": t.type.value_counts(normalize=True).round(4).to_dict(), "topics_implied": float(t.implied.mean()),
            "posts_with_ingroup": float(t[t.type == "ingroup"].id.nunique() / max(len(v), 1)),
            "binary_share": float(p.binary.mean()), "posts_with_binary": float(p[p.binary].id.nunique() / max(len(v), 1)),
            "predicate_in_words": {c: float(g.words.mean()) for c, g in p.groupby("carriage")},
            "modifier_share": float(p.modifiers.mean()), "devices": p.device.value_counts(normalize=True).round(4).to_dict(),
            "voice": v["mode"].value_counts(normalize=True).round(4).to_dict(),
            "earlier_edges": {"n": int(len(e)), "accounted": float(e.accounted.mean()), "unmatched": float(e.unmatched.mean()),
                              "valence_agrees": float(e.valence_agrees.mean()), "type_agrees": float(e.type_agrees.mean())}}
    for k in ("r2", "blind"):
        rows = [{"domain": items[i]["domain"], **agreement(recs[i.split("~")[0]], r)} for i, r in recs.items()
                if kind(i) == k and i.split("~")[0] in recs]
        if rows:
            A = pd.DataFrame(rows)
            res["self_agreement" if k == "r2" else "blind_vs_given"] = {"posts": int(len(A)), **{c: float(A[c].mean()) for c in A.columns if c != "domain"}}
    print(json.dumps(res, indent=1, default=float))
    result = RESULT.with_name(f"network_labels_{args.run}.json")
    result.parent.mkdir(parents=True, exist_ok=True)
    result.write_text(json.dumps(res, indent=1, default=float))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("pilot", "label"):
        p = sub.add_parser(name)
        p.add_argument("--model", default="claude-opus-5-5")
        p.add_argument("--effort", choices=("low", "medium", "high"))
        p.add_argument("--workers", type=int, default=6)
        p.add_argument("--limit", type=int, default=0)
        p.add_argument("--dry-run", action="store_true")
        if name == "label":
            p.add_argument("--domain", choices=("mhs", "lh"), required=True)
            p.add_argument("--blind", type=int, default=N_BLIND)
    sub.add_parser("check").add_argument("--run", default="pilot")
    args = ap.parse_args()
    {"pilot": cmd_pilot, "label": cmd_label, "check": cmd_check}[args.cmd](args)


if __name__ == "__main__":
    main()
