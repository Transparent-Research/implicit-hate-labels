"""The context-note lexicon, canonized by the LLM (step 2 of the small-model plan, report/small-graph-model.md).

ihl.notes.build_lexicon gives every recurring term its modal note. Here Opus reads all the notes written for a term
(up to eight, distinct) and returns one plain meaning, the group the term stands in for (or none) and its kind, so
the lexicon a small model is handed is one sentence per term rather than whichever note was most common.

Terms: noted in at least --min-posts graphs of the pool, which leaves out the seed-0 Latent Hatred test split (the
red team's population and the evaluation split of the small-model experiments), so no test post's note is read.

    uv run python experiments/notes_lexicon.py run [--dry-run] [--limit N]    # data/exp2/notes_lexicon/<term-key>.json
    uv run python experiments/notes_lexicon.py export                           # outputs/lexicon/notes_canonical.json
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

from ihl import latent
from ihl.notes import build_lexicon, normalize_term

ROOT = Path(__file__).resolve().parents[1]
NOTES = ROOT / "outputs" / "graphs" / "context_notes.parquet"
CAMPAIGN = "notes_lexicon"
OUT_DIR = ROOT / "data" / "exp2" / CAMPAIGN
EXPORT = ROOT / "outputs" / "lexicon" / "notes_canonical.json"
PROMPT_VERSION = "v1-notes-lexicon"

SYSTEM = """You compile a glossary for a study of implicit hate speech. Each item is a term that appeared in social
media posts, mostly from US extremist communities and accounts engaging with them (2015-2018) and from a general
corpus of online comments, with the notes that annotators wrote to explain it to a reader outside those communities.
The notes may disagree or repeat; write one entry per term.

For each item return:
- term: as given.
- meaning: one plain sentence, at most 25 words, what the term refers to or means in these posts. Do not repeat
  slurs; name the group they target.
- stands_in_for: when the term works as a stand-in, code or slur for a group of people (a protected group, a
  political group, a nationality, a profession), that group in plain words (for example "Hispanic people",
  "Jewish people", "gay men", "liberals"); otherwise "none". A person's name stands in for no group.
- kind: slur, coded_term, group_name, person, organization, event, slang, hashtag, or other.
If the notes are too thin to say, give your best plain reading and set kind to other.

Return JSON: {"items": [{"id": "<id>", "term": "...", "meaning": "...", "stands_in_for": "...", "kind": "..."}, ...]},
one entry per item, in the order given, each with the item's id."""
SCHEMA = {"type": "object", "properties": {"items": {"type": "array", "items": {
    "type": "object", "properties": {"id": {"type": "string"}, "term": {"type": "string"}, "meaning": {"type": "string"},
                                     "stands_in_for": {"type": "string"},
                                     "kind": {"type": "string", "enum": ["slur", "coded_term", "group_name", "person", "organization",
                                                                         "event", "slang", "hashtag", "other"]}},
    "required": ["id", "term", "meaning", "stands_in_for", "kind"], "additionalProperties": False}}},
    "required": ["items"], "additionalProperties": False}
KEEP = ("id", "term", "meaning", "stands_in_for", "kind")


def term_key(term: str) -> str:
    return hashlib.sha1(term.encode()).hexdigest()[:16]


def pool_ids():
    """Every graphed post except the seed-0 Latent Hatred test split."""
    N = pd.read_parquet(NOTES)
    df = latent.load_binary()
    _, _, te = latent.split(df.y.to_numpy(), 0)
    held = set(df.id.iloc[te])
    return N, set(N.id) - held


def items(min_posts, per_term=8):
    N, allowed = pool_ids()
    lex = build_lexicon(N, allowed, min_posts=min_posts)
    N = N[N.id.isin(allowed)].copy()
    N["t"] = N.term.map(normalize_term)
    out = []
    for t in lex.term:
        notes = N[N.t == t].means.str.strip()
        distinct = list(dict.fromkeys(notes))
        counts = notes.value_counts()
        sample = sorted(distinct, key=lambda m: -counts[m])[:per_term]
        out.append({"id": term_key(t), "term": t, "posts": int(lex.set_index("term").posts[t]), "notes": sample})
    return out


def render(it):
    return f"term: {it['term']}\nnoted in {it['posts']} posts\nnotes:\n" + "\n".join(f"- {n}" for n in it["notes"])


def cmd_run(args):
    import graph_local
    its = items(args.min_posts)
    print(f"{len(its)} terms noted in >= {args.min_posts} pool posts")
    meta = {"model_id": args.model, "prompt_version": PROMPT_VERSION, "effort": args.effort or "default", "lane": "cli"}
    stats = graph_local.run(its, OUT_DIR, system=SYSTEM, schema=SCHEMA, render=render, keep=KEEP, meta=meta, pack=args.pack,
                            workers=args.workers, model=args.model, extra_args=("--effort", args.effort) if args.effort else (),
                            limit=args.limit, dry_run=args.dry_run)
    print(json.dumps({**stats, "usage": graph_local.usage(OUT_DIR)}, indent=1))
    sys.exit(stats["exit"])


def cmd_export(args):
    its = {it["id"]: it for it in items(args.min_posts)}
    rows = []
    for p in sorted(OUT_DIR.glob("*.json")):
        d = json.loads(p.read_text())
        src = its.get(p.stem)
        if src is None:
            continue
        rows.append({"term": src["term"], "posts": src["posts"], "meaning": d["meaning"], "stands_in_for": d["stands_in_for"], "kind": d["kind"]})
    EXPORT.parent.mkdir(parents=True, exist_ok=True)
    EXPORT.write_text(json.dumps({"prompt_version": PROMPT_VERSION, "min_posts": args.min_posts, "pool": "all graphs except the seed-0 LH test split",
                                  "terms": rows}, indent=1))
    df = pd.DataFrame(rows)
    print(f"{len(df)} canonical terms -> {EXPORT}")
    print(df.kind.value_counts().to_string())
    print(f"stand-ins: {(df.stands_in_for.str.lower() != 'none').sum()}; top groups: "
          + ", ".join(f"{g} ({k})" for g, k in df[df.stands_in_for.str.lower() != 'none'].stands_in_for.str.lower().value_counts().head(12).items()))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in (("run", cmd_run), ("export", cmd_export)):
        p = sub.add_parser(name)
        p.add_argument("--min-posts", type=int, default=3)
        if name == "run":
            p.add_argument("--model", default="claude-opus-5-5")
            p.add_argument("--effort", choices=("low", "medium", "high"))
            p.add_argument("--pack", type=int, default=25)
            p.add_argument("--workers", type=int, default=4)
            p.add_argument("--limit", type=int, default=0)
            p.add_argument("--dry-run", action="store_true")
        p.set_defaults(fn=fn)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
