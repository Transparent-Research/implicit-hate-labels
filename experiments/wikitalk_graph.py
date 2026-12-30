"""Graph a sample of Wikipedia Talk comments with the v8 prompt (the MHS variant with the source named), so the joint
rater-edge model can be fitted on a corpus with hundreds of ratings per rater (NEXT.md "One graph, many readers",
item 2; ihl.wikitalk).

The sample concentrates ratings on a core of workers: the 500 worker ids with the most ratings over toxicity and
attack together, then the 14,000 toxicity comments and the 6,000 attack/aggression comments (at most 1,500
characters) with the most ratings by those workers. The draw is recorded in data/wikitalk/sample.json (ids, no
text). It was made before the two corpora's worker numberings were found to be different people (ihl.wikitalk);
within each corpus the chosen comments are still those most rated by that corpus's heavy workers, which is what the
depth analysis needs. Output goes to data/wikitalk/<campaign>/ (git-ignored), one JSON per comment, through the
subscription lane (graph_local.py).

    uv run python experiments/wikitalk_graph.py select                                   # writes the sample record
    uv run python experiments/wikitalk_graph.py run --campaign wikitalk_v8 [--limit N] [--dry-run] [--workers 6]
"""

import argparse
import json
import sys
from pathlib import Path

import graph_local
from exp2_graph import KEEP, SCHEMA
from mhs_graph import SPEAKER_MHS, SYSTEM_MHS

from ihl import wikitalk

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "wikitalk"
SAMPLE = DATA / "sample.json"
PROMPT_VERSION = "v8-graph-wikitalk"
N_CORE, N_TOX, N_ATT = 500, 14000, 6000

SOURCE_MHS = "these comments were collected from YouTube, Reddit and Twitter before 2020,\nsampled so that many mention identity groups."
SOURCE_WT = ("these comments were posted on Wikipedia talk pages (editors discussing articles and each other)\n"
             "between 2001 and 2015, sampled so that about half come from editors who were then blocked for personal attacks.")
assert SOURCE_MHS in SPEAKER_MHS, "MHS speaker paragraph changed; update SOURCE_MHS"
SYSTEM_WT = SYSTEM_MHS.replace(SOURCE_MHS, SOURCE_WT)


def render(item):
    return f"date: {item['year']}\npost: {item['post']}"


def cmd_select(args):
    core = wikitalk.core_workers(N_CORE)
    rec = {"n_core": N_CORE, "core_workers": [int(w) for w in core], "max_chars": wikitalk.MAX_CHARS, "corpora": {}}
    for corpus, n in (("toxicity", N_TOX), ("attack", N_ATT)):
        S = wikitalk.select(corpus, n, core)
        rec["corpora"][corpus] = {"n_comments": int(len(S)), "ids": S.index.tolist(), "n_ratings": int(S.n_ratings.sum()),
                                  "core_ratings": int(S.core_ratings.sum()), "min_core_ratings_per_comment": int(S.core_ratings.min()),
                                  "sample_mix": S["sample"].value_counts().to_dict()}
        print(f"{corpus}: {len(S)} comments, {S.n_ratings.sum()} ratings, {S.core_ratings.sum()} by core workers "
              f"(min {S.core_ratings.min()} per comment); {S['sample'].value_counts().to_dict()}")
    DATA.mkdir(parents=True, exist_ok=True)
    SAMPLE.write_text(json.dumps(rec))
    print(f"wrote {SAMPLE}")


def items():
    rec = json.loads(SAMPLE.read_text())
    out = []
    for corpus in ("toxicity", "attack"):
        C = wikitalk.comments(corpus)
        ids = rec["corpora"][corpus]["ids"]
        sub = C.loc[ids]
        out += [{"id": f"{corpus[:3]}_{i}", "post": t, "year": str(y), "corpus": corpus} for i, t, y in zip(sub.index, sub.text, sub.year)]
    return out


def cmd_run(args):
    I = items()
    out = DATA / args.campaign
    print(f"{len(I)} Wikipedia Talk comments selected for {out}")
    meta = lambda it: {"model_id": args.model, "prompt_version": PROMPT_VERSION, "effort": "default", "dataset": "wikitalk",  # noqa: E731
                       "corpus": it["corpus"], "lane": "cli"}
    stats = graph_local.run(I, out, system=SYSTEM_WT, schema=SCHEMA, render=render, keep=KEEP, meta=meta, pack=args.pack,
                            workers=args.workers, model=args.model, limit=args.limit, dry_run=args.dry_run)
    print(json.dumps({**stats, "usage": graph_local.usage(out)}, indent=1))
    sys.exit(stats["exit"])


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("select").set_defaults(fn=cmd_select)
    p = sub.add_parser("run")
    p.add_argument("--campaign", default="wikitalk_v8")
    p.add_argument("--model", default=graph_local.MODEL)
    p.add_argument("--pack", type=int, default=6)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(fn=cmd_run)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
