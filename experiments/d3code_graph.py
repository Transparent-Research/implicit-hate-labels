"""Graph the D3CODE comments with the v8 prompt (the MHS variant), so the joint rater-edge model can be fitted on a
second corpus with per-rater labels (report/joint-rater-edges.md, report/per-rater-datasets.md).

The prompt is the MHS one word for word except the sentence naming the comments' source. Output goes to
data/d3code/<campaign>/ (git-ignored), one JSON per item, through the subscription lane (graph_local.py).

    uv run python experiments/d3code_graph.py --campaign d3code_v8 [--limit N] [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path

import graph_local
from exp2_graph import KEEP, SCHEMA
from mhs_graph import SPEAKER_MHS, SYSTEM_MHS

from ihl import d3code

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "d3code"
PROMPT_VERSION = "v8-graph-d3code"

SOURCE_MHS = "these comments were collected from YouTube, Reddit and Twitter before 2020,\nsampled so that many mention identity groups."
SOURCE_D3 = "these comments come from public comment collections released by Jigsaw (news-site and\ndiscussion comments) before 2020, sampled so that many mention religious and LGBTQ groups."
assert SOURCE_MHS in SPEAKER_MHS, "MHS speaker paragraph changed; update SOURCE_MHS"
SYSTEM_D3 = SYSTEM_MHS.replace(SOURCE_MHS, SOURCE_D3)


def render(item):
    return f"date: unknown (before 2020)\npost: {item['post']}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign", default="d3code_v8")
    ap.add_argument("--model", default=graph_local.MODEL)
    ap.add_argument("--pack", type=int, default=6)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    I = d3code.items()
    items = [{"id": i, "post": t} for i, t in zip(I.item_id, I.text)]
    out = DATA / args.campaign
    print(f"{len(items)} D3CODE items selected for {out}")
    meta = {"model_id": args.model, "prompt_version": PROMPT_VERSION, "effort": "default", "dataset": "d3code", "lane": "cli"}
    stats = graph_local.run(items, out, system=SYSTEM_D3, schema=SCHEMA, render=render, keep=KEEP, meta=meta, pack=args.pack,
                            workers=args.workers, model=args.model, limit=args.limit, dry_run=args.dry_run)
    print(json.dumps({**stats, "usage": graph_local.usage(out)}, indent=1))
    sys.exit(stats["exit"])


if __name__ == "__main__":
    main()
