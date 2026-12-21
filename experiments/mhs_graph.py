"""Graph Measuring Hate Speech comments with the v8 prompt, so each rater can be fitted as a query over graphs.

The v8 system prompt is reused word for word except its speaker-and-audience paragraph: MHS comments come
from YouTube, Reddit and Twitter with no speaker community and no date. Output goes to data/mhs/<campaign>/
(git-ignored), one JSON per comment, through the subscription lane (cli_lane.py); --dry-run prints the
selection only.

Selections:
  linking  the comments rated by every rater cohort (70, each rated by 243-815 raters)
  raters   a seeded draw of --n-raters raters and every comment they rated, so each drawn rater's ratings
           are all graphed

    uv run python experiments/mhs_graph.py --campaign mhs_v8_linking --select linking
    uv run python experiments/mhs_graph.py --campaign mhs_v8_raters --select raters --n-raters 300
"""

import argparse
import json
from pathlib import Path

import cli_lane
import numpy as np
from exp2_graph import KEEP, SCHEMA, SYSTEM

from ihl import mhs

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "mhs"
PROMPT_VERSION = "v8-graph-mhs"
LINKING_MIN_RATERS = 10

SPEAKER_LH = """Speaker and audience: these posts were collected from Twitter accounts of US extremist groups and from
accounts engaging with them, mostly in 2015-2018 (a few come from other platforms). Treat that as the
speaker's likely community and the likely audience, and use each post's date. Read the post as its
audience would, including coded references, while keeping what is stated apart from what is implied."""

SPEAKER_MHS = """Speaker and audience: these comments were collected from YouTube, Reddit and Twitter before 2020,
sampled so that many mention identity groups. Nothing is known about the speaker beyond the comment. Infer
the likely audience from the comment itself; do not assume an extremist community unless the comment
signals one. Read the comment as its likely audience would, including coded references, while keeping
what is stated apart from what is implied."""

assert SPEAKER_LH in SYSTEM, "v8 speaker paragraph changed; update SPEAKER_LH"
SYSTEM_MHS = SYSTEM.replace(SPEAKER_LH, SPEAKER_MHS)


def render(item):
    return f"date: unknown (before 2020)\npost: {item['post']}"


def select(ratings, how: str, n_raters: int, seed: int):
    """Comment ids to graph, and the draw record."""
    per_comment = ratings.groupby("comment_id").size()
    linking = per_comment[per_comment >= LINKING_MIN_RATERS].index
    if how == "linking":
        return list(linking), {"select": "linking", "min_raters": LINKING_MIN_RATERS}
    raters = np.sort(ratings.annotator_id.unique())
    drawn = np.random.default_rng(seed).choice(raters, size=n_raters, replace=False)
    ids = ratings[ratings.annotator_id.isin(drawn)].comment_id.unique()
    return sorted(ids, key=lambda c: (c not in linking, c)), {
        "select": "raters", "draw_seed": seed, "n_raters": n_raters, "n_raters_total": len(raters),
        "inclusion_p": n_raters / len(raters), "raters": sorted(int(r) for r in drawn)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign", required=True)
    ap.add_argument("--select", choices=("linking", "raters"), required=True)
    ap.add_argument("--n-raters", type=int, default=300)
    ap.add_argument("--draw-seed", type=int, default=0)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    ratings = mhs.load_ratings()
    ids, record = select(ratings, args.select, args.n_raters, args.draw_seed)
    ids = ids[: args.limit] if args.limit else ids
    text = ratings.groupby("comment_id").text.first()
    items = [{"id": str(int(c)), "post": text[c]} for c in ids]
    n_ratings = int(ratings.comment_id.isin(ids).sum())
    print(f"{len(items)} comments, {n_ratings} ratings by {ratings[ratings.comment_id.isin(ids)].annotator_id.nunique()} raters")
    if args.dry_run:
        return
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / f"{args.campaign}_draw.json").write_text(json.dumps(
        {**record, "prompt_version": PROMPT_VERSION, "comments": [it["id"] for it in items]}, indent=1))
    meta = {"model_id": cli_lane.MODEL, "prompt_version": PROMPT_VERSION, "effort": "default",
            "dataset": "measuring-hate-speech", "lane": "cli"}
    stats = cli_lane.run(items, DATA / args.campaign, system=SYSTEM_MHS, schema=SCHEMA, render=render, keep=KEEP,
                         meta=meta, workers=args.workers)
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
