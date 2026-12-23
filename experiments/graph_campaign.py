"""Graph a set of posts with the v8 prompt on the subscription lane (graph_local.py / LocalCampaign).

Selections (one of):
  --from-campaign C     the posts of an existing campaign (re-graphs: the noise floor, a cheaper model or effort)
  --ids FILE            a JSON list of ids, a dqp draw (rows with "key"), or an exp2 draw record ("posts")
  --split S             every ungraphed post of a Latent Hatred split (seed 0), in order; 'explicit' is the
                        explicit_hate class the binary task leaves out
Source: --source lh (data/exp2/<campaign>/, Latent Hatred binary posts) or mhs (data/mhs/<campaign>/).
Arms differ by --model and --effort; each arm is its own campaign.

    uv run python experiments/graph_campaign.py --campaign pilot_floor_opus --from-campaign graph_v8_train_r1
    uv run python experiments/graph_campaign.py --campaign pilot_floor_sonnet --from-campaign graph_v8_train_r1 --model claude-sonnet-5-5
    uv run python experiments/graph_campaign.py --campaign pilot_floor_opus_low --from-campaign graph_v8_train_r1 --effort low
    uv run python experiments/graph_campaign.py --campaign graph_v8_round1 --ids data/exp2/round1_draw.jsonl
"""

import argparse
import json
import sys
from pathlib import Path

import graph_local
import pandas as pd
from exp2_graph import KEEP, PROMPT_VERSION, SCHEMA, SYSTEM, render
from mhs_graph import PROMPT_VERSION as PROMPT_VERSION_MHS
from mhs_graph import SYSTEM_MHS
from mhs_graph import render as render_mhs

from ihl import latent, mhs

ROOT = Path(__file__).resolve().parents[1]


def read_ids(path: Path) -> list[str]:
    text = path.read_text()
    if path.suffix == ".jsonl":
        rows = [json.loads(l) for l in text.splitlines() if l.strip()]
        return [str(r.get("key") or r.get("id")) for r in rows]
    d = json.loads(text)
    if isinstance(d, dict):
        d = d.get("rows") or d.get("posts") or d.get("comments") or d["ids"]  # rows: a dqp-draw/1 record
    return [str(x.get("id") or x["key"]) if isinstance(x, dict) else str(x) for x in d]


def lh_pool(ids=None, split=None):
    if split == "explicit":   # the explicit_hate posts, outside the binary task
        df = latent.load_explicit()
        df["split"] = "explicit"
        return df[["id", "post", "split"]].to_dict("records")
    df = latent.load_binary()
    tr, va, te = latent.split(df.y.to_numpy(), 0)
    split_of = pd.Series("train", index=df.index)
    split_of.iloc[va], split_of.iloc[te] = "val", "test"
    df["split"] = split_of
    if split:
        idx = {"train": tr, "val": va, "test": te}[split]
        df = df.iloc[idx]
    if ids is not None:
        have = set(df.id)
        df = df.set_index("id").loc[[i for i in ids if i in have]].reset_index()
    return df[["id", "post", "split"]].to_dict("records")


def mhs_pool(ids):
    r = mhs.load_ratings()
    text = r.groupby("comment_id").text.first()
    text.index = text.index.astype(str)
    return [{"id": i, "post": text[i]} for i in ids if i in text.index]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign", required=True)
    ap.add_argument("--source", choices=("lh", "mhs"), default="lh")
    ap.add_argument("--from-campaign")
    ap.add_argument("--ids", type=Path)
    ap.add_argument("--split", choices=("train", "val", "test", "explicit"))
    ap.add_argument("--model", default=graph_local.MODEL)
    ap.add_argument("--effort", choices=("low", "medium", "high"))
    ap.add_argument("--pack", type=int, default=6)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--usage", action="store_true", help="print the campaign's token and cost totals and exit")
    args = ap.parse_args()

    data = ROOT / "data" / ("exp2" if args.source == "lh" else "mhs")
    out = data / args.campaign
    if args.usage:
        print(json.dumps(graph_local.usage(out), indent=1))
        return
    ids = None
    if args.from_campaign:
        ids = sorted(p.stem for p in (data / args.from_campaign).glob("*.json"))
    elif args.ids:
        ids = read_ids(args.ids)
    elif not args.split:
        raise SystemExit("one of --from-campaign, --ids, --split")
    elif args.source == "mhs":
        raise SystemExit("--split selects Latent Hatred posts; MHS takes --from-campaign or --ids")
    if args.source == "lh":
        items = lh_pool(ids, args.split)
        base = {"model_id": args.model, "prompt_version": PROMPT_VERSION, "effort": args.effort or "default",
                "seed": 0, "lane": "cli"}
        meta = lambda it: {**base, "split": it["split"]}  # noqa: E731
        system, rend = SYSTEM, render
    else:
        items = mhs_pool(ids)
        meta = {"model_id": args.model, "prompt_version": PROMPT_VERSION_MHS, "effort": args.effort or "default",
                "dataset": "measuring-hate-speech", "lane": "cli"}
        system, rend = SYSTEM_MHS, render_mhs
    print(f"{len(items)} posts selected for {out}")
    stats = graph_local.run(items, out, system=system, schema=SCHEMA, render=rend, keep=KEEP, meta=meta,
                            pack=args.pack, workers=args.workers, model=args.model,
                            extra_args=("--effort", args.effort) if args.effort else (), limit=args.limit,
                            dry_run=args.dry_run)
    print(json.dumps({**stats, "usage": graph_local.usage(out)}, indent=1))
    sys.exit(stats["exit"])  # LocalCampaign's code: 0 clean, 1 some packs failed, 2 wall, 3 paused


if __name__ == "__main__":
    main()
