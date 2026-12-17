"""Experiment 2: an LLM labels Latent Hatred posts (implicit hate vs not), through llm-labeling's
`claude -p` lane (claude_labeling.LocalCampaign) with this file's system prompt in place of Claude Code's
(CLAUDE_LABELING_SLIM=1). One JSON file per post under data/exp2/<campaign>/ (git-ignored: labels sit
next to post IDs, and the corpus is not redistributed). Each record keeps the call's token accounting.

    uv run python experiments/exp2_label.py --split train --limit 200 --campaign pilot_sonnet
    uv run python experiments/exp2_label.py --report pilot_sonnet     # agreement with human labels, cost

Judge these labels only against the human labels.
"""

import argparse
import json
import os
import subprocess
from pathlib import Path

import numpy as np

from ihl import latent

DATA = Path(__file__).resolve().parents[1] / "data" / "exp2"
RESULTS = Path(__file__).resolve().parents[1] / "results" / "exp2"
PROMPT_VERSION = "v1"

SYSTEM = """You label social media posts for a hate speech study.

Hate here means content that attacks, demeans, or dehumanizes people because of a protected
characteristic: race, ethnicity, nationality or immigration status, religion, sex or gender, sexual
orientation, or disability. It includes implicit hate, which is coded or indirect rather than overt:
grievance on behalf of a dominant group cast as victimhood, incitement or calls to action against a group,
claims that a group is inferior, sarcasm or irony that carries a hateful message, stereotypes, and veiled
threats. Posts can be hateful without slurs or profanity.

Not hate: everything else, including offensive or crude language not aimed at a protected group, and
criticism of ideas, policies, organizations, or public figures that does not attack a protected group.

Answer with the label and how confident you are. Do not explain."""

SCHEMA = {
    "type": "object",
    "properties": {
        "label": {"type": "string", "enum": ["hate", "not_hate"]},
        "confidence": {"type": "string", "enum": ["low", "medium", "high"]},
    },
    "required": ["label", "confidence"],
    "additionalProperties": False,
}


def resolve_model(alias: str) -> str:
    """The model ID a `claude -p` alias resolves to now (one tiny call that sends no data)."""
    env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}
    out = subprocess.run(["claude", "-p", "--model", alias, "--output-format", "json", "--max-turns", "1",
                          "Reply with OK"], capture_output=True, text=True, env=env, timeout=120)
    ids = list((json.loads(out.stdout).get("modelUsage") or {}).keys())
    return ids[0] if len(ids) == 1 else ",".join(ids)


def report(campaign: str):
    df = latent.load_binary().set_index("id")
    recs = [json.loads(p.read_text()) for p in sorted((DATA / campaign).glob("*.json"))]
    if not recs:
        raise SystemExit(f"no labels in {DATA / campaign}")
    y = np.array([df.y[r["id"]] for r in recs])
    p = np.array([r["label"] == "hate" for r in recs]).astype(int)
    tp, fp, fn = int(((p == 1) & (y == 1)).sum()), int(((p == 1) & (y == 0)).sum()), int(((p == 0) & (y == 1)).sum())
    prec, rec = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    calls = [r.get("_call", {}) for r in recs]
    cost = sum(c.get("total_cost_usd", 0) or 0 for c in calls)
    usage = [c.get("usage", {}) for c in calls]
    tin = np.mean([(u.get("input_tokens", 0) + u.get("cache_read_input_tokens", 0)
                    + u.get("cache_creation_input_tokens", 0)) for u in usage])
    tout = np.mean([u.get("output_tokens", 0) for u in usage])
    by_conf = {c: round(float((p == y)[[r["confidence"] == c for r in recs]].mean()), 3)
               for c in ("low", "medium", "high") if any(r["confidence"] == c for r in recs)}
    out = json.dumps({
        "campaign": campaign, "n": len(recs), "human_implicit_rate": round(float(y.mean()), 3),
        "llm_hate_rate": round(float(p.mean()), 3), "accuracy": round(float((p == y).mean()), 3),
        "precision": round(prec, 3), "recall": round(rec, 3),
        "f1": round(2 * prec * rec / max(prec + rec, 1e-9), 3), "accuracy_by_confidence": by_conf,
        "confidence_counts": {c: sum(r["confidence"] == c for r in recs) for c in ("low", "medium", "high")},
        "api_equiv_usd_total": round(cost, 4), "api_equiv_usd_per_1000": round(1000 * cost / len(recs), 2),
        "mean_input_tokens": round(float(tin)), "mean_output_tokens": round(float(tout)),
        "model_ids": sorted({r.get("model_id", "?") for r in recs}),
    }, indent=1)
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"{campaign}.json").write_text(out)
    print(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign")
    ap.add_argument("--split", choices=("train", "val", "test"), default="train")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, help="label only the first N posts of the (shuffled) split")
    ap.add_argument("--model", default="sonnet", help="claude -p alias: sonnet (house default) or opus")
    ap.add_argument("--concurrency", type=int, default=6)
    ap.add_argument("--report", metavar="CAMPAIGN")
    args = ap.parse_args()
    if args.report:
        return report(args.report)

    os.environ["CLAUDE_LABELING_SLIM"] = "1"
    from claude_labeling.local import LocalCampaign  # imported after SLIM is set

    df = latent.load_binary()
    tr, va, te = latent.split(df.y.to_numpy(), args.seed)
    idx = {"train": tr, "val": va, "test": te}[args.split][: args.limit]
    items = df.iloc[idx][["id", "post"]].to_dict("records")

    model_id = resolve_model(args.model)
    print("model:", args.model, "->", model_id)
    campaign = LocalCampaign(name=args.campaign, out_dir=DATA / args.campaign, schema=SCHEMA,
                             model=args.model, system=SYSTEM, required=("label", "confidence"),
                             garble_check=None,  # posts are plain text; no extraction to garble
                             key_fn=lambda it: it["id"], max_turns=1, record_cost=True,
                             cost_per_item=0.002)

    def work(item):
        return campaign.label(item, f"Post:\n{item['post']}",
                              stamp={"id": item["id"], "model_alias": args.model, "model_id": model_id,
                                     "prompt_version": PROMPT_VERSION, "split": args.split, "seed": args.seed})

    raise SystemExit(campaign.run(items, work, concurrency=args.concurrency))


if __name__ == "__main__":
    main()
