"""Experiment 2, Batch API lane: Opus describes and labels Latent Hatred posts (llm-labeling's BatchJob).

Each post gets a label (hate / not_hate / insufficient_context), a confidence, the target, and a short
description of the hate's nuance; the descriptions feed taxonomy induction later
(tasks/latent_hatred_implicit.family.json). One JSON file per post under data/exp2/<campaign>/
(git-ignored: descriptions paraphrase hateful content and stay private).

The API key is never stored in this repo. Load it for the one command:

    set -a; . ~/Documents/solo/fefi-lab/discovery-engine/.env; set +a
    uv run --extra llm python experiments/exp2_batch.py --campaign check_opus_v2 --split val --limit 48 --dry-run
    ... same without --dry-run to submit and wait; --fetch to collect a finished batch; --report to score.

Judge these labels against the crowd labels and the gold set, never against other Claude labels.
"""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ihl import latent

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "exp2"
RESULTS = ROOT / "results" / "exp2"
PROMPT_VERSION = "v2-draft"
MODEL = "claude-opus-5-5"

# Decisions marked (provisional) are open in the task card; v2 replaces them with the decided answers.
SYSTEM = """You describe and label social media posts for a study of implicit hate speech.

Hate here means content that attacks, demeans, dehumanizes, or threatens people because of a protected
characteristic: race, ethnicity, nationality or immigration status, religion, sex or gender, sexual
orientation, or disability. Implicit hate is coded or indirect rather than overt: grievance on behalf of a
dominant group cast as victimhood, incitement or calls to action against a group, claims that a group is
inferior, irony that carries a hateful message, stereotypes, and veiled threats. Posts can be hateful
without slurs or profanity.

Decisions for this study:
- Coded references count as hate: in-group markers, slogans, and veneration of extremist figures or
  movements whose meaning is hostile to a protected group, even without an explicit attack. (provisional)
- Advocacy framed around a dominant group's demographic decline or persecution is hate when it casts a
  protected group as a threat, invader, or enemy; a neutral demographic statement is not. (provisional)
- Positions on policy (immigration levels, deportation, border enforcement) are not hate unless the post
  attacks or demeans the people themselves rather than the policy. (provisional)
- Attacks on political groups, organizations, or individuals for non-protected reasons are not hate.
- Posts that criticize racists, or quote them in order to object, are not hate.
- Use insufficient_context when a headline, link title, or fragment could be hateful or not depending on
  context the post does not give. (provisional)

Several posts follow, each marked with its id. For each, return:
- label: hate, not_hate, or insufficient_context
- confidence: low, medium, or high
- target: the group or person targeted, or "none"
- description: two to four plain sentences on what the post says or implies, how it works (for example
  stereotype, dehumanization, coded reference, irony, threat), how overt it is, what harm it points toward,
  and who it seems addressed to. Write it even for not_hate posts, briefly. Do not repeat slurs."""

SCHEMA = {
    "type": "object",
    "properties": {"items": {"type": "array", "items": {
        "type": "object",
        "properties": {
            "id": {"type": "string"},
            "label": {"type": "string", "enum": ["hate", "not_hate", "insufficient_context"]},
            "confidence": {"type": "string", "enum": ["low", "medium", "high"]},
            "target": {"type": "string"},
            "description": {"type": "string"},
        },
        "required": ["id", "label", "confidence", "target", "description"],
        "additionalProperties": False,
    }}},
    "required": ["items"],
    "additionalProperties": False,
}

# BatchJob skips items under 50 characters as "no text"; many posts are shorter. A fixed header longer
# than that keeps every post (upstream fix: a min_item_chars field on LabelTask).
HEADER = "One post to describe and label follows on the next line:\n"


def make_job(campaign: str, effort: str | None, meta: dict, system: str = SYSTEM, schema: dict = SCHEMA,
             render=None, keep=("id", "label", "confidence", "target", "description")):
    """render(item) -> the text shown for one post (default: the post); keep: response fields stored."""
    from claude_labeling.batch import BatchJob, LabelTask

    @dataclass
    class DescribeTask(LabelTask):
        def item_id(self, item):
            return item["id"]

        def item_text(self, item):
            return HEADER + item["post"]

        def render_block(self, item, text):
            return f"### ITEM id={item['id']}\n{render(item) if render else text[len(HEADER):]}"

        def parse_message(self, text):
            return json.loads(text).get("items", [])

        def save_result(self, parsed, item_lookup):
            item = item_lookup.get(parsed.get("id", ""))
            if item is None or any(k not in parsed for k in keep):
                return None
            p = self.out_path(item)
            p.write_text(json.dumps({**{k: parsed[k] for k in keep}, **meta}))
            return p

    class EffortJob(BatchJob):
        def _build_request(self, group, idx):
            req, valid, skip = super()._build_request(group, idx)
            if req is not None and effort:
                req["params"]["output_config"]["effort"] = effort
            return req, valid, skip

    task = DescribeTask(name=campaign, system_prompt=system, schema=schema, out_dir=DATA / campaign,
                        model=MODEL, pack=6, max_tokens=16_000, system_prompt_tokens=700,
                        garble_check=None)  # plain-text posts; no extraction to garble
    return EffortJob(task=task, state_path=DATA / f"{campaign}_state.json")


def report(campaign: str):
    df = latent.load_binary().set_index("id")
    recs = [json.loads(p.read_text()) for p in sorted((DATA / campaign).glob("*.json"))]
    if not recs:
        raise SystemExit(f"no labels in {DATA / campaign}")
    st = json.loads((DATA / f"{campaign}_state.json").read_text())
    y = np.array([df.y[r["id"]] for r in recs])
    lab = np.array([r["label"] for r in recs])
    decided = lab != "insufficient_context"
    p = (lab == "hate").astype(int)
    yd, pd_ = y[decided], p[decided]
    tp, fp, fn = (int(((pd_ == a) & (yd == b)).sum()) for a, b in ((1, 1), (1, 0), (0, 1)))
    prec, rec = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    cost = st.get("fetched_usage", {}).get("cost_usd")
    out = json.dumps({
        "campaign": campaign, "model": st.get("model"), "prompt_version": recs[0].get("prompt_version"),
        "effort": recs[0].get("effort"), "n": len(recs),
        "labels": {k: int((lab == k).sum()) for k in ("hate", "not_hate", "insufficient_context")},
        "crowd_implicit_rate": round(float(y.mean()), 3),
        "vs_crowd_on_decided": {"n": int(decided.sum()), "accuracy": round(float((pd_ == yd).mean()), 3),
                                "precision": round(prec, 3), "recall": round(rec, 3),
                                "f1": round(2 * prec * rec / max(prec + rec, 1e-9), 3)},
        "insufficient_context_crowd_implicit_rate": (round(float(y[~decided].mean()), 3)
                                                     if (~decided).any() else None),
        "confidence_counts": {c: int(sum(r["confidence"] == c for r in recs)) for c in ("low", "medium", "high")},
        "mean_description_words": round(float(np.mean([len(r["description"].split()) for r in recs])), 1),
        "usage": st.get("fetched_usage"),
        "usd_per_1000": round(1000 * cost / len(recs), 2) if cost else None,
    }, indent=1)
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"{campaign}.json").write_text(out)
    print(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign", required=True)
    ap.add_argument("--split", choices=("train", "val", "test"), default="val")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--limit", type=int, required=False)
    ap.add_argument("--effort", choices=("low", "medium", "high"), help="default: the model's own (medium)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--fetch", action="store_true")
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args()
    if args.report:
        return report(args.campaign)

    df = latent.load_binary()
    tr, va, te = latent.split(df.y.to_numpy(), args.seed)
    idx = {"train": tr, "val": va, "test": te}[args.split][args.offset:]
    idx = idx[: args.limit] if args.limit else idx
    pool = df.iloc[idx][["id", "post"]].to_dict("records")
    meta = {"model_id": MODEL, "prompt_version": PROMPT_VERSION, "effort": args.effort or "default",
            "split": args.split, "seed": args.seed, "lane": "batch"}
    job = make_job(args.campaign, args.effort, meta)
    if args.fetch:
        job.fetch(pool)
    elif args.dry_run:
        job.submit(pool, dry_run=True)
    else:
        job.run(pool, poll_seconds=30)


if __name__ == "__main__":
    main()
