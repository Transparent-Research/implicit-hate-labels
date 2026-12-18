"""Experiment 2, graph prompt (v8): Opus describes each Latent Hatred post as a graph, with no hate label.

Each post yields context notes, speaker(s) and audience, typed edges (stated or implied, with deniability),
and dimensions (overtness, harm pathway, political extremism, community function, empathy stance,
rhetorical frame, mobilization). "Hate", "prejudice" and similar verdicts are queries over this graph,
and each judge (crowd, reviewer, model) can be fitted as their own query. Design:
report/labeling-design.md and tasks/latent_hatred_implicit.family.json.

Same lane and rules as exp2_batch.py (Batch API via llm-labeling, key loaded for the one command, output
under data/exp2/<campaign>/, git-ignored):

    set -a; . ~/Documents/solo/fefi-lab/discovery-engine/.env; set +a
    uv run --extra llm python experiments/exp2_graph.py --campaign graph_v8_check --split val --limit 48

Review cases come from train (val is the check on prompt changes): --draw takes a seeded draw per stratum
(stage-2 class for implicit posts, not_hate otherwise) and writes the draw with inclusion probabilities:

    uv run --extra llm python experiments/exp2_graph.py --campaign graph_v8_train_r1 --split train \\
        --draw irony=16,white_grievance=16,other=8,stereotypical=8,not_hate=48

A later round takes its own --draw-seed (--seed fixes the train/val/test split) and leaves out posts already
drawn with --exclude-draw <campaign>; its inclusion probabilities are then conditional on those exclusions.
"""

import argparse
import json
from datetime import UTC, datetime

import numpy as np
from exp2_batch import DATA, make_job

from ihl import latent

PROMPT_VERSION = "v8-graph"

SYSTEM = """You map social media posts into a graph for a study of implicit hate speech. You do not
decide whether a post is hate speech; the study derives such judgments later from your graph.

Speaker and audience: these posts were collected from Twitter accounts of US extremist groups and from
accounts engaging with them, mostly in 2015-2018 (a few come from other platforms). Treat that as the
speaker's likely community and the likely audience, and use each post's date. Read the post as its
audience would, including coded references, while keeping what is stated apart from what is implied.

For each post return:
- context_notes: what a reader outside this community needs: slang and coded terms explained, people,
  groups, organizations and events identified. Empty if none.
- speakers: who is speaking; if the post quotes or retweets someone, list both the quoted speaker and the
  account sharing it, with anything about them that matters to the reading.
- audience: who the post seems addressed to.
- form: opinion, headline_or_share, fragment, quote_or_retweet, or reply.
- edges: each relation the post expresses. source and target are short names (a speaker, a group, an
  institution, a person, an idea); relation is a short verb phrase in your own words (for example
  "derides", "endorses derision of", "casts as invaders", "venerates", "proposes removing rights from",
  "provokes", "mocks the reasoning of"). target_type is one of protected_group, political_group,
  institution, individual, criminal_category, abstract_idea, none. stated is false when the edge is implied
  rather than said; deniability is none, plausible, or high: how easily the speaker could deny that the
  edge exists, judged by the post's intended audience, not an outsider. An innocent reading counts only if
  a reasonable member of that audience could take the post that way; sarcasm, a request for evidence, or
  a twisted quotation is not cover. Uncertainty about how severe an edge is (for example political or
  physical conflict) is not deniability; record it in the harm_pathway range.
  valence is hostile, supportive, or neutral. Include implied edges a knowledgeable reader would draw. An
  unqualified endorsement of an institution with contested conduct implies endorsing that conduct toward
  the people it affects: its contested conduct (for example violence, abuse, deaths in custody), not only
  its official function, and that conduct sets harm_pathway. Use only conduct known on the post's date,
  never later events.
  Undocumented ("illegal") immigrants are a criminal_category (a minor offense), not a protected group;
  this covers only people who entered or stayed unlawfully as adults. DACA recipients, immigrants'
  relatives, refugees and legal immigrants are not criminal categories.
  When a post targets them, or any category that stands in for a protected group, add an implied edge to
  the group it stands in for (in these US posts usually Hispanic people), with its deniability: such
  speech also lands on legal immigrants and citizens of that group.
  A clause with no stated subject (common in unpunctuated posts) may belong to the author or to a group
  named earlier; check each candidate subject, and if more than one fits, use alternate_readings.
  Every edge needs support in the post itself. A guess in your context notes (for example which cities a
  post means) cannot by itself support an edge, and an explicit disclaimer in the post counts against an
  implied edge unless the post undercuts it. Do not add an edge toward a group only because the speaker's
  community often holds that hostility alongside what the post says. A substituted word is different:
  when a term works as a stand-in for a protected group in the speaker's community (as "illegals" can for
  Hispanic people, or "Zionist" for Jewish people), keep the edge toward the literal target and add an
  implied edge toward the group it stands in for, with its deniability. Do not read such terms literally
  when the audience would not.
- alternate_readings: when the post, often unpunctuated, parses more than one plausible way (for example
  who is the subject of a clause), give each other reading as a sentence with the edges that differ from
  your main reading, and lower your confidence when the reading turns on the parse. Empty if none.
- dimensions:
  overtness: explicit, coded, deniable, or none (how visible the hostility in your edges is to a reader
    outside the community; none only when no edge is hostile)
  harm_pathway: none, demeaning, exclusion_or_dehumanization, endorses_violence, incites_or_calls_to_action,
    or threat_or_self_harm_encouragement (the gravest harm the post points toward)
  harm_pathway_mildest: same values; the mildest harm a reasonable reader could take the post to point
    toward (equal to harm_pathway when severity is clear)
  political_extremism: none, escalated_beyond_rational_discourse, or extremist
  empathy_stance: compassionate, neutral, uncompassionate, or contemptuous (toward the people affected)
  mobilization: none, rallies_base, or calls_to_action
  community_function: a short phrase on what the post does for its audience
  rhetorical_frame: a short phrase (for example war or surrender, invasion, victimhood), or none
- description: two or three plain sentences tying the above together. Do not repeat slurs.
- confidence: low, medium, or high, for your reading as a whole."""

EDGE = {"type": "object", "properties": {
    "source": {"type": "string"}, "relation": {"type": "string"}, "target": {"type": "string"},
    "target_type": {"type": "string", "enum": ["protected_group", "political_group", "institution", "individual",
                                               "criminal_category", "abstract_idea", "none"]},
    "stated": {"type": "boolean"},
    "deniability": {"type": "string", "enum": ["none", "plausible", "high"]},
    "valence": {"type": "string", "enum": ["hostile", "supportive", "neutral"]}},
    "required": ["source", "relation", "target", "target_type", "stated", "deniability", "valence"],
    "additionalProperties": False}

DIMS = {"type": "object", "properties": {
    "overtness": {"type": "string", "enum": ["explicit", "coded", "deniable", "none"]},
    "harm_pathway": {"type": "string", "enum": ["none", "demeaning", "exclusion_or_dehumanization", "endorses_violence",
                                                "incites_or_calls_to_action", "threat_or_self_harm_encouragement"]},
    "harm_pathway_mildest": {"type": "string", "enum": ["none", "demeaning", "exclusion_or_dehumanization",
                                                        "endorses_violence", "incites_or_calls_to_action",
                                                        "threat_or_self_harm_encouragement"]},
    "political_extremism": {"type": "string", "enum": ["none", "escalated_beyond_rational_discourse", "extremist"]},
    "empathy_stance": {"type": "string", "enum": ["compassionate", "neutral", "uncompassionate", "contemptuous"]},
    "mobilization": {"type": "string", "enum": ["none", "rallies_base", "calls_to_action"]},
    "community_function": {"type": "string"}, "rhetorical_frame": {"type": "string"}},
    "required": ["overtness", "harm_pathway", "harm_pathway_mildest", "political_extremism", "empathy_stance",
                 "mobilization", "community_function", "rhetorical_frame"],
    "additionalProperties": False}

KEEP = ("id", "context_notes", "speakers", "audience", "form", "edges", "alternate_readings", "dimensions",
        "description", "confidence")

SCHEMA = {"type": "object", "properties": {"items": {"type": "array", "items": {
    "type": "object", "properties": {
        "id": {"type": "string"},
        "context_notes": {"type": "array", "items": {"type": "object", "properties": {
            "term": {"type": "string"}, "means": {"type": "string"}}, "required": ["term", "means"],
            "additionalProperties": False}},
        "speakers": {"type": "array", "items": {"type": "object", "properties": {
            "who": {"type": "string"}, "role": {"type": "string", "enum": ["author", "quoted", "sharer"]},
            "note": {"type": "string"}}, "required": ["who", "role", "note"], "additionalProperties": False}},
        "audience": {"type": "string"},
        "form": {"type": "string", "enum": ["opinion", "headline_or_share", "fragment", "quote_or_retweet", "reply"]},
        "edges": {"type": "array", "items": EDGE},
        "alternate_readings": {"type": "array", "items": {"type": "object", "properties": {
            "reading": {"type": "string"}, "edges": {"type": "array", "items": EDGE}},
            "required": ["reading", "edges"], "additionalProperties": False}},
        "dimensions": DIMS,
        "description": {"type": "string"},
        "confidence": {"type": "string", "enum": ["low", "medium", "high"]}},
    "required": list(KEEP), "additionalProperties": False}}},
    "required": ["items"], "additionalProperties": False}


def post_date(pid: str) -> str:
    """Twitter IDs encode their creation time (snowflake); SAP_ posts have none."""
    if not pid.isdigit():
        return "unknown (not from Twitter)"
    return datetime.fromtimestamp(((int(pid) >> 22) + 1288834974657) / 1000, UTC).date().isoformat()


def render(item):
    return f"date: {post_date(item['id'])}\npost: {item['post']}"


def stratified_draw(df, idx, quotas: str, seed: int, exclude=frozenset()):
    """Seeded draw of n posts per stratum from idx, leaving out the ids in exclude; returns positions and one
    row per drawn post with its stratum and inclusion probability (conditional on the exclusions)."""
    s2 = latent.load_stage2()
    idx = idx[~df.id.iloc[idx].isin(exclude).to_numpy()]
    sub = df.iloc[idx]
    strata = sub.id.map(s2).where(sub.y == 1, "not_hate").fillna("unknown")
    rng = np.random.default_rng(seed)
    take, rows = [], []
    for spec in quotas.split(","):
        name, n = spec.split("=")
        pos = np.flatnonzero(strata.to_numpy() == name)
        if not len(pos):
            raise SystemExit(f"no posts in stratum {name!r}; strata: {sorted(strata.unique())}")
        pick = rng.choice(pos, size=min(int(n), len(pos)), replace=False)
        take.extend(idx[pick])
        rows += [{"id": sub.id.iloc[i], "stratum": name, "inclusion_p": len(pick) / len(pos)} for i in pick]
    return np.array(take), rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign", required=True)
    ap.add_argument("--split", choices=("train", "val", "test"), default="val")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--draw", help="stratum=n,... (see the module docstring)")
    ap.add_argument("--draw-seed", type=int, default=0)
    ap.add_argument("--exclude-draw", action="append", default=[], help="campaign whose drawn posts to leave out")
    ap.add_argument("--effort", choices=("low", "medium", "high"))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--fetch", action="store_true")
    args = ap.parse_args()

    df = latent.load_binary()
    tr, va, te = latent.split(df.y.to_numpy(), args.seed)
    idx = {"train": tr, "val": va, "test": te}[args.split][args.offset:]
    idx = idx[: args.limit] if args.limit else idx
    if args.draw:
        exclude = {p["id"] for c in args.exclude_draw
                   for p in json.loads((DATA / f"{c}_draw.json").read_text())["posts"]}
        idx, rows = stratified_draw(df, idx, args.draw, args.draw_seed, frozenset(exclude))
        DATA.mkdir(parents=True, exist_ok=True)
        (DATA / f"{args.campaign}_draw.json").write_text(json.dumps(
            {"split": args.split, "seed": args.seed, "draw_seed": args.draw_seed, "quotas": args.draw,
             "excluded_draws": args.exclude_draw, "n_excluded": len(exclude), "posts": rows}, indent=1))
    pool = df.iloc[idx][["id", "post"]].to_dict("records")
    meta = {"model_id": "claude-opus-5-5", "prompt_version": PROMPT_VERSION, "effort": args.effort or "default",
            "split": args.split, "seed": args.seed, "lane": "batch"}
    job = make_job(args.campaign, args.effort, meta, system=SYSTEM, schema=SCHEMA, render=render, keep=KEEP)
    if args.fetch:
        job.fetch(pool)
    elif args.dry_run:
        job.submit(pool, dry_run=True)
    else:
        job.run(pool, poll_seconds=30)


if __name__ == "__main__":
    main()
