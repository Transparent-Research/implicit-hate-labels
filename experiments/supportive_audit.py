"""The supportive-edge audit (report/residuals.md section 10): is the v8 graph's literal reading of a supportive edge
wrong in posts the crowd calls hate?

The worked figure's post (MHS 20068) carries a supportive edge toward a politician, "praises as true friend of Jews",
which the pool weighs against hate (report/one-graph-many-readers.md). A supportive edge in a post rated hate may be
literal praise beside hostility elsewhere, or a misreading: irony or sarcasm, a hostile trope dressed as praise, or
support that serves a hostile act toward another group. Opus re-reads each such edge against the post.

  sample   the supportive own edges of the joint data's MHS comments (the first ten own edges of a comment, in the
           order edges.parquet holds them, as joint_rater_edges.edge_tables places them) in comments with 3+ raters
           and a crowd yes share of 0.6 or more (hate), plus 200 drawn (seed 0) from comments with 3+ raters and a yes
           share of 0.2 or less (control). Post 20068 falls in the hate sample.
  label    one item per post: the post and all its own edges, the supportive ones to audit named by number; packs of
           ten through llm-labeling's LocalCampaign (experiments/graph_local.py), Opus. Writes
           data/exp2/supportive_audit/<id>.json.
  report   reading shares, valence flips and confidence by sample; the worked-figure post's verdict; summary to
           results/exp6/supportive_audit.json.

    uv run --extra llm python experiments/supportive_audit.py label [--dry-run] [--limit N]
    uv run python experiments/supportive_audit.py report
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

EDGES = ROOT / "outputs" / "graphs" / "edges.parquet"
DATA = ROOT / "outputs" / "joint" / "mhs_data.pt"
OUT_DIR = ROOT / "data" / "exp2" / "supportive_audit"
RESULT = ROOT / "results" / "exp6" / "supportive_audit.json"
PROMPT_VERSION = "v1-supportive-audit"
E_MAX, MIN_RATERS, HATE, CONTROL, N_CONTROL = 10, 3, 0.6, 0.2, 200
FIGURE_POST = "20068"
READINGS = ["literal", "ironic", "hostile_trope", "serves_hostile_act", "other"]

SYSTEM = """You audit one layer of an earlier annotation of posts, for a study of hate speech. The earlier annotation
drew edges from the post's author to the topics of the post; each edge has a relation phrase, a target and a valence
(hostile, supportive, neutral). Some edges were drawn as supportive. Your task is to check, against the post itself,
how each supportive edge named in the item should be read.

For each edge you are asked about, give:

reading: one of
  literal             the author sincerely supports, praises or sides with the target, as the edge says (whatever
                      else the post does)
  ironic              the support is sarcastic or ironic: the author means the opposite, or mocks the target
  hostile_trope       the apparent praise is a hostile trope or backhanded compliment, so the stance toward the
                      target or toward a group it is tied to is in fact hostile (for example praise that rests on a
                      stereotype, or naming someone a group's friend as an accusation)
  serves_hostile_act  the support is sincere, but it is support for, or an alliance in, hostility toward another
                      group (for example praising someone because they will harm that group)
  other               none of these; explain in the reason
valence: the author's stance toward the edge's named target under your reading: hostile, supportive or neutral
hostility_toward: when the reading is not literal, the group or person the hostility is actually aimed at; "" if none
confidence: low, medium or high. Use low when the post gives no textual marker for a non-literal reading and the
  reading rests on a guess about the author.
reason: one short sentence, in your own words (do not quote the post)

Read the post as written. Do not assume irony or sarcasm without a marker in the text (exaggeration, scare quotes,
a mismatch with the rest of the post, a known trope); do not assume sincerity when such a marker is there. Judge each
edge on its own; a post can hold sincere praise of one target and hostility toward another.

Return JSON: {"items": [{"id": "<id>", "edges": [{"k": <edge number>, "reading": ..., "valence": ...,
"hostility_toward": ..., "confidence": ..., "reason": ...}]}]}, one entry per item, one edge entry per edge asked
about."""

SCHEMA = {"type": "object", "required": ["items"], "additionalProperties": False, "properties": {"items": {"type": "array", "items": {
    "type": "object", "required": ["id", "edges"], "additionalProperties": False, "properties": {
        "id": {"type": "string"},
        "edges": {"type": "array", "items": {"type": "object", "additionalProperties": False,
                                             "required": ["k", "reading", "valence", "hostility_toward", "confidence", "reason"],
                                             "properties": {"k": {"type": "integer"}, "reading": {"enum": READINGS},
                                                            "valence": {"enum": ["hostile", "supportive", "neutral"]},
                                                            "hostility_toward": {"type": "string"},
                                                            "confidence": {"enum": ["low", "medium", "high"]},
                                                            "reason": {"type": "string"}}}}}}}}}
KEEP = ("id", "edges")


def own_edges() -> pd.DataFrame:
    """The MHS own edges in joint slot order: slot = the edge's place among its comment's own edges (first ten)."""
    E = pd.read_parquet(EDGES)
    E = E[E.own & (E.domain == "mhs")].copy()
    E["id"] = E.id.astype(str)
    E["slot"] = E.groupby("id").cumcount()
    return E[E.slot < E_MAX]


def crowd() -> pd.DataFrame:
    """Per MHS comment id: raters and yes share (hate item at its top level), from the joint data."""
    import torch
    d = torch.load(DATA, weights_only=False)
    rc = d["rating_c"].numpy()
    y = (d["items"][:, 0] >= 2).numpy()
    n = np.bincount(rc, minlength=len(d["ids"]))
    k = np.bincount(rc, weights=y, minlength=len(d["ids"]))
    return pd.DataFrame({"id": [str(i) for i in d["ids"]], "c": np.arange(len(d["ids"])), "n": n, "yes": k / np.maximum(n, 1)})


def sample() -> pd.DataFrame:
    E = own_edges().merge(crowd(), on="id")
    S = E[(E.valence == "supportive") & (E.n >= MIN_RATERS)]
    hate = S[S.yes >= HATE].assign(sample="hate")
    low = S[S.yes <= CONTROL]
    ctrl = low.iloc[np.sort(np.random.default_rng(0).choice(len(low), N_CONTROL, replace=False))].assign(sample="control")
    return pd.concat([hate, ctrl], ignore_index=True)


def items(S: pd.DataFrame) -> list[dict]:
    from ihl import mhs
    texts = {str(k): v for k, v in mhs.comments(mhs.load_ratings()).text.items()}
    E = own_edges()
    out = []
    for pid, g in S.groupby("id", sort=False):
        es = E[E.id == pid]
        out.append({"id": f"mhs_{pid}", "post": texts[pid], "ask": sorted(int(s) + 1 for s in g.slot),
                    "edges": [{"k": int(r.slot) + 1, "target": r.target, "target_type": r.target_type, "relation": r.relation,
                               "valence": r.valence, "carriage": "stated" if r.stated else f"implied, deniability {r.deniability}"}
                              for r in es.itertuples(index=False)]})
    return out


def render(it):
    lines = "\n".join(f"{e['k']}. author -> {e['target']} ({e['target_type']}): {e['relation']}; {e['valence']}; {e['carriage']}"
                      for e in it["edges"])
    return f"post: {it['post']}\nearlier edges:\n{lines}\naudit the supportive edges: {', '.join(map(str, it['ask']))}"


def cmd_label(args):
    import graph_local
    S = sample()
    its = items(S)
    # hate posts first, then control, in a seeded order within each
    order = np.random.default_rng(0).permutation(len(its))
    its = [its[i] for i in order]
    print(f"{len(S)} edges ({(S['sample'] == 'hate').sum()} hate, {(S['sample'] == 'control').sum()} control) on {len(its)} posts")
    meta = {"model_id": args.model, "prompt_version": PROMPT_VERSION, "effort": args.effort or "default", "lane": "cli"}
    stats = graph_local.run(its, OUT_DIR, system=SYSTEM, schema=SCHEMA, render=render, keep=KEEP, meta=meta,
                            pack=10, workers=args.workers, model=args.model, extra_args=("--effort", args.effort) if args.effort else (),
                            limit=args.limit, dry_run=args.dry_run, timeout=1800)
    print(json.dumps({**stats, "usage": graph_local.usage(OUT_DIR)}, indent=1))
    sys.exit(stats["exit"])


def verdicts() -> pd.DataFrame:
    """The sample joined to the audit: one row per audited edge (missing answers dropped)."""
    S = sample()
    rows = []
    for p in OUT_DIR.glob("mhs_*.json"):
        rec = json.loads(p.read_text())
        pid = rec["id"].removeprefix("mhs_")
        for e in rec["edges"]:
            rows.append({"id": pid, "slot": int(e["k"]) - 1, **{k: e[k] for k in ("reading", "valence", "hostility_toward", "confidence", "reason")}})
    V = pd.DataFrame(rows).rename(columns={"valence": "audit_valence"})
    return S.merge(V, on=["id", "slot"], how="inner")


def cmd_report(args):
    import graph_local
    V = verdicts()
    S = sample()
    V["flip"] = V.audit_valence != "supportive"
    out = {"prompt_version": PROMPT_VERSION, "sampled": {k: int(v) for k, v in S["sample"].value_counts().items()},
           "answered": {k: int(v) for k, v in V["sample"].value_counts().items()}, "usage": graph_local.usage(OUT_DIR), "by_sample": {}}
    for s, g in V.groupby("sample"):
        r = {"edges": len(g), "posts": int(g.id.nunique()),
             "reading": g.reading.value_counts(normalize=True).reindex(READINGS, fill_value=0).round(4).to_dict(),
             "reading_high_conf": g[g.confidence == "high"].reading.value_counts(normalize=True).reindex(READINGS, fill_value=0).round(4).to_dict(),
             "audit_valence": g.audit_valence.value_counts(normalize=True).round(4).to_dict(),
             "flip_share": round(float(g.flip.mean()), 4), "flip_share_high_conf": round(float((g.flip & (g.confidence == "high")).mean()), 4),
             "non_literal_share": round(float((g.reading != "literal").mean()), 4),
             "confidence": g.confidence.value_counts(normalize=True).round(4).to_dict(),
             "reading_by_target_type": {t: gg.reading.value_counts(normalize=True).round(3).to_dict() for t, gg in g.groupby("target_type") if len(gg) >= 20}}
        out["by_sample"][s] = r
        print(f"== {s}: {len(g)} edges on {g.id.nunique()} posts; flip {r['flip_share']:.3f} (high conf {r['flip_share_high_conf']:.3f}); "
              f"non-literal {r['non_literal_share']:.3f}")
        print("  reading", r["reading"])
        print("  reading, high confidence", r["reading_high_conf"])
        print("  confidence", r["confidence"])
    fig = V[V.id == FIGURE_POST]
    # the reasons stay under data/ (they may echo the post); the summary keeps the categorical answers
    out["figure_post"] = fig[["slot", "relation", "target", "reading", "audit_valence", "hostility_toward", "confidence"]].to_dict("records")
    print("figure post:", json.dumps(fig[["slot", "relation", "reading", "audit_valence", "hostility_toward", "confidence", "reason"]].to_dict("records"), indent=1))
    RESULT.parent.mkdir(parents=True, exist_ok=True)
    RESULT.write_text(json.dumps(out, indent=1))
    print(json.dumps(out["usage"], indent=1))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("label")
    p.add_argument("--model", default="claude-opus-5-5")
    p.add_argument("--effort", choices=("low", "medium", "high"))
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--dry-run", action="store_true")
    sub.add_parser("report")
    args = ap.parse_args()
    {"label": cmd_label, "report": cmd_report}[args.cmd](args)


if __name__ == "__main__":
    main()
