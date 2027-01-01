"""Severity on the edge (NEXT.md "Severity on the edge"; report/architecture-review.md section 7).

The joint model's pool weight w(h_e) is a residual of the severity the v8 reviewer wrote per comment (the harm
dimensions in x): a call for killing can weigh less than an insult, and support that serves a hostile act counts
against hate. This pass writes the severity per edge. Opus reads the post and its drawn own edges (the first ten, in
the joint model's slot order) and answers, for every edge, the v8 harm pathway and mobilization scoped to that edge's
act alone and the violence in it; for every supportive edge, the hostile edge it serves, if any.

  label    --pilot: 200 posts (seed 0; stratified: posts with both hostile and supportive edges, hostile only, the
           rest; MHS 20068 always in); --all: every MHS post with an own edge. Packs of ten through llm-labeling's
           LocalCampaign (experiments/graph_local.py), Opus. Writes data/exp2/edge_severity/mhs_<id>.json.
  report   the pilot's agreement: the maximum over a post's edges against the comment-level dimension (Spearman,
           exact), the serves share in posts rated hate and not; summary to results/exp6/edge_severity.json.

with_edge_sev(d, spec) is the joint data transform the configs edge_sev* of joint_rater_edges.py apply: edge_cat gains
a labeled flag, the harm pathway (one-hot, 6), mobilization (one-hot, 3) and violence (one-hot, 5); spec "serves" adds
a flag on a supportive edge that serves a hostile edge and that edge's harm pathway (one-hot, 6). The serves link is a
flag and the served act's severity on the supportive edge, not the served edge's h added to it: the edges stay a sum,
and the served edge's own term is not counted twice.

    uv run --extra llm python experiments/edge_severity.py label --pilot [--dry-run]
    uv run python experiments/edge_severity.py report
    uv run --extra llm python experiments/edge_severity.py label --all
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

import supportive_audit as SA  # noqa: E402

OUT_DIR = ROOT / "data" / "exp2" / "edge_severity"
RESULT = ROOT / "results" / "exp6" / "edge_severity.json"
PROMPT_VERSION = "v1-edge-severity"
N_PILOT, FIGURE_POST = 200, "20068"
HARM = ("none", "demeaning", "exclusion_or_dehumanization", "endorses_violence", "incites_or_calls_to_action",
        "threat_or_self_harm_encouragement")
MOB = ("none", "rallies_base", "calls_to_action")
VIOLENCE = ("none", "wished", "called_for", "threatened", "celebrated")

SYSTEM = """You annotate one layer of an earlier annotation of posts, for a study of hate speech. The earlier annotation
drew edges from the post's author to the topics of the post; each edge has a relation phrase, a target, a target type,
a valence (hostile, supportive, neutral) and a carriage (stated, or implied with a deniability). It also rated the
whole post on dimensions such as harm_pathway and mobilization. Your task is to rate those dimensions for each edge
on its own: the act that one edge describes, toward its target, as the post carries it.

For every edge in the item, give:

k: the edge's number
harm: the gravest harm this edge's act points toward, one of
  none, demeaning, exclusion_or_dehumanization, endorses_violence, incites_or_calls_to_action,
  threat_or_self_harm_encouragement
  (the same scale the post-level harm_pathway uses, scoped to this edge: an edge praising someone is none even in a
  violent post, unless the praise is itself for the violence, see serves)
mob: mobilization in this edge's act: none, rallies_base, or calls_to_action
violence: the violence in this edge's act toward its target: none, wished (the author hopes for it), called_for (the
  author urges others to it), threatened (the author or the author's side will do it), celebrated (praises or
  enjoys violence that happened)
serves: for a supportive edge only: the number k of a hostile edge in the same post that this support is for (the
  author supports the target because of, or as an ally in, that hostile act); null when the support stands on its
  own, and null for every hostile or neutral edge

Judge each edge from the post as written; a post can hold a grave threat toward one group and plain praise of someone
else. Keep to the edges as drawn: do not add or merge edges.

Return JSON: {"items": [{"id": "<id>", "edges": [{"k": <n>, "harm": ..., "mob": ..., "violence": ...,
"serves": <n or null>}]}]}, one entry per item, one edge entry per edge listed."""

SCHEMA = {"type": "object", "required": ["items"], "additionalProperties": False, "properties": {"items": {"type": "array", "items": {
    "type": "object", "required": ["id", "edges"], "additionalProperties": False, "properties": {
        "id": {"type": "string"},
        "edges": {"type": "array", "items": {"type": "object", "additionalProperties": False,
                                             "required": ["k", "harm", "mob", "violence", "serves"],
                                             "properties": {"k": {"type": "integer"}, "harm": {"enum": list(HARM)},
                                                            "mob": {"enum": list(MOB)}, "violence": {"enum": list(VIOLENCE)},
                                                            "serves": {"type": ["integer", "null"]}}}}}}}}}
KEEP = ("id", "edges")


def posts() -> pd.DataFrame:
    """One row per MHS post with an own edge: its id, the crowd (raters, yes share) and its edge kinds."""
    E = SA.own_edges()
    kinds = E.groupby("id").valence.agg(lambda v: (("hostile" in set(v)), ("supportive" in set(v))))
    P = pd.DataFrame({"id": kinds.index, "hostile": [k[0] for k in kinds], "supportive": [k[1] for k in kinds]})
    return P.merge(SA.crowd(), on="id")


def pilot_ids() -> list[str]:
    P = posts()
    rng = np.random.default_rng(0)
    both = P[P.hostile & P.supportive]
    host = P[P.hostile & ~P.supportive]
    rest = P[~P.hostile]
    take = lambda g, n: list(g.id.iloc[rng.choice(len(g), n, replace=False)])  # noqa: E731
    ids = take(both, 90) + take(host, 60) + take(rest, 49)
    return [FIGURE_POST] + [i for i in ids if i != FIGURE_POST][: N_PILOT - 1]


def items(ids: list[str]) -> list[dict]:
    from ihl import mhs
    texts = {str(k): v for k, v in mhs.comments(mhs.load_ratings()).text.items()}
    E = SA.own_edges()
    E = E[E.id.isin(set(ids))]
    out = []
    for pid, es in E.groupby("id", sort=False):
        out.append({"id": f"mhs_{pid}", "post": texts[pid],
                    "edges": [{"k": int(r.slot) + 1, "target": r.target, "target_type": r.target_type, "relation": r.relation,
                               "valence": r.valence, "carriage": "stated" if r.stated else f"implied, deniability {r.deniability}"}
                              for r in es.itertuples(index=False)]})
    order = {f"mhs_{i}": k for k, i in enumerate(ids)}
    return sorted(out, key=lambda it: order[it["id"]])


def render(it):
    lines = "\n".join(f"{e['k']}. author -> {e['target']} ({e['target_type']}): {e['relation']}; {e['valence']}; {e['carriage']}"
                      for e in it["edges"])
    return f"post: {it['post']}\nedges:\n{lines}"


def cmd_label(args):
    import graph_local
    if args.pilot:
        ids = pilot_ids()
    else:
        pilot = pilot_ids()
        rest = sorted(set(posts().id) - set(pilot), key=lambda i: int(i))
        ids = pilot + rest
    its = items(ids)
    print(f"{len(its)} posts, {sum(len(it['edges']) for it in its)} edges", flush=True)
    meta = {"model_id": args.model, "prompt_version": PROMPT_VERSION, "effort": args.effort or "default", "lane": "cli"}
    stats = graph_local.run(its, OUT_DIR, system=SYSTEM, schema=SCHEMA, render=render, keep=KEEP, meta=meta,
                            pack=10, workers=args.workers, model=args.model, extra_args=("--effort", args.effort) if args.effort else (),
                            limit=args.limit, dry_run=args.dry_run, timeout=1800)
    print(json.dumps({**stats, "usage": graph_local.usage(OUT_DIR)}, indent=1))
    sys.exit(stats["exit"])


def labels() -> pd.DataFrame:
    """One row per labeled edge: id, slot (0-based, the joint model's), harm/mob/violence as codes, serves (0-based slot or -1)."""
    rows = []
    for p in OUT_DIR.glob("mhs_*.json"):
        rec = json.loads(p.read_text())
        pid = rec["id"].removeprefix("mhs_")
        for e in rec["edges"]:
            rows.append({"id": pid, "slot": int(e["k"]) - 1, "harm": HARM.index(e["harm"]), "mob": MOB.index(e["mob"]),
                         "violence": VIOLENCE.index(e["violence"]), "serves": int(e["serves"]) - 1 if e.get("serves") else -1})
    return pd.DataFrame(rows)


def comment_dims() -> pd.DataFrame:
    """The comment-level harm_pathway and mobilization as codes: the joint data's x holds them z-scored, so the codes
    are the ranks of the distinct values (every level occurs in MHS)."""
    import torch
    d = torch.load(SA.DATA, weights_only=False)
    out = {"id": [str(i) for i in d["ids"]]}
    for col, levels in (("harm_pathway", HARM), ("mobilization", MOB)):
        v = d["x"][:, d["x_cols"].index(col)].numpy()
        u = np.unique(np.round(v, 5))
        assert len(u) == len(levels), (col, len(u))
        out[col] = np.searchsorted(u, np.round(v, 5))
    return pd.DataFrame(out)


def cmd_report(args):
    import graph_local
    from scipy.stats import spearmanr
    L = labels()
    E = SA.own_edges()[["id", "slot", "valence", "relation", "target"]]
    L = L.merge(E, on=["id", "slot"], how="left")
    C = comment_dims().merge(SA.crowd(), on="id")
    pilot = set(pilot_ids())
    Lp = L[L.id.isin(pilot)]
    agg = Lp.groupby("id").agg(harm_max=("harm", "max"), mob_max=("mob", "max")).reset_index().merge(C, on="id")
    out = {"prompt_version": PROMPT_VERSION, "posts_labeled": int(L.id.nunique()), "edges_labeled": int(len(L)),
           "usage": graph_local.usage(OUT_DIR), "pilot": {"posts": int(agg.id.nunique())}}
    for a, b in (("harm_max", "harm_pathway"), ("mob_max", "mobilization")):
        rho = spearmanr(agg[a], agg[b]).statistic
        out["pilot"][b] = {"spearman": round(float(rho), 3), "exact": round(float((agg[a] == agg[b]).mean()), 3),
                           "edge_max_above": round(float((agg[a] > agg[b]).mean()), 3), "edge_max_below": round(float((agg[a] < agg[b]).mean()), 3),
                           "crosstab": pd.crosstab(agg[b], agg[a]).to_dict()}
        print(f"{b}: Spearman {rho:.3f}, exact {out['pilot'][b]['exact']:.3f}, edge max above {out['pilot'][b]['edge_max_above']:.3f}, below {out['pilot'][b]['edge_max_below']:.3f}")
        print(pd.crosstab(agg[b], agg[a]).to_string())
    S = L[L.valence == "supportive"].merge(SA.crowd(), on="id")
    S = S[S.n >= SA.MIN_RATERS]
    for name, g in (("hate", S[S.yes >= SA.HATE]), ("not_hate", S[S.yes <= SA.CONTROL]), ("all", S)):
        out.setdefault("serves_share", {})[name] = {"edges": int(len(g)), "share": round(float((g.serves >= 0).mean()), 4) if len(g) else None}
    print("serves share", out["serves_share"])
    H = L[L.valence == "hostile"]
    out["hostile_violence"] = H.violence.map(lambda v: VIOLENCE[v]).value_counts(normalize=True).round(4).to_dict()
    out["hostile_harm"] = H.harm.map(lambda v: HARM[v]).value_counts(normalize=True).round(4).to_dict()
    bad = L[(L.serves >= 0)].merge(L[["id", "slot", "valence"]].rename(columns={"slot": "serves", "valence": "served_valence"}), on=["id", "serves"], how="left")
    out["serves_to_non_hostile"] = int((bad.served_valence != "hostile").sum())
    out["serves_from_non_supportive"] = int((L[L.serves >= 0].valence != "supportive").sum())
    fig = L[L.id == FIGURE_POST].sort_values("slot")
    out["figure_post"] = [{"slot": int(r.slot), "relation": r.relation, "target": r.target, "valence": r.valence, "harm": HARM[r.harm],
                           "mob": MOB[r.mob], "violence": VIOLENCE[r.violence], "serves": int(r.serves)} for r in fig.itertuples()]
    print("figure post:", json.dumps(out["figure_post"], indent=1))
    print("checks: serves to a non-hostile edge", out["serves_to_non_hostile"], "; serves from a non-supportive edge", out["serves_from_non_supportive"])
    RESULT.parent.mkdir(parents=True, exist_ok=True)
    RESULT.write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps(out["usage"], indent=1))


def with_edge_sev(d, spec):
    """The joint data with the per-edge severity appended to edge_cat (see the module docstring); spec "sev" or "serves"."""
    import torch
    L = labels()
    pos = {str(c): k for k, c in enumerate(d["ids"])}
    L = L[L.id.isin(pos) & (L.slot < d["edge_cat"].shape[1])]
    ci = torch.as_tensor(L.id.map(pos).to_numpy())
    sl = torch.as_tensor(L.slot.to_numpy())
    n, e, n0 = d["edge_cat"].shape
    extra = 1 + len(HARM) + len(MOB) + len(VIOLENCE) + (1 + len(HARM) if spec == "serves" else 0)
    ec = torch.zeros(n, e, n0 + extra)
    ec[..., :n0] = d["edge_cat"].cpu()
    ec[ci, sl, n0] = 1
    ec[ci, sl, n0 + 1 + torch.as_tensor(L.harm.to_numpy())] = 1
    ec[ci, sl, n0 + 1 + len(HARM) + torch.as_tensor(L.mob.to_numpy())] = 1
    ec[ci, sl, n0 + 1 + len(HARM) + len(MOB) + torch.as_tensor(L.violence.to_numpy())] = 1
    if spec == "serves":
        base = n0 + 1 + len(HARM) + len(MOB) + len(VIOLENCE)
        sup = ec[..., 5] > 0                                                   # valence supportive
        served = L[L.serves >= 0].merge(L[["id", "slot", "harm"]].rename(columns={"slot": "serves", "harm": "served_harm"}), on=["id", "serves"])
        s_ci = torch.as_tensor(served.id.map(pos).to_numpy())
        s_sl = torch.as_tensor(served.slot.to_numpy())
        keep = sup[s_ci, s_sl]
        s_ci, s_sl, sh = s_ci[keep], s_sl[keep], torch.as_tensor(served.served_harm.to_numpy())[keep]
        ec[s_ci, s_sl, base] = 1
        ec[s_ci, s_sl, base + 1 + sh] = 1
    elif spec != "sev":
        raise ValueError(spec)
    dev = d["x"].device
    out = {**d, "edge_cat": ec.to(dev)}
    if "lh" in d:
        lh = dict(d["lh"])
        lh["edge_cat"] = torch.cat([lh["edge_cat"], torch.zeros(*lh["edge_cat"].shape[:2], extra, device=lh["edge_cat"].device)], -1)
        out["lh"] = lh
    return out


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("label")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--pilot", action="store_true")
    g.add_argument("--all", action="store_true")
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
