"""Patch mode: the LLM corrects a draft of the graph instead of writing one from scratch.

Each item shows the post with a DRAFT summary of its graph: form, which kinds of hostile edge the author
expresses (target type and how carried), the dimensions, confidence, whether readings differ. The model
writes the free-text parts in full as before (edges with named targets, speakers, audience, context notes,
alternate readings) and returns under `changes` only the form and dimension fields it disagrees with; no
description. The stored record is rebuilt into the v8 shape (draft values where unchanged), so
ihl.graph_features reads it like any other graph, with `_patch` keeping the draft, the changes and any
injected errors for the pilot's analysis.

Drafts come from the local predictor (--draft local: outputs/preds/graph_predict_holdout.parquet, a model
that never saw these posts) or from the reference graphs with a share of features flipped at random
(--draft inject --error-rate 0.10), which measures anchoring: an injected error that survives into the
output was accepted, not read.

    uv run python experiments/graph_patch.py --campaign pilot_patch_local --from-campaign graph_v8_train_r1 --draft local
    uv run python experiments/graph_patch.py --campaign pilot_patch_inj10 --from-campaign graph_v8_train_r1 --draft inject --error-rate 0.10
    uv run python experiments/graph_patch.py --campaign pilot_patch_inj25 --from-campaign graph_v8_train_r1 --draft inject --error-rate 0.25
"""

import argparse
import hashlib
import json
from pathlib import Path

import graph_local
import numpy as np
import pandas as pd
from exp2_graph import DIMS, EDGE, PROMPT_VERSION, SCHEMA, SYSTEM, render
from graph_campaign import lh_pool

from ihl import graph_features as gf

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "exp2"
PREDS = ROOT / "outputs" / "preds"
PROMPT_VERSION_PATCH = PROMPT_VERSION + "-patch"

PATCH_NOTE = """

Patch mode. Each item comes with a DRAFT summary of its graph written by a small local model. The draft is
often wrong, most often about implied edges and their deniability, so read the post fresh and trust the
post, not the draft. Write edges, speakers, audience, context_notes and alternate_readings in full as
described above. For form and the dimensions, return under `changes` only the fields whose draft value
you disagree with, with your value; leave `changes` empty when the draft is right. Do not write a
description."""
SYSTEM_PATCH = SYSTEM + PATCH_NOTE

CHANGES = {"type": "object", "properties": {
    "form": SCHEMA["properties"]["items"]["items"]["properties"]["form"],
    **{k: v for k, v in DIMS["properties"].items() if k not in ("community_function", "rhetorical_frame")}},
    "additionalProperties": False}
KEEP_PATCH = ("id", "context_notes", "speakers", "audience", "edges", "alternate_readings", "changes", "confidence")
ITEM = SCHEMA["properties"]["items"]["items"]
SCHEMA_PATCH = {"type": "object", "properties": {"items": {"type": "array", "items": {
    "type": "object", "properties": {**{k: ITEM["properties"][k] for k in KEEP_PATCH if k != "changes"}, "changes": CHANGES},
    "required": list(KEEP_PATCH), "additionalProperties": False}}},
    "required": ["items"], "additionalProperties": False}

# the draft's units: one line each; every unit can be flipped by the injection
EDGE_UNITS = [f"edge:{k}" for k in gf.EDGE_TYPES]
CATEGORICAL = {"overtness": gf.OVERTNESS, "form": gf.FORMS, "confidence": gf.CONFIDENCE}


def levels_from_features(row: dict) -> dict:
    """A graph's 45 features (ihl.graph_features scale) as draft levels: edge units 0/1, ordinal level
    indices, categorical names, a hostile-edge count, alternate_reading 0/1."""
    d = {u: int(round(row[u])) for u in EDGE_UNITS}
    d["n_hostile_edges"] = int(round(row["n_hostile_edges"]))
    for k, scale in gf.ORDINAL.items():
        d[k] = int(round(row[k] * (len(scale) - 1)))
    for k, scale in CATEGORICAL.items():
        if k == "confidence":
            d[k] = scale[int(round(row["confidence"] * 2))]
        else:
            on = [v for v in scale if row.get(f"{k}:{v}", 0) >= 0.5]
            d[k] = on[0] if on else scale[-1]
    d["alternate_reading"] = int(round(row["alternate_reading"]))
    return d


def levels_from_prediction(row: pd.Series) -> dict:
    """The predictor's pred:/p: columns as draft levels (one-hot groups resolved to their likeliest member)."""
    d = {u: int(row[f"pred:{u}"]) for u in EDGE_UNITS}
    d["n_hostile_edges"] = int(row["pred:n_hostile_edges"])
    for k in gf.ORDINAL:
        d[k] = int(row[f"pred:{k}"])
    for k, scale in CATEGORICAL.items():
        if k == "confidence":
            d[k] = scale[int(row["pred:confidence"])]
        else:
            p1 = {v: (row[f"p:{k}:{v}"] if row[f"pred:{k}:{v}"] == 1 else 1 - row[f"p:{k}:{v}"]) for v in scale}
            d[k] = max(p1, key=p1.get)
    d["alternate_reading"] = int(row["pred:alternate_reading"])
    return d


def inject(levels: dict, rate: float, pid: str, seed: int = 0) -> tuple[dict, dict]:
    """Flip round(rate * 45) draft units at random (seeded by the post id); returns the draft and the flips."""
    rng = np.random.default_rng(int(hashlib.sha1(f"{seed}:{pid}".encode()).hexdigest()[:8], 16))
    units = EDGE_UNITS + ["n_hostile_edges", *gf.ORDINAL, *CATEGORICAL, "alternate_reading"]
    k = int(round(rate * 45))
    out, flips = dict(levels), {}
    for u in rng.choice(units, size=k, replace=False):
        old = levels[u]
        if u in EDGE_UNITS or u == "alternate_reading":
            new = 1 - old
        elif u == "n_hostile_edges":
            new = old + 1 if old == 0 else old - 1 if rng.random() < 0.5 else old + 1
        elif u in gf.ORDINAL:
            new = int(rng.choice([i for i in range(len(gf.ORDINAL[u])) if i != old]))
        else:
            new = str(rng.choice([v for v in CATEGORICAL[u] if v != old]))
        out[u], flips[u] = new, {"from": old, "to": new}
    return out, flips


def draft_text(d: dict) -> str:
    edges = [f"{t} {c.replace('implied_', 'implied, deniability ').replace('_', ' ')}"
             for t in gf.TARGET_TYPES for c in gf.CARRIED if d[f"edge:{t}:{c}"]]
    dims = "; ".join(f"{k}={gf.ORDINAL[k][d[k]]}" for k in gf.ORDINAL)
    return ("DRAFT (local model, may be wrong):\n"
            f"form: {d['form']}\n"
            f"hostile edges from the author, by target type and how carried: {'; '.join(edges) or 'none'}\n"
            f"number of hostile edges: {d['n_hostile_edges']}\n"
            f"overtness: {d['overtness']}; {dims}\n"
            f"confidence: {d['confidence']}; alternate readings: {'yes' if d['alternate_reading'] else 'none'}")


def render_patch(item):
    return render(item) + "\n" + draft_text(item["draft"])


def finish(parsed: dict, item: dict) -> dict:
    """Rebuild a v8-shaped record from the draft and the model's changes."""
    d, ch = item["draft"], parsed.get("changes") or {}
    dims = {k: gf.ORDINAL[k][d[k]] for k in gf.ORDINAL} | {"overtness": d["overtness"]}
    dims.update({k: v for k, v in ch.items() if k != "form"})
    dims["community_function"] = dims["rhetorical_frame"] = ""
    return {"id": parsed["id"], "context_notes": parsed["context_notes"], "speakers": parsed["speakers"],
            "audience": parsed["audience"], "form": ch.get("form", d["form"]), "edges": parsed["edges"],
            "alternate_readings": parsed["alternate_readings"], "dimensions": dims, "description": "",
            "confidence": parsed["confidence"],
            "_patch": {"draft": d, "changes": ch, "injected": item.get("injected", {}), "source": item["draft_source"]}}


def drafts(ids, how: str, reference: str, rate: float, seed: int):
    if how == "local":
        H = pd.read_parquet(PREDS / "graph_predict_holdout.parquet")
        missing = [i for i in ids if i not in H.index]
        if missing:
            raise SystemExit(f"{len(missing)} posts have no holdout prediction (the predictor saw them?): {missing[:3]}")
        return {i: (levels_from_prediction(H.loc[i]), {}) for i in ids}
    R = gf.load(DATA / reference)
    out = {}
    for i in ids:
        lv = levels_from_features(R.loc[i].to_dict())
        out[i] = inject(lv, rate, i, seed) if rate else (lv, {})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign", required=True)
    ap.add_argument("--from-campaign", required=True, help="reference campaign whose posts are re-graphed")
    ap.add_argument("--draft", choices=("local", "inject"), required=True)
    ap.add_argument("--error-rate", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default=graph_local.MODEL)
    ap.add_argument("--effort", choices=("low", "medium", "high"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    ids = sorted(p.stem for p in (DATA / args.from_campaign).glob("*.json"))
    items = lh_pool(ids)
    D = drafts([it["id"] for it in items], args.draft, args.from_campaign, args.error_rate, args.seed)
    for it in items:
        it["draft"], it["injected"] = D[it["id"]]
        it["draft_source"] = args.draft if args.draft == "local" else f"{args.from_campaign}+inject{args.error_rate}"
    if args.dry_run:
        print(render_patch(items[0]))
    base = {"model_id": args.model, "prompt_version": PROMPT_VERSION_PATCH, "effort": args.effort or "default",
            "seed": 0, "lane": "cli"}
    stats = graph_local.run(items, DATA / args.campaign, system=SYSTEM_PATCH, schema=SCHEMA_PATCH, render=render_patch,
                            keep=KEEP_PATCH, meta=lambda it: {**base, "split": it["split"]}, workers=args.workers,
                            model=args.model, extra_args=("--effort", args.effort) if args.effort else (),
                            limit=args.limit, dry_run=args.dry_run, finish=finish)
    print(json.dumps({**stats, "usage": graph_local.usage(DATA / args.campaign)}, indent=1))


if __name__ == "__main__":
    main()
