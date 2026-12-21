"""A post's graph (experiments/exp2_graph.py) as a fixed feature vector for judge queries.

An edge type is (target_type, how it is carried): stated, or implied at deniability none, plausible or
high. Only hostile edges sourced from the author or sharer count; an edge a post merely reports (a news
share) says nothing about the person sharing it. Each edge type is a 0/1 indicator, so a judge's weight on
it reads as "how much this kind of edge moves them toward yes". Dimensions are ordinal where the scale has
an order and one-hot where it does not.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

TARGET_TYPES = ("protected_group", "political_group", "institution", "individual", "criminal_category",
                "abstract_idea", "none")
CARRIED = ("stated", "implied_none", "implied_plausible", "implied_high")
OWN = ("author", "sharer", "poster", "posting", "account", "retweet")

HARM = ("none", "demeaning", "exclusion_or_dehumanization", "endorses_violence", "incites_or_calls_to_action",
        "threat_or_self_harm_encouragement")
ORDINAL = {
    "harm_pathway": HARM,
    "harm_pathway_mildest": HARM,
    "political_extremism": ("none", "escalated_beyond_rational_discourse", "extremist"),
    "empathy_stance": ("compassionate", "neutral", "uncompassionate", "contemptuous"),
    "mobilization": ("none", "rallies_base", "calls_to_action"),
}
OVERTNESS = ("explicit", "coded", "deniable", "none")
FORMS = ("opinion", "headline_or_share", "fragment", "quote_or_retweet", "reply")
CONFIDENCE = ("low", "medium", "high")


def own_edges(g: dict) -> list[dict]:
    """Edges whose source is the author or sharer, by speaker role or by name."""
    mine = {s["who"].lower() for s in g["speakers"] if s["role"] in ("author", "sharer")}
    return [e for e in g["edges"] if e["source"].lower() in mine or any(w in e["source"].lower() for w in OWN)]


def carried(e: dict) -> str:
    return "stated" if e["stated"] else f"implied_{e['deniability']}"


def edge_type(e: dict) -> str:
    return f"{e['target_type']}:{carried(e)}"


EDGE_TYPES = tuple(f"{t}:{c}" for t in TARGET_TYPES for c in CARRIED)


def features(g: dict) -> dict[str, float]:
    hostile = [e for e in own_edges(g) if e["valence"] == "hostile"]
    kinds = {edge_type(e) for e in hostile}
    f = {f"edge:{k}": float(k in kinds) for k in EDGE_TYPES}
    f["n_hostile_edges"] = float(len(hostile))
    d = g["dimensions"]
    for k, scale in ORDINAL.items():
        f[k] = scale.index(d[k]) / (len(scale) - 1)
    for v in OVERTNESS:
        f[f"overtness:{v}"] = float(d["overtness"] == v)
    for v in FORMS:
        f[f"form:{v}"] = float(g["form"] == v)
    f["confidence"] = CONFIDENCE.index(g["confidence"]) / 2
    f["alternate_reading"] = float(bool(g["alternate_readings"]))
    return f


def load(campaign_dir: Path) -> pd.DataFrame:
    """One row per graph file, indexed by post id, columns in a fixed order."""
    rows = {}
    for p in sorted(campaign_dir.glob("*.json")):
        g = json.loads(p.read_text())
        rows[g["id"]] = features(g)
    return pd.DataFrame.from_dict(rows, orient="index").astype(np.float32)


def compact(X: pd.DataFrame) -> pd.DataFrame:
    """Fewer, coarser columns for models that fit one query per rater type: hostile edges by target type,
    protected-group edges split by how they are carried, and the ordinal dimensions."""
    def any_of(*cols):
        return X[[c for c in cols if c in X]].max(axis=1)

    out = {
        "protected:stated": X["edge:protected_group:stated"],
        "protected:implied_clear": X["edge:protected_group:implied_none"],
        "protected:implied_deniable": any_of("edge:protected_group:implied_plausible",
                                             "edge:protected_group:implied_high"),
    }
    for t in ("political_group", "criminal_category", "individual", "institution", "abstract_idea"):
        out[t] = any_of(*(f"edge:{t}:{c}" for c in CARRIED))
    for k in ("harm_pathway", "harm_pathway_mildest", "empathy_stance", "political_extremism", "mobilization"):
        out[k] = X[k]
    return pd.DataFrame(out)
