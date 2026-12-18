"""Rank a graph campaign's posts for conversational review: the trickiest first.

Signals: an alternate reading, low (or medium) confidence, implied edges the author could deny, and a graph
that disagrees with the crowd label (a hostile edge toward a protected group on a not_hate post, or no hostile
edge on an implicit_hate post). Only edges sourced from the author or sharer count: an edge a post merely
reports (a news share) says nothing about the person sharing it.

Prints ids, strata and reasons, never post text (run it locally; posts are shown in review, not here):

    uv run python experiments/review_rank.py --campaign graph_v8_train_r2 --top 10
"""

import argparse
import json

from exp2_batch import DATA

from ihl import latent

OWN = ("author", "sharer", "poster", "posting", "account", "retweet")


def own_edges(g):
    """Edges whose source is the author or sharer, by speaker role or by name."""
    mine = {s["who"].lower() for s in g["speakers"] if s["role"] in ("author", "sharer")}
    return [e for e in g["edges"] if e["source"].lower() in mine or any(w in e["source"].lower() for w in OWN)]


def score(g, crowd_y):
    es, why, s = own_edges(g), [], 0
    if g["alternate_readings"]:
        s += 2
        why.append("alternate_reading")
    if g["confidence"] == "low":
        s += 2
        why.append("low_confidence")
    elif g["confidence"] == "medium":
        s += 1
    n = sum(1 for e in es if not e["stated"] and e["deniability"] in ("plausible", "high"))
    if n:
        s += 1
        why.append(f"deniable_implied_{n}")
    hostile = [e for e in es if e["valence"] == "hostile"]
    if crowd_y == 0 and any(e["target_type"] == "protected_group" for e in hostile):
        s += 2
        why.append("crowd_not_hate_but_hostile_to_protected")
    if crowd_y == 1 and not hostile:
        s += 2
        why.append("crowd_implicit_but_no_hostile_edge")
    return s, why


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign", required=True)
    ap.add_argument("--top", type=int, default=10)
    args = ap.parse_args()

    y = latent.load_binary().set_index("id").y
    draw = {p["id"]: p for p in json.loads((DATA / f"{args.campaign}_draw.json").read_text())["posts"]}
    ranked = []
    for f in sorted((DATA / args.campaign).glob("*.json")):
        g = json.loads(f.read_text())
        s, why = score(g, y[g["id"]])
        ranked.append((s, g["id"], draw[g["id"]]["stratum"], why))
    ranked.sort(key=lambda r: (-r[0], r[1]))
    for s, pid, stratum, why in ranked[: args.top]:
        print(f"{s}  {pid}  {stratum:16} {', '.join(why)}")


if __name__ == "__main__":
    main()
