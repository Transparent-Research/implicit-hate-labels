"""The word-use edge, derived from what is already drawn (NEXT.md, "Labeling plan, best guess", step 0; "The word-use
edge", items 1 and 2), on MHS.

The residual lists put the largest single cost on a word the graph does not draw: a slur in a post whose act is
friendly (raters 0.69 yes, the graph arm 0.27; report/residuals.md section 3). No new labels: every input is on disk.

  word      Opus's context notes on the v8 graph (outputs/graphs/context_notes.parquet: term, means). A note is a word-use
            when its meaning names a slur (the residuals' test: "slur" or "n-word"), profanity, or a coded term.
  group     the network-label topic whose verbatim words contain the term, its node by the joint data's own node map;
            else the longest protected-group node named in the note's meaning; else other:<type>.
  use       from the network labels (data/exp2/network_labels_mhs, the given labelings): quoted when the voice is quoting or
            reporting or the term is in a quoted span; else the author's stance toward the matched topic, or toward the
            topics of the predicates whose words contain the term: hostile, friendly (supportive), neutral. When the
            term is in no topic or predicate (most often a slur as address or banter), the post's own stance: hostile
            if any toward a protected group or the in-group, friendly if any supportive, else neutral (use_from post).

Each word-use becomes an own edge beside the v8 edges (at most three a comment): the node of the group, no relation
phrase (a zero row), and categorical columns of its own (a word-use flag, the class, the use) after the 14 of an
ordinary edge, where it is stated, with the group's target type and no valence. Arms, five seeds, the reference's
config (rater_scalar+comment), scored on the same splits as its saved checkpoints:

    class       the word-use edges with their class, the use left out
    class+use   the word-use edges with class and use

The residual cells are read before and after: observed yes share against the mean predicted P(yes) of the votes cast,
per cell, and the paired vote NLL per test comment.

    uv run python experiments/word_use_edge.py derive
    uv run python experiments/word_use_edge.py fit
    uv run python experiments/word_use_edge.py report
    uv run python experiments/word_use_edge.py fit --base ft_text+comment --arms class+use   (beside the fine-tuned encoder)
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

import joint_rater_edges as J  # noqa: E402
from ihl.device import describe, pick_device  # noqa: E402

NOTES = ROOT / "outputs" / "graphs" / "context_notes.parquet"
NET = ROOT / "data" / "exp2" / "network_labels_mhs"
WORK = ROOT / "outputs" / "word_use"
DERIVED = WORK / "mhs_word_use.parquet"
OUT = ROOT / "results" / "exp6" / "word_use_edge.json"
REF = "rater_scalar+comment"
CLASSES = {"slur": r"slur|n-word", "profanity": r"profan|expletive|vulgar|obscen|swear|curse word|crude",
           "coded": r"dog ?whistle|coded|code word|euphemis|numeric code"}
USES = ("hostile", "friendly", "neutral", "quoted", "unknown")
W_MAX = 3
ARMS = ("class", "class+use")
BASES = (REF, "rater_scalar+text+comment", "ft_text+comment")    # graph only; with the frozen text residual; with the fine-tuned one


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", "", str(s).lower()).strip()


def contains(words, term) -> bool:
    t = norm(term)
    if len(t) < 3:
        return False
    return any(t in w or (len(w) >= 3 and w in t) for w in map(norm, words))


def note_class(term: str, means: str) -> str | None:
    text = f"{term} {means}".lower()
    for c, p in CLASSES.items():
        if re.search(p, text):
            return c
    return None


def derive_post(notes, net, node_of, group_nodes):
    """Word-use rows of one post: (class, use, node, target type)."""
    rows = []
    topics = {t["t"]: t for t in net.get("topics", [])} if net else {}
    stance = {}
    for s in (net or {}).get("stance", []):
        stance.setdefault(s["topic"], []).append(s["valence"])
    voice = (net or {}).get("voice") or {}
    for term, means in notes:
        cls = note_class(term, means)
        if cls is None:
            continue
        hit = [t for t in topics.values() if contains(t.get("words", []), term)]
        preds = [p for p in (net or {}).get("predicates", []) if contains(p.get("words", []) + p.get("modifier_words", []), term)]
        if net is None:
            use = "unknown"
        elif voice.get("mode") in ("quoting", "reporting") or contains(voice.get("quoted", []), term):
            use = "quoted"
        else:
            vals = [v for t in hit for v in stance.get(t["t"], [])]
            vals += [v for p in preds for a in p.get("args", []) for v in stance.get(a, [])]
            use = ("hostile" if "hostile" in vals else "friendly" if "supportive" in vals else "neutral" if vals
                   else "neutral" if (hit or preds) else "unknown")
        use_from = "term"
        if use == "unknown" and net is not None:
            # the term is in no topic or predicate (most often a slur as address or banter): the post's own stance
            types = {t["t"]: t.get("type") for t in topics.values()}
            post = [(s["valence"], types.get(s["topic"])) for s in net.get("stance", [])]
            use = ("hostile" if any(v == "hostile" and ty in ("protected_group", "ingroup") for v, ty in post)
                   else "friendly" if any(v == "supportive" for v, _ in post) else "neutral")
            use_from = "post"
        # the group the word names
        node, typ = None, "protected_group" if cls == "slur" else "none"
        for t in hit:
            ttype = t.get("type") if t.get("type") in J.TARGET_TYPES else None
            for key in (t.get("node"), t.get("name")):
                for ty in ([ttype] if ttype else []) + ["protected_group"]:
                    n = node_of.get((ty, J.clean(key)))
                    if n:
                        node, typ = n, ty
                        break
                if node:
                    break
            if node:
                break
        if node is None and cls == "slur":
            named = [g for g in group_nodes if re.search(rf"\b{re.escape(g)}\b", str(means).lower())]
            if named:
                node = max(named, key=len)
        rows.append({"cls": cls, "use": use, "use_from": use_from, "node": node or f"other:{typ}", "target_type": typ})
    return rows


def cmd_derive(args):
    d = torch.load(J.DATA, weights_only=False)
    node_of = {tuple(k.split("\t", 1)): v for k, v in d["node_of"].items()}
    nodes = set(d["nodes"])
    node_of = {k: v for k, v in node_of.items() if v in nodes}
    group_nodes = sorted({v for (t, _), v in node_of.items() if t == "protected_group" and not v.startswith("other:")})
    N = pd.read_parquet(NOTES)
    N = N[N.domain == "mhs"]
    by_id = {str(i): list(zip(g.term, g.means)) for i, g in N.groupby("id")}
    out, seen_net = [], 0
    for cid in d["ids"]:
        notes = by_id.get(cid)
        if not notes:
            continue
        p = NET / f"mhs_{cid}.json"
        net = json.loads(p.read_text()) if p.exists() else None
        seen_net += net is not None
        for r in derive_post(notes, net, node_of, group_nodes)[:W_MAX]:
            out.append({"id": cid, **r})
    D = pd.DataFrame(out)
    WORK.mkdir(parents=True, exist_ok=True)
    D.to_parquet(DERIVED)
    print(f"{len(D)} word-use edges on {D.id.nunique()} comments ({seen_net} of the noted comments have network labels)")
    print(pd.crosstab(D.cls, D.use).to_string())
    print(f"named node: {(~D.node.str.startswith('other:')).mean():.2f} of edges; slur edges on a named group "
          f"{(~D[D.cls == 'slur'].node.str.startswith('other:')).mean():.2f}")


def with_word_use(d, arm):
    """The joint data with the word-use edges appended to each comment's edges."""
    D = pd.read_parquet(DERIVED)
    pos = {c: k for k, c in enumerate(d["ids"])}
    node_index = {n: k + 1 for k, n in enumerate(d["nodes"])}
    n, e = d["edge_node"].shape
    n_cat0 = d["edge_cat"].shape[-1]
    extra = 1 + len(CLASSES) + len(USES)
    en = torch.zeros(n, e + W_MAX, dtype=d["edge_node"].dtype)
    er = torch.zeros(n, e + W_MAX, dtype=d["edge_rel"].dtype)
    ec = torch.zeros(n, e + W_MAX, n_cat0 + extra)
    en[:, :e], er[:, :e], ec[:, :e, :n_cat0] = d["edge_node"].cpu(), d["edge_rel"].cpu(), d["edge_cat"].cpu()
    zero_rel = d["rel"].shape[0]
    fill = Counter()
    for row in D.itertuples(index=False):
        k = pos[row.id]
        j = e + fill[k]; fill[k] += 1
        en[k, j] = node_index[row.node]
        er[k, j] = zero_rel
        ec[k, j, 0] = 1                                                    # stated
        ec[k, j, 7 + J.TARGET_TYPES.index(row.target_type)] = 1
        ec[k, j, n_cat0] = 1                                               # the word-use flag
        ec[k, j, n_cat0 + 1 + list(CLASSES).index(row.cls)] = 1
        if arm == "class+use":
            ec[k, j, n_cat0 + 1 + len(CLASSES) + USES.index(row.use)] = 1
    dev = d["x"].device
    lh = dict(d["lh"])
    lh["edge_cat"] = torch.cat([lh["edge_cat"], torch.zeros(*lh["edge_cat"].shape[:2], extra)], -1)
    return {**d, "edge_node": en.to(dev), "edge_rel": er.to(dev), "edge_cat": ec.to(dev),
            "rel": torch.cat([d["rel"], torch.zeros(1, d["rel"].shape[1], device=dev)]), "lh": lh}


def scores(model, dm, seed, cfg, device):
    """Per test comment vote NLL (votes together) and per test rating P(yes) (averaged over the comment draw)."""
    sp = J.rating_splits(dm, seed)
    with torch.no_grad():
        g = J.grouped_eval(model, dm, sp["te"], J.item_weights(cfg, device, dm["items"].shape[1]))
        te = torch.as_tensor(sp["te"], device=device)
        p = []
        for s in range(0, len(te), 16384):
            b = te[s: s + 16384]
            ci = dm["rating_c"][b]
            p.append(model.p_yes(model.utility(ci, dm["rating_r"][b], dm), model.comment_s(ci, dm)).cpu().numpy())
    return g["comments"], g["vote"] / g["counts"], np.asarray(sp["te"]), np.concatenate(p)


def save_scores(path, comments, nll, te, p):
    np.savez(path, comments=comments, nll=nll, te=te, p=p)


def base_config(base):
    if base == "ft_text+comment":
        import finetune_residual as FR
        return FR.CONFIGS[base]
    return J.CONFIGS[base]


def base_data(d, base, seed, device):
    """The base's data for a seed: the fine-tuned base reads that seed's fine-tuned encoder states as its text."""
    if base == "ft_text+comment":
        import finetune_residual as FR
        return FR.data_with(d, seed, device)
    return d


def npz(name, base, seed):
    return WORK / (f"{name}_seed{seed}.npz" if base == REF else f"{name}@{base}_seed{seed}.npz")


def cmd_fit(args):
    device = pick_device()
    d = J.load_data(device)
    base = args.base
    WORK.mkdir(parents=True, exist_ok=True)
    res = json.loads(OUT.read_text()) if OUT.exists() else {"meta": describe(device), "runs": {}}
    cfg = {**J.DEFAULTS, **base_config(base)}
    for seed in range(args.seeds):                                         # the base: its saved checkpoints, or refitted
        path = npz(base, base, seed)
        if path.exists():
            continue
        ckpt = J.JOINT / f"{base}_seed{seed}.pt"
        if ckpt.exists():
            model, cfg_r, dm = J.load_checkpoint(ckpt, base_data(d, base, seed, device), device)
            save_scores(path, *scores(model, dm, seed, cfg_r, device))
        else:
            dd = base_data(d, base, seed, device)
            model, r, _ = J.fit(cfg, dd, seed, device, lr=cfg["lr"], verbose=args.verbose)
            save_scores(path, *scores(model, dd, seed, cfg, device))
            res["runs"][f"{base}|{base}|{seed}"] = {"arm": "none", "base": base, "seed": seed, "cfg": cfg, **r}
            print(f"{base} (refitted) seed {seed}: test vote nll {r['test']['vote_nll']:.4f}", flush=True)
    for arm in args.arms.split(","):
        dw = with_word_use(d, arm)
        for seed in range(args.seeds):
            path = npz(arm, base, seed)
            if path.exists() and not args.force:
                continue
            dd = base_data(dw, base, seed, device)
            model, r, _ = J.fit(cfg, dd, seed, device, lr=cfg["lr"], verbose=args.verbose)
            save_scores(path, *scores(model, dd, seed, cfg, device))
            res["runs"][f"{arm}|{base}|{seed}" if base != REF else f"{arm}|{seed}"] = {"arm": arm, "base": base, "seed": seed, "cfg": cfg, **r}
            print(f"{arm} on {base} seed {seed}: test vote nll {r['test']['vote_nll']:.4f} rating auc {r['test']['rating_auc']:.4f} "
                  f"epoch {r['best_epoch']} ({r['minutes']} min)", flush=True)
            OUT.parent.mkdir(parents=True, exist_ok=True)
            OUT.write_text(json.dumps(res, indent=1, default=float))


def cells(d):
    """Per comment: slur noted (the residuals' test), any word-use edge, a hostile own edge toward a protected group."""
    N = pd.read_parquet(NOTES)
    N = N[N.domain == "mhs"]
    text = (N.term + " " + N.means).str.lower()
    slur = set(N[text.str.contains("slur") | text.str.contains("n-word")].id.astype(str))
    E = pd.read_parquet(J.EDGES)
    hp = set(E[(E.domain == "mhs") & E.own & (E.valence == "hostile") & (E.target_type == "protected_group")].id.astype(str))
    D = pd.read_parquet(DERIVED)
    use = D[D.cls == "slur"].groupby("id").use.agg(lambda s: "hostile" if "hostile" in set(s) else s.iloc[0])
    ids = pd.Index(d["ids"])
    return pd.DataFrame({"slur": ids.isin(list(slur)), "hostile_protected": ids.isin(list(hp)),
                         "slur_use": use.reindex(ids).fillna("").to_numpy()}, index=np.arange(len(ids)))


def cmd_report(args):
    d = torch.load(J.DATA, weights_only=False)
    C = cells(d)
    y_all = (d["items"][:, 0] >= 2).float().numpy()
    rc = d["rating_c"].numpy()
    base = args.base
    names = [base] + list(ARMS)
    S = {n: {s: np.load(npz(n, base, s)) for s in range(args.seeds) if npz(n, base, s).exists()} for n in names}
    names = [n for n in names if S[n]]
    arms = [n for n in ARMS if n in names]
    defs = [("slur noted, hostile edge toward a protected group drawn", C.slur & C.hostile_protected),
            ("slur noted, no hostile edge toward a protected group", C.slur & ~C.hostile_protected),
            ("  of which the slur's use is friendly", C.slur & ~C.hostile_protected & (C.slur_use == "friendly")),
            ("  of which neutral", C.slur & ~C.hostile_protected & (C.slur_use == "neutral")),
            ("  of which quoted", C.slur & ~C.hostile_protected & (C.slur_use == "quoted")),
            ("  of which hostile", C.slur & ~C.hostile_protected & (C.slur_use == "hostile")),
            ("no slur noted, hostile edge drawn", ~C.slur & C.hostile_protected),
            ("no slur noted, none drawn", ~C.slur & ~C.hostile_protected),
            ("all", C.slur | ~C.slur)]
    rows = []
    for name, sel in defs:
        sel = sel.to_numpy()
        row = {"cell": name}
        for n in names:
            obs, pred, nll, cm, votes = [], [], [], [], 0
            for s, z in S[n].items():
                m = sel[rc[z["te"]]]
                obs.append(y_all[z["te"]][m].mean()); pred.append(z["p"][m].mean()); votes = int(m.sum())
                k = sel[z["comments"]]
                nll.append(z["nll"][k].mean()); cm.append(int(k.sum()))
            if n == base:
                row.update({"test comments": cm[0] if cm else 0, "votes": votes, "observed": float(np.mean(obs))})
            row[f"{n} pred"] = float(np.mean(pred))
            row[f"{n} nll"] = float(np.mean(nll))
        rows.append(row)
    T = pd.DataFrame(rows)
    paired = {}
    for n in arms:
        common = [s for s in S[n] if s in S[base]]
        diffs = [pd.Series(S[n][s]["nll"], index=S[n][s]["comments"]) - pd.Series(S[base][s]["nll"], index=S[base][s]["comments"]) for s in common]
        paired[f"{n} minus {base}"] = {"all": J.pooled_paired_ci([x.dropna() for x in diffs])}
        for name, sel in defs[:2]:
            keep = set(np.flatnonzero(sel.to_numpy()))
            paired[f"{n} minus {base}"][name] = J.pooled_paired_ci([x[x.index.isin(keep)].dropna() for x in diffs])
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    res.setdefault("reports", {})[base] = {"cells": rows, "paired": paired}
    res.pop("report", None)
    OUT.write_text(json.dumps(res, indent=1, default=float))
    pd.set_option("display.width", 250)
    print(T.round(3).to_string(index=False))
    for k, v in paired.items():
        print(k)
        for c, ci in v.items():
            print(f"  {c:58} {ci['mean']:+.4f} [{ci['lo']:+.4f}, {ci['hi']:+.4f}]")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("derive").set_defaults(fn=cmd_derive)
    p = sub.add_parser("fit"); p.add_argument("--arms", default=",".join(ARMS)); p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--base", default=REF, choices=BASES)
    p.add_argument("--force", action="store_true"); p.add_argument("--verbose", action="store_true"); p.set_defaults(fn=cmd_fit)
    p = sub.add_parser("report"); p.add_argument("--seeds", type=int, default=5); p.add_argument("--base", default=REF, choices=BASES)
    p.set_defaults(fn=cmd_report)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
