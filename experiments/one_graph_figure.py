"""The worked figure of report/one-graph-many-readers.md: one Measuring Hate Speech comment, its graph, and two of
its raters read through the fitted joint model (ihl.joint; report/joint-rater-edges.md).

The utility of rater j on comment i is a sum over the comment's edges,

    u_ij = a . x_i + sum_e w(h_e) exp(z_j M h_e) + z_j . N x_i + b_j,

so the gap between two raters' utilities splits exactly into per-edge terms w(h_e) (f_je - f_j'e), a non-edge term
(z_j - z_j') . N x_i and the threshold difference b_j - b_j'. This script finds test comments (seed 0) whose raters
disagree, picks two raters of one comment far apart on the rater axis, and writes every term of that decomposition,
with the model's P(yes) for each (integrated over the comment's shared draw), the observed votes, the population
average and the comment's observed yes share. The comment's text is printed to the terminal for the writer to
paraphrase and never written to the results file (README, data rules).

    uv run python experiments/one_graph_figure.py --list                # candidate comments, ranked
    uv run python experiments/one_graph_figure.py --comment <id>        # the figure for one comment -> results/exp5/one_graph_figure.json
    uv run python experiments/one_graph_figure.py --corpus wikitalk --task attack --min-train 100 --list
    uv run python experiments/one_graph_figure.py --corpus wikitalk --task attack --min-train 100 --comment att_<rev> --out results/exp5/one_graph_figure_wt_attack.json
    uv run python experiments/one_graph_figure.py --comment <id> --seed <k> --out results/exp5/one_graph_figure_miss.json   # a residual-list miss (unanimous)

--corpus wikitalk reads outputs/joint_wikitalk (joint_wikitalk.py) with the worker's survey in place of ideology. A
unanimous comment (a residual-list miss) has no yes/no pair; the two raters shown are then the ones the model places
highest and lowest. report/figures/ holds the drawing (experiments/draw_figure.py).
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import joint_wikitalk as W  # noqa: E402
from joint_rater_edges import EDGES, JOINT, TARGET_TYPES, ideology_of, item_weights, load_checkpoint, load_data, rating_splits, vote_y  # noqa: E402
from residuals import survey_desc  # noqa: E402

OUT = ROOT / "results" / "exp5" / "one_graph_figure.json"
CARRIAGE_NAMES = ["stated", "implied, deniability none", "implied, plausibly deniable", "implied, highly deniable"]
VALENCE_NAMES = ["hostile", "supportive", "neutral"]


def rater_terms(model, d, ci, ri):
    """Every additive term of u_ij for the ratings (ci, ri), the edge terms per edge."""
    with torch.no_grad():
        u, parts = model.utility(ci, ri, d, return_parts=True)
        x = d["x"][ci]
        z = model.rater_z(ri, d["demog"])
        out = {"u": u, "a_x": model.a(x).squeeze(-1), "b": model.rater_b(ri, d["demog"]), "z": z,
               "zNx": (model.N(x) * z).sum(1) if z is not None else torch.zeros_like(u),
               "w": parts["w"], "factor": parts["factor"], "mask": parts["mask"], "s": model.comment_s(ci, d)}
        out["p"] = model.p_yes(u, out["s"])
    return out


def population_p(model, d, c):
    R = len(d["rater_ids"])
    raters = torch.arange(R)
    with torch.no_grad():
        z, b = model.rater_z(raters, d["demog"]), model.rater_b(raters, d["demog"])
        cc = torch.tensor([c])
        u = model.utility_grid(cc, z, b, d)
        return float(model.p_yes(u, model.comment_s(cc, d)[:, None].expand_as(u)).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="rater_scalar+comment")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--comment", default=None, help="MHS comment id")
    ap.add_argument("--min-train", type=int, default=10, help="training ratings a shown rater must have")
    ap.add_argument("--top", type=int, default=12)
    ap.add_argument("--corpus", default="mhs", choices=["mhs", "wikitalk"])
    ap.add_argument("--task", default="attack", help="wikitalk question")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    device = torch.device("cpu")
    out_path = Path(args.out) if args.out else OUT
    if args.corpus == "mhs":
        d = load_data(device)
        model, cfg, _ = load_checkpoint(JOINT / f"{args.config}_seed{args.seed}.pt", d, device)
        ideo = ideology_of(d)
        yes_from = 2
    else:
        d = W.load_data(args.task, device)
        model, cfg, d = load_checkpoint(W.WORK / f"{args.task}_{args.config}_seed{args.seed}.pt", d, device, prepare=lambda cfg: W.data_for(cfg, d, device))
        ideo = survey_desc(d)
        yes_from = d["yes_from"]
    sp = rating_splits(d, args.seed)
    rc, rr, items = d["rating_c"].numpy(), d["rating_r"].numpy(), d["items"].numpy()
    n_train = np.bincount(rr[sp["tr"]], minlength=len(d["rater_ids"]))
    yes_train = np.bincount(rr[sp["tr"]], weights=(items[sp["tr"], 0] >= yes_from), minlength=len(d["rater_ids"]))
    ids = np.array(d["ids"])
    te = sp["te"]
    te_c = np.unique(rc[te])
    en = d["edge_node"].numpy()
    ec = d["edge_cat"].numpy()

    if args.list or args.comment is None:
        rows = []
        for c in te_c:
            rows_c = te[rc[te] == c]
            m = len(rows_c)
            k = int((items[rows_c, 0] >= yes_from).sum())
            n_e = int((en[c] > 0).sum())
            if m < 5 or k == 0 or k == m or n_e < 3:
                continue
            kinds = {(int(ec[c, e, 4:7].argmax()), int(ec[c, e, 7:].argmax())) for e in range(n_e)}
            if len(kinds) < 2:
                continue
            ri = torch.as_tensor(rr[rows_c])
            ci = torch.full_like(ri, int(c))
            t = rater_terms(model, d, ci, ri)
            z = t["z"][:, 0].numpy()
            ok = n_train[rr[rows_c]] >= args.min_train
            y = items[rows_c, 0] >= yes_from
            best = None
            for a in np.flatnonzero(ok & y):
                for b in np.flatnonzero(ok & ~y):
                    gap = abs(z[a] - z[b])
                    edge_gap = float(((t["w"][a] * t["factor"][a] - t["w"][b] * t["factor"][b]) * t["mask"][a]).sum())
                    right = (t["p"][a] > t["p"][b]).item()
                    score = gap * (2 if right else 1) + abs(edge_gap)
                    if best is None or score > best[0]:
                        best = (score, int(rows_c[a]), int(rows_c[b]), gap, edge_gap, right)
            if best is None:
                continue
            rows.append({"comment": ids[c], "m": m, "k": k, "edges": n_e, "kinds": len(kinds), "z_gap": best[3], "edge_gap": best[4],
                         "order_right": best[5], "score": best[0]})
        T = pd.DataFrame(rows).sort_values("score", ascending=False)
        print(T.head(args.top).to_string(index=False))
        if args.comment is None:
            return

    c = int(np.flatnonzero(ids == str(args.comment))[0])
    assert c in te_c, "not a test comment of this seed"
    rows_c = te[rc[te] == c]
    ri = torch.as_tensor(rr[rows_c])
    ci = torch.full_like(ri, c)
    t = rater_terms(model, d, ci, ri)
    y = items[rows_c, 0] >= yes_from
    z = t["z"][:, 0].numpy()
    ok = n_train[rr[rows_c]] >= args.min_train
    if not ok.any():
        ok = np.ones_like(ok)
    p_np = t["p"].numpy()
    if y.all() or not y.any():
        # a unanimous comment (a residual-list miss): the raters the model places highest and lowest
        A, B = int(np.flatnonzero(ok)[p_np[ok].argmax()]), int(np.flatnonzero(ok)[p_np[ok].argmin()])
    else:
        # the pair: a yes-voter and a no-voter, far apart on the axis, the model ordering them the right way if it can
        pairs = [(abs(z[a] - z[b]) * (2 if p_np[a] > p_np[b] else 1), a, b) for a in np.flatnonzero(ok & y) for b in np.flatnonzero(ok & ~y)]
        if not pairs:
            pairs = [(abs(z[a] - z[b]) * (2 if p_np[a] > p_np[b] else 1), a, b) for a in np.flatnonzero(y) for b in np.flatnonzero(~y)]
        _, A, B = max(pairs)

    if args.corpus == "mhs":
        E = pd.read_parquet(EDGES)
        E = E[(E.domain == "mhs") & E.own & (E.id.astype(str) == str(args.comment))].reset_index(drop=True)
    else:
        _, E = W.graphs()
        E = E[E.own & (E.id.astype(str) == str(args.comment))].reset_index(drop=True)
        E["source"] = "author"
    n_e = int((en[c] > 0).sum())
    edges = []
    for e in range(n_e):
        row = E.iloc[e]
        edges.append({"source": row.source, "relation": row.relation, "target": row.target, "node": d["nodes"][en[c, e] - 1],
                      "target_type": TARGET_TYPES[int(ec[c, e, 7:].argmax())], "carriage": CARRIAGE_NAMES[int(ec[c, e, :4].argmax())],
                      "valence": VALENCE_NAMES[int(ec[c, e, 4:7].argmax())], "w": float(t["w"][A, e]),
                      "factor_A": float(t["factor"][A, e]), "factor_B": float(t["factor"][B, e]),
                      "term_A": float(t["w"][A, e] * t["factor"][A, e]), "term_B": float(t["w"][B, e] * t["factor"][B, e])})

    def rater(j):
        r = int(rr[rows_c[j]])
        return {"rater_index": r, "ideology": ideo[r], "n_train_ratings": int(n_train[r]), "train_yes_rate": float(yes_train[r] / max(1, n_train[r])),
                "z": float(z[j]), "b": float(t["b"][j]), "zNx": float(t["zNx"][j]), "edge_sum": float((t["w"][j] * t["factor"][j] * t["mask"][j]).sum()),
                "u": float(t["u"][j]), "p_yes": float(t["p"][j]), "hate_item": int(items[rows_c[j], 0]), "vote": bool(y[j])}

    with torch.no_grad():
        z_all = model.rater_z(torch.arange(len(d["rater_ids"])), d["demog"])[:, 0].numpy()
        b_all = model.rater_b(torch.arange(len(d["rater_ids"])), d["demog"]).numpy()
    out = {"config": args.config, "seed": args.seed, "corpus": args.corpus if args.corpus == "mhs" else f"wikitalk_{args.task}", "comment": str(args.comment), "m": int(len(rows_c)), "k": int(y.sum()),
           "x": {k_: float(v) for k_, v in zip(d["x_cols"], d["x"][c].numpy())}, "a_x": float(t["a_x"][0]), "s": float(t["s"][0]),
           "population_p_yes": population_p(model, d, c), "observed_yes_share": float(y.mean()),
           "rater_A": rater(A), "rater_B": rater(B), "edges": edges,
           "all_raters": [{"z": float(z[j]), "b": float(t["b"][j]), "p_yes": float(t["p"][j]), "vote": bool(y[j]), "n_train": int(n_train[rr[rows_c[j]]])}
                          for j in range(len(rows_c))],
           "axis_sd": float(z_all.std()), "threshold_sd": float(b_all.std()),
           "z_percentile_A": float((z_all < z[A]).mean()), "z_percentile_B": float((z_all < z[B]).mean()),
           "b_percentile_A": float((b_all < t["b"][A].item()).mean()), "b_percentile_B": float((b_all < t["b"][B].item()).mean())}
    # many readers of the one graph: the comment's raters binned by threshold and by axis position, predicted against observed
    R_ = pd.DataFrame(out["all_raters"])
    bins = {}
    for col in ("b", "z"):
        q = pd.qcut(R_[col], min(5, R_[col].nunique()), labels=False, duplicates="drop")
        g = R_.groupby(q)
        bins[col] = [{"bin": int(i), "n": int(len(s)), f"{col}_mean": float(s[col].mean()), "p_pred": float(s.p_yes.mean()), "yes_obs": float(s.vote.mean())}
                     for i, s in g]
    out["bins"] = bins
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=1))

    if args.corpus == "mhs":
        from ihl import mhs
        text = mhs.comments(mhs.load_ratings()).text.get(int(args.comment), "")
    else:
        from ihl import wikitalk
        text = wikitalk.comments(W.TASK_CORPUS[args.task]).text.get(d["rev_ids"][c], "")
    print(f"\ncomment {args.comment} (text for paraphrase only, not saved):\n  {text}\n")
    print(f"votes {out['k']} yes of {out['m']}; population P(yes) {out['population_p_yes']:.3f}; draw sd {out['s']:.2f}; a.x {out['a_x']:+.3f}")
    print(pd.DataFrame(edges)[["relation", "target", "node", "carriage", "valence", "target_type", "w", "factor_A", "factor_B", "term_A", "term_B"]].round(3).to_string(index=False))
    for name in ("rater_A", "rater_B"):
        r = out[name]
        print(f"{name}: {r['ideology']}, {r['n_train_ratings']} train ratings (yes rate {r['train_yes_rate']:.2f}); z {r['z']:+.3f} b {r['b']:+.3f} "
              f"edges {r['edge_sum']:+.3f} zNx {r['zNx']:+.3f} u {r['u']:+.3f} P(yes) {r['p_yes']:.3f} vote {'yes' if r['vote'] else 'no'} (item {r['hate_item']})")
    print(f"axis sd {out['axis_sd']:.3f} (A at pct {out['z_percentile_A']:.2f}, B {out['z_percentile_B']:.2f}); threshold sd {out['threshold_sd']:.3f} "
          f"(A pct {out['b_percentile_A']:.2f}, B {out['b_percentile_B']:.2f})")
    for col in ("b", "z"):
        print(f"raters binned by {col}:\n" + pd.DataFrame(bins[col]).round(3).to_string(index=False))
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
