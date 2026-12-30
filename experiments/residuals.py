"""Reading the residuals (NEXT.md "Reading the residuals", item 1): what the joint model gets wrong on Measuring Hate
Speech, on which comments, for which raters.

The joint model (ihl.joint) scores every rating as its own ordered-probit observation of one latent utility, so no
majority label exists anywhere in it. The comment-level residual is the observed yes share against the share the
model predicts for the comment's own raters (each vote's P(yes) with the comment's shared draw integrated out); the
per-rating residual is the vote's probability. Per comment the excess is its summed vote NLL above m H(k/m), the
entropy of the observed share: the nats the model loses on the comment beyond a model that knew the share and
nothing about who voted which way. It is zero when every vote is predicted at the share and equal to the whole NLL
on a unanimous comment.

mhs: the test comments of five seeds under three fitted arms (graph: rater_scalar+comment, Opus's edges and the
dimensions; graph+ft_text: ft_text+comment, the same with the fine-tuned backbone's residual; ft_text_only:
ft_text_only+comment, the residual alone), plus the graph arm read by the survey alone (the rater offsets zeroed)
for the rater side.
  (a) the ranking: Spearman of the predicted share with the observed, for the comment's raters and for the whole
      rater population, calibration by decile of the predicted share; the comments with the largest excess under the
      graph arm, pooled over seeds, with the text arms' excess beside (the residual closes the gap, or neither sees
      it) and the edges Opus drew;
  (b) the split: comments the model calls with confidence (predicted share under 0.1 or over 0.9) whose raters
      divide, comments predicted divided whose raters agree, their share of the total excess; and within each
      divided comment whether the votes are ordered by the model's P(yes), with and without the rater offsets;
  (c) the raters: the rater term's gain per test vote against the survey-only reading, by depth; the raters it
      hurts most and helps most.
--show prints the worst comments with their text for the writer to paraphrase (never saved; README, data rules).
A hand-written categories file (results/exp5/residuals_mhs_categories.json, comment id -> {category, note}) is
summarized when present: counts, excess carried, and how often the text residual closes the gap, by category.

    HF_HUB_OFFLINE=1 uv run python experiments/residuals.py mhs --seeds 5 --top 50 [--show]   -> results/exp5/residuals_mhs.json
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import finetune_residual as FR  # noqa: E402
import joint_rater_edges as J  # noqa: E402
from ihl import mhs  # noqa: E402
from ihl.device import pick_device  # noqa: E402

OUT_MHS = ROOT / "results" / "exp5" / "residuals_mhs.json"
CATEGORIES_MHS = ROOT / "results" / "exp5" / "residuals_mhs_categories.json"
CACHE_MHS = J.JOINT / "residuals_mhs_ratings.parquet"
NOTES = ROOT / "outputs" / "graphs" / "context_notes.parquet"
ARMS_MHS = {"graph": "rater_scalar+comment", "graph+ft_text": "ft_text+comment", "ft_text_only": "ft_text_only+comment"}
CARRIAGE = ["stated", "implied, deniability none", "implied, plausibly deniable", "implied, highly deniable"]
VALENCE = ["hostile", "supportive", "neutral"]
DEPTH_BINS = [(0, 5), (5, 10), (10, 15), (15, 10**9)]   # MHS raters have 2 to 24 training ratings
LINK_MIN = 50   # a comment with this many raters is one of the release's linking comments (rated by hundreds)


def entropy_nats(share):
    s = np.clip(np.asarray(share, float), 1e-12, 1 - 1e-12)
    h = -(s * np.log(s) + (1 - s) * np.log(1 - s))
    h[(share <= 0) | (share >= 1)] = 0.0
    return h


def nll_of(p, y):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def rating_p(model, d, idx, survey_only=False):
    """P(yes) of each rating in idx, the comment's draw integrated out; survey_only reads every rater from the survey
    columns alone (the fitted offsets eps_z and eps_b replaced by zero)."""
    ci, ri = d["rating_c"][idx], d["rating_r"][idx]
    kw = {}
    if survey_only:
        kw = {"eps_z": torch.zeros_like(model.eps_z) if getattr(model, "eps_z", None) is not None else None,
              "eps_b": torch.zeros_like(model.eps_b) if getattr(model, "eps_b", None) is not None else None}
    ps = []
    with torch.no_grad():
        for s in range(0, len(idx), 8192):
            c, r = ci[s: s + 8192], ri[s: s + 8192]
            ps.append(model.p_yes(model.utility(c, r, d, **kw), model.comment_s(c, d)))
    return torch.cat(ps).cpu().numpy()


def mhs_ratings(seeds, d, device):
    """One row per test rating per seed: its vote, P(yes) under each arm, the survey-only P(yes) of the graph arm, the
    graph arm's population share of its comment, the rater's depth; plus per-seed rater parameters."""
    frames, raters = [], []
    for seed in seeds:
        sp = J.rating_splits(d, seed)
        te = sp["te"]
        rc, rr = d["rating_c"][te].cpu().numpy(), d["rating_r"][te].cpu().numpy()
        tr_r = d["rating_r"][sp["tr"]].cpu().numpy()
        n_train = np.bincount(tr_r, minlength=len(d["rater_ids"]))
        yes_train = np.bincount(tr_r, weights=J.vote_y(d, d["items"][sp["tr"]]).cpu().numpy(), minlength=len(d["rater_ids"]))
        T = pd.DataFrame({"seed": seed, "c": rc, "r": rr, "n_train": n_train[rr], "level": d["items"][te, 0].cpu().numpy()})
        T["y"] = J.vote_y(d, d["items"][te]).cpu().numpy()
        for arm, name in ARMS_MHS.items():
            dd = FR.data_with(d, seed, device) if name.startswith("ft_") else d
            model, cfg, dd = J.load_checkpoint(J.JOINT / f"{name}_seed{seed}.pt", dd, device)
            T[f"p_{arm}"] = rating_p(model, dd, te)
            if arm == "graph":
                T["p_graph_survey"] = rating_p(model, dd, te, survey_only=True)
                te_c = np.unique(rc)
                pop = J.population_p_yes(model, dd, te_c, device)
                T["pop_graph"] = pd.Series(pop, index=te_c).reindex(rc).to_numpy()
                with torch.no_grad():
                    R = torch.arange(len(d["rater_ids"]), device=device)
                    z = model.rater_z(R, dd["demog"])[:, 0].cpu().numpy()
                    b = model.rater_b(R, dd["demog"]).cpu().numpy()
                raters.append(pd.DataFrame({"seed": seed, "r": np.arange(len(z)), "z": z, "b": b, "n_train": n_train,
                                            "yes_train": yes_train / np.maximum(1, n_train)}))
        print(f"seed {seed}: {len(T)} test ratings of {len(np.unique(rc))} comments", flush=True)
        frames.append(T)
    return pd.concat(frames, ignore_index=True), pd.concat(raters, ignore_index=True)


def per_comment(T, arms):
    for arm in arms:
        T[f"nll_{arm}"] = nll_of(T[f"p_{arm}"].to_numpy(), T.y.to_numpy())
    T["nll_graph_survey"] = nll_of(T.p_graph_survey.to_numpy(), T.y.to_numpy())
    g = T.groupby(["seed", "c"])
    C = g.agg(m=("y", "size"), k=("y", "sum"), n_unclear=("level", lambda s: int((s == 1).sum())), pop_graph=("pop_graph", "first"))
    C["share"] = C.k / C.m
    H = entropy_nats(C.share.to_numpy())
    for arm in list(arms) + ["graph_survey"]:
        if arm != "graph_survey":
            C[f"pred_{arm}"] = g[f"p_{arm}"].mean()
        C[f"nll_{arm}"] = g[f"nll_{arm}"].sum()
        C[f"excess_{arm}"] = C[f"nll_{arm}"] - C.m * H
    return C.reset_index()


def calibration(C, col, bins=10):
    q = pd.qcut(C[col], bins, labels=False, duplicates="drop")
    rows = []
    for i, s in C.groupby(q):
        rows.append({"decile": int(i), "n_comments": int(len(s)), "predicted": float(s[col].mean()), "observed": float(s.share.mean()),
                     "observed_votes": float(s.k.sum() / s.m.sum())})
    return rows


def within_comment_auc(T, C, col, min_m=5):
    """Mean AUC of the votes against P(yes) within each divided comment (0 < k < m, m >= min_m): does the model order
    the comment's own raters?"""
    keys = C[(C.k > 0) & (C.k < C.m) & (C.m >= min_m)][["seed", "c"]]
    sub = T.merge(keys, on=["seed", "c"])
    aucs = sub.groupby(["seed", "c"]).apply(lambda s: roc_auc_score(s.y, s[col]), include_groups=False)
    return {"n_comments": int(len(aucs)), "mean_auc": float(aucs.mean()), "share_above_half": float((aucs > 0.5).mean()),
            "share_below_half": float((aucs < 0.5).mean())}


def split_analysis(T, C, arms):
    """The split itself, for comments with at least 3 and at least 5 raters (most MHS comments have 3; the linking
    comments have hundreds): confident calls on divided comments, divisions predicted on unanimous ones, and whether
    the model orders the raters within a divided comment."""
    out = {}
    total = float(C.excess_graph.sum())
    for min_m in (3, 5):
        big = C[C.m >= min_m]
        conf = big[((big.pred_graph < 0.1) | (big.pred_graph > 0.9)) & (big.share >= 0.3) & (big.share <= 0.7)]
        div = big[(big.pred_graph >= 0.35) & (big.pred_graph <= 0.65) & ((big.share == 0) | (big.share == 1))]
        unan = big[(big.share == 0) | (big.share == 1)]
        divided = big[(big.share >= 0.3) & (big.share <= 0.7)]
        out[f"min_m_{min_m}"] = {
            "comments": int(len(big)), "divided_0.3_to_0.7": int(len(divided)), "unanimous": int(len(unan)),
            "confident_but_divided": {"n": int(len(conf)), "share_of_divided": float(len(conf) / max(1, len(divided))),
                                      "excess_graph": float(conf.excess_graph.sum()), "share_of_total_excess": float(conf.excess_graph.sum() / total),
                                      "excess_graph+ft_text": float(conf["excess_graph+ft_text"].sum())},
            "divided_predicted_but_unanimous": {"n": int(len(div)), "share_of_unanimous": float(len(div) / max(1, len(unan))),
                                                "excess_graph": float(div.excess_graph.sum()), "share_of_total_excess": float(div.excess_graph.sum() / total),
                                                "excess_graph+ft_text": float(div["excess_graph+ft_text"].sum())},
            "within_comment_auc": {a: within_comment_auc(T, C, f"p_{a}", min_m) for a in ("graph", "graph_survey", "graph+ft_text", "ft_text_only")}}
    # where does the excess sit: unanimous against divided comments, by the number of raters
    rows = []
    for name, s in (("unanimous", C[(C.share == 0) | (C.share == 1)]), ("divided", C[(C.share > 0) & (C.share < 1)])):
        rows.append({"comments": name, "n": int(len(s)), "ratings": int(s.m.sum()), "excess_graph": float(s.excess_graph.sum()),
                     "share_of_total_excess": float(s.excess_graph.sum() / total), "excess_per_rating": float(s.excess_graph.sum() / s.m.sum()),
                     **{f"excess_{a}": float(s[f"excess_{a}"].sum()) for a in arms if a != "graph"}})
    out["by_agreement"] = rows
    return out


def rater_analysis(T, Rt, ideo):
    T = T.copy()
    T["gain"] = T.nll_graph - T.nll_graph_survey          # negative: the fitted offsets help
    rows = []
    for lo, hi in DEPTH_BINS:
        s = T[(T.n_train >= lo) & (T.n_train < hi)]
        per_r = s.groupby(["seed", "r"]).gain.agg(["sum", "size"])
        per_r = per_r[per_r["size"] >= 3]
        rows.append({"bin": f"{lo}-{hi - 1}" if hi < 10**9 else f"{lo}+", "ratings": int(len(s)), "raters_3plus_test": int(len(per_r)),
                     "gain_per_vote": float(s.gain.mean()), "share_of_raters_hurt": float((per_r["sum"] > 0).mean())})
    per = T.groupby("r").agg(n_test=("gain", "size"), gain_sum=("gain", "sum"), gain_mean=("gain", "mean"), nll=("nll_graph", "mean"),
                             nll_survey=("nll_graph_survey", "mean"), yes=("y", "mean"), seeds=("seed", "nunique"))
    pr = Rt.groupby("r").agg(z=("z", "mean"), b=("b", "mean"), n_train=("n_train", "mean"), yes_train=("yes_train", "mean"))
    per = per.join(pr)
    per["ideology"] = [ideo[r] for r in per.index]
    per = per[per.n_test >= 5]

    def rows_of(s):
        return [{"rater_index": int(r), "ideology": x.ideology, "n_test": int(x.n_test), "n_train": float(x.n_train), "yes_test": float(x.yes),
                 "yes_train": float(x.yes_train), "z": float(x.z), "b": float(x.b), "gain_sum": float(x.gain_sum), "gain_per_vote": float(x.gain_mean),
                 "nll": float(x.nll), "nll_survey_only": float(x.nll_survey)} for r, x in s.iterrows()]
    return {"by_depth": rows, "raters_5plus_test": int(len(per)), "share_hurt": float((per.gain_sum > 0).mean()),
            "total_gain": float(T.gain.sum()), "gain_per_vote": float(T.gain.mean()),
            "hurt_most": rows_of(per.sort_values("gain_sum", ascending=False).head(20)),
            "helped_most": rows_of(per.sort_values("gain_sum").head(20))}


def hostile_protected(d, c, stated_only=False):
    """The inventory nodes of comment c's hostile edges toward a protected group (stated only, or any carriage)."""
    en, ec = d["edge_node"][c].cpu().numpy(), d["edge_cat"][c].cpu().numpy()
    out = set()
    for e in range(int((en > 0).sum())):
        if ec[e, 4:7].argmax() == 0 and ec[e, 7:].argmax() == 0 and (not stated_only or ec[e, :4].argmax() == 0):
            out.add(d["nodes"][en[e] - 1])
    return out


def by_target(C, d, arms, min_n=10):
    """Observed against predicted yes share by the protected-group node a comment's stated hostile edges point at
    (a comment with two such targets counts under both): where the pool's weights read a target too low or too high."""
    rows = []
    for _, x in C.iterrows():
        for node in hostile_protected(d, int(x.c), stated_only=True):
            rows.append({"node": node, "m": x.m, "k": x.k, **{f"pred_{a}": x[f"pred_{a}"] * x.m for a in arms}, **{f"excess_{a}": x[f"excess_{a}"] for a in arms}})
    R = pd.DataFrame(rows)
    g = R.groupby("node").agg(n=("m", "size"), ratings=("m", "sum"), k=("k", "sum"), **{f"pred_{a}": (f"pred_{a}", "sum") for a in arms},
                              **{f"excess_{a}": (f"excess_{a}", "sum") for a in arms})
    g = g[g.n >= min_n]
    out = []
    for node, x in g.iterrows():
        out.append({"node": node, "n_comment_seeds": int(x.n), "ratings": int(x.ratings), "observed": float(x.k / x.ratings),
                    **{f"predicted_{a}": float(x[f"pred_{a}"] / x.ratings) for a in arms},
                    **{f"excess_per_rating_{a}": float(x[f"excess_{a}"] / x.ratings) for a in arms}})
    return sorted(out, key=lambda r: r["predicted_graph"] - r["observed"])


def slur_note_cells(C, d, ids, arms):
    """Opus's context notes (outputs/graphs/context_notes.parquet: per post, the terms it glossed and what they mean)
    name a slur where the graph may draw no hostile edge: an in-group or reclaimed use. Cells: a slur in the notes and
    a hostile edge toward a protected group drawn; a slur in the notes and none drawn; no slur in the notes."""
    N = pd.read_parquet(NOTES)
    N = N[N.domain == "mhs"]
    text = (N.term.astype(str) + " " + N.means.astype(str)).str.lower()
    flagged = set(N[text.str.contains("slur") | text.str.contains("n-word")].id.astype(str))
    C = C.copy()
    C["slur_note"] = [str(ids[c]) in flagged for c in C.c]
    C["hostile_protected"] = [len(hostile_protected(d, int(c))) > 0 for c in C.c]
    total = float(C.excess_graph.sum())
    cells = [("slur noted, hostile edge toward a protected group drawn", C.slur_note & C.hostile_protected),
             ("slur noted, no hostile edge toward a protected group", C.slur_note & ~C.hostile_protected),
             ("no slur noted, hostile edge toward a protected group drawn", ~C.slur_note & C.hostile_protected),
             ("no slur noted, no hostile edge toward a protected group", ~C.slur_note & ~C.hostile_protected)]
    out = []
    for name, sel in cells:
        s = C[sel]
        out.append({"cell": name, "n_comment_seeds": int(len(s)), "ratings": int(s.m.sum()), "observed": float(s.k.sum() / max(1, s.m.sum())),
                    **{f"predicted_{a}": float((s[f"pred_{a}"] * s.m).sum() / max(1, s.m.sum())) for a in arms},
                    **{f"excess_per_rating_{a}": float(s[f"excess_{a}"].sum() / max(1, s.m.sum())) for a in arms},
                    "share_of_total_excess_graph": float(s.excess_graph.sum() / total),
                    "unanimous_yes": int(((s.share == 1)).sum()), "unanimous_no": int(((s.share == 0)).sum())})
    return out


def edges_of(d, E, c, cid):
    en, ec = d["edge_node"][c].cpu().numpy(), d["edge_cat"][c].cpu().numpy()
    rows = E[E.id.astype(str) == str(cid)].reset_index(drop=True)
    out = []
    for e in range(int((en > 0).sum())):
        row = rows.iloc[e] if e < len(rows) else None
        out.append({"node": d["nodes"][en[e] - 1], "relation": None if row is None else row.relation,
                    "target_type": J.TARGET_TYPES[int(ec[e, 7:].argmax())], "carriage": CARRIAGE[int(ec[e, :4].argmax())],
                    "valence": VALENCE[int(ec[e, 4:7].argmax())], "_target": None if row is None else row.target})
    return out


def top_comments(C, T, d, E, ids, top, kind):
    """kind "ordinary": comments with fewer than LINK_MIN raters ranked by excess per rating under the graph arm, pooled
    over the seeds that held them out (the list the writer reads); kind "linking": the comments with LINK_MIN or more
    raters, all of them, ranked by total excess, with the within-comment AUC of their votes."""
    sel = C[C.m < LINK_MIN] if kind == "ordinary" else C[C.m >= LINK_MIN]
    agg = sel.groupby("c").agg(seeds=("seed", "size"), m=("m", "first"), k=("k", "first"), n_unclear=("n_unclear", "first"), share=("share", "first"),
                               pred_graph=("pred_graph", "mean"), pred_pop_graph=("pop_graph", "mean"), **{f"pred_{a}": (f"pred_{a}", "mean") for a in ARMS_MHS if a != "graph"},
                               **{f"excess_{a}": (f"excess_{a}", "mean") for a in list(ARMS_MHS) + ["graph_survey"]})
    agg["excess_per_rating"] = agg.excess_graph / agg.m
    agg = agg.sort_values("excess_per_rating" if kind == "ordinary" else "excess_graph", ascending=False)
    if kind == "ordinary":
        agg = agg.head(top)
    rows = []
    for c, x in agg.iterrows():
        row = {"comment": str(ids[c]), "c": int(c), "seeds": int(x.seeds), "m": int(x.m), "k": int(x.k), "n_unclear": int(x.n_unclear), "share": float(x.share),
               "pred_graph": float(x.pred_graph), "pred_population_graph": float(x.pred_pop_graph), "pred_graph+ft_text": float(x["pred_graph+ft_text"]),
               "pred_ft_text_only": float(x.pred_ft_text_only), "excess_graph": float(x.excess_graph), "excess_per_rating_graph": float(x.excess_per_rating),
               "excess_graph_pooled": float(x.excess_graph * x.seeds),   # summed over the seeds that held the comment out, as the total is
               "excess_graph+ft_text": float(x["excess_graph+ft_text"]), "excess_ft_text_only": float(x.excess_ft_text_only),
               "excess_graph_survey_only": float(x.excess_graph_survey),
               "text_closes": bool(x["excess_graph+ft_text"] < 0.5 * x.excess_graph), "edges": edges_of(d, E, c, ids[c])}
        if kind == "linking":
            s = T[T.c == c]
            row["within_comment_auc"] = {a: float(np.mean([roc_auc_score(g.y, g[f"p_{a}"]) for _, g in s.groupby("seed") if 0 < g.y.mean() < 1] or [np.nan]))
                                         for a in ("graph", "graph_survey", "graph+ft_text", "ft_text_only")}
        rows.append(row)
    return rows


def show(rows, T, Rt, d, ideo, texts):
    """The writer's view: text, edges with their raw targets, and every rater's line. Printed, never saved."""
    for i, r in enumerate(rows):
        print(f"\n=== {i + 1}. comment {r['comment']}  votes {r['k']} yes ({r['n_unclear']} unclear) of {r['m']}  share {r['share']:.2f}  "
              f"pred graph {r['pred_graph']:.2f} (population {r['pred_population_graph']:.2f})  +ft_text {r['pred_graph+ft_text']:.2f}  text only {r['pred_ft_text_only']:.2f}")
        print(f"    excess graph {r['excess_graph']:.2f}  +ft_text {r['excess_graph+ft_text']:.2f}  text only {r['excess_ft_text_only']:.2f}  "
              f"survey-only reader {r['excess_graph_survey_only']:.2f}  {'TEXT CLOSES' if r['text_closes'] else 'neither sees it'}  (seeds {r['seeds']})")
        print(f"    TEXT: {texts.get(int(r['comment']), '(missing)')!r}")
        for e in r["edges"]:
            print(f"    edge: {e['relation']!r} -> {e['_target']!r} [{e['node']}; {e['target_type']}; {e['carriage']}; {e['valence']}]")
        s = T[T.c == r["c"]].sort_values(["seed", "p_graph"])
        seed0 = s.seed.min()
        s = s[s.seed == seed0].merge(Rt[Rt.seed == seed0][["r", "z", "b", "yes_train"]], on="r")
        if len(s) < LINK_MIN:
            for _, x in s.iterrows():
                print(f"    rater {int(x.r):5d} {ideo[int(x.r)]:>22s} train {int(x.n_train):3d} (yes {x.yes_train:.2f}) z {x.z:+.2f} b {x.b:+.2f}  "
                      f"p graph {x.p_graph:.2f} survey {x.p_graph_survey:.2f} +text {x['p_graph+ft_text']:.2f}  level {int(x.level)} {'YES' if x.y else 'no'}")
        else:   # a linking comment: the raters binned by axis position and by threshold, predicted against observed
            if "within_comment_auc" in r:
                print("    within-comment AUC " + "  ".join(f"{a} {v:.2f}" for a, v in r["within_comment_auc"].items()))
            for col in ("z", "b"):
                q = pd.qcut(s[col], 5, labels=False, duplicates="drop")
                g = s.groupby(q).agg(n=("y", "size"), lo=(col, "min"), hi=(col, "max"), p=("p_graph", "mean"), p_text=("p_graph+ft_text", "mean"), yes=("y", "mean"))
                print(f"    by {col}: " + " | ".join(f"[{x.lo:+.2f},{x.hi:+.2f}] n {int(x.n)} pred {x.p:.2f} (+text {x.p_text:.2f}) obs {x.yes:.2f}" for _, x in g.iterrows()))


def summarize_categories(rows, path):
    if not path.exists():
        return None
    cats = json.loads(path.read_text())
    R = pd.DataFrame(rows)
    R["category"] = R.comment.map(lambda c: cats.get(c, {}).get("category", "unread"))
    total = float(R.excess_graph_pooled.sum())
    out = []
    for cat, s in R.groupby("category"):
        out.append({"category": cat, "n": int(len(s)), "excess_graph": float(s.excess_graph_pooled.sum()), "share_of_listed_excess": float(s.excess_graph_pooled.sum() / total),
                    "text_closes": int(s.text_closes.sum()), "mean_share": float(s.share.mean()), "mean_pred_graph": float(s.pred_graph.mean()),
                    "unanimous": int(((s.share == 0) | (s.share == 1)).sum())})
    return sorted(out, key=lambda x: -x["excess_graph"])


def cmd_mhs(args):
    device = pick_device()
    d = J.load_data(device)
    seeds = list(range(args.seeds))
    # the cached per-rating table holds whatever seeds were computed so far; the seeds asked for are computed if missing
    # and the analysis runs on exactly those seeds
    raters_cache = CACHE_MHS.with_name("residuals_mhs_raters.parquet")
    T = pd.read_parquet(CACHE_MHS) if CACHE_MHS.exists() and not args.force else None
    Rt = pd.read_parquet(raters_cache) if T is not None else None
    missing = [s for s in seeds if T is None or s not in set(T.seed)]
    if missing:
        T2, R2 = mhs_ratings(missing, d, device)
        T = T2 if T is None else pd.concat([T, T2], ignore_index=True)
        Rt = R2 if Rt is None else pd.concat([Rt, R2], ignore_index=True)
        T.to_parquet(CACHE_MHS); Rt.to_parquet(raters_cache)
    T = T[T.seed.isin(seeds)].reset_index(drop=True)
    Rt = Rt[Rt.seed.isin(seeds)].reset_index(drop=True)
    print(f"rating table: {len(T)} rows over seeds {sorted(T.seed.unique().tolist())}")
    arms = list(ARMS_MHS)
    C = per_comment(T, arms)
    ids = np.array(d["ids"])
    ideo = J.ideology_of(d)
    E = pd.read_parquet(J.EDGES)
    E = E[(E.domain == "mhs") & E.own]
    total = {a: float(C[f"excess_{a}"].sum()) for a in arms + ["graph_survey"]}
    out = {"meta": {"protocol": "70/10/20 by comment (ihl.mhs.split), test comments with 3+ raters, five seeds pooled; P(yes) per vote with the comment's draw "
                              "integrated out; excess = summed vote NLL - m H(k/m)", "arms": ARMS_MHS, "seeds": seeds,
                    "n_comment_seeds": int(len(C)), "n_ratings": int(len(T)), "n_distinct_comments": int(C.c.nunique())},
           "excess_total": total, "excess_per_rating": {a: v / len(T) for a, v in total.items()},
           "nll_per_rating": {a: float(T[f"nll_{a}"].mean()) for a in arms + ["graph_survey"]},
           "ranking": {}, "split": split_analysis(T, C, arms), "raters": rater_analysis(T, Rt, ideo)}
    for a in arms:
        out["ranking"][a] = {"spearman_own_raters": float(spearmanr(C[f"pred_{a}"], C.share).correlation),
                             "pearson_own_raters": float(np.corrcoef(C[f"pred_{a}"], C.share)[0, 1]),
                             "calibration": calibration(C, f"pred_{a}")}
    out["ranking"]["graph_population"] = {"spearman": float(spearmanr(C.pop_graph, C.share).correlation), "calibration": calibration(C, "pop_graph")}
    out["ranking"]["graph_survey_only"] = {"spearman_own_raters": float(spearmanr(T.groupby(["seed", "c"]).p_graph_survey.mean().to_numpy(), C.share).correlation)}
    # where the excess sits: the linking comments (hundreds of raters each) against the ordinary ones
    link = C[C.m >= LINK_MIN]
    out["linking_vs_ordinary"] = [{"comments": name, "n_comment_seeds": int(len(s)), "n_distinct": int(s.c.nunique()), "ratings": int(s.m.sum()),
                                   **{f"excess_{a}": float(s[f"excess_{a}"].sum()) for a in arms + ["graph_survey"]},
                                   **{f"excess_per_rating_{a}": float(s[f"excess_{a}"].sum() / s.m.sum()) for a in arms + ["graph_survey"]},
                                   "share_of_total_excess_graph": float(s.excess_graph.sum() / total["graph"])}
                                  for name, s in (("linking", link), ("ordinary", C[C.m < LINK_MIN]))]

    def pack(rows):
        return [{k: v for k, v in r.items() if k != "edges"} | {"edges": [{k: v for k, v in e.items() if not k.startswith("_")} for e in r["edges"]]} for r in rows]
    rows = top_comments(C, T, d, E, ids, args.top, "ordinary")
    links = top_comments(C, T, d, E, ids, args.top, "linking")
    pooled = float(sum(r["excess_graph_pooled"] for r in rows))
    out["top"] = {"n": len(rows), "excess_graph_pooled": pooled, "share_of_total_excess": pooled / total["graph"],
                  "text_closes": int(sum(r["text_closes"] for r in rows)), "unanimous": int(sum((r["share"] in (0.0, 1.0)) for r in rows)),
                  "rows": pack(rows)}
    out["linking"] = {"n": len(links), "text_closes": int(sum(r["text_closes"] for r in links)), "rows": pack(links)}
    out["categories"] = summarize_categories(rows, CATEGORIES_MHS)
    out["by_target"] = by_target(C, d, arms)
    out["slur_notes"] = slur_note_cells(C, d, ids, arms)
    OUT_MHS.parent.mkdir(parents=True, exist_ok=True)
    OUT_MHS.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k not in ("top", "raters", "split")}, indent=1))
    print(json.dumps({k: v for k, v in out["split"].items()}, indent=1))
    print(json.dumps({k: v for k, v in out["raters"].items() if k in ("by_depth", "share_hurt", "total_gain", "gain_per_vote", "raters_5plus_test")}, indent=1))
    print(json.dumps({k: v for k, v in out["top"].items() if k != "rows"}, indent=1))
    print(pd.DataFrame(out["linking_vs_ordinary"]).round(4).to_string(index=False))
    print(pd.DataFrame(links)[["comment", "seeds", "m", "k", "share", "pred_graph", "pred_graph+ft_text", "excess_per_rating_graph", "excess_graph", "excess_graph+ft_text", "within_comment_auc"]].round(3).to_string(index=False))
    if out["categories"]:
        print(pd.DataFrame(out["categories"]).round(3).to_string(index=False))
    print(pd.DataFrame(out["by_target"]).round(3).to_string(index=False))
    print(pd.DataFrame(out["slur_notes"]).round(3).to_string(index=False))
    if args.show:
        texts = mhs.load_ratings().groupby("comment_id").text.first().to_dict()
        print("\n##### ORDINARY COMMENTS, by excess per rating")
        show(rows, T, Rt, d, ideo, texts)
        print("\n##### LINKING COMMENTS, by total excess")
        show(links, T, Rt, d, ideo, texts)
    print(f"wrote {OUT_MHS}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("mhs")
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--top", type=int, default=50)
    p.add_argument("--show", action="store_true", help="print the worst comments with their text (for paraphrase; never saved)")
    p.add_argument("--force", action="store_true")
    args = ap.parse_args()
    cmd_mhs(args)


if __name__ == "__main__":
    main()
