"""Reading the residuals (NEXT.md "Reading the residuals", items 1 and 2): what the joint model gets wrong, on which
comments, for which raters, on Measuring Hate Speech and on Wikipedia Talk.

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
      rater population, calibration by decile of the predicted share; the ordinary comments (under 50 raters) with
      the largest excess per rating under the graph arm, pooled over seeds, with the text arms' excess beside (the
      residual closes the gap, or neither sees it) and the edges Opus drew; every linking comment (50 or more raters);
  (b) the split: comments the model calls with confidence (predicted share under 0.1 or over 0.9) whose raters
      divide, comments predicted divided whose raters agree, their share of the total excess; and within each
      divided comment whether the votes are ordered by the model's P(yes), with and without the rater offsets;
  (c) the raters: the rater term's gain per test vote against the survey-only reading, by depth; the raters it
      hurts most and helps most;
  (d) by target: observed against predicted share by the protected-group node of a comment's stated hostile edges;
  (e) the cell test from Opus's context notes: a slur glossed in the notes, with and without a hostile edge toward a
      protected group drawn.
wikitalk --task attack|toxicity: the same on outputs/joint_wikitalk (arms graph: rater_scalar+comment; graph_8d:
rater_8d+comment; no_rater: no_rater+comment; the graph arm from the survey alone), with the depth bins of the
corpus (under 20, 20 to 99, 100 or more training ratings) and, for the workers with 100 or more, their
worst-predicted test votes: what a threshold and one axis leave out at depth.
lh: the Latent Hatred miss list (item 3). On the 4,079 test posts every system has, the full edge reading
(outputs/preds/lh_edges_query_full_edges.npy, one shared reader fitted to the crowd's labels) against Opus told who
the judge is (data/exp2/opus_crowd_lh_test): the posts where their calls differ, which one the crowd sides with,
tabulated by the graph's carriage, deniability, target type and overtness and by the stage-2 implicit class; the
fifty posts where Opus is right and the edges most wrong, and the fifty the other way, with the edges and Opus's
direct label and target beside, for what Opus knew that is not an edge as drawn. Calls are at 0.5 and at each
system's own positive-label count (ties broken by post id).
--show prints the worst comments with their text for the writer to paraphrase (never saved; README, data rules).
Hand-written categories files (results/exp5/residuals_mhs_categories.json: comment id -> {category, note};
results/exp5/residuals_wikitalk_categories.json: {"comments": {task: {id: ...}}, "deep_votes": {task: {"id/worker": ...}}})
are summarized when present: counts and excess carried by category.

    HF_HUB_OFFLINE=1 uv run python experiments/residuals.py mhs --seeds 5 --top 50 [--show]                 -> results/exp5/residuals_mhs.json
    HF_HUB_OFFLINE=1 uv run python experiments/residuals.py wikitalk --task attack --seeds 5 --top 50 [--show] -> results/exp5/residuals_wikitalk.json
    uv run python experiments/residuals.py lh --top 50 [--show]                                                -> results/exp5/residuals_lh.json
"""

import argparse
import json
import os
import re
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
import joint_wikitalk as W  # noqa: E402
from ihl import latent, mhs, wikitalk  # noqa: E402
from ihl.device import pick_device  # noqa: E402

OUT_MHS = ROOT / "results" / "exp5" / "residuals_mhs.json"
OUT_WT = ROOT / "results" / "exp5" / "residuals_wikitalk.json"
OUT_LH = ROOT / "results" / "exp5" / "residuals_lh.json"
CATEGORIES_LH = ROOT / "results" / "exp5" / "residuals_lh_categories.json"
LH_PREDS = ROOT / "outputs" / "preds"
LH_CROWD_DIR = ROOT / "data" / "exp2" / "opus_crowd_lh_test"    # Opus told who the judge is (opus_direct.py --crowd)
LH_DIRECT_DIR = ROOT / "data" / "exp2" / "opus_direct_lh_test"  # Opus asked directly
CATEGORIES_MHS = ROOT / "results" / "exp5" / "residuals_mhs_categories.json"
CATEGORIES_WT = ROOT / "results" / "exp5" / "residuals_wikitalk_categories.json"
CACHE_MHS = J.JOINT / "residuals_mhs_ratings.parquet"
NOTES = ROOT / "outputs" / "graphs" / "context_notes.parquet"
ARMS_MHS = {"graph": "rater_scalar+comment", "graph+ft_text": "ft_text+comment", "ft_text_only": "ft_text_only+comment"}
ARMS_WT = {"graph": "rater_scalar+comment", "graph_8d": "rater_8d+comment", "no_rater": "no_rater+comment"}
CARRIAGE = ["stated", "implied, deniability none", "implied, plausibly deniable", "implied, highly deniable"]
VALENCE = ["hostile", "supportive", "neutral"]
DEPTH_BINS_MHS = [(0, 5), (5, 10), (10, 15), (15, 10**9)]   # MHS raters have 2 to 24 training ratings
DEPTH_BINS_WT = [(0, 20), (20, 100), (100, 10**9)]           # Wikipedia Talk: the corpus's depth bins (joint_wikitalk.cmd_depth)
LINK_MIN = 50   # a comment with this many raters is one of MHS's linking comments (rated by hundreds)
DEEP_MIN = 100  # a Wikipedia Talk worker with this many training ratings is deep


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


def rating_tables(seeds, d, device, arms, loader):
    """One row per test rating per seed: its vote and level, P(yes) under each arm, the survey-only P(yes) of the graph
    arm, the graph arm's population share of its comment, the rater's depth; plus per-seed rater parameters of the
    graph arm. loader(name, seed) -> (model, cfg, data as fitted on)."""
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
        for arm, name in arms.items():
            model, cfg, dd = loader(name, seed)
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


def cached_tables(cache, seeds, compute, force=False):
    """The per-rating table and the rater table for exactly the seeds asked for: the cache holds whatever seeds were
    computed so far, missing seeds are computed and appended."""
    raters_cache = cache.with_name(cache.name.replace("_ratings", "_raters"))
    T = pd.read_parquet(cache) if cache.exists() and not force else None
    Rt = pd.read_parquet(raters_cache) if T is not None else None
    missing = [s for s in seeds if T is None or s not in set(T.seed)]
    if missing:
        T2, R2 = compute(missing)
        T = T2 if T is None else pd.concat([T, T2], ignore_index=True)
        Rt = R2 if Rt is None else pd.concat([Rt, R2], ignore_index=True)
        T.to_parquet(cache); Rt.to_parquet(raters_cache)
    T = T[T.seed.isin(seeds)].reset_index(drop=True)
    Rt = Rt[Rt.seed.isin(seeds)].reset_index(drop=True)
    print(f"rating table: {len(T)} rows over seeds {sorted(T.seed.unique().tolist())}")
    return T, Rt


def per_comment(T, arms):
    for arm in arms:
        T[f"nll_{arm}"] = nll_of(T[f"p_{arm}"].to_numpy(), T.y.to_numpy())
    T["nll_graph_survey"] = nll_of(T.p_graph_survey.to_numpy(), T.y.to_numpy())
    g = T.groupby(["seed", "c"])
    C = g.agg(m=("y", "size"), k=("y", "sum"), n_unclear=("level", lambda s: int((s == 1).sum())), pop_graph=("pop_graph", "first"))
    C["share"] = C.k / C.m
    H = entropy_nats(C.share.to_numpy())
    for arm in list(arms) + ["graph_survey"]:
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


def split_analysis(T, C, arms, close_arm, min_ms=(3, 5)):
    """The split itself, for comments with at least min_m raters: confident calls on divided comments, divisions
    predicted on unanimous ones, and whether the model orders the raters within a divided comment."""
    out = {}
    total = float(C.excess_graph.sum())
    for min_m in min_ms:
        big = C[C.m >= min_m]
        conf = big[((big.pred_graph < 0.1) | (big.pred_graph > 0.9)) & (big.share >= 0.3) & (big.share <= 0.7)]
        div = big[(big.pred_graph >= 0.35) & (big.pred_graph <= 0.65) & ((big.share == 0) | (big.share == 1))]
        unan = big[(big.share == 0) | (big.share == 1)]
        divided = big[(big.share >= 0.3) & (big.share <= 0.7)]
        out[f"min_m_{min_m}"] = {
            "comments": int(len(big)), "divided_0.3_to_0.7": int(len(divided)), "unanimous": int(len(unan)),
            "confident_but_divided": {"n": int(len(conf)), "share_of_divided": float(len(conf) / max(1, len(divided))),
                                      "excess_graph": float(conf.excess_graph.sum()), "share_of_total_excess": float(conf.excess_graph.sum() / total),
                                      f"excess_{close_arm}": float(conf[f"excess_{close_arm}"].sum())},
            "divided_predicted_but_unanimous": {"n": int(len(div)), "share_of_unanimous": float(len(div) / max(1, len(unan))),
                                                "excess_graph": float(div.excess_graph.sum()), "share_of_total_excess": float(div.excess_graph.sum() / total),
                                                f"excess_{close_arm}": float(div[f"excess_{close_arm}"].sum())},
            "within_comment_auc": {a: within_comment_auc(T, C, f"p_{a}", min_m) for a in list(arms) + ["graph_survey"]}}
    # where does the excess sit: unanimous against divided comments
    rows = []
    for name, s in (("unanimous", C[(C.share == 0) | (C.share == 1)]), ("divided", C[(C.share > 0) & (C.share < 1)])):
        rows.append({"comments": name, "n": int(len(s)), "ratings": int(s.m.sum()), "excess_graph": float(s.excess_graph.sum()),
                     "share_of_total_excess": float(s.excess_graph.sum() / total), "excess_per_rating": float(s.excess_graph.sum() / s.m.sum()),
                     **{f"excess_{a}": float(s[f"excess_{a}"].sum()) for a in arms if a != "graph"}})
    out["by_agreement"] = rows
    return out


def rater_analysis(T, Rt, desc, bins, min_test=5):
    """The fitted offsets (eps_z, eps_b) against the survey-only reading, by depth, and the raters they hurt and help
    most. desc[r] describes rater r (ideology on MHS, the survey on Wikipedia Talk)."""
    T = T.copy()
    T["gain"] = T.nll_graph - T.nll_graph_survey          # negative: the fitted offsets help
    rows = []
    for lo, hi in bins:
        s = T[(T.n_train >= lo) & (T.n_train < hi)]
        per_r = s.groupby(["seed", "r"]).gain.agg(["sum", "size"])
        per_r = per_r[per_r["size"] >= 3]
        rows.append({"bin": f"{lo}-{hi - 1}" if hi < 10**9 else f"{lo}+", "ratings": int(len(s)), "raters_3plus_test": int(len(per_r)),
                     "gain_per_vote": float(s.gain.mean()) if len(s) else None, "share_of_raters_hurt": float((per_r["sum"] > 0).mean()) if len(per_r) else None})
    per = T.groupby("r").agg(n_test=("gain", "size"), gain_sum=("gain", "sum"), gain_mean=("gain", "mean"), nll=("nll_graph", "mean"),
                             nll_survey=("nll_graph_survey", "mean"), yes=("y", "mean"), seeds=("seed", "nunique"))
    pr = Rt.groupby("r").agg(z=("z", "mean"), b=("b", "mean"), n_train=("n_train", "mean"), yes_train=("yes_train", "mean"))
    per = per.join(pr)
    # how far the rater's votes follow the pool: AUC of their test votes against the graph arm's population share of the
    # comment (a rater who flags what the pool flags scores near 1; one whose yes votes fall on comments the pool reads as
    # benign scores near 0.5)
    per["auc_vs_pool"] = T.groupby("r").apply(lambda s: roc_auc_score(s.y, s.pop_graph) if 0 < s.y.mean() < 1 else np.nan, include_groups=False)
    per["desc"] = [desc[r] for r in per.index]
    per = per[per.n_test >= min_test]
    ok = per.dropna(subset=["auc_vs_pool"])
    agreement = {"corr_gain_per_vote_vs_auc": float(np.corrcoef(ok.gain_mean, ok.auc_vs_pool)[0, 1]) if len(ok) > 2 else None,
                 "share_hurt_by_auc_tercile": [{"tercile": int(t), "auc_range": [float(g.auc_vs_pool.min()), float(g.auc_vs_pool.max())], "n": int(len(g)),
                                                "share_hurt": float((g.gain_sum > 0).mean()), "gain_per_vote": float(g.gain_mean.mean())}
                                               for t, g in ok.groupby(pd.qcut(ok.auc_vs_pool, 3, labels=False, duplicates="drop"))]}

    def rows_of(s):
        return [{"rater_index": int(r), "rater": x.desc, "n_test": int(x.n_test), "n_train": float(x.n_train), "yes_test": float(x.yes),
                 "yes_train": float(x.yes_train), "z": float(x.z), "b": float(x.b), "gain_sum": float(x.gain_sum), "gain_per_vote": float(x.gain_mean),
                 "nll": float(x.nll), "nll_survey_only": float(x.nll_survey), "auc_vs_pool": float(x.auc_vs_pool)} for r, x in s.iterrows()]
    hurt, helped = per.sort_values("gain_sum", ascending=False).head(20), per.sort_values("gain_sum").head(20)
    return {"by_depth": rows, f"raters_{min_test}plus_test": int(len(per)), "share_hurt": float((per.gain_sum > 0).mean()),
            "total_gain": float(T.gain.sum()), "gain_per_vote": float(T.gain.mean()), "agreement_with_pool": agreement,
            "hurt_most": rows_of(hurt), "helped_most": rows_of(helped),
            "hurt_most_mean_auc_vs_pool": float(hurt.auc_vs_pool.mean()), "helped_most_mean_auc_vs_pool": float(helped.auc_vs_pool.mean())}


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
    if not rows:
        return []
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


def slur_note_cells(C, d, ids, arms, N):
    """Opus's context notes (per post, the terms it glossed and what they mean; N: id, term, means) name a slur where
    the graph may draw no hostile edge: an in-group or reclaimed use. Cells: a slur in the notes and a hostile edge
    toward a protected group drawn; a slur in the notes and none drawn; no slur in the notes."""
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


PROFANITY = re.compile(r"\b(f+u+c+k\w*|f\*+\w*|sh[i1]t\w*|ass(hole|es)?|dick\w*|cunt\w*|bitch\w*|bastard\w*|damn\w*|crap\w*|wtf|stfu|piss\w*|cock\w*|whore\w*|retard\w*|idiot\w*|moron\w*|stupid|suck\w*|loser\w*)\b", re.I)


def profanity_cells(C, d, ids, arms, texts):
    """Profanity or a common insult word in the text (a short pattern, applied in memory; the texts are never saved)
    against a hostile edge toward an individual (the addressee, another commenter, a named person) in the graph. Where
    the words are present and no such edge is drawn is where the raters' attack vote is lexical and the graph's is not."""
    C = C.copy()
    C["profane"] = [bool(PROFANITY.search(texts.get(str(ids[c]), ""))) for c in C.c]
    ind = {k for k, t in enumerate(J.TARGET_TYPES) if t == "individual"}
    C["hostile_individual"] = [bool(((d["edge_node"][int(c)] > 0).cpu().numpy() & (d["edge_cat"][int(c)][:, 4:7].argmax(1).cpu().numpy() == 0)
                                     & np.isin(d["edge_cat"][int(c)][:, 7:].argmax(1).cpu().numpy(), list(ind))).any()) for c in C.c]
    total = float(C.excess_graph.sum())
    out = []
    for name, sel in (("profanity, hostile edge toward an individual drawn", C.profane & C.hostile_individual),
                      ("profanity, no hostile edge toward an individual", C.profane & ~C.hostile_individual),
                      ("no profanity, hostile edge toward an individual drawn", ~C.profane & C.hostile_individual),
                      ("no profanity, no hostile edge toward an individual", ~C.profane & ~C.hostile_individual)):
        s = C[sel]
        out.append({"cell": name, "n_comment_seeds": int(len(s)), "ratings": int(s.m.sum()), "observed": float(s.k.sum() / max(1, s.m.sum())),
                    **{f"predicted_{a}": float((s[f"pred_{a}"] * s.m).sum() / max(1, s.m.sum())) for a in arms},
                    **{f"excess_per_rating_{a}": float(s[f"excess_{a}"].sum() / max(1, s.m.sum())) for a in arms},
                    "share_of_total_excess_graph": float(s.excess_graph.sum() / total), "unanimous_yes": int((s.share == 1).sum()), "unanimous_no": int((s.share == 0).sum())})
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


def top_comments(C, T, d, E, ids, arms, close_arm, top, kind):
    """kind "ordinary": comments with fewer than LINK_MIN raters ranked by excess per rating under the graph arm, pooled
    over the seeds that held them out (the list the writer reads); kind "linking": the comments with LINK_MIN or more
    raters, all of them, ranked by total excess, with the within-comment AUC of their votes. close_arm is the arm whose
    excess below half the graph's counts as closing the gap."""
    sel = C[C.m < LINK_MIN] if kind == "ordinary" else C[C.m >= LINK_MIN]
    if not len(sel):
        return []
    agg = sel.groupby("c").agg(seeds=("seed", "size"), m=("m", "first"), k=("k", "first"), n_unclear=("n_unclear", "first"), share=("share", "first"),
                               pred_pop_graph=("pop_graph", "mean"), **{f"pred_{a}": (f"pred_{a}", "mean") for a in arms},
                               **{f"excess_{a}": (f"excess_{a}", "mean") for a in list(arms) + ["graph_survey"]})
    agg["excess_per_rating"] = agg.excess_graph / agg.m
    agg = agg.sort_values("excess_per_rating" if kind == "ordinary" else "excess_graph", ascending=False)
    if kind == "ordinary":
        agg = agg.head(top)
    rows = []
    for c, x in agg.iterrows():
        row = {"comment": str(ids[c]), "c": int(c), "seeds": int(x.seeds), "m": int(x.m), "k": int(x.k), "n_unclear": int(x.n_unclear), "share": float(x.share),
               **{f"pred_{a}": float(x[f"pred_{a}"]) for a in arms}, "pred_population_graph": float(x.pred_pop_graph),
               **{f"excess_{a}": float(x[f"excess_{a}"]) for a in arms}, "excess_graph_survey_only": float(x.excess_graph_survey),
               "excess_per_rating_graph": float(x.excess_per_rating),
               "excess_graph_pooled": float(x.excess_graph * x.seeds),   # summed over the seeds that held the comment out, as the total is
               "closes": bool(x[f"excess_{close_arm}"] < 0.5 * x.excess_graph), "edges": edges_of(d, E, c, ids[c])}
        if kind == "linking":
            s = T[T.c == c]
            row["within_comment_auc"] = {a: float(np.mean([roc_auc_score(g.y, g[f"p_{a}"]) for _, g in s.groupby("seed") if 0 < g.y.mean() < 1] or [np.nan]))
                                         for a in list(arms) + ["graph_survey"]}
        rows.append(row)
    return rows


def votes_against_majority(T, bins):
    """By the rater's depth: the share of test votes cast against the majority of the comment's other raters, and the
    share of the graph arm's NLL those votes carry. A vote against the majority on a comment the pool reads one way is
    what no rater parameter predicts unless the rater is consistently contrary."""
    g = T.groupby(["seed", "c"]).y.agg(["sum", "size"])
    k_other = g["sum"].reindex(pd.MultiIndex.from_arrays([T.seed, T.c])).to_numpy() - T.y.to_numpy()
    m_other = g["size"].reindex(pd.MultiIndex.from_arrays([T.seed, T.c])).to_numpy() - 1
    other = k_other / np.maximum(1, m_other)
    against = ((T.y.to_numpy() == 1) & (other < 0.5)) | ((T.y.to_numpy() == 0) & (other > 0.5))
    rows = []
    for lo, hi in bins:
        sel = ((T.n_train >= lo) & (T.n_train < hi)).to_numpy()
        a, w = against & sel, ~against & sel
        rows.append({"bin": f"{lo}-{hi - 1}" if hi < 10**9 else f"{lo}+", "ratings": int(sel.sum()), "share_against_majority": float(against[sel].mean()),
                     "share_of_nll_graph": float(T.nll_graph.to_numpy()[a].sum() / max(1e-9, T.nll_graph.to_numpy()[sel].sum())),
                     "nll_per_vote_against": float(T.nll_graph.to_numpy()[a].mean()) if a.any() else None,
                     "nll_per_vote_with": float(T.nll_graph.to_numpy()[w].mean()) if w.any() else None,
                     "gain_per_vote_against": float((T.nll_graph - T.nll_graph_survey).to_numpy()[a].mean()) if a.any() else None,
                     "gain_per_vote_with": float((T.nll_graph - T.nll_graph_survey).to_numpy()[w].mean()) if w.any() else None})
    return rows


def deep_votes(T, Rt, d, ids, arms, min_train=DEEP_MIN, top=30):
    """The worst-predicted test votes of the deep workers under the graph arm, one per comment: the vote, its P(yes)
    under each arm and from the survey alone, the worker's parameters and training yes rate, the comment's share."""
    s = T[T.n_train >= min_train].copy()
    if not len(s):
        return []
    share = T.groupby(["seed", "c"]).y.agg(["mean", "size"])
    s = s.sort_values("nll_graph", ascending=False).drop_duplicates("c").head(top)
    rows = []
    for _, x in s.iterrows():
        rr = Rt[(Rt.seed == x.seed) & (Rt.r == x.r)].iloc[0]
        sh = share.loc[(x.seed, x.c)]
        rows.append({"comment": str(ids[int(x.c)]), "c": int(x.c), "seed": int(x.seed), "worker_index": int(x.r), "n_train": int(x.n_train),
                     "yes_train": float(rr.yes_train), "z": float(rr.z), "b": float(rr.b), "level": int(x.level), "vote": bool(x.y),
                     **{f"p_{a}": float(x[f"p_{a}"]) for a in arms}, "p_graph_survey": float(x.p_graph_survey), "nll_graph": float(x.nll_graph),
                     "comment_share": float(sh["mean"]), "comment_m": int(sh["size"])})
    return rows


def show(rows, T, Rt, d, desc, texts, arms, close_arm):
    """The writer's view: text, edges with their raw targets, and every rater's line. Printed, never saved."""
    for i, r in enumerate(rows):
        preds = "  ".join(f"{a} {r[f'pred_{a}']:.2f}" for a in arms)
        exc = "  ".join(f"{a} {r[f'excess_{a}']:.2f}" for a in arms)
        print(f"\n=== {i + 1}. comment {r['comment']}  votes {r['k']} yes ({r['n_unclear']} at level 1) of {r['m']}  share {r['share']:.2f}  pred {preds}  (population {r['pred_population_graph']:.2f})")
        print(f"    excess {exc}  survey-only reader {r['excess_graph_survey_only']:.2f}  {close_arm.upper() + ' CLOSES' if r['closes'] else 'not closed'}  (seeds {r['seeds']})")
        print(f"    TEXT: {texts.get(r['comment'], '(missing)')!r}")
        for e in r["edges"]:
            print(f"    edge: {e['relation']!r} -> {e['_target']!r} [{e['node']}; {e['target_type']}; {e['carriage']}; {e['valence']}]")
        s = T[T.c == r["c"]].sort_values(["seed", "p_graph"])
        seed0 = s.seed.min()
        s = s[s.seed == seed0].merge(Rt[Rt.seed == seed0][["r", "z", "b", "yes_train"]], on="r")
        if len(s) < LINK_MIN:
            for _, x in s.iterrows():
                ps = " ".join(f"{a} {x[f'p_{a}']:.2f}" for a in arms)
                print(f"    rater {int(x.r):5d} {desc[int(x.r)]:>40s} train {int(x.n_train):3d} (yes {x.yes_train:.2f}) z {x.z:+.2f} b {x.b:+.2f}  "
                      f"p {ps} survey {x.p_graph_survey:.2f}  level {int(x.level)} {'YES' if x.y else 'no'}")
        else:   # a linking comment: the raters binned by axis position and by threshold, predicted against observed
            if "within_comment_auc" in r:
                print("    within-comment AUC " + "  ".join(f"{a} {v:.2f}" for a, v in r["within_comment_auc"].items()))
            for col in ("z", "b"):
                q = pd.qcut(s[col], 5, labels=False, duplicates="drop")
                g = s.groupby(q).agg(n=("y", "size"), lo=(col, "min"), hi=(col, "max"), p=("p_graph", "mean"), p2=(f"p_{close_arm}", "mean"), yes=("y", "mean"))
                print(f"    by {col}: " + " | ".join(f"[{x.lo:+.2f},{x.hi:+.2f}] n {int(x.n)} pred {x.p:.2f} ({close_arm} {x.p2:.2f}) obs {x.yes:.2f}" for _, x in g.iterrows()))


def show_deep(rows, d, E, ids, desc, texts, arms):
    for i, r in enumerate(rows):
        ps = " ".join(f"{a} {r[f'p_{a}']:.2f}" for a in arms)
        print(f"\n=== deep {i + 1}. comment {r['comment']} seed {r['seed']}  worker {r['worker_index']} {desc[r['worker_index']]}  train {r['n_train']} (yes {r['yes_train']:.2f}) "
              f"z {r['z']:+.2f} b {r['b']:+.2f}  vote {'YES' if r['vote'] else 'no'} (level {r['level']})  p {ps} survey {r['p_graph_survey']:.2f}  nll {r['nll_graph']:.2f}  "
              f"comment share {r['comment_share']:.2f} of {r['comment_m']}")
        print(f"    TEXT: {texts.get(r['comment'], '(missing)')!r}")
        for e in edges_of(d, E, r["c"], ids[r["c"]]):
            print(f"    edge: {e['relation']!r} -> {e['_target']!r} [{e['node']}; {e['target_type']}; {e['carriage']}; {e['valence']}]")


def summarize_categories(rows, cats, key=lambda r: r["comment"]):
    """Counts and excess by hand category over the listed rows (cats: key -> {category, note})."""
    if cats is None or not rows:
        return None
    R = pd.DataFrame(rows)
    R["category"] = [cats.get(key(r), {}).get("category", "unread") for r in rows]
    weight = "excess_graph_pooled" if "excess_graph_pooled" in R else "nll_graph"
    total = float(R[weight].sum())
    out = []
    for cat, s in R.groupby("category"):
        row = {"category": cat, "n": int(len(s)), "excess_graph": float(s[weight].sum()), "share_of_listed_excess": float(s[weight].sum() / total)}
        if "closes" in s:
            row.update({"closes": int(s.closes.sum()), "mean_share": float(s.share.mean()), "mean_pred_graph": float(s.pred_graph.mean()),
                        "unanimous": int(((s.share == 0) | (s.share == 1)).sum())})
        out.append(row)
    return sorted(out, key=lambda x: -x["excess_graph"])


def pack(rows):
    return [{k: v for k, v in r.items() if k != "edges"} | ({"edges": [{k: v for k, v in e.items() if not k.startswith("_")} for e in r["edges"]]} if "edges" in r else {})
            for r in rows]


def analysis(T, Rt, d, ids, E, N, arms, close_arm, desc, bins, top, cats_comments, meta, texts=None):
    """Everything but the printing, for one corpus. texts (id -> text), when given, feed the profanity cells and nothing else."""
    arms = list(arms)
    C = per_comment(T, arms)
    total = {a: float(C[f"excess_{a}"].sum()) for a in arms + ["graph_survey"]}
    out = {"meta": {**meta, "arms": arms, "n_comment_seeds": int(len(C)), "n_ratings": int(len(T)), "n_distinct_comments": int(C.c.nunique()),
                    "ratings_per_comment": {"median": float(C.m.median()), "mean": float(C.m.mean()), "max": int(C.m.max())}},
           "excess_total": total, "excess_per_rating": {a: v / len(T) for a, v in total.items()},
           "nll_per_rating": {a: float(T[f"nll_{a}"].mean()) for a in arms + ["graph_survey"]},
           "ranking": {}, "split": split_analysis(T, C, arms, close_arm), "raters": rater_analysis(T, Rt, desc, bins),
           "votes_against_majority": votes_against_majority(T, bins)}
    for a in arms:
        out["ranking"][a] = {"spearman_own_raters": float(spearmanr(C[f"pred_{a}"], C.share).correlation),
                             "pearson_own_raters": float(np.corrcoef(C[f"pred_{a}"], C.share)[0, 1]), "calibration": calibration(C, f"pred_{a}")}
    out["ranking"]["graph_population"] = {"spearman": float(spearmanr(C.pop_graph, C.share).correlation), "calibration": calibration(C, "pop_graph")}
    out["ranking"]["graph_survey_only"] = {"spearman_own_raters": float(spearmanr(C.pred_graph_survey, C.share).correlation)}
    link = C[C.m >= LINK_MIN]
    out["linking_vs_ordinary"] = [{"comments": name, "n_comment_seeds": int(len(s)), "n_distinct": int(s.c.nunique()), "ratings": int(s.m.sum()),
                                   **{f"excess_{a}": float(s[f"excess_{a}"].sum()) for a in arms + ["graph_survey"]},
                                   **{f"excess_per_rating_{a}": float(s[f"excess_{a}"].sum() / max(1, s.m.sum())) for a in arms + ["graph_survey"]},
                                   "share_of_total_excess_graph": float(s.excess_graph.sum() / total["graph"])}
                                  for name, s in (("linking", link), ("ordinary", C[C.m < LINK_MIN]))]
    rows = top_comments(C, T, d, E, ids, arms, close_arm, top, "ordinary")
    links = top_comments(C, T, d, E, ids, arms, close_arm, top, "linking")
    pooled = float(sum(r["excess_graph_pooled"] for r in rows))
    out["top"] = {"n": len(rows), "excess_graph_pooled": pooled, "share_of_total_excess": pooled / total["graph"], "closes": int(sum(r["closes"] for r in rows)),
                  "close_arm": close_arm, "unanimous": int(sum((r["share"] in (0.0, 1.0)) for r in rows)), "rows": pack(rows)}
    out["linking"] = {"n": len(links), "closes": int(sum(r["closes"] for r in links)), "rows": pack(links)}
    out["categories"] = summarize_categories(rows, cats_comments)
    out["by_target"] = by_target(C, d, arms)
    out["slur_notes"] = slur_note_cells(C, d, ids, arms, N)
    if texts is not None:
        out["profanity_cells"] = profanity_cells(C, d, ids, arms, texts)
    return out, rows, links


def print_summary(out, arms):
    print(json.dumps({k: v for k, v in out.items() if k in ("meta", "excess_total", "excess_per_rating", "nll_per_rating")}, indent=1))
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "calibration"} for k, v in out["ranking"].items()}, indent=1))
    print(json.dumps(out["split"], indent=1))
    print(json.dumps({k: v for k, v in out["raters"].items() if k not in ("hurt_most", "helped_most")}, indent=1))
    print(json.dumps({k: v for k, v in out["top"].items() if k != "rows"}, indent=1))
    print(pd.DataFrame(out["linking_vs_ordinary"]).round(4).to_string(index=False))
    if out["linking"]["rows"]:
        print(pd.DataFrame(out["linking"]["rows"])[["comment", "seeds", "m", "k", "share"] + [f"pred_{a}" for a in arms] + ["excess_per_rating_graph", "excess_graph", "within_comment_auc"]].round(3).to_string(index=False))
    if out["categories"]:
        print(pd.DataFrame(out["categories"]).round(3).to_string(index=False))
    if out["by_target"]:
        print(pd.DataFrame(out["by_target"]).round(3).to_string(index=False))
    print(pd.DataFrame(out["slur_notes"]).round(3).to_string(index=False))
    if "profanity_cells" in out:
        print(pd.DataFrame(out["profanity_cells"]).round(3).to_string(index=False))
    print(pd.DataFrame(out["votes_against_majority"]).round(4).to_string(index=False))
    print(json.dumps(out["raters"]["agreement_with_pool"], indent=1), out["raters"]["hurt_most_mean_auc_vs_pool"], out["raters"]["helped_most_mean_auc_vs_pool"])


# -------------------------------------------------------------------------------------------------------------- mhs

def cmd_mhs(args):
    device = pick_device()
    d = J.load_data(device)
    seeds = list(range(args.seeds))

    def loader(name, seed):
        dd = FR.data_with(d, seed, device) if name.startswith("ft_") else d
        return J.load_checkpoint(J.JOINT / f"{name}_seed{seed}.pt", dd, device)
    T, Rt = cached_tables(CACHE_MHS, seeds, lambda s: rating_tables(s, d, device, ARMS_MHS, loader), args.force)
    ids = np.array(d["ids"])
    desc = J.ideology_of(d)
    E = pd.read_parquet(J.EDGES)
    E = E[(E.domain == "mhs") & E.own]
    N = pd.read_parquet(NOTES)
    N = N[N.domain == "mhs"]
    cats = json.loads(CATEGORIES_MHS.read_text()) if CATEGORIES_MHS.exists() else None
    meta = {"protocol": "70/10/20 by comment (ihl.mhs.split), test comments with 3+ raters, five seeds pooled; P(yes) per vote with the comment's draw "
                        "integrated out; excess = summed vote NLL - m H(k/m)", "arm_configs": ARMS_MHS, "seeds": seeds}
    texts = {str(k): v for k, v in mhs.load_ratings().groupby("comment_id").text.first().items()}
    out, rows, links = analysis(T, Rt, d, ids, E, N, ARMS_MHS, "graph+ft_text", desc, DEPTH_BINS_MHS, args.top, cats, meta, texts)
    OUT_MHS.parent.mkdir(parents=True, exist_ok=True)
    OUT_MHS.write_text(json.dumps(out, indent=1))
    print_summary(out, list(ARMS_MHS))
    if args.show:
        print("\n##### ORDINARY COMMENTS, by excess per rating")
        show(rows, T, Rt, d, desc, texts, list(ARMS_MHS), "graph+ft_text")
        print("\n##### LINKING COMMENTS, by total excess")
        show(links, T, Rt, d, desc, texts, list(ARMS_MHS), "graph+ft_text")
    print(f"wrote {OUT_MHS}")


# --------------------------------------------------------------------------------------------------------- wikitalk

def survey_desc(d):
    """A worker's survey in words: the set columns of gender, English first language, age group, education."""
    D = d["demog"].cpu().numpy()
    cols = d["demog_cols"]
    out = []
    for row in D:
        if row[-1] > 0:
            out.append("no survey"); continue
        parts = []
        for c, v in zip(cols, row):
            if v > 0 and ":" in c:
                k, val = c.split(":", 1)
                parts.append({"english_first_language": "en " + ("yes" if val.startswith("1") else "no")}.get(k, val))
        out.append(", ".join(parts))
    return out


def wikitalk_notes():
    rows = []
    for p in sorted(W.CAMPAIGN.glob("*.json")):
        g = json.loads(p.read_text())
        for n in g.get("context_notes") or []:
            rows.append({"id": str(g["id"]), "term": n.get("term", ""), "means": n.get("means", "")})
    return pd.DataFrame(rows, columns=["id", "term", "means"])


def cmd_wikitalk(args):
    device = pick_device()
    d = W.load_data(args.task, device)
    seeds = list(range(args.seeds))
    cache = W.WORK / f"residuals_{args.task}_ratings.parquet"

    def loader(name, seed):
        return J.load_checkpoint(W.WORK / f"{args.task}_{name}_seed{seed}.pt", d, device, prepare=lambda cfg: W.data_for(cfg, d, device))
    T, Rt = cached_tables(cache, seeds, lambda s: rating_tables(s, d, device, ARMS_WT, loader), args.force)
    ids = np.array(d["ids"])
    desc = survey_desc(d)
    _, E = W.graphs()
    E = E[E.own]
    N = wikitalk_notes()
    cats_all = json.loads(CATEGORIES_WT.read_text()) if CATEGORIES_WT.exists() else {}
    meta = {"task": args.task, "protocol": "70/10/20 by comment, test comments with 3+ raters, five seeds pooled; P(yes) per vote with the comment's draw "
                                          "integrated out; excess = summed vote NLL - m H(k/m); priors per task as in joint_wikitalk.json", "arm_configs": ARMS_WT, "seeds": seeds}
    Ct = wikitalk.comments(W.TASK_CORPUS[args.task])
    texts = {gid: Ct.text.get(rev, "(missing)") for gid, rev in zip(d["ids"], d["rev_ids"])}
    out, rows, links = analysis(T, Rt, d, ids, E, N, ARMS_WT, "graph_8d", desc, DEPTH_BINS_WT, args.top, cats_all.get("comments", {}).get(args.task), meta, texts)
    deep = deep_votes(T, Rt, d, ids, list(ARMS_WT), top=args.top)
    # a worst vote cast against the majority of the comment's other raters is a lapse no rater parameter predicts
    against = sum(1 for r in deep if (r["vote"] and (r["comment_share"] * r["comment_m"] - 1) / max(1, r["comment_m"] - 1) < 0.5)
                  or (not r["vote"] and r["comment_share"] * r["comment_m"] / max(1, r["comment_m"] - 1) > 0.5))
    out["deep_votes"] = {"min_train": DEEP_MIN, "n": len(deep), "n_against_majority": against, "rows": deep,
                         "categories": summarize_categories(deep, cats_all.get("deep_votes", {}).get(args.task), key=lambda r: f"{r['comment']}/{r['worker_index']}")}
    res = json.loads(OUT_WT.read_text()) if OUT_WT.exists() else {}
    res[args.task] = out
    OUT_WT.write_text(json.dumps(res, indent=1))
    print_summary(out, list(ARMS_WT))
    if out["deep_votes"]["categories"]:
        print(pd.DataFrame(out["deep_votes"]["categories"]).round(3).to_string(index=False))
    if args.show:
        print("\n##### WORST COMMENTS, by excess per rating")
        show(rows, T, Rt, d, desc, texts, list(ARMS_WT), "graph_8d")
        print(f"\n##### WORST-PREDICTED VOTES OF WORKERS WITH {DEEP_MIN}+ TRAINING RATINGS")
        show_deep(deep, d, E, ids, desc, texts, list(ARMS_WT))
    print(f"wrote {OUT_WT}")


# --------------------------------------------------------------------------------------------------------------- lh

def lh_records(d):
    """The saved Opus records of one directory (one JSON per post), indexed by post id; read directly so the analysis
    does not import the labeling backend (opus_direct.records does the same)."""
    rows = [json.loads(p.read_text()) for p in sorted(d.glob("*.json"))]
    return pd.DataFrame(rows).set_index("id")


def lh_table():
    """One row per common test post: the label, the full edge reading (five-init average), the warm-started reading,
    the 45-column query, Opus predicting the crowd, Opus's direct label and target, the stage-2 class."""
    dm = torch.load(J.DATA, weights_only=False)
    lh = dm["lh"]
    ids = np.array(lh["ids"]).astype(str)
    P = np.load(LH_PREDS / "lh_edges_query_full_edges.npy")
    ci = P[:, 0].astype(int)
    T = pd.DataFrame({"c": ci, "id": ids[ci], "y": lh["y"].numpy()[ci].astype(int), "p_edges": P[:, 1]})
    warm = LH_PREDS / "lh_edges_query_full_edges_warm.npy"
    if warm.exists():
        W_ = np.load(warm); assert (W_[:, 0].astype(int) == ci).all(); T["p_edges_warm"] = W_[:, 1]
    z = np.load(LH_PREDS / "lh_pool_seed0.npz", allow_pickle=True)
    T["p_query45"] = pd.Series(z["direct_query_full"], index=z["ids"].astype(str)).reindex(T.id).to_numpy()
    C = lh_records(LH_CROWD_DIR)
    T["p_crowd"] = (C.p_crowd.astype(float) / 100).reindex(T.id).to_numpy()
    T["crowd_confidence"] = C.confidence.reindex(T.id).to_numpy()
    L = lh_records(LH_DIRECT_DIR)
    T["p_direct"] = (L.p_hate.astype(float) / 100).reindex(T.id).to_numpy()
    T["direct_label"] = L.label.reindex(T.id).to_numpy()
    T["direct_target"] = L.target.reindex(T.id).astype(str).to_numpy()
    s2 = latent.load_stage2()
    # a hate post with no stage-2 annotation is its own class, not a negative
    T["stage2"] = [(s2.get(i, "hate_no_stage2") if y_ else "not_hate") for i, y_ in zip(T.id, T.y)]
    x = lh["x"].numpy()[ci]
    cols = dm["x_cols"]
    T["overtness"] = [["explicit", "coded", "deniable", "none"][int(np.argmax(r))] for r in x[:, [cols.index(f"overtness:{k}") for k in ("explicit", "coded", "deniable", "none")]]]
    en, ec = lh["edge_node"].numpy()[ci], lh["edge_cat"].numpy()[ci]
    has = en > 0
    hostile = has & (ec[:, :, 4:7].argmax(-1) == 0)
    T["n_edges"] = has.sum(1)
    T["n_hostile"] = hostile.sum(1)
    carr = ec[:, :, :4].argmax(-1)
    T["carriage"] = ["none" if not h.any() else CARRIAGE[int(carr[i][h].min())] for i, h in enumerate(hostile)]   # the most stated hostile edge
    T["hostile_protected"] = (hostile & (ec[:, :, 7:].argmax(-1) == 0)).any(1)
    T["hostile_target_types"] = [sorted({J.TARGET_TYPES[int(t)] for t in ec[i, :, 7:].argmax(-1)[h]}) for i, h in enumerate(hostile)]
    d = {"ids": list(ids), "edge_node": lh["edge_node"], "edge_cat": lh["edge_cat"], "nodes": dm["nodes"]}
    return T, d


def lh_calls(T, how):
    """Each system's yes call: at 0.5, or exactly as many yes calls as there are positive labels, taken from the top of
    the system's scores (ties, frequent in Opus's integer percentages, broken by post id, which is label-independent)."""
    out = {}
    k = int(T.y.sum())
    ids = T.id.astype(str).to_numpy()
    for sysname in ("edges", "crowd", "query45", "direct"):
        p = T[f"p_{sysname}"].to_numpy()
        if how == "0.5":
            out[sysname] = (p >= 0.5).astype(int)
        else:
            order = np.lexsort((ids, -p))   # highest score first, ties by id
            call = np.zeros(len(p), dtype=int); call[order[:k]] = 1
            out[sysname] = call
    return out


def lh_disagreement(T, how):
    """Where the edge reading and Opus told the judge call differently, which one the crowd sides with, by the graph's
    features and the stage-2 class; with the 45-column query and Opus's direct read for reference."""
    calls = lh_calls(T, how)
    y = T.y.to_numpy()
    e, o = calls["edges"], calls["crowd"]
    kinds = {"both_right": (e == y) & (o == y), "both_wrong": (e != y) & (o != y), "opus_right_edges_wrong": (e != y) & (o == y), "edges_right_opus_wrong": (e == y) & (o != y)}
    out = {"threshold": how, "n": int(len(T)), "accuracy": {k: float((v == y).mean()) for k, v in calls.items()},
           "auc": {k: float(roc_auc_score(y, T[f"p_{k}"])) for k in calls},
           "kinds": {k: int(v.sum()) for k, v in kinds.items()},
           "disagreements": int(((e != o)).sum()), "opus_wins_share_of_disagreements": float(kinds["opus_right_edges_wrong"].sum() / max(1, (e != o).sum()))}
    out["by_label"] = {"y": {int(v): {k: int((m & (y == v)).sum()) for k, m in kinds.items()} for v in (0, 1)}}
    tabs = {}
    for col in ("stage2", "overtness", "carriage", "hostile_protected", "n_hostile"):
        rows = []
        for val, g in T.groupby(col):
            idx = g.index.to_numpy()
            rows.append({col: str(val) if not isinstance(val, (bool, np.bool_)) else bool(val), "n": int(len(g)), "y_rate": float(g.y.mean()),
                         **{k: int(m[idx].sum()) for k, m in kinds.items()},
                         "edges_acc": float((e[idx] == y[idx]).mean()), "opus_acc": float((o[idx] == y[idx]).mean()),
                         "edges_mean_p": float(g.p_edges.mean()), "opus_mean_p": float(g.p_crowd.mean())})
        tabs[col] = rows
    rows = []
    for tt in J.TARGET_TYPES:
        m = T.hostile_target_types.apply(lambda ts: tt in ts).to_numpy()
        if m.sum() >= 20:
            rows.append({"hostile_target_type": tt, "n": int(m.sum()), "y_rate": float(y[m].mean()), **{k: int((mm & m).sum()) for k, mm in kinds.items()},
                         "edges_acc": float((e[m] == y[m]).mean()), "opus_acc": float((o[m] == y[m]).mean())})
    tabs["hostile_target_type"] = rows
    out["tables"] = tabs
    # Opus's direct label where Opus-told-the-judge is right and the edges wrong: did Opus itself call it hate?
    m = kinds["opus_right_edges_wrong"]
    out["direct_label_where_opus_right_edges_wrong"] = {str(k): int(v) for k, v in T[m].groupby(["y", "direct_label"]).size().items()}
    return out, kinds


def lh_top(T, d, E, kind_mask, top, by):
    """The posts of one kind ranked by how much more one system loses than the other on the label (NLL difference)."""
    sub = T[kind_mask].copy()
    sub["nll_edges"] = nll_of(sub.p_edges.to_numpy(), sub.y.to_numpy())
    sub["nll_crowd"] = nll_of(sub.p_crowd.to_numpy(), sub.y.to_numpy())
    sub["gap"] = (sub.nll_edges - sub.nll_crowd) * (1 if by == "opus" else -1)
    sub = sub.sort_values("gap", ascending=False).head(top)
    rows = []
    for _, x in sub.iterrows():
        rows.append({"post": x.id, "c": int(x.c), "y": int(x.y), "stage2": x.stage2, "p_edges": float(x.p_edges), "p_crowd": float(x.p_crowd), "p_query45": float(x.p_query45),
                     "p_direct": float(x.p_direct), "direct_label": x.direct_label, "direct_target": x.direct_target, "crowd_confidence": x.crowd_confidence,
                     "overtness": x.overtness, "carriage": x.carriage, "gap_nats": float(x.gap), "edges": edges_of(d, E, int(x.c), x.id)})
    return rows


def show_lh(rows, texts, N):
    for i, r in enumerate(rows):
        print(f"\n=== {i + 1}. post {r['post']}  label {'HATE' if r['y'] else 'not'} ({r['stage2']})  edges {r['p_edges']:.2f}  opus-crowd {r['p_crowd']:.2f} ({r['crowd_confidence']})  "
              f"query45 {r['p_query45']:.2f}  opus-direct {r['p_direct']:.2f} {r['direct_label']} -> {r['direct_target']!r}  overtness {r['overtness']}  gap {r['gap_nats']:.2f}")
        print(f"    TEXT: {texts.get(r['post'], '(missing)')!r}")
        for e in r["edges"]:
            print(f"    edge: {e['relation']!r} -> {e['_target']!r} [{e['node']}; {e['target_type']}; {e['carriage']}; {e['valence']}]")
        for _, n in N[N.id.astype(str) == r["post"]].iterrows():
            print(f"    note: {n.term!r}: {n.means!r}")


def cmd_lh(args):
    T, d = lh_table()
    E = pd.read_parquet(J.EDGES)
    E = E[(E.domain == "lh") & E.own]
    N = pd.read_parquet(NOTES)
    N = N[N.domain == "lh"]
    cats = json.loads(CATEGORIES_LH.read_text()) if CATEGORIES_LH.exists() else None
    out = {"meta": {"n_posts": int(len(T)), "base_rate": float(T.y.mean()), "systems": {"edges": "lh_edges_query full_edges, five-init average", "crowd": "Opus told who the judge is (opus_crowd_lh_test)",
                                                                                          "query45": "the 45-column probit query (lh_pool_seed0 direct_query_full)", "direct": "Opus asked directly (opus_direct_lh_test)"}},
           "calibration": {k: calibration(T.assign(share=T.y, k=T.y, m=1), f"p_{k}") for k in ("edges", "crowd")}}
    masks = {}
    for how in ("0.5", "base_rate"):
        out[f"calls_at_{how}"], masks[how] = lh_disagreement(T, how)
    km = masks["0.5"]
    opus_right = lh_top(T, d, E, km["opus_right_edges_wrong"], args.top, "opus")
    edges_right = lh_top(T, d, E, km["edges_right_opus_wrong"], args.top, "edges")
    both_wrong = lh_top(T, d, E, km["both_wrong"], args.top, "opus")
    out["top_opus_right_edges_wrong"] = {"n": len(opus_right), "rows": pack(opus_right)}
    out["top_edges_right_opus_wrong"] = {"n": len(edges_right), "rows": pack(edges_right)}
    out["both_wrong"] = {"n": int(km["both_wrong"].sum()), "rows": pack(both_wrong)}
    if cats:
        for key, rows in (("opus_right_edges_wrong", opus_right), ("edges_right_opus_wrong", edges_right)):
            if key in cats:
                R = pd.DataFrame(rows); R["category"] = [cats[key].get(r["post"], {}).get("category", "unread") for r in rows]
                out[f"categories_{key}"] = sorted([{"category": c, "n": int(len(g)), "gap_nats": float(g.gap_nats.sum()), "share_of_listed_gap": float(g.gap_nats.sum() / R.gap_nats.sum()),
                                                     "y_rate": float(g.y.mean())} for c, g in R.groupby("category")], key=lambda r: -r["gap_nats"])
    OUT_LH.write_text(json.dumps(out, indent=1))
    for how in ("0.5", "base_rate"):
        o = out[f"calls_at_{how}"]
        print(json.dumps({k: v for k, v in o.items() if k not in ("tables",)}, indent=1))
        for col, rows in o["tables"].items():
            print(pd.DataFrame(rows).round(3).to_string(index=False))
    for key in ("categories_opus_right_edges_wrong", "categories_edges_right_opus_wrong"):
        if key in out:
            print(key); print(pd.DataFrame(out[key]).round(3).to_string(index=False))
    if args.show:
        texts = dict(zip(latent.load_binary().id.astype(str), latent.load_binary().post))
        print("\n##### OPUS RIGHT, EDGES WRONG (by NLL gap)"); show_lh(opus_right, texts, N)
        print("\n##### EDGES RIGHT, OPUS WRONG"); show_lh(edges_right, texts, N)
        print("\n##### BOTH WRONG"); show_lh(both_wrong[:20], texts, N)
    print(f"wrote {OUT_LH}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("mhs", "wikitalk", "lh"):
        p = sub.add_parser(name)
        p.add_argument("--seeds", type=int, default=5)
        p.add_argument("--top", type=int, default=50)
        p.add_argument("--show", action="store_true", help="print the worst comments with their text (for paraphrase; never saved)")
        p.add_argument("--force", action="store_true")
        if name == "wikitalk":
            p.add_argument("--task", default="attack", choices=["attack", "toxicity", "aggression"])
    args = ap.parse_args()
    {"mhs": cmd_mhs, "wikitalk": cmd_wikitalk, "lh": cmd_lh}[args.cmd](args)


if __name__ == "__main__":
    main()
