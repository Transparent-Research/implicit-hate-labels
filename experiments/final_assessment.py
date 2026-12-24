"""The closing comparison on both corpora: our models with the graph known, Opus asked directly, the published scores.

Latent Hatred (seed-0 test split of the binary task, 4,079 posts, every one graphed):
    systems    fine-tuned ModernBERT-large (train split); the graph query, probit on 45 features fitted on train +
               validation (lh_pool's "direct query, full"); the graph_vs_text models (graph XGBoost, text + graph
               stack, fitted by cross-validation inside the test split); Opus 5.5 asked directly
               (experiments/opus_direct.py, p_hate 0-100 and a label)
    scored on  the posts every system has (the stack's 3,985 graphed posts that Opus answered): AUC, macro-F1 at
               0.5, NLL, with a paired bootstrap over posts of each system against Opus direct
    published  the literature table of report/graph-vs-text.md, repeated for the record

Measuring Hate Speech:
    heads      results/exp1/graph_heads.json (experiments/mhs_graph_heads.py) aggregated over seeds, beside
               experiment 1's embedding heads (results/exp1/results.json, boost.json)
    Opus       the 2,000 drawn seed-0 test comments: Opus's expected yes share and severity against the crowd's
               vote fraction, majority and IRT score, paired against the graph models refitted on seed 0 (boosted
               probit and Gaussian severity, graph and emb+graph) on the same comments
    published  Kennedy et al. 2020, Table 2: RoBERTa-Large on the continuous score MAE 0.861 / Pearson 0.839,
               with IRT multitask 0.849 / 0.843 (protocol unstated in the paper)

    uv run python experiments/final_assessment.py [--boot 2000] [--no-refit]
    -> results/exp2/final_assessment.json; printed tables go into report/final-assessment.md
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import f1_score, roc_auc_score

from ihl import latent, mhs

sys.path.insert(0, str(Path(__file__).resolve().parent))
import opus_direct  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PREDS = ROOT / "outputs" / "preds"
RES = ROOT / "results"

PUBLISHED_LH = {
    "ElSherief et al. 2021, 60/20/20, BERT (F1 of the implicit class)": 68.9,
    "ElSherief et al. 2021, 60/20/20, BERT + augmentation (F1)": 70.4,
    "ImpCon (COLING 2022), 80/10/10, BERT (macro-F1)": 77.7,
    "ImpCon (COLING 2022), 80/10/10, BERT + ImpCon (macro-F1)": 78.0,
    "AmpleHate (EMNLP 2025), 80/10/10, LAHN / SharedCon (macro-F1)": "78.4 / 78.5",
    "AmpleHate (EMNLP 2025), 80/10/10, AmpleHate bert-base-ner / bert-large-ner (macro-F1)": "81.5 / 81.9",
}
PUBLISHED_MHS = {
    "Kennedy et al. 2020, RoBERTa-Large, continuous score": {"mae": 0.861, "pearson": 0.839},
    "Kennedy et al. 2020, RoBERTa-Large, ordinal items + IRT": {"mae": 0.858, "pearson": 0.841},
    "Kennedy et al. 2020, RoBERTa-Large, categorical items + IRT": {"mae": 0.849, "pearson": 0.843},
    "Kennedy et al. 2020, BERT-Large, continuous score": {"mae": 0.893, "pearson": 0.824},
}


def nll_of(p, y):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def binary_scores(p, y):
    return {"auc": float(roc_auc_score(y, p)), "macro_f1": float(f1_score(y, (p >= 0.5).astype(int), average="macro")),
            "f1": float(f1_score(y, (p >= 0.5).astype(int))), "nll": float(nll_of(p, y)), "n": int(len(y))}


def paired_boot(fn, a, b, y, n_boot, seed=0):
    """Mean and 95% interval of fn(a, y) - fn(b, y) over bootstrap resamples of the items."""
    rng = np.random.default_rng(seed)
    n = len(y)
    diffs = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        if y[i].min() == y[i].max():
            continue
        diffs.append(fn(a[i], y[i]) - fn(b[i], y[i]))
    d = np.array(diffs)
    return {"mean": float(fn(a, y) - fn(b, y)), "lo": float(np.percentile(d, 2.5)), "hi": float(np.percentile(d, 97.5))}


def paired_boot_pair(fn, a, b, t, n_boot, seed=0):
    rng = np.random.default_rng(seed)
    n = len(t)
    d = np.array([fn(a[i], t[i]) - fn(b[i], t[i]) for i in (rng.integers(0, n, n) for _ in range(n_boot))])
    return {"mean": float(fn(a, t) - fn(b, t)), "lo": float(np.percentile(d, 2.5)), "hi": float(np.percentile(d, 97.5))}


def latent_hatred(args):
    out = {"published": PUBLISHED_LH}
    z = np.load(PREDS / "lh_pool_seed0.npz", allow_pickle=True)
    ids_all, y_all = z["ids"].astype(str), z["y"].astype(int)
    systems = {"graph query (45 features, probit, fitted on train + validation)": pd.Series(z["direct_query_full"], index=ids_all),
               "graph query (13 compact features, probit)": pd.Series(z["direct_query"], index=ids_all)}
    g = np.load(PREDS / "graph_vs_text_seed0.npz", allow_pickle=True)
    gid = g["ids"].astype(str)
    for key, name in (("finetune", "fine-tuned ModernBERT-large (train split)"),
                      ("graph_xgb", "graph only, XGBoost (CV in test)"),
                      ("stack_text", "fine-tuned, recalibrated (CV in test)"),
                      ("stack_text_graph", "fine-tuned + graph stack (CV in test)")):
        systems[name] = pd.Series(g[key].astype(float), index=gid)
    L = opus_direct.records(opus_direct.LH_DIR)
    direct = None
    if len(L):
        direct = pd.Series(L.p_hate.to_numpy(float) / 100, index=L.index.astype(str))
        label = pd.Series((L.label == "hate").astype(float).to_numpy(), index=L.index.astype(str))
        systems["Opus 5.5 asked directly (p_hate)"] = direct
        systems["Opus 5.5 asked directly (label = hate)"] = label
    C = opus_direct.records(opus_direct.LH_CROWD_DIR)
    if len(C):
        systems["Opus 5.5 predicting the crowd (p_crowd)"] = pd.Series(C.p_crowd.to_numpy(float) / 100, index=C.index.astype(str))
    y = pd.Series(y_all, index=ids_all)
    out["on_every_post_each_has"] = {name: binary_scores(s.to_numpy(), y.reindex(s.index).to_numpy())
                                     for name, s in systems.items()}
    common = ids_all
    for s in systems.values():
        common = common[np.isin(common, s.index)]
    yc = y.reindex(common).to_numpy()
    out["common_posts"] = {"n": int(len(common)), "base_rate": float(yc.mean()), "scores": {}, "paired_vs_opus_direct": {}}
    P = {name: s.reindex(common).to_numpy() for name, s in systems.items()}
    for name, p in P.items():
        out["common_posts"]["scores"][name] = binary_scores(p, yc)
    if direct is not None:
        ref = P["Opus 5.5 asked directly (p_hate)"]
        for name, p in P.items():
            if name.startswith("Opus 5.5 asked"):
                continue
            out["common_posts"]["paired_vs_opus_direct"][name] = {
                "auc": paired_boot(lambda a, b: roc_auc_score(b, a), p, ref, yc, args.boot),
                "macro_f1": paired_boot(lambda a, b: f1_score(b, (a >= 0.5).astype(int), average="macro"), p, ref, yc, args.boot),
                "nll": paired_boot(lambda a, b: -nll_of(a, b), p, ref, yc, args.boot)}
        # Opus direct against the crowd by Opus's own confidence, and where it says insufficient context
        conf = L.confidence.reindex(common.astype(str) if L.index.dtype == object else common)
        out["opus_direct"] = {"answered": int(len(L)), "labels": L.label.value_counts().to_dict(),
                              "by_confidence": {c: binary_scores(ref[(conf == c).to_numpy()], yc[(conf == c).to_numpy()])
                                                for c in ("low", "medium", "high") if (conf == c).sum() > 20 and yc[(conf == c).to_numpy()].std() > 0},
                              "insufficient_context_crowd_rate": float(yc[(L.label.reindex(common) == "insufficient_context").to_numpy()].mean())
                              if (L.label.reindex(common) == "insufficient_context").any() else None}
    return out


def aggregate_heads(path, key_fields, metrics, scope="all"):
    d = json.loads(Path(path).read_text())
    rows = {}
    for r in d["runs"]:
        if r.get("coding", "unclear_is_no") != "unclear_is_no":
            continue
        key = tuple(r.get(k, "") for k in key_fields)
        rows.setdefault(key, []).append(r[scope])
    out = {}
    for key, vals in rows.items():
        out[" | ".join(map(str, key))] = {"seeds": len(vals), **{m: {"mean": float(np.mean([v[m] for v in vals])),
                                                                 "sd": float(np.std([v[m] for v in vals]))}
                                                             for m in metrics if all(m in v for v in vals)}}
    return out


def measuring_hate_speech(args):
    out = {"published": PUBLISHED_MHS}
    bin_metrics = ("nll", "ece", "split_auc", "spread_rho")
    out["embedding_heads_exp1"] = aggregate_heads(RES / "exp1" / "results.json", ("head",), bin_metrics)
    out["embedding_heads_exp1_linear"] = aggregate_heads(RES / "exp1" / "results_linear.json", ("head",), bin_metrics)
    out["embedding_xgb_exp1d"] = aggregate_heads(RES / "exp1" / "boost.json", ("head",), bin_metrics)
    gh = RES / "exp1" / "graph_heads.json"
    if gh.exists():
        d = json.loads(gh.read_text())
        by_head = {}
        for r in d["runs"]:
            if r.get("coding", "unclear_is_no") != "unclear_is_no":   # the main coding only, as experiment 1 reports it
                continue
            by_head.setdefault(r["head"], []).append(r)
        out["graph_heads"] = {}
        for head, runs in by_head.items():
            metrics = (("mae", "rmse", "pearson", "spearman", "nll", "coverage90") if head == "gauss" else
                       ("nll", "auc_yes_vs_majority", "split_auc", "spread_rho", "mu_spearman_vs_score", "mu_pearson_vs_score") if head == "oprobit"
                       else bin_metrics)
            groups = {}
            for r in runs:
                groups.setdefault((r["features"], r["fit"]), []).append(r)
            out["graph_heads"][head] = {}
            for (fs, fit), rs in groups.items():
                entry = {"seeds": len(rs)}
                for scope in (("all", "raters3plus") if head == "gauss" else ("all",)):
                    entry[scope] = {m: {"mean": float(np.mean([r[scope][m] for r in rs])), "sd": float(np.std([r[scope][m] for r in rs]))}
                                    for m in metrics if all(m in r[scope] for r in rs)}
                out["graph_heads"][head][f"{fs} | {fit}"] = entry
    # Opus direct on the drawn comments, against the crowd and against graph models on the same comments
    M = opus_direct.records(opus_direct.MHS_DIR)
    if len(M):
        M.index = M.index.astype(int)
        ratings = mhs.load_ratings()
        c = mhs.comments(ratings)
        draw = opus_direct.mhs_draw(0).reindex(M.index)
        score = ratings.groupby("comment_id").hate_speech_score.first().reindex(M.index).to_numpy(float)
        frac = (draw.k / draw.m).to_numpy(float)
        major = (frac > 0.5).astype(int)
        share = M.share_yes.to_numpy(float) / 100
        sev = M.severity.to_numpy(float)
        own = (M.hatespeech == "yes").to_numpy().astype(int)
        res = {"n": int(len(M)), "opus": {
            "share_yes": {"auc_vs_majority": float(roc_auc_score(major, share)), "pearson_vs_vote_fraction": float(pearsonr(share, frac)[0]),
                          "mae_vs_vote_fraction": float(np.abs(share - frac).mean()), "nll_vs_votes": float(-(draw.k * np.log(np.clip(share, 1e-3, 1 - 1e-3)) + (draw.m - draw.k) * np.log(np.clip(1 - share, 1e-3, 1 - 1e-3))).sum() / draw.m.sum()),
                          "pearson_vs_score": float(pearsonr(share, score)[0])},
            "own_answer": {"macro_f1_vs_majority": float(f1_score(major, own, average="macro")), "accuracy_vs_majority": float((own == major).mean()),
                           "answers": M.hatespeech.value_counts().to_dict()},
            "severity": {"pearson_vs_score": float(pearsonr(sev, score)[0]), "spearman_vs_score": float(spearmanr(sev, score).statistic)}}}
        if not args.no_refit:
            res["graph_models_same_comments"], res["paired_vs_opus"] = refit_mhs_models(c, ratings, M.index, frac, major, score, share, sev, args)
        out["opus_direct_drawn_comments"] = res
    return out


def refit_mhs_models(c, ratings, drawn_ids, frac, major, score, share, sev, args):
    """Seed-0 boosted probit (yes share) and Gaussian (IRT score) on graph and emb+graph, scored on the drawn comments."""
    import torch
    from ihl import boost, graph_features, heads, ordinal
    from ihl.device import pick_device, seed_everything
    from ihl.embed import embed
    from mhs_graph_heads import mhs_graphs
    device = pick_device()
    xdev = "cuda" if device.type == "cuda" else "cpu"
    seed_everything(0)
    G = mhs_graphs().reindex(c.index.astype(str)).to_numpy(np.float32)
    E = embed(c.text.tolist())
    feats = {"graph": G, "emb+graph": np.hstack([E, G]), "emb": E}
    k_all, m_all = mhs.votes(c, "unclear_is_no")
    score_all = ratings.groupby("comment_id").hate_speech_score.first().reindex(c.index).to_numpy(float)
    tr, va, te = mhs.split(len(c), 0)
    tr, va = (s[m_all[s] >= 1] for s in (tr, va))
    pos = pd.Series(np.arange(len(c)), index=c.index).reindex(drawn_ids).to_numpy()
    assert not np.isin(pos, np.concatenate([tr, va])).any(), "drawn comments must be test comments"
    frac_all = k_all / np.maximum(m_all, 1)
    y_major = (frac_all > 0.5).astype(float)
    models, paired = {}, {}

    def nll_votes(p, kk, mm):
        p = np.clip(p, 1e-3, 1 - 1e-3)
        return float(-(kk * np.log(p) + (mm - kk) * np.log(1 - p)).sum() / mm.sum())

    kk, mm = k_all[pos], m_all[pos]
    for fs in ("graph", "emb", "emb+graph"):
        X = feats[fs]
        t0 = time.time()
        b = boost.fit_comments("probit", X, k_all, m_all, y_major, tr, va, device=xdev)
        raw = boost.margins(b, X[pos])
        Ep = heads.predict("probit", raw, torch.tensor(mm, dtype=torch.float64))["Ep"].numpy()
        bg = ordinal.boost_gauss(X, score_all, tr, va, device=xdev)
        mu, sigma = (v.numpy() for v in ordinal.gauss_params(boost.margins(bg, X[pos])))
        models[fs] = {"probit_xgb": {"auc_vs_majority": float(roc_auc_score(major, Ep)), "pearson_vs_vote_fraction": float(pearsonr(Ep, frac)[0]),
                                     "mae_vs_vote_fraction": float(np.abs(Ep - frac).mean()), "nll_vs_votes": nll_votes(Ep, kk, mm),
                                     "pearson_vs_score": float(pearsonr(Ep, score)[0])},
                      "gauss_xgb": {"mae_vs_score": float(np.abs(mu - score).mean()), "pearson_vs_score": float(pearsonr(mu, score)[0]),
                                    "spearman_vs_score": float(spearmanr(mu, score).statistic)},
                      "minutes": round((time.time() - t0) / 60, 1)}
        paired[fs] = {
            "auc_vs_majority: probit_xgb - opus share_yes": paired_boot(lambda a, b: roc_auc_score(b, a), Ep, share, major, args.boot),
            "pearson_vs_vote_fraction: probit_xgb - opus share_yes": paired_boot_pair(lambda a, b: pearsonr(a, b)[0], Ep, share, frac, args.boot),
            "spearman_vs_score: gauss_xgb - opus severity": paired_boot_pair(lambda a, b: spearmanr(a, b).statistic, mu, sev, score, args.boot),
            "pearson_vs_score: gauss_xgb - opus share_yes": paired_boot_pair(lambda a, b: pearsonr(a, b)[0], mu, share, score, args.boot)}
        print(f"  refit {fs}: {models[fs]}", flush=True)
    return models, paired


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--no-refit", action="store_true")
    args = ap.parse_args()
    res = {"latent_hatred": latent_hatred(args), "mhs": measuring_hate_speech(args)}
    (RES / "exp2" / "final_assessment.json").write_text(json.dumps(res, indent=1, default=float))
    lh = res["latent_hatred"]
    print(f"Latent Hatred, {lh['common_posts']['n']} posts every system has (base rate {lh['common_posts']['base_rate']:.3f}):")
    for name, s in lh["common_posts"]["scores"].items():
        pv = lh["common_posts"]["paired_vs_opus_direct"].get(name)
        extra = f"  vs Opus: AUC {pv['auc']['mean']:+.3f} [{pv['auc']['lo']:+.3f}, {pv['auc']['hi']:+.3f}], macro-F1 {pv['macro_f1']['mean']:+.3f} [{pv['macro_f1']['lo']:+.3f}, {pv['macro_f1']['hi']:+.3f}]" if pv else ""
        print(f"  {name:62s} AUC {s['auc']:.3f}  macro-F1 {s['macro_f1']:.3f}  F1 {s['f1']:.3f}  NLL {s['nll']:.3f}{extra}")
    if "opus_direct" in lh:
        print("  Opus direct:", json.dumps(lh["opus_direct"], default=float)[:600])
    m = res["mhs"]
    if "graph_heads" in m:
        print("MHS graph heads (mean over seeds):")
        for head, groups in m["graph_heads"].items():
            for key, e in groups.items():
                a = e["all"]
                print(f"  {head:9s} {key:20s} " + "  ".join(f"{k} {v['mean']:.4f}" for k, v in a.items()))
    if "opus_direct_drawn_comments" in m:
        print("MHS Opus direct:", json.dumps(m["opus_direct_drawn_comments"]["opus"], default=float))
        for fs, pv in m["opus_direct_drawn_comments"].get("paired_vs_opus", {}).items():
            print(f"  {fs}: " + "; ".join(f"{k} {v['mean']:+.3f} [{v['lo']:+.3f}, {v['hi']:+.3f}]" for k, v in pv.items()))
    print("wrote", RES / "exp2" / "final_assessment.json")


if __name__ == "__main__":
    main()
