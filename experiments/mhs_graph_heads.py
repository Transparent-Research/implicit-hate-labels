"""Measuring Hate Speech modeled from the graph: the aleatoric probit family, extended to severity and to XGBoost.

Every MHS comment has an Opus 5.5 v8 graph. Experiment 1 fitted four heads (majority, soft, beta-binomial,
grouped probit) on frozen ModernBERT-large embeddings; this runs the same heads, on the same 70/10/20 splits
and the same test comments (three or more raters, seeds 0-4, "unclear" counted as no; every row records its
--coding, and the sensitivity coding can share the file), with the graph as the features, and adds two heads for what MHS has beyond a yes/no count (ihl.ordinal):

    oprobit  the three-answer item (no / unclear / yes) as an ordered probit with a comment latent and shared
             cutpoints: NLL per rating, AUC of the expected yes share against the majority, Spearman of the
             latent against the dataset's IRT hate_speech_score
    gauss    the IRT hate_speech_score itself, mean and spread per comment: MAE, RMSE, Pearson, NLL, coverage
             of the 90% interval (Kennedy et al. 2020 report MAE 0.861 / r 0.839 for a fine-tuned RoBERTa-Large)

Feature sets: graph (45 features), graph13 (ihl.graph_features.compact), emb (1,024-d embeddings), emb+graph.
Fits: linear and one-hidden-layer torch heads (graph sets), XGBoost with each head's likelihood as its
objective (ihl.boost, all sets), and the rating-level probit booster with the rater's leak-free severity beside
the graph (per-individual predictions, as exp1d did on embeddings). Aggregates only:

    uv run python experiments/mhs_graph_heads.py [--seeds 5] [--sets graph,graph13,emb,emb+graph]
    -> results/exp1/graph_heads.json
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import roc_auc_score

from ihl import boost, graph_features, heads, mhs, ordinal, raters
from ihl.device import describe, pick_device, seed_everything
from ihl.embed import embed

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp1_disagreement import MIN_RATERS, score  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "exp1"
CACHE = ROOT / "outputs" / "preds" / "mhs_graph_features.parquet"
MHS_CAMPAIGNS = tuple(sorted(d.name for d in (ROOT / "data" / "mhs").glob("mhs_v8_*")
                             if d.is_dir() and not d.name.endswith("_packs")))


def mhs_graphs() -> pd.DataFrame:
    """Every MHS comment's 45 graph features, first graph of record kept, cached."""
    if CACHE.exists():
        return pd.read_parquet(CACHE)
    X = pd.concat([graph_features.load(ROOT / "data" / "mhs" / c) for c in MHS_CAMPAIGNS])
    X = X[~X.index.duplicated()]
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    X.to_parquet(CACHE)
    return X


def level_counts(ratings: pd.DataFrame, index: pd.Index) -> np.ndarray:
    """(n, 3) counts of no / unclear / yes per comment."""
    ct = pd.crosstab(ratings.comment_id, ratings.hatespeech).reindex(index, fill_value=0)
    return ct.reindex(columns=[0, 1, 2], fill_value=0).to_numpy(float)


def oprobit_scores(P, mu, D, P_split, counts, score_irt):
    m = counts.sum(1)
    major = counts[:, 2] / m > 0.5
    same = (counts * (counts - 1)).sum(1) / (m * (m - 1))
    split = (counts > 0).sum(1) > 1
    out = {"n": int(len(counts)),
           "auc_yes_vs_majority": float(roc_auc_score(major, P[:, 2])),
           "spread_rho": float(spearmanr(D, 1 - same).statistic),
           "split_auc": float(roc_auc_score(split, P_split)),
           "mu_spearman_vs_score": float(spearmanr(mu, score_irt).statistic),
           "mu_pearson_vs_score": float(pearsonr(mu, score_irt)[0])}
    return out


def gauss_scores(mu, sigma, y):
    z = (y - mu) / sigma
    return {"n": int(len(y)), "mae": float(np.abs(y - mu).mean()), "rmse": float(np.sqrt(((y - mu) ** 2).mean())),
            "pearson": float(pearsonr(mu, y)[0]), "spearman": float(spearmanr(mu, y).statistic),
            "nll": float((0.5 * np.log(2 * np.pi) + np.log(sigma) + z ** 2 / 2).mean()),
            "coverage90": float((np.abs(z) < 1.6449).mean()),
            "sigma_mean": float(sigma.mean()), "sigma_resid_rho": float(spearmanr(sigma, np.abs(y - mu)).statistic)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--sets", default="graph,graph13,emb,emb+graph")
    ap.add_argument("--coding", default="unclear_is_no", choices=mhs.CODINGS)
    ap.add_argument("--encoder", default="answerdotai/ModernBERT-large")
    ap.add_argument("--no-ratings", action="store_true")
    args = ap.parse_args()
    sets = args.sets.split(",")

    device = pick_device()
    xdev = "cuda" if device.type == "cuda" else "cpu"
    t0 = time.time()
    ratings = mhs.load_ratings()
    c = mhs.comments(ratings)
    G = mhs_graphs().reindex(c.index.astype(str))
    assert G.notna().all().all(), f"{int(G.isna().any(axis=1).sum())} comments without a graph"
    feats = {"graph": G.to_numpy(np.float32), "graph13": graph_features.compact(G).to_numpy(np.float32)}
    if "emb" in sets or "emb+graph" in sets:
        E = embed(c.text.tolist(), args.encoder)
        feats["emb"] = E
        feats["emb+graph"] = np.hstack([E, feats["graph"]])
    groups = {g: c[g].to_numpy() for g in mhs.FOCUS_GROUPS}
    k_all, m_all = mhs.votes(c, args.coding)
    counts_all = level_counts(ratings, c.index)
    score_all = ratings.groupby("comment_id").hate_speech_score.first().reindex(c.index).to_numpy(float)
    rt = raters.ratings_table(ratings, c.index, args.coding)
    r_c = rt.c.to_numpy()
    print(f"{len(c)} comments, graphs {G.shape}, {time.time() - t0:.0f}s", flush=True)

    out_path = OUT / "graph_heads.json"
    runs = json.loads(out_path.read_text())["runs"] if out_path.exists() else []

    def record(row):
        nonlocal runs
        row = {"coding": args.coding, **row}
        key = ("coding", "seed", "features", "fit", "head")
        runs = [r for r in runs if tuple(r[k] for k in key) != tuple(row[k] for k in key)]
        runs.append(row)
        a = row["all"]
        shown = {k: round(v, 4) for k, v in a.items() if isinstance(v, float)}
        print(f"seed {row['seed']} {row['features']:10s} {row['fit']:7s} {row['head']:9s} {shown} "
              f"{row.get('minutes', '')}", flush=True)
        OUT.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps({"meta": {"codings": sorted({r["coding"] for r in runs}), "min_raters": MIN_RATERS,
                                                 "split": "70/10/20 by comment_id (exp1)", "encoder": args.encoder,
                                                 "graph_campaigns": len(MHS_CAMPAIGNS), **describe(device)},
                                        "runs": runs}, indent=1))

    for seed in range(args.seeds):
        seed_everything(seed)
        tr, va, te = mhs.split(len(c), seed)
        te_all = te.copy()
        tr, va, te = (s[m_all[s] >= 1] for s in (tr, va, te))
        te = te[m_all[te] >= MIN_RATERS]
        frac = k_all / np.maximum(m_all, 1)
        tie = np.random.default_rng(seed).random(len(c)) < 0.5
        y_major = np.where(frac == 0.5, tie, frac > 0.5).astype(float)
        kt, mt = k_all[te], m_all[te]
        k_t, m_t = torch.tensor(k_all, dtype=torch.float32, device=device), torch.tensor(m_all, dtype=torch.float32, device=device)
        ym_t = torch.tensor(y_major, dtype=torch.float32, device=device)
        counts_t = torch.tensor(counts_all, dtype=torch.float32, device=device)
        score_t = torch.tensor(score_all, dtype=torch.float32, device=device)
        idx = {n: torch.tensor(s, device=device) for n, s in (("tr", tr), ("va", va), ("te", te), ("te_all", te_all))}
        m_te64 = torch.tensor(mt, dtype=torch.float64)

        def by_group(pred, fn, *targets):
            row = {"all": fn(pred, *targets)}
            for g, flag in groups.items():
                sel = flag[te]
                row[g] = fn({n: v[sel] for n, v in pred.items()}, *(t[sel] for t in targets))
            return row

        cuts_by_set = {}
        for fs in sets:
            X = feats[fs]
            Xt = torch.tensor(X, device=device)
            mean, std = Xt[idx["tr"]].mean(0), Xt[idx["tr"]].std(0) + 1e-6
            Xs = (Xt - mean) / std

            # torch heads on the graph sets: linear and one hidden layer
            if fs.startswith("graph"):
                for width, fit in ((0, "linear"), (256, "mlp")):
                    for kind in heads.KINDS:
                        t1 = time.time()
                        net = heads.fit(kind, Xs, k_t, m_t, ym_t, idx["tr"], idx["va"], width=width)
                        with torch.no_grad():
                            raw = net(Xs[idx["te"]])
                            pred = heads.predict(kind, raw, m_t[idx["te"]])
                            pred["nll"] = heads.vote_nll(kind, raw, k_t[idx["te"]], m_t[idx["te"]]) / m_t[idx["te"]]
                        pred = {n: v.double().cpu().numpy() for n, v in pred.items()}
                        record({"seed": seed, "features": fs, "fit": fit, "head": kind,
                                "minutes": round((time.time() - t1) / 60, 2), **by_group(pred, score, kt, mt)})
                    # ordered probit
                    t1 = time.time()
                    net = ordinal.fit_oprobit(Xs, counts_t, idx["tr"], idx["va"], width=width)
                    with torch.no_grad():
                        cuts = net.cuts()
                        raw = net(Xs[idx["te"]])
                        nll = (ordinal.oprobit_nll(raw, counts_t[idx["te"]], cuts) / m_t[idx["te"]]).double().cpu().numpy()
                        P = ordinal.oprobit_predict(raw, cuts, m_t[idx["te"]])
                    P = {n: v.double().cpu().numpy() for n, v in P.items()}
                    if width == 0:
                        cuts_by_set[fs] = cuts.double().cpu().numpy()
                    row = {"seed": seed, "features": fs, "fit": fit, "head": "oprobit", "cuts": cuts.tolist(),
                           "minutes": round((time.time() - t1) / 60, 2)}
                    row["all"] = {"nll": float(nll.mean()), **oprobit_scores(P["P"], P["mu"], P["D"], P["P_split"], counts_all[te], score_all[te])}
                    for g, flag in groups.items():
                        sel = flag[te]
                        row[g] = {"nll": float(nll[sel].mean()), **oprobit_scores(P["P"][sel], P["mu"][sel], P["D"][sel], P["P_split"][sel], counts_all[te][sel], score_all[te][sel])}
                    record(row)
                    # Gaussian severity, scored on every test comment and on the 3+ rater ones
                    t1 = time.time()
                    net = ordinal.fit_gauss(Xs, score_t, idx["tr"], idx["va"], width=width)
                    with torch.no_grad():
                        mu, sigma = (v.double().cpu().numpy() for v in ordinal.gauss_params(net(Xs[idx["te_all"]])))
                    in3 = np.isin(te_all, te)
                    row = {"seed": seed, "features": fs, "fit": fit, "head": "gauss", "minutes": round((time.time() - t1) / 60, 2),
                           "all": gauss_scores(mu, sigma, score_all[te_all]),
                           "raters3plus": gauss_scores(mu[in3], sigma[in3], score_all[te_all][in3])}
                    record(row)

            # XGBoost, every set
            for kind in heads.KINDS:
                t1 = time.time()
                b = boost.fit_comments(kind, X, k_all, m_all, y_major, tr, va, device=xdev)
                raw = boost.margins(b, X[te])
                pred = heads.predict(kind, raw, m_te64)
                pred["nll"] = heads.vote_nll(kind, raw, torch.tensor(kt, dtype=torch.float64), m_te64) / m_te64
                pred = {n: v.numpy() for n, v in pred.items()}
                record({"seed": seed, "features": fs, "fit": "xgb", "head": kind, "rounds": b.best_iteration + 1,
                        "minutes": round((time.time() - t1) / 60, 2), **by_group(pred, score, kt, mt)})
            cuts = cuts_by_set.get("graph", cuts_by_set.get(fs))
            if cuts is not None:
                t1 = time.time()
                b = ordinal.boost_oprobit(X, counts_all, tr, va, cuts, device=xdev)
                raw = boost.margins(b, X[te])
                ct = torch.tensor(cuts, dtype=torch.float64)
                cnt = torch.tensor(counts_all[te], dtype=torch.float64)
                nll = (ordinal.oprobit_nll(raw, cnt, ct) / m_te64).numpy()
                P = {n: v.numpy() for n, v in ordinal.oprobit_predict(raw, ct, m_te64).items()}
                row = {"seed": seed, "features": fs, "fit": "xgb", "head": "oprobit", "cuts": cuts.tolist(),
                       "rounds": b.best_iteration + 1, "minutes": round((time.time() - t1) / 60, 2),
                       "all": {"nll": float(nll.mean()), **oprobit_scores(P["P"], P["mu"], P["D"], P["P_split"], counts_all[te], score_all[te])}}
                for g, flag in groups.items():
                    sel = flag[te]
                    row[g] = {"nll": float(nll[sel].mean()), **oprobit_scores(P["P"][sel], P["mu"][sel], P["D"][sel], P["P_split"][sel], counts_all[te][sel], score_all[te][sel])}
                record(row)
            t1 = time.time()
            b = ordinal.boost_gauss(X, score_all, tr, va, device=xdev)
            raw = boost.margins(b, X[te_all])
            mu, sigma = (v.numpy() for v in ordinal.gauss_params(raw))
            in3 = np.isin(te_all, te)
            record({"seed": seed, "features": fs, "fit": "xgb", "head": "gauss", "rounds": b.best_iteration + 1,
                    "minutes": round((time.time() - t1) / 60, 2), "all": gauss_scores(mu, sigma, score_all[te_all]),
                    "raters3plus": gauss_scores(mu[in3], sigma[in3], score_all[te_all][in3])})

            # rating level: the comment's features plus the rater's leak-free severity
            if not args.no_ratings and fs in ("graph", "emb+graph"):
                t1 = time.time()
                sev = raters.residual_severity(rt, tr)
                Fr = np.hstack([X[r_c], sev[:, None]]).astype(np.float32)
                rows = {n: np.flatnonzero(np.isin(r_c, s)) for n, s in (("tr", tr), ("va", va), ("te", te))}
                b = boost.fit_ratings(Fr, rt.y.to_numpy(), r_c, rows["tr"], rows["va"], device=xdev)
                raw = boost.margins(b, Fr[rows["te"]])
                pos = np.searchsorted(te, r_c[rows["te"]], sorter=np.argsort(te))
                rc = torch.tensor(np.argsort(te)[pos])
                yv = torch.tensor(rt.y.to_numpy()[rows["te"]], dtype=torch.float64)
                with torch.no_grad():
                    nll, p_split, D = raters.rating_terms("probit", raw, 0.0, rc, yv, len(te))
                Ep = heads.predict("probit", raw, torch.ones(len(raw), dtype=torch.float64))["Ep"]
                Ep_c = torch.zeros(len(te), dtype=torch.float64).index_add_(0, rc, Ep) / torch.tensor(mt)
                pred = {"nll": nll.numpy(), "P_split": p_split.numpy(), "D": D.numpy(), "Ep": Ep_c.numpy()}
                record({"seed": seed, "features": fs, "fit": "xgb", "head": "probit+sev", "rounds": b.best_iteration + 1,
                        "minutes": round((time.time() - t1) / 60, 2), **by_group(pred, score, kt, mt)})
    print(f"done in {(time.time() - t0) / 60:.1f} min; wrote {out_path}")


if __name__ == "__main__":
    main()
