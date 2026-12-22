"""How much does the graph add over the best text-only models? One test set, every model scored on it.

The graphed Latent Hatred posts are the seed-0 test split (3,985 of its 4,079 posts have a v8 graph), so
every model here is scored on those posts, implicit hate against not hate (ihl.latent).

Text-only models trained on the seed-0 train split (12,234 posts), validation for early stopping:
    finetune     ModernBERT-large fine-tuned end to end (exp2_baseline.run), the published baseline
                 with a newer encoder
    xgb_text     XGBoost on frozen ModernBERT-large embeddings (masked mean, ihl.embed)
    logit_text   L2 logistic regression on the same embeddings

Models that need a graph can only be trained on graphed posts, and only the test posts are graphed, so
they are fitted by stratified 5-fold cross-validation within the test set (out-of-fold predictions). The
text models are fitted the same way too, so that graph and text are compared on equal training data:
    graph_probit     probit on the 45 graph features (experiments/judge_query.py)
    graph_xgb        XGBoost on the graph features
    text_xgb_cv      XGBoost on the embeddings, within-test CV
    text_finetune_cv ModernBERT-large fine-tuned within-test CV (--finetune-cv)
    both_xgb         XGBoost on embeddings + graph features
    stack_text       probit on logit(finetune's probability): the text model recalibrated, a control
    stack_text_graph probit on logit(finetune's probability) + graph features: what the graph adds on
                     top of the best text model, since that model never saw the test posts

Paired bootstrap over test posts gives intervals for the differences that matter. Macro-F1 is reported
beside positive-class F1 because the literature on this corpus reports macro-F1. Writes
results/exp2/graph_vs_text.json (aggregates only) and per-post predictions (no text) to outputs/preds/.

    uv run python experiments/graph_vs_text.py --finetune-cv
"""

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from exp2_baseline import run as finetune_run
from judge_query import ece, fit_probit
from scipy.special import logit
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from ihl import graph_features, latent
from ihl.device import describe, pick_device, seed_everything
from ihl.embed import embed

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "exp2"
OUT = ROOT / "results" / "exp2"
PREDS = ROOT / "outputs" / "preds"


def nll(p, y):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def score(p, y):
    yhat = (p >= 0.5).astype(int)
    return {"auc": roc_auc_score(y, p), "f1": f1_score(y, yhat), "macro_f1": f1_score(y, yhat, average="macro"),
            "nll": nll(p, y), "ece": ece(p, y)}


def xgb_fit(Xtr, ytr, Xva, yva, seed, device):
    m = xgb.XGBClassifier(n_estimators=3000, learning_rate=0.03, max_depth=4, subsample=0.8, colsample_bytree=0.5,
                          min_child_weight=2, reg_lambda=1.0, early_stopping_rounds=100, eval_metric="logloss",
                          tree_method="hist", device=device, random_state=seed)
    return m.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)


def cv_predict(fit_predict, X, y, folds, seed):
    """Out-of-fold predictions; fit_predict(Xtr, ytr, Xva, yva, Xte) -> p_te, with a tenth of each training
    fold held out for early stopping."""
    p = np.empty(len(y))
    for k, (tr, te) in enumerate(folds):
        rng = np.random.default_rng(seed + k)
        tr = rng.permutation(tr)
        va, tr = tr[: len(tr) // 10], tr[len(tr) // 10:]
        p[te] = fit_predict(X[tr], y[tr], X[va], y[va], X[te])
    return p


def paired_bootstrap(pa, pb, y, n=2000, seed=0):
    """Differences (b - a) in auc and nll with 95% intervals, resampling test posts."""
    rng = np.random.default_rng(seed)
    d = {"auc": [], "nll": []}
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        d["auc"].append(roc_auc_score(y[i], pb[i]) - roc_auc_score(y[i], pa[i]))
        d["nll"].append(nll(pb[i], y[i]) - nll(pa[i], y[i]))
    return {k: {"mean": float(np.mean(v)), "lo": float(np.percentile(v, 2.5)), "hi": float(np.percentile(v, 97.5))}
            for k, v in d.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign", default="graph_v8_test")
    ap.add_argument("--seed", type=int, default=0, help="the split seed; must be the campaign's")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--finetune-cv", action="store_true", help="also fine-tune ModernBERT-large within the test CV")
    ap.add_argument("--encoder", default="answerdotai/ModernBERT-large")
    args = ap.parse_args()

    device = pick_device()
    df = latent.load_binary()
    y_all = df.y.to_numpy()
    tr, va, te = latent.split(y_all, args.seed)
    G = graph_features.load(DATA / args.campaign)
    pos = pd.Series(np.arange(len(df)), index=df.id)
    te = np.array(sorted(pos[G.index].to_numpy()))
    assert set(df.id.iloc[te]) <= set(df.id.iloc[latent.split(y_all, args.seed)[2]]), "graphed posts are not this seed's test split"
    y = y_all[te]
    Xg = G.loc[df.id.iloc[te]].to_numpy(float)
    print(f"test posts with a graph: {len(te)} (base rate {y.mean():.3f}); train {len(tr)}, val {len(va)}", flush=True)

    E = embed(df.post.tolist(), args.encoder)
    xdev = "cuda" if device.type == "cuda" else "cpu"
    preds, minutes = {}, {}

    # text models on the train split
    t0 = time.time()
    PREDS.mkdir(parents=True, exist_ok=True)
    ft_path = PREDS / f"finetune_{args.encoder.replace('/', '__')}_seed{args.seed}_test.npy"  # keyed on the encoder too
    cached = ft_path.exists()
    if cached:
        p_ft_all = np.load(ft_path)
    else:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.encoder)
        enc = tok(df.post.tolist(), padding="max_length", truncation=True, max_length=128, return_tensors="pt")
        ids, mask = enc["input_ids"].to(device), enc["attention_mask"].to(device)
        yt = torch.tensor(y_all, dtype=torch.float32, device=device)
        fa = SimpleNamespace(epochs=3, batch_size=32, lr=2e-5)
        p_full, _ = finetune_run(args.encoder, ids, mask, yt, tr, va, np.arange(len(df)), device, fa, args.seed)
        p_ft_all = p_full
        np.save(ft_path, p_ft_all)
    preds["finetune"] = p_ft_all[te]
    minutes["finetune"] = None if cached else round((time.time() - t0) / 60, 1)  # a cached fit has no timing

    t0 = time.time()
    preds["xgb_text"] = xgb_fit(E[tr], y_all[tr], E[va], y_all[va], args.seed, xdev).predict_proba(E[te])[:, 1]
    minutes["xgb_text"] = round((time.time() - t0) / 60, 1)
    lr = LogisticRegression(C=1.0, max_iter=2000).fit(E[tr], y_all[tr])
    preds["logit_text"] = lr.predict_proba(E[te])[:, 1]
    for k in ("finetune", "xgb_text", "logit_text"):
        s = score(preds[k], y)
        print(f"  {k:18} auc {s['auc']:.3f}  f1 {s['f1']:.3f}  macro-f1 {s['macro_f1']:.3f}  nll {s['nll']:.3f}", flush=True)

    # within-test cross-validation
    folds = list(StratifiedKFold(args.folds, shuffle=True, random_state=args.seed).split(Xg, y))

    def probit(Xtr, ytr, Xva, yva, Xte):
        w, b = fit_probit(np.vstack([Xtr, Xva]), np.concatenate([ytr, yva]), 1.0)
        return norm.cdf(Xte @ w + b)

    def boosted(Xtr, ytr, Xva, yva, Xte):
        return xgb_fit(Xtr, ytr, Xva, yva, args.seed, xdev).predict_proba(Xte)[:, 1]

    L = logit(np.clip(preds["finetune"], 1e-4, 1 - 1e-4))[:, None]
    cv = {"graph_probit": (probit, Xg), "graph_xgb": (boosted, Xg), "text_xgb_cv": (boosted, E[te]),
          "both_xgb": (boosted, np.hstack([E[te], Xg])),
          "stack_text": (probit, L), "stack_text_graph": (probit, np.hstack([L, Xg]))}
    for name, (fn, X) in cv.items():
        t0 = time.time()
        preds[name] = cv_predict(fn, X, y, folds, args.seed)
        minutes[name] = round((time.time() - t0) / 60, 1)
        s = score(preds[name], y)
        print(f"  {name:18} auc {s['auc']:.3f}  f1 {s['f1']:.3f}  macro-f1 {s['macro_f1']:.3f}  nll {s['nll']:.3f}  "
              f"({minutes[name]} min)", flush=True)

    if args.finetune_cv:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.encoder)
        enc = tok(df.post.tolist(), padding="max_length", truncation=True, max_length=128, return_tensors="pt")
        ids, mask = enc["input_ids"].to(device), enc["attention_mask"].to(device)
        yt = torch.tensor(y_all, dtype=torch.float32, device=device)
        fa = SimpleNamespace(epochs=3, batch_size=32, lr=2e-5)
        t0 = time.time()
        p = np.empty(len(y))
        for k, (ftr, fte) in enumerate(folds):
            rng = np.random.default_rng(args.seed + k)
            ftr = rng.permutation(ftr)
            fva, ftr = ftr[: len(ftr) // 10], ftr[len(ftr) // 10:]
            p[fte], _ = finetune_run(args.encoder, ids, mask, yt, te[ftr], te[fva], te[fte], device, fa, args.seed + k)
        preds["text_finetune_cv"] = p
        minutes["text_finetune_cv"] = round((time.time() - t0) / 60, 1)
        s = score(p, y)
        print(f"  {'text_finetune_cv':18} auc {s['auc']:.3f}  f1 {s['f1']:.3f}  macro-f1 {s['macro_f1']:.3f}  "
              f"nll {s['nll']:.3f}  ({minutes['text_finetune_cv']} min)", flush=True)

    pairs = [("finetune", "stack_text_graph"), ("stack_text", "stack_text_graph"), ("finetune", "graph_xgb"),
             ("text_xgb_cv", "graph_xgb"), ("text_xgb_cv", "both_xgb"), ("xgb_text", "finetune")]
    if "text_finetune_cv" in preds:
        pairs += [("text_finetune_cv", "graph_xgb"), ("text_finetune_cv", "graph_probit")]
    diffs = {f"{b} - {a}": paired_bootstrap(preds[a], preds[b], y) for a, b in pairs}
    for k, d in diffs.items():
        print(f"  {k:36} auc {d['auc']['mean']:+.3f} [{d['auc']['lo']:+.3f}, {d['auc']['hi']:+.3f}]  "
              f"nll {d['nll']['mean']:+.4f} [{d['nll']['lo']:+.4f}, {d['nll']['hi']:+.4f}]")

    out = {"campaign": args.campaign, "seed": args.seed, "n_test": int(len(te)), "base_rate": float(y.mean()),
           "n_train": int(len(tr)), "folds": args.folds, "encoder": args.encoder, **describe(device),
           "models": {k: {**score(p, y), "minutes": minutes.get(k)} for k, p in preds.items()},
           "paired_bootstrap": diffs}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "graph_vs_text.json").write_text(json.dumps(out, indent=1))
    np.savez(PREDS / f"graph_vs_text_seed{args.seed}.npz", ids=df.id.iloc[te].to_numpy(), y=y, **preds)


if __name__ == "__main__":
    main()
