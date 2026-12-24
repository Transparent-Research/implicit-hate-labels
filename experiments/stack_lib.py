"""Shared pieces for the stacking experiments on Latent Hatred's 80/10/10 protocol (graph_benchmark.py): the
posts with their graphs of record, the cached fine-tune predictions per seed, the graph models, the probit
combiner fitted on validation posts, scores, paired bootstraps and the summary over seeds. Imported by
soft_graph_stack.py, relation_text.py and multitask_finetune.py so every arm is scored the same way.

The text model's predictions come from graph_benchmark.py's cache (outputs/preds/finetune_*_80_10_10_seed<k>_all.npy):
the fine-tune of each seed's train split, scored on every post. Nothing here retrains it.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from graph_benchmark import FRAC, PREDS, graphs_of_record, lg
from graph_vs_text import paired_bootstrap, score, xgb_fit
from judge_query import fit_probit
from scipy.stats import norm

from ihl import latent

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "exp2"
ENCODER = "answerdotai/ModernBERT-large"


def corpus():
    """df (id, post, y); X, the 45 graph features of record per post (NaN rows where a post has none); the
    feature names; has_graph."""
    df = latent.load_binary()
    G = graphs_of_record()
    G = G.loc[G.index.intersection(df.id)]
    pos = pd.Series(np.arange(len(df)), index=df.id)
    X = np.full((len(df), G.shape[1]), np.nan, np.float32)
    X[pos[G.index].to_numpy()] = G.to_numpy()
    return df, X, list(G.columns), np.isfinite(X[:, 0])


def text_preds(seed, encoder=ENCODER):
    path = PREDS / f"finetune_{encoder.replace('/', '__')}_80_10_10_seed{seed}_all.npy"
    if not path.exists():
        raise SystemExit(f"{path} missing: graph_benchmark.py --seeds {seed + 1} caches the fine-tune of that seed")
    return np.load(path)


def splits(y, seed):
    return latent.split(y, seed, FRAC)


def probit_all(Xtr, ytr, X_all, lam=1.0):
    """L2 probit fitted on (Xtr, ytr), probabilities for every row of X_all (NaN rows read as zeros)."""
    w, b = fit_probit(np.nan_to_num(Xtr), ytr, lam)
    return norm.cdf(np.nan_to_num(X_all) @ w + b), w, b


def xgb_all(Xtr, ytr, Xva, yva, X_all, seed, device):
    """XGBoost with early stopping on the validation rows, probabilities for every row of X_all."""
    m = xgb_fit(np.nan_to_num(Xtr), ytr, np.nan_to_num(Xva), yva, seed, device)
    return m.predict_proba(np.nan_to_num(X_all))[:, 1], m


def combine(parts, va, y, lam=1.0):
    """Probit on the logits of the parts, fitted on the validation posts (the text model never trained on them, and
    neither did the graph models); probabilities for every post, and the weights."""
    Z = np.column_stack([lg(p) for p in parts])
    w, b = fit_probit(Z[va], y[va], lam)
    return norm.cdf(Z @ w + b), {"weights": [float(x) for x in w], "intercept": float(b)}


def scores(models, idx, y):
    return {k: {m: float(v) for m, v in score(p[idx], y[idx]).items()} for k, p in models.items()}


def pairs(models, pairs_, idx, y, n=2000):
    return {f"{b} - {a}": paired_bootstrap(models[a][idx], models[b][idx], y[idx], n=n) for a, b in pairs_}


def summarize(runs, part):
    """mean, sd and per-seed values of each metric for each model in runs[*][part]."""
    out = {}
    for m in dict.fromkeys(m for r in runs for m in r[part]):
        out[m] = {}
        for met in ("auc", "macro_f1", "f1", "nll", "ece"):
            v = [r[part][m][met] for r in runs if m in r[part]]
            out[m][met] = {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)) if len(v) > 1 else None,
                           "per_seed": [float(x) for x in v]}
    return out


def summarize_pairs(runs, part):
    """Mean over seeds of the paired differences, with the per-seed intervals kept."""
    out = {}
    for k in dict.fromkeys(k for r in runs for k in r[part]):
        rows = [r[part][k] for r in runs if k in r[part]]
        out[k] = {met: {"mean": float(np.mean([x[met]["mean"] for x in rows])),
                        "per_seed": [[x[met]["mean"], x[met]["lo"], x[met]["hi"]] for x in rows]}
                  for met in ("auc", "nll")}
    return out


def print_part(title, s):
    print(f"\n{title}: macro-F1 (sd) and AUC over seeds")
    for m, d in s.items():
        print(f"  {m:22} {100 * d['macro_f1']['mean']:6.2f} ({100 * (d['macro_f1']['sd'] or 0):.2f})   auc {d['auc']['mean']:.4f}   nll {d['nll']['mean']:.4f}")


def print_pairs(title, s):
    print(f"\n{title}: paired differences, mean over seeds [per-seed 95% intervals]")
    for k, d in s.items():
        per = "  ".join(f"[{lo:+.3f}, {hi:+.3f}]" for _, lo, hi in d["auc"]["per_seed"])
        print(f"  {k:36} auc {d['auc']['mean']:+.4f}  nll {d['nll']['mean']:+.4f}   {per}")
