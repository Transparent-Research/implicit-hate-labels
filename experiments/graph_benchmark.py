"""The like-for-like number: the graph on the literature's 80/10/10 Latent Hatred protocol, three seeds, macro-F1.

ImpCon (Kim, Park and Han 2022) and AmpleHate (Lee et al. 2025) report macro-F1 on an 80/10/10 split of the
binary task (implicit hate against not hate), three seeds for AmpleHate; our fine-tuned ModernBERT-large on that
protocol is results/exp2/baseline_80_10_10.json. report/graph-vs-text.md measured the graph only on the seed-0
test posts of the 60/20/20 split, with the graph model trained inside the test set. The routed rounds graphed
7,000 posts beyond that test split, so a graph model can now be trained on a train split and scored on a test
split like the text models.

Per seed, split 80/10/10 stratified (ihl.latent.split):
    text          ModernBERT-large fine-tuned on the train split, validation for early stopping (exp2_baseline.run)
    graph_probit  probit on the 45 graph features, fitted on the graphed train posts
    graph_xgb     XGBoost on the graph features, graphed train posts, early stopping on graphed validation posts
    text_recal    probit on logit(text), fitted on graphed validation posts: the control for the stack
    stack         probit on [logit(text), logit(graph_xgb)], fitted on graphed validation posts (the text model
                  never trained on them, so neither input is in-sample)
Test posts without an LLM graph get either the text prediction (`stack_or_text`, what a deployment with partial
graphs does) or the stack on the local predictor's graph (`stack_or_predicted`, outputs/preds/graph_predict_lh.parquet,
feature probabilities in place of 0/1 features; the predictor never sees labels). Every model is scored on the
full test split and on its graphed and ungraphed parts; paired bootstraps on the graphed part. Writes
results/exp2/graph_benchmark.json (aggregates) and outputs/preds/graph_benchmark_seed<k>.npz (ids, no text).

    nohup uv run python experiments/graph_benchmark.py --seeds 3 > data/exp2/graph_benchmark.log 2>&1 &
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
from graph_vs_text import nll, paired_bootstrap, score, xgb_fit
from judge_query import fit_probit
from scipy.special import logit
from scipy.stats import norm
from sklearn.metrics import f1_score

from ihl import graph_features, latent
from ihl.device import describe, pick_device

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "exp2"
OUT = ROOT / "results" / "exp2"
PREDS = ROOT / "outputs" / "preds"
FRAC = (0.8, 0.1, 0.1)


def graphs_of_record():
    """Every v8 Latent Hatred graph, one row per post (the first campaign's graph if a post has several)."""
    frames = []
    for d in sorted(DATA.glob("graph_v8_*")):
        if d.is_dir() and not d.name.endswith("_packs"):
            G = graph_features.load(d)
            if len(G):
                frames.append(G)
    G = pd.concat(frames)
    return G[~G.index.duplicated(keep="first")]


def predicted_graphs(columns):
    """The local predictor's graph for ungraphed posts, in the graph feature order and on the graph's own scale.

    pred:<f> is the predicted value (0/1, or a level index); p:<f> is the confidence in it, always >= 0.5, and is
    not a feature value. Ordinal levels map to level / (levels - 1) as in graph_features; the hostile-edge count
    stays a count (capped at 4 by the predictor), as in red_team.system_graph_pred."""
    from graph_predict import ORDINAL as ORD_LEVELS
    P = pd.read_parquet(PREDS / "graph_predict_lh.parquet")
    if P.empty:   # every post has a graph of record: no predicted graph is needed
        return pd.DataFrame(columns=list(columns), index=P.index, dtype=np.float32)
    missing = [c for c in columns if f"pred:{c}" not in P.columns]
    assert not missing, f"predictor lacks features {missing[:3]}..."
    out = {}
    for c in columns:
        v = P[f"pred:{c}"].astype(float)
        out[c] = v / (ORD_LEVELS[c] - 1) if c in ORD_LEVELS else v
    return pd.DataFrame(out, index=P.index).astype(np.float32)


def lg(p):
    return logit(np.clip(p, 1e-4, 1 - 1e-4))


def macro_f1(p, y):
    return float(f1_score(y, (p >= 0.5).astype(int), average="macro"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--encoder", default="answerdotai/ModernBERT-large")
    ap.add_argument("--epochs", type=int, default=3)
    args = ap.parse_args()

    device = pick_device()
    xdev = "cuda" if device.type == "cuda" else "cpu"
    df = latent.load_binary()
    y_all = df.y.to_numpy()
    pos = pd.Series(np.arange(len(df)), index=df.id)
    G = graphs_of_record()
    G = G.loc[G.index.intersection(df.id)]
    Pg = predicted_graphs(G.columns)
    Pg = Pg.loc[Pg.index.intersection(df.id).difference(G.index)]
    has_graph = np.zeros(len(df), bool)
    has_graph[pos[G.index].to_numpy()] = True
    print(f"{len(df)} posts; {has_graph.sum()} with a graph of record, {len(Pg)} with a predicted graph, "
          f"{len(df) - has_graph.sum() - len(Pg)} with neither", flush=True)
    Xg_all = np.full((len(df), G.shape[1]), np.nan, np.float32)
    Xg_all[pos[G.index].to_numpy()] = G.to_numpy()
    Xp_all = Xg_all.copy()
    Xp_all[pos[Pg.index].to_numpy()] = Pg.to_numpy()

    tok = enc = None
    runs = []
    for seed in range(args.seeds):
        t_seed = time.time()
        tr, va, te = latent.split(y_all, seed, FRAC)
        print(f"\nseed {seed}: train {len(tr)} ({has_graph[tr].sum()} graphed), val {len(va)} ({has_graph[va].sum()}), "
              f"test {len(te)} ({has_graph[te].sum()} graphed, {np.isfinite(Xp_all[te, 0]).sum() - has_graph[te].sum()} predicted)", flush=True)

        # text model: fine-tuned on the train split, predictions for every post, cached
        ft_path = PREDS / f"finetune_{args.encoder.replace('/', '__')}_80_10_10_seed{seed}_all.npy"
        if ft_path.exists():
            p_text = np.load(ft_path)
            minutes_ft = None
        else:
            if tok is None:
                from transformers import AutoTokenizer
                tok = AutoTokenizer.from_pretrained(args.encoder)
                enc = tok(df.post.tolist(), padding="max_length", truncation=True, max_length=128, return_tensors="pt")
                enc = (enc["input_ids"].to(device), enc["attention_mask"].to(device))
            yt = torch.tensor(y_all, dtype=torch.float32, device=device)
            t0 = time.time()
            p_text, _ = finetune_run(args.encoder, enc[0], enc[1], yt, tr, va, np.arange(len(df)), device,
                                     SimpleNamespace(epochs=args.epochs, batch_size=32, lr=2e-5), seed)
            minutes_ft = round((time.time() - t0) / 60, 1)
            PREDS.mkdir(parents=True, exist_ok=True)
            np.save(ft_path, p_text)

        # graph models on the graphed train posts
        trg, vag = tr[has_graph[tr]], va[has_graph[va]]
        teg, teu = te[has_graph[te]], te[~has_graph[te]]
        w, b = fit_probit(Xg_all[trg], y_all[trg], 1.0)
        p_probit_all = norm.cdf(np.nan_to_num(Xp_all) @ w + b)       # defined wherever a graph or a predicted graph exists
        m = xgb_fit(Xg_all[trg], y_all[trg], Xg_all[vag], y_all[vag], seed, xdev)
        p_gxgb_all = m.predict_proba(np.nan_to_num(Xp_all))[:, 1]

        # combiner and control, fitted on the graphed validation posts
        Z = lambda idx, pg: np.column_stack([lg(p_text[idx]), lg(pg[idx])])
        ws, bs = fit_probit(Z(vag, p_gxgb_all), y_all[vag], 1.0)
        wr, br = fit_probit(lg(p_text[vag])[:, None], y_all[vag], 1.0)
        p_stack_all = norm.cdf(Z(np.arange(len(df)), p_gxgb_all) @ ws + bs)
        p_recal_all = norm.cdf(lg(p_text)[:, None] @ wr + br)
        p_stack_or_text = np.where(has_graph, p_stack_all, p_text)
        p_stack_or_pred = np.where(np.isfinite(Xp_all[:, 0]), p_stack_all, p_text)

        y = y_all

        def scores(models, idx):   # a subset can be empty: with the corpus fully graphed, no test post is ungraphed
            return {k: score(p[idx], y[idx]) for k, p in models.items()} if len(idx) else {}

        models_full = {"text": p_text, "stack_or_text": p_stack_or_text, "stack_or_predicted": p_stack_or_pred}
        models_graphed = {"text": p_text, "text_recal": p_recal_all, "graph_probit": p_probit_all, "graph_xgb": p_gxgb_all,
                          "stack": p_stack_all}
        models_ungraphed = {"text": p_text, "stack_predicted": p_stack_all, "graph_xgb_predicted": p_gxgb_all}
        run = {"seed": seed, "n": {"train": len(tr), "train_graphed": int(len(trg)), "val": len(va), "val_graphed": int(len(vag)),
                                   "test": len(te), "test_graphed": int(len(teg)), "test_ungraphed": int(len(teu)),
                                   "test_predicted": int(np.isfinite(Xp_all[teu, 0]).sum())},
               "minutes_finetune": minutes_ft,
               "full_test": scores(models_full, te),
               "graphed_test": scores(models_graphed, teg),
               "ungraphed_test": scores(models_ungraphed, teu),
               "paired_bootstrap_graphed": {} if not len(teg) else {
                   "stack - text_recal": paired_bootstrap(p_recal_all[teg], p_stack_all[teg], y[teg]),
                   "graph_xgb - text": paired_bootstrap(p_text[teg], p_gxgb_all[teg], y[teg]),
                   "graph_probit - text": paired_bootstrap(p_text[teg], p_probit_all[teg], y[teg])},
               "paired_bootstrap_ungraphed": {} if not len(teu) else {
                   "stack_predicted - text": paired_bootstrap(p_text[teu], p_stack_all[teu], y[teu])},
               "stack_weights": {"text_logit": float(ws[0]), "graph_logit": float(ws[1]), "intercept": float(bs)},
               "minutes": round((time.time() - t_seed) / 60, 1)}
        runs.append(run)
        for part in ("full_test", "graphed_test", "ungraphed_test"):
            for k, s in run[part].items():
                print(f"  {part:14} {k:20} auc {s['auc']:.3f}  macro-f1 {s['macro_f1']:.3f}  f1 {s['f1']:.3f}  nll {s['nll']:.3f}", flush=True)
        for k, d in run["paired_bootstrap_graphed"].items():
            print(f"  graphed  {k:26} auc {d['auc']['mean']:+.3f} [{d['auc']['lo']:+.3f}, {d['auc']['hi']:+.3f}]", flush=True)
        np.savez(PREDS / f"graph_benchmark_seed{seed}.npz", ids=df.id.to_numpy()[te], y=y[te], has_graph=has_graph[te],
                 **{k: p[te] for k, p in {**models_full, **models_graphed}.items()})

    def agg(part, model, metric):   # over the seeds where the subset was not empty
        v = [r[part][model][metric] for r in runs if model in r[part]]
        return {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)) if len(v) > 1 else None, "per_seed": [float(x) for x in v]}

    summary = {part: {m: {met: agg(part, m, met) for met in ("auc", "macro_f1", "f1", "nll")}
                      for m in dict.fromkeys(m for r in runs for m in r[part])}
               for part in ("full_test", "graphed_test", "ungraphed_test")}
    out = {"protocol": "Latent Hatred implicit_hate vs not_hate, 80/10/10 stratified by seed (ihl.latent.split), macro-F1 at 0.5",
           "literature": {"AmpleHate (EMNLP 2025), bert-large-ner": 81.94, "AmpleHate, bert-base-ner": 81.46,
                          "BERT (AmpleHate's run)": 77.70, "ImpCon BERT": 77.7, "our fine-tuned ModernBERT-large (baseline_80_10_10.json)": 78.4},
           "encoder": args.encoder, **describe(device), "n_graphed_posts": int(has_graph.sum()), "n_predicted_posts": int(len(Pg)),
           "summary": summary, "runs": runs}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "graph_benchmark.json").write_text(json.dumps(out, indent=1))
    print("\nmacro-F1 over seeds (mean, sd):")
    for part in summary:
        for m, s in summary[part].items():
            print(f"  {part:14} {m:20} {100 * s['macro_f1']['mean']:.2f} ({100 * (s['macro_f1']['sd'] or 0):.2f})   auc {s['auc']['mean']:.3f}")


if __name__ == "__main__":
    main()
