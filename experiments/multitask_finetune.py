"""The multi-task fine-tune: the crowd label head beside the 45 graph-feature heads (item 1 of NEXT.md's
edge-weights list).

ModernBERT-large with one head per graph feature (graph_predict_curve.MultiHead) and one label head in front.
Graph targets: every graphed post of both corpora except this seed's Latent Hatred validation and test posts,
whose graphs stay unseen so the heads' probabilities on them are honest (soft_graph_stack.py --soft multitask).
Label targets: the train split's human labels. Each step's batch is drawn from the union; the label loss
averages over the labeled posts in the batch, the feature loss over the heads, weighted --label-weight : 1.
Early stopping by the label NLL on the validation posts, checked --evals-per-epoch times per epoch. Same
optimizer, schedule, batch size and 128-token window as the fine-tune it is compared with (exp2_baseline.run).

Outputs per run (frac, seed):
  outputs/models/multitask_<frac>_seed<k>/         model.pt, spec.json (encoder, heads, holdout ids = the test split)
  outputs/preds/multitask_<frac>_seed<k>.parquet    every Latent Hatred post, no text: p_label, soft:<feature> (the
                                                    expected value on the feature's scale), pred:<feature>, p:<feature>
  results/exp2/multitask.json                       the label head on the test split against the cached fine-tune of
                                                    the same split (paired bootstrap); the feature heads against the
                                                    LLM's graphs of the test posts (wrong features per post, AUC by kind)

    uv run python experiments/multitask_finetune.py --frac 0.6,0.2,0.2 --seed 0      # the red team's split
    uv run python experiments/multitask_finetune.py --frac 0.8,0.1,0.1 --seed 0      # the benchmark's protocol
"""

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from graph_predict import ORDINAL, load_graphs
from graph_predict_curve import MultiHead, kinds, split_heads
from graph_predict_curve import score as feature_score
from graph_vs_text import paired_bootstrap, score
from soft_graph_stack import expected_values, specs_of, targets_of
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from ihl import latent
from ihl.device import autocast_dtype, describe, pick_device, seed_everything

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "exp2"
PREDS = ROOT / "outputs" / "preds"
MODELS = ROOT / "outputs" / "models"


def run_name(frac, seed, suffix=""):
    return f"multitask_{'_'.join(str(round(100 * f)) for f in frac)}_seed{seed}{suffix}"


def cached_finetune(frac, seed, encoder):
    """The plain fine-tune's predictions for every post on this split, from graph_benchmark.py (80/10/10) or
    graph_vs_text.py (60/20/20, seed 0); None when not cached."""
    enc = encoder.replace("/", "__")
    path = PREDS / (f"finetune_{enc}_80_10_10_seed{seed}_all.npy" if frac == (0.8, 0.1, 0.1) else f"finetune_{enc}_seed{seed}_test.npy")
    return np.load(path) if path.exists() and frac in ((0.8, 0.1, 0.1), (0.6, 0.2, 0.2)) else None


def predict_all(model, ids, mask, idx, device, dtype, bs=128):
    model.eval()
    lengths = mask.sum(1).cpu().numpy()
    order = idx[np.argsort(lengths[idx], kind="stable")]
    out = torch.empty((len(idx), model.head.out_features))
    pos = {j: i for i, j in enumerate(idx)}
    with torch.no_grad():
        for i in range(0, len(order), bs):
            b = torch.as_tensor(order[i:i + bs], device=device)
            L = int(mask[b].sum(1).max())
            with torch.autocast(device.type, dtype=dtype or torch.float32, enabled=dtype is not None):
                o = model(ids[b, :L], mask[b, :L])
            out[[pos[j] for j in order[i:i + bs]]] = o.float().cpu()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frac", default="0.6,0.2,0.2")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--encoder", default="answerdotai/ModernBERT-large")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--label-weight", type=float, default=1.0)
    ap.add_argument("--evals-per-epoch", type=int, default=2)
    ap.add_argument("--no-mhs", action="store_true", help="graph targets from Latent Hatred only")
    ap.add_argument("--limit", type=int, default=0, help="smoke test: this many training rows")
    ap.add_argument("--augment", action="store_true",
                    help="append the LLM's context notes for the lexicon terms a text contains (ihl.notes; lexicon from training posts only)")
    ap.add_argument("--max-length", type=int, default=None, help="token window; 128 as the fine-tune, 192 with --augment")
    ap.add_argument("--min-posts", type=int, default=3, help="a lexicon term must be noted in this many training posts")
    ap.add_argument("--nodes", action="store_true",
                    help="add one 5-way head per inventory node (outputs/graphs/edges_nodes.parquet, node_inventory.py export): absent, "
                         "stated, implied at deniability none / plausible / high, the strongest carriage when a post has several edges to the node")
    ap.add_argument("--regraph", default=None, metavar="CAMPAIGN",
                    help="a second v8 graph of some training posts (data/exp2/<campaign>, e.g. regraph_v8_train): a feature the two graphs "
                         "disagree on gets weight --disagree-weight in the feature loss, the LLM's own noise floor as a soft target")
    ap.add_argument("--disagree-weight", type=float, default=0.0)
    ap.add_argument("--lexicon", default="modal", choices=("modal", "canonical"),
                    help="modal: each term's most common note; canonical: Opus's one-sentence entry with the group it stands in for "
                         "(experiments/notes_lexicon.py export), for the terms noted in training posts")
    args = ap.parse_args()
    frac = tuple(float(x) for x in args.frac.split(","))
    max_length = args.max_length or (192 if args.augment else 128)
    name = run_name(frac, args.seed, (("_aug" if args.lexicon == "modal" else "_augc") if args.augment else "") + ("_nodes" if args.nodes else "")
                    + ("_soft" if args.regraph else ""))
    device = pick_device()
    dtype = autocast_dtype(device)
    seed_everything(args.seed)
    t_start = time.time()

    df = latent.load_binary()
    y_all = df.y.to_numpy()
    tr, va, te = latent.split(y_all, args.seed, frac)
    G = load_graphs()
    if args.no_mhs:
        G = G[G.domain == "lh"]
    feats = [c for c in G.columns if c not in ("domain", "text")]
    specs = specs_of(feats)
    kind = kinds(feats)
    lh_ids = df.id.to_numpy()
    unseen = set(lh_ids[va]) | set(lh_ids[te])
    train_ids = set(lh_ids[tr])
    # rows: every LH post (label where in train, graph where of record and not held out) plus MHS graphed comments
    G_lh = G[G.domain == "lh"]
    G_mhs = G[G.domain == "mhs"]
    rows = pd.DataFrame({"id": lh_ids, "text": df.post.to_numpy(), "label": np.where(np.isin(lh_ids, list(train_ids)), y_all, np.nan)})
    rows["graph"] = rows.id.isin(G_lh.index) & ~rows.id.isin(unseen)
    mrows = pd.DataFrame({"id": G_mhs.index.to_numpy(), "text": G_mhs.text.to_numpy(), "label": np.nan, "graph": True})
    rows = pd.concat([rows, mrows], ignore_index=True)
    n_lh = len(df)
    Y = np.full((len(rows), len(feats)), np.nan)
    g_all = pd.concat([G_lh[feats], G_mhs[feats]])
    g_all = g_all[~g_all.index.duplicated()]
    have = rows.graph.to_numpy()
    Y[have] = g_all.reindex(rows.id[have]).to_numpy(float)
    T = np.zeros((len(rows), len(specs)), np.int64)
    T[have] = targets_of(Y[have], feats, specs)
    W = np.ones((len(rows), len(specs)), np.float32)      # per (row, feature) weight in the feature loss
    n_regraph = 0
    if args.regraph:
        from ihl import graph_features
        G2 = graph_features.load(ROOT / "data" / "exp2" / args.regraph)
        G2 = G2.loc[G2.index.intersection(rows.id[have])]
        T2 = targets_of(G2[feats].to_numpy(float), feats, specs)
        row_at = {i: k for k, i in enumerate(rows.id)}
        r2 = np.array([row_at[i] for i in G2.index])
        disagree = T[r2] != T2
        W[r2] = np.where(disagree, args.disagree_weight, 1.0)
        n_regraph = len(G2)
        print(f"re-graphs: {n_regraph} training posts have a second graph; the two differ on {disagree.sum(1).mean():.2f} of {len(specs)} "
              f"features per post; disagreeing features weighted {args.disagree_weight}", flush=True)
    node_names = []
    if args.nodes:
        EN = pd.read_parquet(ROOT / "outputs" / "graphs" / "edges_nodes.parquet")
        EN = EN[EN.own & (EN.valence == "hostile") & ~EN.node.str.startswith("other:")]
        carriage = np.where(EN.stated, 1, EN.deniability.map({"none": 2, "plausible": 3, "high": 4}).to_numpy())
        EN = EN.assign(c=carriage)
        node_names = sorted(EN.node.unique())
        node_at = {n: j for j, n in enumerate(node_names)}
        row_at = {i: k for k, i in enumerate(rows.id)}
        TN = np.zeros((len(rows), len(node_names)), np.int64)
        strongest = EN.groupby(["id", "node"]).c.min()     # 1 stated beats 2 implied/none beats 3 plausible beats 4 high
        for (pid, node), c in strongest.items():
            if pid in row_at:
                TN[row_at[pid], node_at[node]] = c
        T = np.hstack([T, TN])
        W = np.hstack([W, np.ones((len(rows), len(node_names)), np.float32)])
        specs = specs + [(f"node:{n}", 5) for n in node_names]
        print(f"node heads: {len(node_names)} inventory nodes; {int((TN > 0).sum())} (post, node) edges in the training table", flush=True)
    train_rows = np.flatnonzero(have | rows.label.notna().to_numpy())
    train_rows = train_rows[~np.isin(train_rows, np.concatenate([va, te]))]   # LH val and test rows are at positions va, te
    if args.limit:
        train_rows = np.random.default_rng(args.seed).permutation(train_rows)[: args.limit]
    n_label = int(rows.label.iloc[train_rows].notna().sum())
    n_graph = int(have[train_rows].sum())
    print(f"{name}: {len(train_rows)} training rows ({n_label} labeled, {n_graph} with a graph, {int((train_rows >= n_lh).sum())} MHS); "
          f"val {len(va)}, test {len(te)} ({describe(device)})", flush=True)

    augmenter = None
    texts = rows.text.tolist()
    if args.augment:
        from ihl.notes import Augmenter, build_lexicon
        notes = pd.read_parquet(ROOT / "outputs" / "graphs" / "context_notes.parquet")
        lex = build_lexicon(notes, set(rows.id.iloc[train_rows]), min_posts=args.min_posts)
        if args.lexicon == "canonical":
            canon = pd.DataFrame(json.loads((ROOT / "outputs" / "lexicon" / "notes_canonical.json").read_text())["terms"])
            canon["meaning"] = [m.rstrip(". ") + (f". Stands in for {g}." if g.strip().lower() != "none" else ".")
                                for m, g in zip(canon.meaning, canon.stands_in_for)]
            lex = lex[["term", "posts"]].merge(canon[["term", "meaning"]], on="term", how="inner")
        augmenter = Augmenter(lex)
        texts = [augmenter(t) for t in texts]
        n_aug = sum(t != o for t, o in zip(texts, rows.text))
        print(f"lexicon: {len(lex)} terms from the training posts' notes; {n_aug} of {len(texts)} texts augmented "
              f"({sum(t != o for t, o in zip(texts[:n_lh], rows.text[:n_lh]))} of {n_lh} Latent Hatred posts)", flush=True)
    tok = AutoTokenizer.from_pretrained(args.encoder)
    enc = tok(texts, padding="max_length", truncation=True, max_length=max_length, return_tensors="pt")
    ids, mask = enc["input_ids"].to(device), enc["attention_mask"].to(device)
    lengths = mask.sum(1).cpu().numpy()
    label = torch.tensor(np.nan_to_num(rows.label.to_numpy(), nan=0.0), dtype=torch.float32, device=device)
    has_label = torch.tensor(rows.label.notna().to_numpy(), device=device)
    has_graph = torch.tensor(have, device=device)
    Tt = torch.tensor(T, device=device)
    Wt = torch.tensor(W, device=device)

    model = MultiHead(args.encoder, [1] + [w for _, w in specs]).to(device)
    opt = torch.optim.AdamW([{"params": model.enc.parameters(), "lr": args.lr},
                             {"params": model.head.parameters(), "lr": 50 * args.lr}], weight_decay=0.01)
    steps_per_epoch = -(-len(train_rows) // args.batch_size)
    steps = args.epochs * steps_per_epoch
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
    rng = np.random.default_rng(args.seed)

    def batches(idx, size):
        idx = rng.permutation(idx)
        idx = idx[np.argsort(lengths[idx], kind="stable")]
        out = [idx[i:i + size] for i in range(0, len(idx), size)]
        return [out[i] for i in rng.permutation(len(out))]

    def losses(out, b):
        lab = has_label[b]
        l_label = torch.nn.functional.binary_cross_entropy_with_logits(out[lab, 0], label[b][lab]) if lab.any() else out.sum() * 0
        g = has_graph[b]
        l_feat, at = out.sum() * 0, 1
        if g.any():
            og, tg, wg = out[g], Tt[b][g], Wt[b][g]
            for j, (f, w) in enumerate(specs):
                if w == 1:
                    lj = torch.nn.functional.binary_cross_entropy_with_logits(og[:, at], tg[:, j].float(), reduction="none")
                else:
                    lj = torch.nn.functional.cross_entropy(og[:, at: at + w], tg[:, j], reduction="none")
                l_feat = l_feat + (lj * wg[:, j]).sum() / wg[:, j].sum().clamp(min=1.0)
                at += w
            l_feat = l_feat / len(specs)
        return l_label, l_feat

    def forward(b):
        b = torch.as_tensor(b, device=device)
        L = int(mask[b].sum(1).max())
        with torch.autocast(device.type, dtype=dtype or torch.float32, enabled=dtype is not None):
            return model(ids[b, :L], mask[b, :L]).float(), b

    def val_nll():
        out = predict_all(model, ids, mask, va, device, dtype)
        p = np.clip(torch.sigmoid(out[:, 0]).numpy(), 1e-6, 1 - 1e-6)
        yv = y_all[va]
        return float(-(yv * np.log(p) + (1 - yv) * np.log(1 - p)).mean())

    eval_every = max(1, steps_per_epoch // args.evals_per_epoch)
    best, best_state, best_step, step = float("inf"), None, -1, 0
    history = []
    for epoch in range(args.epochs):
        model.train()
        run_l, run_f, n_b = 0.0, 0.0, 0
        for b in batches(train_rows, args.batch_size):
            out, bt = forward(b)
            l_label, l_feat = losses(out, bt)
            loss = args.label_weight * l_label + l_feat
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            run_l += float(l_label.detach())
            run_f += float(l_feat.detach())
            n_b += 1
            if step % eval_every == 0 or step == steps:
                v = val_nll()
                history.append({"step": step, "epoch": round(step / steps_per_epoch, 2), "val_label_nll": v,
                                "train_label_loss": run_l / n_b, "train_feature_loss": run_f / n_b})
                print(f"    step {step}/{steps} (epoch {step / steps_per_epoch:.2f})  val label nll {v:.4f}  "
                      f"train label {run_l / n_b:.4f}  features {run_f / n_b:.4f}  {(time.time() - t_start) / 60:.1f} min", flush=True)
                run_l, run_f, n_b = 0.0, 0.0, 0
                if v < best:
                    best, best_step = v, step
                    best_state = copy.deepcopy({n: t.detach().cpu() for n, t in model.state_dict().items()})
                model.train()
    model.load_state_dict(best_state)
    minutes_train = round((time.time() - t_start) / 60, 1)

    # predictions for every Latent Hatred post
    out = predict_all(model, ids, mask, np.arange(n_lh), device, dtype)
    p_label = torch.sigmoid(out[:, 0]).numpy()
    P = split_heads(out[:, 1:], specs)
    feat_specs = [(f, w) for f, w in specs if not f.startswith("node:")]
    ev = expected_values(P, feat_specs)
    table = {"p_label": p_label}
    for f, w in specs:
        if f.startswith("node:"):
            table[f"pred:{f}"] = P[f].argmax(1)
            table[f"p:{f}"] = P[f].max(1)
            table[f"pedge:{f}"] = 1 - P[f][:, 0]
            continue
        table[f"soft:{f}"] = ev[f]
        if w == 1:
            table[f"pred:{f}"] = (P[f] >= 0.5).astype(int)
            table[f"p:{f}"] = np.where(P[f] >= 0.5, P[f], 1 - P[f])
        else:
            table[f"pred:{f}"] = P[f].argmax(1)
            table[f"p:{f}"] = P[f].max(1)
    preds = pd.DataFrame(table, index=pd.Index(lh_ids, name="id"))
    PREDS.mkdir(parents=True, exist_ok=True)
    preds.to_parquet(PREDS / f"{name}.parquet")
    mdir = MODELS / name
    mdir.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, mdir / "model.pt")
    if augmenter is not None:
        augmenter.save(mdir / "lexicon.json")
    (mdir / "spec.json").write_text(json.dumps({
        "encoder": args.encoder, "frac": list(frac), "seed": args.seed, "label_weight": args.label_weight,
        "augment": bool(args.augment), "lexicon": args.lexicon if args.augment else None, "max_length": max_length,
        "regraph": args.regraph, "n_regraph": n_regraph, "disagree_weight": args.disagree_weight if args.regraph else None,
        "lexicon_terms": None if augmenter is None else len(augmenter.meaning),
        "widths": [1] + [w for _, w in specs], "specs": [[f, w] for f, w in specs], "label_head": 0, "nodes": node_names,
        "holdout_ids": [str(i) for i in lh_ids[np.concatenate([va, te])]], "test_ids": [str(i) for i in lh_ids[te]],
        "train_labeled": n_label, "train_graphs": n_graph, "best_step": best_step, "steps": steps}, indent=1))

    # scores: the label head on the test split against the cached fine-tune; the feature heads against the LLM's graphs
    y_te = y_all[te]
    res = {"name": name, "frac": list(frac), "seed": args.seed, "label_weight": args.label_weight, "epochs": args.epochs,
           "augment": bool(args.augment), "max_length": max_length, "lexicon_terms": None if augmenter is None else len(augmenter.meaning),
           "regraph": args.regraph, "n_regraph": n_regraph, "disagree_weight": args.disagree_weight if args.regraph else None,
           "mhs_graphs": not args.no_mhs, "n": {"train_rows": int(len(train_rows)), "train_labeled": n_label, "train_graphs": n_graph,
                                                  "val": int(len(va)), "test": int(len(te))},
           "best_step": best_step, "steps": steps, "history": history, "minutes_train": minutes_train,
           "test": {"multitask": {k: float(v) for k, v in score(p_label[te], y_te).items()}}, **describe(device)}
    p_ft = cached_finetune(frac, args.seed, args.encoder)
    if p_ft is not None:
        res["test"]["finetune"] = {k: float(v) for k, v in score(p_ft[te], y_te).items()}
        res["paired_bootstrap"] = {"multitask - finetune": paired_bootstrap(p_ft[te], p_label[te], y_te)}
    graphed_te = te[np.isin(lh_ids[te], G_lh.index)]
    if len(graphed_te):
        Yte = G_lh[feats].reindex(lh_ids[graphed_te]).to_numpy(float)
        binary = [f for f, w in feat_specs if w == 1]
        ordinal = [f for f, w in feat_specs if w > 1]
        Pte = {f: P[f][graphed_te] for f, _ in feat_specs}
        fs = feature_score(Pte, Yte, feats, binary, ordinal, kind)
        res["features_test"] = {"n": int(len(graphed_te)), "wrong_per_post": fs["wrong_per_post"],
                                "predicted_wrong_per_post": fs["predicted_wrong_per_post"], "auc_by_kind": fs["auc_by_kind"]}
    if args.nodes and len(te):
        TNte = T[te, len(feat_specs):]
        pred = np.stack([P[f"node:{n}"][te].argmax(1) for n in node_names], 1)
        tp_e = ((pred > 0) & (TNte > 0)).sum(); fp_e = ((pred > 0) & (TNte == 0)).sum(); fn_e = ((pred == 0) & (TNte > 0)).sum()
        tp_c = ((pred == TNte) & (TNte > 0)).sum()
        prec, rec = tp_e / max(tp_e + fp_e, 1), tp_e / max(tp_e + fn_e, 1)
        res["nodes_test"] = {"n_nodes": len(node_names), "edges_llm": int((TNte > 0).sum()), "edges_predicted": int((pred > 0).sum()),
                             "edge_precision": float(prec), "edge_recall": float(rec), "edge_f1": float(2 * prec * rec / max(prec + rec, 1e-9)),
                             "carriage_exact_recall": float(tp_c / max((TNte > 0).sum(), 1)),
                             "posts_exact": float((pred == TNte).all(1).mean())}
        nt = res["nodes_test"]
        print(f"  node edges on {len(te)} test posts: LLM {nt['edges_llm']}, predicted {nt['edges_predicted']}, precision {prec:.3f} recall {rec:.3f} "
              f"f1 {nt['edge_f1']:.3f}; carriage exact {nt['carriage_exact_recall']:.3f}; posts fully right {nt['posts_exact']:.3f}")
    path = OUT / "multitask.json"
    prev = json.loads(path.read_text()) if path.exists() else {"runs": {}}
    prev["runs"][name] = res
    OUT.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(prev, indent=1))
    m = res["test"]["multitask"]
    print(f"{name}: test auc {m['auc']:.4f}  macro-f1 {m['macro_f1']:.4f}  nll {m['nll']:.4f}  (best step {best_step}, {minutes_train} min)")
    if p_ft is not None:
        f = res["test"]["finetune"]
        d = res["paired_bootstrap"]["multitask - finetune"]
        print(f"  fine-tune    auc {f['auc']:.4f}  macro-f1 {f['macro_f1']:.4f}  nll {f['nll']:.4f};  multitask - finetune auc "
              f"{d['auc']['mean']:+.4f} [{d['auc']['lo']:+.4f}, {d['auc']['hi']:+.4f}]  nll {d['nll']['mean']:+.4f} [{d['nll']['lo']:+.4f}, {d['nll']['hi']:+.4f}]")
    if "features_test" in res:
        ft = res["features_test"]
        print(f"  feature heads on {ft['n']} graphed test posts: wrong/post {ft['wrong_per_post']:.2f}  "
              + "  ".join(f"{k} {v:.3f}" for k, v in sorted(ft["auc_by_kind"].items())))


if __name__ == "__main__":
    main()
