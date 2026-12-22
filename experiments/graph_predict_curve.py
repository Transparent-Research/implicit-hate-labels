"""How many graphs does a local graph predictor need? Learning curve on the graphs we have.

A fixed fifth of the graphed posts is held out. The frozen-embedding predictor of graph_predict.py is
fitted on nested subsets of the rest (500, 1,000, 2,000, 4,000, all) and scored on the holdout: wrong
features per post, AUC by feature kind (stated edges, implied edges, the rest), and the routing gain (wrong
features left at a 50% LLM budget, routed by predicted error against random). With --finetune, a
ModernBERT-large fine-tuned end to end with one head per feature is fitted on all training posts and scored
the same way, which says whether fine-tuning moves the curve or only shifts it.

Per feature, AUC is also recorded against the number of positive examples in training, since a feature
with 50 positives in 6,000 posts is limited by its positives, not by the corpus size. Writes
results/exp2/graph_predict_curve.json.

    uv run python experiments/graph_predict_curve.py --finetune --finetune-sizes 1000,2000,4000,all
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from graph_predict import ORDINAL, OUT, levels_of, load_graphs
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from ihl.device import autocast_dtype, describe, pick_device, seed_everything
from ihl.embed import embed

SIZES = (500, 1000, 2000, 4000, None)


def kinds(feats):
    k = {}
    for f in feats:
        if f.startswith("edge:"):
            k[f] = "implied edge" if "implied" in f else "stated edge"
        elif f in ORDINAL or f == "n_hostile_edges":
            k[f] = "ordinal dimension"
        else:
            k[f] = "form / overtness / other"
    return k


def score(P, Y_te, feats, binary, ordinal, kind):
    """P: dict feature -> holdout probabilities (binary: (n,), ordinal: (n, levels))."""
    err = np.zeros(len(Y_te))
    p_err = np.zeros(len(Y_te))
    auc = {}
    for f in binary:
        y = Y_te[:, feats.index(f)].astype(int)
        p = P[f]
        err += (p >= 0.5) != y
        p_err += np.minimum(p, 1 - p)
        if 0 < y.sum() < len(y):
            auc[f] = float(roc_auc_score(y, p))
    for f in ordinal:
        v = Y_te[:, feats.index(f)]
        y = np.minimum(v, 4).astype(int) if f == "n_hostile_edges" else levels_of(f, v)
        pr = P[f]
        err += pr.argmax(1) != y
        p_err += 1 - pr.max(1)
    order = np.argsort(-p_err)
    k = len(err) // 2
    left = np.ones(len(err), bool)
    left[order[:k]] = False
    by_kind = {}
    for kd in set(kind.values()):
        vals = [a for f, a in auc.items() if kind[f] == kd]
        if vals:
            by_kind[kd] = float(np.mean(vals))
    return {"wrong_per_post": float(err.mean()), "predicted_wrong_per_post": float(p_err.mean()),
            "auc_by_kind": by_kind, "auc": auc,
            "routing_50": {"routed": float(err[left].sum() / len(err)), "random": float(err.mean() / 2)}}


def frozen(Z_tr, Y_tr, Z_te, feats, binary, ordinal, C):
    P = {}
    for f in binary + ordinal:
        v = Y_tr[:, feats.index(f)]
        if f in binary:
            y, n = v.astype(int), 2
        elif f == "n_hostile_edges":
            y, n = np.minimum(v, 4).astype(int), 5
        else:
            y, n = levels_of(f, v), ORDINAL[f]
        out = np.zeros((len(Z_te), n))
        present = np.unique(y)
        if len(present) < 2:
            out[:, present[0]] = 1.0
        else:
            m = LogisticRegression(C=C, max_iter=3000).fit(Z_tr, y)
            out[:, m.classes_] = m.predict_proba(Z_te)
        P[f] = out[:, 1] if f in binary else out
    return P


class MultiHead(torch.nn.Module):
    def __init__(self, name, widths):
        super().__init__()
        from transformers import AutoModel
        self.enc = AutoModel.from_pretrained(name)
        self.drop = torch.nn.Dropout(0.1)
        self.head = torch.nn.Linear(self.enc.config.hidden_size, sum(widths))

    def forward(self, ids, mask):
        h = self.enc(input_ids=ids, attention_mask=mask).last_hidden_state.float()
        m = mask.unsqueeze(-1).float()
        return self.head(self.drop((h * m).sum(1) / m.sum(1)))


def finetune(texts, Y, feats, binary, ordinal, tr, te, device, encoder, epochs=4, bs=32, lr=2e-5, seed=0,
             return_model=False):
    from transformers import AutoTokenizer, get_linear_schedule_with_warmup
    seed_everything(seed)
    rng = np.random.default_rng(seed)
    tok = AutoTokenizer.from_pretrained(encoder)
    enc = tok(texts, padding="max_length", truncation=True, max_length=128, return_tensors="pt")
    ids, mask = enc["input_ids"].to(device), enc["attention_mask"].to(device)
    specs = [(f, 1) for f in binary] + [(f, 5 if f == "n_hostile_edges" else ORDINAL[f]) for f in ordinal]
    targets = []
    for f, w in specs:
        v = Y[:, feats.index(f)]
        targets.append(v.astype(int) if w == 1 else (np.minimum(v, 4).astype(int) if f == "n_hostile_edges" else levels_of(f, v)))
    T = torch.tensor(np.stack(targets, 1), device=device)
    model = MultiHead(encoder, [w for _, w in specs]).to(device)
    dtype = autocast_dtype(device)
    tr = rng.permutation(tr)
    va, tr = tr[: len(tr) // 10], tr[len(tr) // 10:]
    opt = torch.optim.AdamW([{"params": model.enc.parameters(), "lr": lr},
                             {"params": model.head.parameters(), "lr": 50 * lr}], weight_decay=0.01)
    steps = epochs * -(-len(tr) // bs)
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)

    def loss_of(out, b):
        total, at = 0.0, 0
        for j, (f, w) in enumerate(specs):
            if w == 1:
                total = total + torch.nn.functional.binary_cross_entropy_with_logits(out[:, at], T[b, j].float())
            else:
                total = total + torch.nn.functional.cross_entropy(out[:, at: at + w], T[b, j])
            at += w
        return total / len(specs)

    def forward(b):
        b = torch.as_tensor(b, device=device)
        L = int(mask[b].sum(1).max())
        with torch.autocast(device.type, dtype=dtype or torch.float32, enabled=dtype is not None):
            return model(ids[b, :L], mask[b, :L]), b

    def evaluate(idx):
        model.eval()
        tot, outs = 0.0, []
        with torch.no_grad():
            for i in range(0, len(idx), 128):
                out, b = forward(idx[i:i + 128])
                tot += loss_of(out.float(), b).item() * len(b)
                outs.append(out.float().cpu())
        return tot / len(idx), torch.cat(outs)

    best, best_state = float("inf"), None
    for ep in range(epochs):
        model.train()
        order = rng.permutation(tr)
        for i in range(0, len(order), bs):
            out, b = forward(order[i:i + bs])
            loss = loss_of(out.float(), b)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
        v, _ = evaluate(va)
        print(f"    epoch {ep} val loss {v:.4f}", flush=True)
        if v < best:
            best, best_state = v, {n: t.detach().clone() for n, t in model.state_dict().items()}
    model.load_state_dict(best_state)
    _, out = evaluate(te)
    P = split_heads(out, specs)
    if return_model:
        return P, model, tok, specs
    return P


def split_heads(out, specs):
    """Logits (n, sum of widths) -> feature -> probabilities: (n,) P(1) for binary, (n, levels) for ordinal."""
    P, at = {}, 0
    for f, w in specs:
        if w == 1:
            P[f] = torch.sigmoid(out[:, at]).numpy()
        else:
            P[f] = torch.softmax(out[:, at: at + w], 1).numpy()
        at += w
    return P


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", default="answerdotai/ModernBERT-large")
    ap.add_argument("--C", type=float, default=0.5)
    ap.add_argument("--finetune", action="store_true")
    ap.add_argument("--finetune-sizes", default="all", help="comma-separated training sizes for the fine-tuned arm, 'all' for the pool")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    G = load_graphs()
    feats = [c for c in G.columns if c not in ("domain", "text")]
    binary = [f for f in feats if f not in ORDINAL and f != "n_hostile_edges"]
    ordinal = [f for f in feats if f in ORDINAL] + ["n_hostile_edges"]
    kind = kinds(feats)
    Y = G[feats].to_numpy(float)
    dom = (G.domain == "mhs").to_numpy()
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(len(G))
    te, tr_all = perm[: len(G) // 5], perm[len(G) // 5:]
    E = embed(G.text.tolist(), args.encoder)
    Z = np.hstack([StandardScaler().fit_transform(E), dom[:, None].astype(float)])
    print(f"{len(G)} graphed posts; holdout {len(te)}, training pool {len(tr_all)}", flush=True)

    rows = []
    for n in SIZES:
        tr = tr_all if n is None else tr_all[:n]
        P = frozen(Z[tr], Y[tr], Z[te], feats, binary, ordinal, args.C)
        s = score(P, Y[te], feats, binary, ordinal, kind)
        n_pos = {f: int(Y[tr, feats.index(f)].sum()) for f in binary}
        rows.append({"model": "frozen + logistic", "n_train": int(len(tr)), **s, "n_pos_train": n_pos})
        print(f"  frozen n={len(tr):5d}  wrong/post {s['wrong_per_post']:.2f}  routing 50% {s['routing_50']['routed']:.2f} "
              f"vs random {s['routing_50']['random']:.2f}  auc " + ", ".join(f"{k} {v:.3f}" for k, v in sorted(s["auc_by_kind"].items())),
              flush=True)

    if args.finetune:
        device = pick_device()
        for n in args.finetune_sizes.split(","):
            tr = tr_all if n == "all" else tr_all[: int(n)]
            P = finetune(G.text.tolist(), Y, feats, binary, ordinal, tr, te, device, args.encoder, seed=args.seed)
            s = score(P, Y[te], feats, binary, ordinal, kind)
            rows.append({"model": "fine-tuned multi-head", "n_train": int(len(tr)), **s,
                         "n_pos_train": {f: int(Y[tr, feats.index(f)].sum()) for f in binary}, **describe(device)})
            print(f"  fine-tuned n={len(tr):5d}  wrong/post {s['wrong_per_post']:.2f}  routing 50% {s['routing_50']['routed']:.2f} "
                  f"vs random {s['routing_50']['random']:.2f}  auc " + ", ".join(f"{k} {v:.3f}" for k, v in sorted(s["auc_by_kind"].items())),
                  flush=True)

    # AUC against positives in training, pooled over sizes: the guideline for "how many graphs"
    pts = [{"feature": f, "kind": kind[f], "n_pos": r["n_pos_train"][f], "n_train": r["n_train"], "auc": a, "model": r["model"]}
           for r in rows for f, a in r["auc"].items()]
    df = pd.DataFrame(pts)
    bins = pd.cut(df.n_pos, [0, 10, 30, 100, 300, 1000, 10000])
    by_pos = df.groupby(["model", bins, "kind"], observed=True).auc.agg(["mean", "size"])
    print("AUC by model, positives in training and feature kind:")
    print(by_pos.to_string())
    out = {"holdout": int(len(te)), "sizes": rows, "features": feats, "kind": kind,
           "auc_by_positives": [{"model": i[0], "n_pos_bin": str(i[1]), "kind": i[2], "mean_auc": float(r["mean"]), "n": int(r["size"])}
                                for i, r in by_pos.iterrows()]}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "graph_predict_curve.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
