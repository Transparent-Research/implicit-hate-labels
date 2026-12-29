"""Graph heads on the Latent Hatred classifier (NEXT.md, "Graph heads inside the encoder"; the program's item 2).

ModernBERT-large fine-tuned on the binary task (implicit hate against not hate) on the literature's 80/10/10 protocol
(ihl.latent.split, three seeds, macro-F1 at 0.5), with the graph heads of experiments/graph_heads.py on the token
states of the supervised layers (--layers, default 17 and the final norm), trained on the network labels of the
training posts. Loss: BCE on the label + lambda x the graph loss.

Arms (--arms):

  control   lambda 0, the mean-pooled text logit only (the recipe of exp2_baseline.run: every layer trained at 2e-5,
            the head at 1e-3, warm-up and linear decay, the best validation epoch)
  aux03 / aux1 / aux3   lambda 0.3 / 1 / 3
  read0 / read1   the edge read: every token a candidate edge gated by its predicate probability, its features from
            its state, the state its arc points at and its relation vector; their weighted sum joins the text logit

    HF_HUB_OFFLINE=1 uv run python experiments/graph_heads_lh.py targets
    HF_HUB_OFFLINE=1 uv run python experiments/graph_heads_lh.py fit --arms control,aux1,read1 --seeds 3
    uv run python experiments/graph_heads_lh.py compare

Outputs: outputs/graph_heads/lh_<arm>_seed<k>.{json,npz}; results/exp6/graph_heads_lh.json. Every arm is paired on the
test posts with the control, with the cached text fine-tune of report/graph-vs-text.md (outputs/preds/finetune_*_80_10_10_
seed<k>_all.npy) and with its text + graph stack (outputs/preds/graph_benchmark_seed<k>.npz), on the same splits.
"""

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

os.environ.setdefault("TORCH_DISABLE_NATIVE_JIT", "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from sklearn.metrics import f1_score, roc_auc_score  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))

import joint_rater_edges as J  # noqa: E402
from encoder_probes import MIN_NODE_TRAIN, MODEL, TAGS, ARC_TYPES, batch_tensors, batches, build_targets  # noqa: E402
from graph_heads import (ATTRS, CONFIGS, D_H, WORK, GraphHeadsModel, Heads, SoftGraphReader, batch_targets, build_preds,  # noqa: E402
                         graph_losses, heads_eval)

from ihl import latent  # noqa: E402
from ihl.device import autocast_dtype, describe, pick_device, seed_everything  # noqa: E402

LABELS = ROOT / "data" / "exp2" / "network_labels_lh"
TARGETS = WORK / "lh_targets.pt"
PREDS = WORK / "lh_preds.pt"
OUT = ROOT / "results" / "exp6" / "graph_heads_lh.json"
BENCH = ROOT / "outputs" / "preds"
MAX_LEN = 128
FRAC = (0.8, 0.1, 0.1)
PAIRS = [("control", "aux03"), ("control", "aux1"), ("control", "aux3"), ("control", "read0"), ("control", "read1"), ("read0", "read1")]


def cmd_targets(args):
    df = latent.load_binary()
    d = torch.load(J.DATA, weights_only=False)
    inventory = {n.lower() for n in d["nodes"]}
    ids, texts = df.id.tolist(), df.post.tolist()
    build_targets(ids, texts, LABELS, "lh", inventory, {}, TARGETS, MAX_LEN)
    build_preds(ids, texts, LABELS, "lh", PREDS, MAX_LEN)


class LHModel(GraphHeadsModel):
    def __init__(self, cfg, device, train_from, layers, n_nodes, d_rel):
        nn.Module.__init__(self)
        from transformers import AutoModel
        self.backbone = AutoModel.from_pretrained(MODEL)
        for name, p in self.backbone.named_parameters():
            layer = int(name.split(".")[1]) if name.startswith("layers.") else None
            p.requires_grad_(train_from == 0 or (layer is not None and layer >= train_from) or name.startswith("final_norm"))
        H = self.backbone.config.hidden_size
        self.n_layers = self.backbone.config.num_hidden_layers
        self.layers = list(layers)
        self.heads = nn.ModuleDict({str(l): Heads(H, n_nodes, d_rel) for l in self.layers})
        self.states = {}
        for l in self.layers:
            if l <= self.n_layers:
                self.backbone.layers[l - 1].register_forward_hook(self._hook(l))
        self.drop = nn.Dropout(0.1)
        self.cls = nn.Linear(H, 1)
        self.read = bool(cfg.get("read"))
        if self.read:
            self.reader = SoftGraphReader(self.heads[str(max(self.layers))], H, d_rel)
            self.w = nn.Linear(D_H, 1)
            nn.init.zeros_(self.w.weight); nn.init.zeros_(self.w.bias)
        self.to(device)

    def logits(self, text, states, valid):
        z = self.cls(self.drop(text)).squeeze(-1)
        if self.read:
            f, gate = self.reader.features(states[max(self.layers)], valid)
            z = z + (gate * self.w(f).squeeze(-1)).sum(1)
        return z


def predict(model, T, idx, device, dtype, bs=128):
    model.eval()
    out = np.zeros(len(T["ids"]))
    with torch.no_grad():
        for b in batches(np.asarray(idx), T["len"].numpy(), bs, None):
            Tb, ib, input_ids, attn, valid = batch_tensors(T, b, device)
            text, states = model.encode(input_ids, attn, valid, dtype)
            out[ib.numpy()] = torch.sigmoid(model.logits(text, states, valid)).cpu().numpy()
    return out[np.asarray(idx)]


def score(p, y):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return {"n": int(len(y)), "macro_f1": float(f1_score(y, (p >= 0.5).astype(int), average="macro")), "f1": float(f1_score(y, (p >= 0.5).astype(int))),
            "auc": float(roc_auc_score(y, p)), "nll": float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())}


def paired(pa, pb, y, n=2000, seed=0, shared=False):
    """b - a in macro-F1, AUC and NLL with 95% intervals, resampling test posts (one draw per seed, the seeds pooled).
    shared: every seed scores the same test posts in the same order (White), so one draw per replicate serves all seeds
    and the seeds' correlated errors stay in the interval; otherwise each seed's split is its own sample (Latent Hatred)."""
    rng = np.random.default_rng(seed)
    if shared:
        assert all(len(yy) == len(y[0]) and (yy == y[0]).all() for yy in y)
    d = {"macro_f1": [], "auc": [], "nll": []}
    for _ in range(n):
        diffs = {k: 0.0 for k in d}
        i0 = rng.integers(0, len(y[0]), len(y[0])) if shared else None
        for a, b, yy in zip(pa, pb, y):
            i = i0 if shared else rng.integers(0, len(yy), len(yy))
            if yy[i].min() == yy[i].max():
                continue
            sa, sb = score(a[i], yy[i]), score(b[i], yy[i])
            for k in d:
                diffs[k] += (sb[k] - sa[k]) / len(y)
        for k in d:
            d[k].append(diffs[k])
    return {k: {"mean": float(np.mean(v)), "lo": float(np.percentile(v, 2.5)), "hi": float(np.percentile(v, 97.5))} for k, v in d.items()}


def fit_arm(arm, seed, T, P, y, device, args):
    from transformers import get_linear_schedule_with_warmup
    cfg = {**CONFIGS[arm], "arm": arm, "layers": args.layers, "train_from": args.train_from, "lr_encoder": args.lr_encoder, "lr_heads": args.lr_heads,
           "batch": args.batch, "epochs": args.epochs, "warmup": args.warmup, "lower_weight": args.lower_weight, "protocol": "80/10/10 ihl.latent.split"}
    seed_everything(seed)
    tr, va, te = latent.split(y, seed, FRAC)
    if args.limit:
        tr = tr[: args.limit]
    sm = T["spans"]["meta"]
    counts = torch.bincount(sm[torch.isin(sm[:, 0], torch.as_tensor(np.sort(tr))), 1], minlength=len(T["node_names"]))
    keep_cls = counts >= MIN_NODE_TRAIN
    cls_map = torch.full((len(T["node_names"]),), -1, dtype=torch.long)
    cls_map[keep_cls] = torch.arange(int(keep_cls.sum()))
    layers = [int(x) for x in args.layers.split(",")]
    model = LHModel(cfg, device, args.train_from, layers, int(keep_cls.sum()), P["E"].shape[1])
    dtype = autocast_dtype(device)
    enc_p = [p for p in model.backbone.parameters() if p.requires_grad]
    head_p = list(model.heads.parameters()) + (list(model.reader.proj.parameters()) + list(model.w.parameters()) if model.read else [])
    cls_p = list(model.cls.parameters())
    opt = torch.optim.AdamW([{"params": enc_p, "lr": args.lr_encoder, "weight_decay": 0.01}, {"params": cls_p, "lr": args.lr_heads, "weight_decay": 0.01},
                             {"params": head_p, "lr": args.lr_heads, "weight_decay": 0.0}])
    lens = T["len"].numpy()
    steps = args.epochs * int(np.ceil(len(tr) / args.batch))
    sched = get_linear_schedule_with_warmup(opt, int(args.warmup * steps), steps)
    rng = np.random.default_rng(seed)
    yt = torch.as_tensor(y, dtype=torch.float32, device=device)
    have = T["have_given"].numpy()
    lam = cfg["lam"]
    lw = {l: (1.0 if l == max(layers) else args.lower_weight) for l in layers}
    best, best_state, best_epoch = float("inf"), None, -1
    t0 = time.time()
    print(f"lh {arm} seed {seed}: lambda {lam}, layers {layers}, trainable from {args.train_from} ({sum(p.numel() for p in enc_p) / 1e6:.0f}M), "
          f"train {len(tr)} ({int(have[tr].sum())} labeled), val {len(va)}, test {len(te)}", flush=True)
    for ep in range(args.epochs):
        model.train()
        sums = {}
        for bi, idx in enumerate(batches(tr, lens, args.batch, rng)):
            Tb, ib, input_ids, attn, valid = batch_tensors(T, idx, device)
            text, states = model.encode(input_ids, attn, valid, dtype)
            loss = F.binary_cross_entropy_with_logits(model.logits(text, states, valid), yt[ib.to(device)])
            sums["bce"] = sums.get("bce", 0.0) + loss.item()
            if lam > 0:
                labeled = torch.as_tensor(have[idx], device=device)
                bt = batch_targets(T, P, idx, Tb, valid & labeled[:, None], cls_map, device)
                for l in layers:
                    terms = graph_losses(model.heads[str(l)], states[l], valid & labeled[:, None], bt, True)
                    loss = loss + lam * lw[l] * sum(terms.values())
                    for k_, v in terms.items():
                        sums[f"{k_}@{l}"] = sums.get(f"{k_}@{l}", 0.0) + v.item()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(enc_p + head_p + cls_p, 1.0)
            opt.step(); sched.step()
            if bi % 200 == 0:
                print(f"    epoch {ep} batch {bi}: " + " ".join(f"{k_} {v / (bi + 1):.3f}" for k_, v in sums.items()) + f" ({(time.time() - t0) / 60:.1f} min)", flush=True)
        pv = predict(model, T, va, device, dtype)
        sv = score(pv, y[va])
        print(f"  epoch {ep} val bce {sv['nll']:.4f} macro-f1 {sv['macro_f1']:.4f} auc {sv['auc']:.4f} ({(time.time() - t0) / 60:.1f} min)", flush=True)
        if sv["nll"] < best:
            best, best_epoch = sv["nll"], ep
            best_state = {k_: v.detach().to("cpu", copy=True) for k_, v in model.state_dict().items()}
    if best_state is None:
        raise RuntimeError(f"lh {arm} seed {seed}: no epoch had a finite validation loss")
    model.load_state_dict(best_state)
    pt = predict(model, T, te, device, dtype)
    res = score(pt, y[te])
    te_lab = te[have[te]]
    hv = heads_eval(model, T, P, te_lab, cls_map, device, dtype)
    suffix = "_limit" if args.limit else ""
    WORK.mkdir(parents=True, exist_ok=True)
    np.savez(WORK / f"lh_{arm}{suffix}_seed{seed}.npz", ids=np.asarray(T["ids"])[te], y=y[te], p=pt)
    rec = {"config": arm, "seed": seed, "cfg": cfg, "best_epoch": best_epoch, "val_nll": best, "minutes": round((time.time() - t0) / 60, 1), "test": res,
           "heads": hv, "node_classes": int(keep_cls.sum()), **describe(device)}
    (WORK / f"lh_{arm}{suffix}_seed{seed}.json").write_text(json.dumps(rec, indent=1))
    top = hv[str(max(layers))]
    print(f"lh {arm} seed {seed}: test macro-f1 {res['macro_f1']:.4f} auc {res['auc']:.4f} nll {res['nll']:.4f} best epoch {best_epoch} ({rec['minutes']} min); "
          f"heads@{max(layers)}: tags " + "/".join(f"{top['tag_f1'][t]:.3f}" for t in TAGS) + f" node {top['node_top1']:.3f} arcs {top['arc_hit']['arg']:.3f}/{top['arc_hit']['mod']:.3f} "
          f"rel {top['relation_top1_in_batch']:.3f} " + " ".join(f"{nm} {top[f'{nm}_acc']:.3f}" for nm, _ in ATTRS), flush=True)
    if args.save:
        torch.save(model.state_dict(), WORK / f"lh_{arm}{suffix}_seed{seed}.pt")
    del model, opt
    torch.cuda.empty_cache()
    return rec


def load_data():
    T = torch.load(TARGETS, weights_only=False)
    P = torch.load(PREDS, weights_only=False)
    df = latent.load_binary()
    assert df.id.tolist() == list(T["ids"])
    return T, P, df.y.to_numpy()


def cmd_fit(args):
    device = pick_device()
    T, P, y = load_data()
    seeds = [int(s) for s in args.only.split(",")] if args.only else list(range(args.seeds))
    for arm in args.arms.split(","):
        for seed in seeds:
            if (WORK / f"lh_{arm}_seed{seed}.json").exists() and not args.force and not args.limit:
                print(f"lh {arm} seed {seed}: done"); continue
            fit_arm(arm, seed, T, P, y, device, args)


def cmd_compare(args):
    fitted = re.compile(r"^lh_[a-z0-9]+_seed\d+\.json$")
    recs = [json.loads(p.read_text()) for p in sorted(WORK.glob("lh_*_seed*.json")) if fitted.match(p.name)]
    R = pd.DataFrame([{"config": r["config"], "seed": r["seed"], "macro_f1": r["test"]["macro_f1"], "auc": r["test"]["auc"], "nll": r["test"]["nll"],
                       "epoch": r["best_epoch"], "minutes": r["minutes"]} for r in recs])
    S = R.groupby("config").agg(n=("seed", "size"), macro_f1=("macro_f1", "mean"), macro_f1_sd=("macro_f1", "std"), auc=("auc", "mean"), nll=("nll", "mean"),
                                epoch=("epoch", "mean"), minutes=("minutes", "mean"))
    print(S.round(4).to_string())
    top = {}
    for r in recs:
        hv = r["heads"][str(max(int(x) for x in r["heads"]))]
        top.setdefault(r["config"], []).append([hv["tag_f1"][t] for t in TAGS] + [hv["node_top1"], hv["arc_hit"]["arg"], hv["arc_hit"]["mod"], hv["relation_top1_in_batch"]]
                                               + [hv[f"{nm}_acc"] for nm, _ in ATTRS])
    cols = [f"tag_{t}" for t in TAGS] + ["node", "arc_arg", "arc_mod", "rel_top1"] + [nm for nm, _ in ATTRS]
    H = pd.DataFrame({k: np.mean(v, 0) for k, v in top.items()}, index=cols).T
    print("\nheads at the top supervised layer (test, mean over seeds):\n" + H.round(3).to_string())
    # the published-protocol references on the same splits
    refs = {}
    for seed in sorted(set(R.seed)):
        f = BENCH / f"graph_benchmark_seed{seed}.npz"
        if f.exists():
            z = np.load(f, allow_pickle=True)
            refs[seed] = {"ids": z["ids"].astype(str), "y": z["y"], "text": z["text"], "stack": z["stack_or_text"]}
    res = {"meta": {"protocol": "Latent Hatred implicit_hate vs not_hate, 80/10/10 stratified by seed (ihl.latent.split), macro-F1 at 0.5; ModernBERT-large "
                                "fine-tuned with graph heads on the supervised layers", "configs": {k: CONFIGS[k] for k in set(R.config) if k in CONFIGS}},
           "summary": [{k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in row.items()} for row in S.round(5).reset_index().to_dict("records")],
           "heads": H.round(5).reset_index().rename(columns={"index": "config"}).to_dict("records"), "references": {}, "pairs": {}, "runs": recs}
    arms_p = {}
    for arm in sorted(set(R.config)):
        arms_p[arm] = {}
        for seed in sorted(R[R.config == arm].seed):
            z = np.load(WORK / f"lh_{arm}_seed{seed}.npz", allow_pickle=True)
            arms_p[arm][seed] = (z["ids"].astype(str), z["y"], z["p"])
    for name in ("text", "stack"):
        seeds = sorted(refs)
        if seeds:
            sc = [score(refs[s][name], refs[s]["y"]) for s in seeds]
            res["references"][name] = {"seeds": seeds, "macro_f1": float(np.mean([x["macro_f1"] for x in sc])), "auc": float(np.mean([x["auc"] for x in sc]))}
            print(f"reference {name:6s} macro-f1 {100 * res['references'][name]['macro_f1']:.2f} auc {res['references'][name]['auc']:.3f} over seeds {seeds}")

    def pair(label, A, B, ys):
        p = paired(A, B, ys)
        res["pairs"][label] = p
        print(f"  {label:26s} macro-f1 {100 * p['macro_f1']['mean']:+.2f} [{100 * p['macro_f1']['lo']:+.2f}, {100 * p['macro_f1']['hi']:+.2f}]  "
              f"auc {p['auc']['mean']:+.4f} [{p['auc']['lo']:+.4f}, {p['auc']['hi']:+.4f}]  nll {p['nll']['mean']:+.4f}")

    for a, b in PAIRS:
        if a in arms_p and b in arms_p:
            seeds = sorted(set(arms_p[a]) & set(arms_p[b]))
            if seeds:
                for s in seeds:
                    assert np.array_equal(arms_p[a][s][0], arms_p[b][s][0])
                pair(f"{b} - {a}", [arms_p[a][s][2] for s in seeds], [arms_p[b][s][2] for s in seeds], [arms_p[a][s][1] for s in seeds])
    for arm in arms_p:
        for name in ("text", "stack"):
            seeds = sorted(set(arms_p[arm]) & set(refs))
            if seeds:
                for s in seeds:
                    assert np.array_equal(arms_p[arm][s][0], refs[s]["ids"]), f"seed {s}: the test posts differ from the benchmark's"
                pair(f"{arm} - {name}", [refs[s][name] for s in seeds], [arms_p[arm][s][2] for s in seeds], [arms_p[arm][s][1] for s in seeds])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1, default=str))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("targets")
    p = sub.add_parser("fit")
    p.add_argument("--arms", default="control,aux1")
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--only", default="")
    p.add_argument("--layers", default="17,29")
    p.add_argument("--train-from", type=int, default=0, help="0 trains every layer (the baseline's recipe)")
    p.add_argument("--lr-encoder", type=float, default=2e-5)
    p.add_argument("--lr-heads", type=float, default=1e-3)
    p.add_argument("--warmup", type=float, default=0.06)
    p.add_argument("--lower-weight", type=float, default=0.5)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--save", action="store_true")
    p.add_argument("--force", action="store_true")
    sub.add_parser("compare")
    args = ap.parse_args()
    {"targets": cmd_targets, "fit": cmd_fit, "compare": cmd_compare}[args.cmd](args)


if __name__ == "__main__":
    main()
