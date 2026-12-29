"""The text-to-graph encoder, and its transfer (the program's item 3): ModernBERT-large with the graph heads of
experiments/graph_heads.py trained on the network labels of Measuring Hate Speech and Latent Hatred together, with no
task loss, then run over a corpus that has no network labels to export a soft graph per post, which a downstream
model reads beside (or instead of) the text against a text-only baseline.

  fit         both corpora's labeled posts (5% of each held out for the graph loss), alternating batches; heads at the
              supervised layers; every layer trained. -> outputs/graph_heads/export_model.pt
  export      --corpus white_full | d3code | mhs | lh: per post, from the top supervised layer: the tag probabilities'
              sums and maxima (6), the predicate-weighted means and maxima of the attribute distributions (carriage,
              deniability, device, valence: 30), and the predicate-weighted mean relation vector (e5 space, 1024).
              -> outputs/graph_heads/export_<corpus>.npz (ids, F)
  downstream  --corpus white_full (de Gibert 2018 Stormfront sentences, hate against noHate, the AmpleHate driver's
              80/10/10 split in data/amplehate/white_full): XGBoost on the frozen text embedding, on the soft graph,
              and on both; the fine-tuned encoder; a probit stack of its logit with the graph XGBoost's, fitted on the
              validation split (as report/graph-vs-text.md's benchmark). Three seeds; macro-F1 at 0.5 and AUC; paired
              bootstrap on the test sentences. -> results/exp6/graph_export_<corpus>.json

    HF_HUB_OFFLINE=1 uv run python experiments/graph_export.py fit
    HF_HUB_OFFLINE=1 uv run python experiments/graph_export.py export --corpus white_full
    HF_HUB_OFFLINE=1 uv run python experiments/graph_export.py downstream --corpus white_full
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("TORCH_DISABLE_NATIVE_JIT", "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from scipy.special import logit  # noqa: E402
from scipy.stats import norm  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))

import graph_heads as GH  # noqa: E402
import graph_heads_lh as GL  # noqa: E402
from encoder_probes import MIN_NODE_TRAIN, MODEL, TAGS, batch_tensors, batches  # noqa: E402
from graph_heads import ATTRS, Heads, GraphHeadsModel, batch_targets, graph_losses, heads_eval  # noqa: E402
from graph_heads_lh import paired, score  # noqa: E402

from ihl.device import autocast_dtype, describe, pick_device, seed_everything  # noqa: E402

WORK = GH.WORK
MODEL_PATH = WORK / "export_model.pt"
OUT = ROOT / "results" / "exp6"
CORPORA = {"mhs": (GH.TARGETS, GH.PREDS), "lh": (GL.TARGETS, GL.PREDS)}
SMALL = [f"tag_sum_{t}" for t in TAGS] + [f"tag_max_{t}" for t in TAGS] + [f"{nm}_{j}_mean" for nm, n in ATTRS for j in range(n)] + \
        [f"{nm}_{j}_max" for nm, n in ATTRS for j in range(n)]


class GraphOnly(GraphHeadsModel):
    def __init__(self, device, train_from, layers, n_nodes, d_rel):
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
        self.read = False
        self.to(device)


def node_union(Ts, trains):
    """Node classes with MIN_NODE_TRAIN+ training spans in either corpus, as one index; per corpus the map from its names."""
    names = []
    maps = []
    for T, tr in zip(Ts, trains):
        sm = T["spans"]["meta"]
        counts = torch.bincount(sm[torch.isin(sm[:, 0], torch.as_tensor(np.sort(tr))), 1], minlength=len(T["node_names"]))
        keep = (counts >= MIN_NODE_TRAIN).numpy()
        for i in np.flatnonzero(keep):
            if T["node_names"][i] not in names:
                names.append(T["node_names"][i])
    idx = {nm: i for i, nm in enumerate(names)}
    for T in Ts:
        cm = torch.full((len(T["node_names"]),), -1, dtype=torch.long)
        for i, nm in enumerate(T["node_names"]):
            if nm in idx:
                cm[i] = idx[nm]
        maps.append(cm)
    return names, maps


def cmd_fit(args):
    from transformers import get_linear_schedule_with_warmup
    device = pick_device()
    dtype = autocast_dtype(device)
    seed_everything(args.seed)
    Ts, Ps, trains, vals = [], [], [], []
    rng = np.random.default_rng(args.seed)
    for name in ("mhs", "lh"):
        T = torch.load(CORPORA[name][0], weights_only=False); P = torch.load(CORPORA[name][1], weights_only=False)
        have = np.flatnonzero(T["have_given"].numpy())
        have = rng.permutation(have)
        nv = int(args.holdout * len(have))
        Ts.append(T); Ps.append(P); vals.append(np.sort(have[:nv])); trains.append(np.sort(have[nv:]))
        if args.limit:
            trains[-1] = trains[-1][: args.limit]; vals[-1] = vals[-1][: max(32, args.limit // 10)]
    names, maps = node_union(Ts, trains)
    layers = [int(x) for x in args.layers.split(",")]
    model = GraphOnly(device, args.train_from, layers, len(names), Ps[0]["E"].shape[1])
    enc_p = [p for p in model.backbone.parameters() if p.requires_grad]
    head_p = list(model.heads.parameters())
    opt = torch.optim.AdamW([{"params": enc_p, "lr": args.lr_encoder, "weight_decay": 0.01}, {"params": head_p, "lr": args.lr_heads, "weight_decay": 0.0}])
    n_batches = sum(int(np.ceil(len(tr) / args.batch)) for tr in trains)
    steps = args.epochs * n_batches
    sched = get_linear_schedule_with_warmup(opt, int(args.warmup * steps), steps)
    lw = {l: (1.0 if l == max(layers) else args.lower_weight) for l in layers}
    print(f"export model: {len(trains[0])} MHS + {len(trains[1])} LH training posts, {len(names)} node classes, layers {layers}, "
          f"trainable {sum(p.numel() for p in enc_p) / 1e6:.0f}M, {n_batches} batches an epoch", flush=True)

    def val_loss():
        model.eval()
        tot, cnt = 0.0, 0
        with torch.no_grad():
            for T, P, va, cm in zip(Ts, Ps, vals, maps):
                for idx in batches(va, T["len"].numpy(), args.batch, None):
                    Tb, ib, input_ids, attn, valid = batch_tensors(T, idx, device)
                    _, states = model.encode(input_ids, attn, valid, dtype)
                    bt = batch_targets(T, P, idx, Tb, valid, cm, device)
                    for l in layers:
                        tot += lw[l] * sum(v.item() for v in graph_losses(model.heads[str(l)], states[l], valid, bt, False).values())
                    cnt += 1
        return tot / max(cnt, 1)

    best, best_state, best_epoch = float("inf"), None, -1
    t0 = time.time()
    for ep in range(args.epochs):
        model.train()
        plan = [(c, idx) for c, (T, tr) in enumerate(zip(Ts, trains)) for idx in batches(tr, T["len"].numpy(), args.batch, rng)]
        order = rng.permutation(len(plan))
        sums, cnt = {}, 0
        for bi, pi in enumerate(order):
            c, idx = plan[pi]
            T, P, cm = Ts[c], Ps[c], maps[c]
            Tb, ib, input_ids, attn, valid = batch_tensors(T, idx, device)
            _, states = model.encode(input_ids, attn, valid, dtype)
            bt = batch_targets(T, P, idx, Tb, valid, cm, device)
            loss = 0.0
            for l in layers:
                terms = graph_losses(model.heads[str(l)], states[l], valid, bt, True)
                loss = loss + lw[l] * sum(terms.values())
                for k_, v in terms.items():
                    sums[f"{k_}@{l}"] = sums.get(f"{k_}@{l}", 0.0) + v.item()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(enc_p + head_p, 1.0)
            opt.step(); sched.step()
            cnt += 1
            if bi % 200 == 0:
                print(f"    epoch {ep} batch {bi}: " + " ".join(f"{k_} {v / cnt:.3f}" for k_, v in sums.items()) + f" ({(time.time() - t0) / 60:.1f} min)", flush=True)
        v = val_loss()
        print(f"  epoch {ep} held-out graph loss {v:.4f} ({(time.time() - t0) / 60:.1f} min)", flush=True)
        if v < best:
            best, best_epoch = v, ep
            best_state = {k_: t.detach().to("cpu", copy=True) for k_, t in model.state_dict().items()}
    model.load_state_dict(best_state)
    hv = {name: heads_eval(model, T, P, va, cm, device, dtype) for name, T, P, va, cm in zip(("mhs", "lh"), Ts, Ps, vals, maps)}
    for name in hv:
        top = hv[name][str(max(layers))]
        print(f"  held-out {name}: tags " + "/".join(f"{top['tag_f1'][t]:.3f}" for t in TAGS) + f" node {top['node_top1']:.3f} arcs {top['arc_hit']['arg']:.3f}/"
              f"{top['arc_hit']['mod']:.3f} rel {top['relation_top1_in_batch']:.3f} " + " ".join(f"{nm} {top[f'{nm}_acc']:.3f}" for nm, _ in ATTRS), flush=True)
    path = MODEL_PATH if not args.limit else WORK / "export_model_limit.pt"
    torch.save({"state": best_state, "layers": layers, "node_names": names, "train_from": args.train_from, "best_epoch": best_epoch,
                "held_out_graph_loss": best, "heads": hv, "cfg": vars(args), "minutes": round((time.time() - t0) / 60, 1), **describe(device)}, path)
    print(f"wrote {path} (best epoch {best_epoch}, {round((time.time() - t0) / 60, 1)} min)", flush=True)


def load_export_model(device, limit=False):
    ck = torch.load(WORK / ("export_model_limit.pt" if limit else "export_model.pt"), map_location="cpu", weights_only=False)
    model = GraphOnly(device, ck["train_from"], ck["layers"], len(ck["node_names"]), ck["state"][f"heads.{max(ck['layers'])}.rel.weight"].shape[0])
    model.load_state_dict(ck["state"])
    model.eval()
    return model, ck


def corpus_texts(name):
    if name == "white_full":
        parts = {k: pd.read_csv(ROOT / "data" / "amplehate" / "white_full" / f"{k}.csv", dtype={"ID": str}) for k in ("train", "valid", "test")}
        df = pd.concat([p.assign(split=k) for k, p in parts.items()], ignore_index=True)
        return df.ID.astype(str).tolist(), df.post.astype(str).tolist(), 128
    if name == "d3code":
        from ihl import d3code
        I = d3code.items()
        return I.item_id.tolist(), I.text.astype(str).tolist(), 192
    if name == "mhs":
        from ihl import mhs
        c = mhs.comments(mhs.load_ratings())
        return [str(i) for i in c.index], c.text.tolist(), 192
    if name == "lh":
        from ihl import latent
        df = latent.load_binary()
        return df.id.tolist(), df.post.tolist(), 128
    raise SystemExit(name)


def cmd_export(args):
    from transformers import AutoTokenizer
    device = pick_device()
    dtype = autocast_dtype(device)
    model, ck = load_export_model(device, args.limit)
    top = max(ck["layers"])
    heads = model.heads[str(top)]
    ids, texts, max_len = corpus_texts(args.corpus)
    tok = AutoTokenizer.from_pretrained(MODEL)
    enc = tok(texts, truncation=True, max_length=max_len, padding="max_length", return_tensors="pt")
    special = torch.ones(len(texts), max_len, dtype=torch.bool)
    for k in range(len(texts)):
        wid = enc.word_ids(k)
        special[k] = torch.tensor([w is None for w in wid])
    T = {"ids": ids, "input_ids": enc["input_ids"], "len": enc["attention_mask"].sum(1), "special": special}
    d_rel = heads.rel.out_features
    Fm = np.zeros((len(texts), len(SMALL) + d_rel), np.float32)
    with torch.no_grad():
        for idx in batches(np.arange(len(texts)), T["len"].numpy(), 128, None):
            Tb, ib, input_ids, attn, valid = batch_tensors(T, idx, device)
            _, states = model.encode(input_ids, attn, valid, dtype)
            h = F.layer_norm(states[top], (states[top].shape[-1],))
            vf = valid.float()
            tags = torch.sigmoid(heads.tag(h)) * vf[:, :, None]                      # (B, T, 3)
            gate = tags[:, :, 1]
            gsum = gate.sum(1, keepdim=True).clamp_min(1e-6)
            feats = [tags.sum(1), tags.max(1).values]
            means, maxes = [], []
            for nm, n in ATTRS:
                pr = torch.softmax(heads.attr[nm](h), -1) * vf[:, :, None]           # (B, T, n)
                means.append((gate[:, :, None] * pr).sum(1) / gsum)
                maxes.append((gate[:, :, None] * pr).max(1).values)
            z = F.normalize(heads.rel(h), dim=-1) * vf[:, :, None]
            zbar = (gate[:, :, None] * z).sum(1) / gsum
            Fm[ib.numpy()] = torch.cat(feats + means + maxes + [zbar], -1).cpu().numpy()
    out = WORK / f"export_{args.corpus}{'_limit' if args.limit else ''}.npz"
    np.savez(out, ids=np.array(ids), F=Fm, columns=np.array(SMALL + [f"rel_{j}" for j in range(d_rel)]))
    print(f"wrote {out}: {Fm.shape}; mean predicate mass {Fm[:, 1].mean():.2f} tokens a post, mean topic mass {Fm[:, 0].mean():.2f}", flush=True)


def cmd_downstream(args):
    from exp2_baseline import run as finetune_run
    from graph_vs_text import xgb_fit
    from judge_query import fit_probit

    from ihl.embed import embed
    if args.corpus != "white_full":
        raise SystemExit("downstream: white_full only for now")
    device = pick_device()
    xdev = "cuda" if device.type == "cuda" else "cpu"
    parts = {k: pd.read_csv(ROOT / "data" / "amplehate" / "white_full" / f"{k}.csv", dtype={"ID": str}) for k in ("train", "valid", "test")}
    df = pd.concat([p.assign(split=k) for k, p in parts.items()], ignore_index=True)
    y = df.label.to_numpy().astype(int)
    tr, va, te = (np.flatnonzero(df.split == k) for k in ("train", "valid", "test"))
    z = np.load(WORK / f"export_{args.corpus}.npz", allow_pickle=True)
    assert list(z["ids"]) == df.ID.astype(str).tolist()
    G = z["F"]
    Xt = embed(df.post.astype(str).tolist(), max_length=128)
    print(f"{args.corpus}: {len(df)} sentences ({y.mean():.3f} hate); test {len(te)}; text {Xt.shape[1]}-d, soft graph {G.shape[1]}-d", flush=True)
    runs, preds = [], {}
    for seed in range(args.seeds):
        P = {}
        for name, X in (("xgb_text", Xt), ("xgb_graph", G), ("xgb_text_graph", np.hstack([Xt, G]))):
            m = xgb_fit(X[tr], y[tr], X[va], y[va], seed, xdev)
            P[name] = m.predict_proba(X)[:, 1]
        if not args.no_finetune:
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(MODEL)
            enc = tok(df.post.astype(str).tolist(), padding="max_length", truncation=True, max_length=128, return_tensors="pt")
            yt = torch.tensor(y, dtype=torch.float32, device=device)
            p_all, _ = finetune_run(MODEL, enc["input_ids"].to(device), enc["attention_mask"].to(device), yt, tr, va, np.arange(len(df)), device,
                                    SimpleNamespace(epochs=3, batch_size=32, lr=2e-5), seed)
            P["finetune"] = p_all
            lg = lambda p: logit(np.clip(p, 1e-6, 1 - 1e-6))  # noqa: E731
            ws, bs = fit_probit(np.column_stack([lg(p_all[va]), lg(P["xgb_graph"][va])]), y[va], 1.0)
            P["stack"] = norm.cdf(np.column_stack([lg(p_all), lg(P["xgb_graph"])]) @ ws + bs)
            wr, br = fit_probit(lg(p_all[va])[:, None], y[va], 1.0)
            P["finetune_recal"] = norm.cdf(lg(p_all)[:, None] @ wr + br)
        rec = {"seed": seed, "test": {k: score(p[te], y[te]) for k, p in P.items()}}
        runs.append(rec)
        preds[seed] = {k: p[te] for k, p in P.items()}
        print(f"seed {seed}: " + "  ".join(f"{k} {100 * s['macro_f1']:.1f}/{s['auc']:.3f}" for k, s in rec["test"].items()), flush=True)
    np.savez(WORK / f"downstream_{args.corpus}_preds.npz", ids=df.ID.astype(str).to_numpy()[te], y=y[te],
             **{f"{k}_seed{s}": p for s, P_ in preds.items() for k, p in P_.items()})   # test predictions, so intervals can be redrawn without refitting
    models = list(preds[0])
    summary = {k: {"macro_f1": float(np.mean([r["test"][k]["macro_f1"] for r in runs])), "macro_f1_sd": float(np.std([r["test"][k]["macro_f1"] for r in runs], ddof=1)) if len(runs) > 1 else None,
                   "auc": float(np.mean([r["test"][k]["auc"] for r in runs])), "nll": float(np.mean([r["test"][k]["nll"] for r in runs]))} for k in models}
    pairs = {}
    for a, b in (("xgb_text", "xgb_text_graph"), ("xgb_text", "xgb_graph"), ("finetune_recal", "stack"), ("finetune", "xgb_text_graph")):
        if a in models and b in models:
            pairs[f"{b} - {a}"] = paired([preds[s][a] for s in preds], [preds[s][b] for s in preds], [y[te]] * len(preds), shared=True)
            p = pairs[f"{b} - {a}"]
            print(f"  {b} - {a}: macro-f1 {100 * p['macro_f1']['mean']:+.2f} [{100 * p['macro_f1']['lo']:+.2f}, {100 * p['macro_f1']['hi']:+.2f}]  "
                  f"auc {p['auc']['mean']:+.4f} [{p['auc']['lo']:+.4f}, {p['auc']['hi']:+.4f}]", flush=True)
    print("\nmacro-F1 (sd) / AUC over seeds: " + "  ".join(f"{k} {100 * v['macro_f1']:.1f} ({100 * (v['macro_f1_sd'] or 0):.1f}) / {v['auc']:.3f}" for k, v in summary.items()))
    out = {"protocol": "White (de Gibert 2018) hate vs noHate, the AmpleHate driver's white_full 80/10/10 split; macro-F1 at 0.5; the soft graph from the export "
                       "model trained on MHS + Latent Hatred network labels (no White labels of any kind)", "summary": summary, "pairs": pairs, "runs": runs,
           "n_test": int(len(te)), "export_model": {k: v for k, v in torch.load(MODEL_PATH, map_location="cpu", weights_only=False).items() if k != "state"}}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"graph_export_{args.corpus}.json").write_text(json.dumps(out, indent=1, default=str))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("fit")
    p.add_argument("--layers", default="17,29")
    p.add_argument("--train-from", type=int, default=0)
    p.add_argument("--lr-encoder", type=float, default=2e-5)
    p.add_argument("--lr-heads", type=float, default=1e-3)
    p.add_argument("--warmup", type=float, default=0.06)
    p.add_argument("--lower-weight", type=float, default=0.5)
    p.add_argument("--batch", type=int, default=48)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--holdout", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit", type=int, default=0)
    p = sub.add_parser("export")
    p.add_argument("--corpus", default="white_full")
    p.add_argument("--limit", action="store_true")
    p = sub.add_parser("downstream")
    p.add_argument("--corpus", default="white_full")
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--no-finetune", action="store_true")
    args = ap.parse_args()
    {"fit": cmd_fit, "export": cmd_export, "downstream": cmd_downstream}[args.cmd](args)


if __name__ == "__main__":
    main()
