"""Graph heads on the fine-tuned backbone (NEXT.md, "Graph heads inside the encoder"; the program's item 1: beat the
fine-tuned backbone alone on the MHS votes with the network labels as word-level supervision).

ModernBERT-large fine-tuned on the votes through the joint rater model (the control of encoder_ceiling.py: rater scalar,
global comment effect, the mean-pooled text residual, no Opus feature), plus heads on the token states of the supervised
layers (--layers, default 17 and the final norm) trained on the network labels of the training comments:

  tags        per token: topic / predicate / modifier (three sigmoids)
  nodes       a topic span's mean state -> its node (the probes' classes)
  arcs        biaffine, predicate -> argument tokens and modifier -> predicate tokens (the row token never its own target)
  relation    a predicate span's mean state -> a unit vector trained toward the e5 embedding of its relation phrase
              (InfoNCE against the batch's phrases, other predicates of the same phrase masked out)
  attributes  per predicate span: carriage, deniability, device, and the stance valence toward its first argument

Loss: the vote NLL as before + lambda x the graph loss (the six terms summed, each averaged; the top layer weighted 1,
lower supervised layers 0.5). lambda 0 is the control, with a steadier schedule than encoder_ceiling.py's (linear
warm-up and decay, the encoder at 1e-5). The heads' own test scores are reported per layer beside the votes, so a
gain or its absence can be read against how well the graph was learned.

The read arms add the design's reviewer read: every token is a candidate edge, gated by its predicate probability,
with features from its state, the state of the argument its biaffine arc points at, and its relation vector; the
joint model sums gate x w(h) x exp(z_j . M h) over them beside the text residual (ihl.joint with an encoder that
reads the tokens, as ihl.wordgraph did over frozen states).

Arms (--arms), five seeds of the word-graph protocol, paired over test comments:

  control   lambda 0, text residual only
  aux01 / aux03 / aux1 / aux3   lambda 0.1 / 0.3 / 1 / 3
  read0     the read, lambda 0 (the architecture without the labels)
  read1     the read, lambda 1

    uv run python experiments/graph_heads.py targets                      # predicate table and e5 phrase embeddings (after encoder_probes.py targets)
    HF_HUB_OFFLINE=1 uv run python experiments/graph_heads.py fit --arms control,aux1 [--seeds 5 | --only 0]
    uv run python experiments/graph_heads.py compare

Outputs: outputs/graph_heads/<arm>_seed<k>.{json,npz,pt}; results/exp6/graph_heads.json.
"""

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

os.environ.setdefault("TORCH_DISABLE_NATIVE_JIT", "1")   # see experiments/encoder_probes.py

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))

import edge_data  # noqa: E402
import joint_rater_edges as J  # noqa: E402
import relation_joint as RJ  # noqa: E402
from encoder_ceiling import BASE, WORK as CEILING  # noqa: E402
from encoder_probes import (ARC_TYPES, D_ARC, LABELS, MAX_LEN, MIN_NODE_TRAIN, MODEL, TAGS, TARGETS, Biaffine, batch_tensors,  # noqa: E402
                            batches, char_spans, gather, row_loss, token_mask)

from ihl import mhs  # noqa: E402
from ihl.device import autocast_dtype, describe, pick_device, seed_everything  # noqa: E402

WORK = ROOT / "outputs" / "graph_heads"
PREDS = WORK / "mhs_preds.pt"
OUT = ROOT / "results" / "exp6" / "graph_heads.json"
CARRIAGE = {"stated": 0, "implied": 1}
DENIABILITY = {"none": 0, "plausible": 1, "high": 2}
DEVICE = {"literal": 0, "metaphor": 1, "irony": 2, "coded_term": 3, "question": 4, "joke": 5, "other": 6}
VALENCE = {"hostile": 0, "supportive": 1, "neutral": 2}
ATTRS = (("carriage", 2), ("deniability", 3), ("device", 7), ("valence", 3))
TAU = 0.05
CONFIGS = {"control": {"lam": 0.0}, "aux01": {"lam": 0.1}, "aux03": {"lam": 0.3}, "aux1": {"lam": 1.0}, "aux3": {"lam": 3.0},
           "read0": {"lam": 0.0, "read": True}, "read1": {"lam": 1.0, "read": True}, "read03": {"lam": 0.3, "read": True}}
PAIRS = [("control", "aux01"), ("control", "aux03"), ("control", "aux1"), ("control", "aux3"), ("control", "read0"), ("control", "read1"),
         ("read0", "read1"), ("control", "read03")]
D_H = 32


# ---------------------------------------------------------------- targets

def cmd_targets(args):
    T = torch.load(TARGETS, weights_only=False)
    c = mhs.comments(mhs.load_ratings())
    assert [str(i) for i in c.index] == T["ids"]
    build_preds(T["ids"], c.text.tolist(), LABELS, "mhs", PREDS, MAX_LEN)


def build_preds(ids, texts, labels_dir, prefix, out_path, max_len):
    """Per predicate with words: its comment, token mask, relation phrase, carriage, deniability, device and the stance
    valence toward its first argument; the distinct phrases' e5 embeddings (unit vectors)."""
    from transformers import AutoTokenizer

    from ihl.embed import embed
    MAX_LEN = max_len
    tok = AutoTokenizer.from_pretrained(MODEL)
    enc = tok(texts, truncation=True, max_length=MAX_LEN, return_offsets_mapping=True)
    phrases, pid = [], {}
    meta, masks = [], []
    for k, cid in enumerate(ids):
        p = labels_dir / f"{prefix}_{cid}.json"
        if not p.exists():
            continue
        lab = json.loads(p.read_text())
        val = {s["topic"]: s["valence"] for s in lab["stance"]}
        offs, L = enc["offset_mapping"][k], len(enc["input_ids"][k])
        for j, pr in enumerate(lab["predicates"]):
            m = token_mask(offs, [x for w in pr["words"] for x in char_spans(texts[k], w)], L)
            if not m.any():
                continue
            ph = re.sub(r"\s+", " ", pr["relation"].strip().lower())
            if ph not in pid:
                pid[ph] = len(phrases); phrases.append(ph)
            v = val.get(pr["args"][0]) if pr["args"] else None
            meta.append((k, pid[ph], CARRIAGE.get(pr["carriage"], 1), DENIABILITY.get(pr["deniability"], 0), DEVICE.get(pr["device"], 6),
                         VALENCE.get(v, -1) if v else -1, j))     # j: the predicate's position in the labeling (relation_space.py)
            full = np.zeros(MAX_LEN, bool); full[: L] = m
            masks.append(full)
    model, prefix = edge_data.ALT["e5"]
    E = embed([prefix + ph for ph in phrases], model_name=model, max_length=32)
    E = E / np.linalg.norm(E, axis=1, keepdims=True)
    print(f"{len(meta)} predicates with words in {len(set(m[0] for m in meta))} comments; {len(phrases)} distinct relation phrases, "
          f"e5 {E.shape[1]}-d", flush=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"meta": torch.as_tensor(np.array(meta, np.int64)), "mask": torch.as_tensor(np.array(masks)), "phrases": phrases,
                "E": torch.as_tensor(E, dtype=torch.float16), "ids": list(ids)}, out_path)
    print(f"wrote {out_path}", flush=True)


# ---------------------------------------------------------------- model

class Heads(nn.Module):
    def __init__(self, d, n_nodes, d_rel):
        super().__init__()
        self.tag = nn.Linear(d, len(TAGS))
        self.node = nn.Linear(d, n_nodes)
        self.arc = Biaffine(d, D_ARC, len(ARC_TYPES))
        self.rel = nn.Linear(d, d_rel)
        self.attr = nn.ModuleDict({name: nn.Linear(d, n) for name, n in ATTRS})


class SoftGraphReader(nn.Module):
    """The joint model's edges from the top supervised layer's states: every word token a candidate edge, gated by its
    predicate probability; its features from its own state, the argument state its arc points at (the biaffine's arg
    rows as an attention), and its relation vector. Shares the layer's heads."""
    reads_tokens = True

    def __init__(self, heads, d, d_rel, d_h=D_H):
        super().__init__()
        self.heads = heads
        self.proj = nn.Linear(2 * d + d_rel, d_h)

    def features(self, h, valid):
        h = F.layer_norm(h, (h.shape[-1],))
        gate = torch.sigmoid(self.heads.tag(h)[..., 1]) * valid.float()
        s = self.heads.arc.all_rows(h, 0)                                               # (B, T, T), arg type
        B, T = valid.shape
        cols = valid[:, None, :] & ~torch.eye(T, dtype=torch.bool, device=h.device)[None]
        a = torch.softmax(s.masked_fill(~cols, -1e4), -1)
        arg = a @ h
        z = F.normalize(self.heads.rel(h), dim=-1)
        return torch.tanh(self.proj(torch.cat([h, arg, z], -1))), gate

    def encode(self, cu, data):
        if "soft" in data:                                                              # evaluation: tables made by encode_all
            return data["soft"]["h"][cu].float(), data["soft"]["gate"][cu].float()
        h, gate = self.features(data["h_tok"], data["valid"])
        return h[cu], gate[cu]


class GraphHeadsModel(nn.Module):
    def __init__(self, cfg, d, device, train_from, layers, n_nodes, d_rel):
        super().__init__()
        from transformers import AutoModel

        from ihl.joint import JointModel
        self.backbone = AutoModel.from_pretrained(MODEL)
        for name, p in self.backbone.named_parameters():
            layer = int(name.split(".")[1]) if name.startswith("layers.") else None
            p.requires_grad_((layer is not None and layer >= train_from) or name.startswith("final_norm"))
        H = self.backbone.config.hidden_size
        self.n_layers = self.backbone.config.num_hidden_layers
        self.layers = list(layers)                      # state layers: 1..28 the encoder layers' outputs, 29 the final norm
        self.heads = nn.ModuleDict({str(l): Heads(H, n_nodes, d_rel) for l in self.layers})
        self.states = {}
        for l in self.layers:
            if l <= self.n_layers:
                self.backbone.layers[l - 1].register_forward_hook(self._hook(l))
        self.read = bool(cfg.get("read"))
        if self.read:
            self.reader = SoftGraphReader(self.heads[str(max(self.layers))], H, d_rel)
            self.head = JointModel(n_nodes=1, d_rel=1, n_cat=1, d_x=d["x"].shape[1], n_raters=len(d["rater_ids"]), d_demog=d["demog"].shape[1],
                                   item_levels=d.get("levels", J.LEVELS), hate_item=0, yes_from=d.get("yes_from"), d_h=D_H, d_z=cfg["d_z"],
                                   use_edges=True, rater_bias=cfg["rater_bias"], demographics=cfg["demographics"], d_text=H,
                                   comment_effect=cfg.get("comment_effect", "none"), encoder=self.reader)
            nn.init.zeros_(self.head.w.weight); nn.init.zeros_(self.head.w.bias)   # every token starts as a silent edge
        else:
            self.head = J.build(cfg, {**d, "text": torch.zeros(1, H)}, device)
        self.to(device)

    def _hook(self, l):
        def f(m, i, o):
            self.states[l] = o[0] if isinstance(o, tuple) else o
        return f

    def encode(self, input_ids, attn, valid, dtype):
        """The text residual (mean over word tokens of the final norm's output) and the supervised layers' states."""
        self.states.clear()
        with torch.autocast(input_ids.device.type, dtype=dtype or torch.float32, enabled=dtype is not None):
            h = self.backbone(input_ids=input_ids, attention_mask=attn).last_hidden_state
        h = h.float()
        if self.n_layers + 1 in self.layers:
            self.states[self.n_layers + 1] = h
        text = (h * valid[:, :, None]).sum(1) / valid.sum(1, keepdim=True).clamp_min(1)
        return text, {l: self.states[l].float() for l in self.layers}


def span_mean(h, meta_b, mask):
    """Mean of h over each span's tokens: meta_b (S,) batch positions, mask (S, T) float."""
    return (mask[:, :, None] * h[meta_b]).sum(1) / mask.sum(1, keepdim=True).clamp_min(1)


def graph_losses(heads, h, valid, batch, train, acc=None, layer=None):
    """The six graph terms for one layer's states h (B, T, d). batch: the batch's targets. Returns a dict of losses;
    with acc, accumulates test counts."""
    out = {}
    h = F.layer_norm(h, (h.shape[-1],))      # parameter-free, as in the probes: a layer's raw scale must not set its heads' pace
    tl = heads.tag(h)
    if valid.any():                        # a batch with no labeled comment has no tag targets (BCE over nothing is NaN)
        out["tags"] = F.binary_cross_entropy_with_logits(tl[valid], batch["tags"][valid])
    if len(batch["scls"]):
        nl = heads.node(span_mean(h, batch["smeta"][:, 0], batch["smask"]))
        out["nodes"] = F.cross_entropy(nl, batch["scls"])
    bidx, ridx, ty, row_valid, rgold = batch["rows"]
    if len(ty):
        nll, hit = row_loss(heads.arc(h, bidx, ridx, ty), row_valid, rgold)
        out["arcs"] = nll.mean()
    pm = batch["pmeta"]
    if len(pm):
        hp = span_mean(h, pm[:, 0], batch["pmask"])
        z = F.normalize(heads.rel(hp), dim=-1)
        E = batch["E"]                                               # (P, d_rel) unit vectors, one per predicate
        logits = z @ E.T / TAU
        same = (pm[:, 1][:, None] == pm[:, 1][None, :]) & ~torch.eye(len(pm), dtype=torch.bool, device=pm.device)
        logits = logits.masked_fill(same, -1e4)                      # other predicates of the same phrase are not negatives
        out["relation"] = F.cross_entropy(logits, torch.arange(len(pm), device=pm.device))
        al = 0.0
        for j, (name, n) in enumerate(ATTRS):
            y = pm[:, 2 + j]
            keep = y >= 0
            if keep.any():
                al = al + F.cross_entropy(heads.attr[name](hp[keep]), y[keep])
                if acc is not None:
                    acc[f"{name}_acc"][layer] += np.array([int((heads.attr[name](hp[keep]).argmax(-1) == y[keep]).sum()), int(keep.sum())])
        out["attributes"] = al / len(ATTRS)
    if acc is not None:
        pred = tl > 0
        for t in range(3):
            g = batch["tags"][valid][:, t] > 0.5; p_ = pred[valid][:, t]
            acc["tags"][layer, t] += np.array([int((g & p_).sum()), int(p_.sum()), int(g.sum())])
        if len(batch["scls"]):
            acc["node"][layer] += np.array([int((nl.argmax(-1) == batch["scls"]).sum()), len(batch["scls"])])
        if len(ty):
            for t in range(2):
                sel = ty == t
                acc["arc_hit"][layer, t] += np.array([hit[sel].sum().item(), int(sel.sum())])
        if len(pm):
            acc["rel_top1"][layer] += np.array([int((logits.argmax(-1) == torch.arange(len(pm), device=pm.device)).sum()), len(pm)])
    return out


def batch_targets(T, P, idx, Tb, valid, cls_map, device):
    """The graph targets of one batch of comments, in batch positions."""
    n = len(T["ids"])
    ib = torch.as_tensor(np.asarray(idx))
    pos = torch.full((n,), -1, dtype=torch.long); pos[ib] = torch.arange(len(idx))
    cset = ib.sort().values
    tags = T["tags"][ib, :Tb].to(device).float()
    rmeta, rgold = gather(T["rows"], "gold", cset, pos)
    rmeta, rgold = rmeta.to(device), rgold[:, :Tb].to(device)
    bidx, ridx, ty = rmeta[:, 0], rmeta[:, 1], rmeta[:, 2]
    row_valid = valid[bidx].clone()
    row_valid[torch.arange(len(ty)), ridx] = False
    rgold = rgold & row_valid
    keep = rgold.any(-1)
    rows = (bidx[keep], ridx[keep], ty[keep], row_valid[keep], rgold[keep])
    smeta, smask = gather(T["spans"], "mask", cset, pos)
    scls = cls_map[smeta[:, 1]]
    sk = scls >= 0
    smeta, smask, scls = smeta[sk].to(device), smask[sk, :Tb].to(device).float(), scls[sk].to(device)
    pmeta, pmask = gather(P, "mask", cset, pos)
    pmask = pmask[:, :Tb]
    pk = pmask.any(-1)
    pmeta, pmask = pmeta[pk].to(device), pmask[pk].to(device).float()
    E = P["E"][pmeta[:, 1].cpu()].to(device).float()
    return {"tags": tags, "rows": rows, "smeta": smeta, "smask": smask, "scls": scls, "pmeta": pmeta, "pmask": pmask, "E": E}


# ---------------------------------------------------------------- fit

def load_data(device):
    d = J.load_data(device)
    d["x"] = torch.zeros(d["x"].shape[0], 1, device=device)
    T = torch.load(TARGETS, weights_only=False)
    P = torch.load(PREDS, weights_only=False)
    P = {"meta": P["meta"], "mask": P["mask"], "E": P["E"], "phrases": P["phrases"]}
    return d, T, P


def encode_all(model, T, comments, device, dtype, bs=128):
    """The text residual of the given comments (zeros elsewhere) and, for a read arm, their soft edge tables."""
    model.eval()
    lens = T["len"].numpy()
    n = len(T["ids"])
    out = {"text": torch.zeros(n, model.backbone.config.hidden_size, device=device)}
    if model.read:
        out["soft"] = {"h": torch.zeros(n, MAX_LEN, D_H, device=device, dtype=torch.float16), "gate": torch.zeros(n, MAX_LEN, device=device, dtype=torch.float16)}
    with torch.no_grad():
        for idx in batches(np.asarray(comments), lens, bs, None):
            Tb, ib, input_ids, attn, valid = batch_tensors(T, idx, device)
            text, states = model.encode(input_ids, attn, valid, dtype)
            out["text"][ib.to(device)] = text
            if model.read:
                h, gate = model.reader.features(states[max(model.layers)], valid)
                out["soft"]["h"][ib.to(device), :Tb] = h.half()
                out["soft"]["gate"][ib.to(device), :Tb] = gate.half()
    return out


def heads_eval(model, T, P, comments, cls_map, device, dtype, bs=64):
    """The heads' test scores per supervised layer."""
    model.eval()
    lens = T["len"].numpy()
    L = len(model.layers)
    acc = {"tags": np.zeros((L, 3, 3)), "node": np.zeros((L, 2)), "arc_hit": np.zeros((L, 2, 2)), "rel_top1": np.zeros((L, 2)),
           **{f"{name}_acc": np.zeros((L, 2)) for name, _ in ATTRS}}
    with torch.no_grad():
        for idx in batches(np.asarray(comments), lens, bs, None):
            Tb, ib, input_ids, attn, valid = batch_tensors(T, idx, device)
            _, states = model.encode(input_ids, attn, valid, dtype)
            b = batch_targets(T, P, idx, Tb, valid, cls_map, device)
            for li, l in enumerate(model.layers):
                graph_losses(model.heads[str(l)], states[l], valid, b, False, acc, li)
    res = {}
    for li, l in enumerate(model.layers):
        prf = lambda a: (lambda p, r: 2 * p * r / max(p + r, 1e-9))(a[0] / max(a[1], 1), a[0] / max(a[2], 1))  # noqa: E731
        res[str(l)] = {"tag_f1": {TAGS[t]: float(prf(acc["tags"][li, t])) for t in range(3)},
                       "node_top1": float(acc["node"][li, 0] / max(acc["node"][li, 1], 1)),
                       "arc_hit": {ARC_TYPES[t]: float(acc["arc_hit"][li, t, 0] / max(acc["arc_hit"][li, t, 1], 1)) for t in range(2)},
                       "relation_top1_in_batch": float(acc["rel_top1"][li, 0] / max(acc["rel_top1"][li, 1], 1)),
                       **{f"{name}_acc": float(acc[f"{name}_acc"][li, 0] / max(acc[f"{name}_acc"][li, 1], 1)) for name, _ in ATTRS}}
    return res


def fit_arm(arm, seed, d, T, P, device, args):
    from transformers import get_linear_schedule_with_warmup
    cfg = {**BASE, **CONFIGS[arm], "arm": arm, "layers": args.layers, "train_from": args.train_from, "lr_encoder": args.lr_encoder,
           "comments_per_batch": args.comments, "epochs": args.epochs, "min_epochs": args.min_epochs, "patience": args.patience,
           "warmup": args.warmup, "lower_weight": args.lower_weight, "tau": TAU}
    seed_everything(seed)
    sp = J.rating_splits(d, seed)
    n = len(d["ids"])
    tr_c, va_c, te_c = mhs.split(n, seed)
    sm = T["spans"]["meta"]
    counts = torch.bincount(sm[torch.isin(sm[:, 0], torch.as_tensor(np.sort(tr_c))), 1], minlength=len(T["node_names"]))
    keep_cls = counts >= MIN_NODE_TRAIN
    cls_map = torch.full((len(T["node_names"]),), -1, dtype=torch.long)
    cls_map[keep_cls] = torch.arange(int(keep_cls.sum()))
    layers = [int(x) for x in args.layers.split(",")]
    model = GraphHeadsModel(cfg, d, device, args.train_from, layers, int(keep_cls.sum()), P["E"].shape[1])
    dtype = autocast_dtype(device)
    head, weights = model.head, J.item_weights(cfg, device, d["items"].shape[1])
    offsets = {id(getattr(head, nm)) for nm in ("eps_z", "eps_b") if hasattr(head, nm)}
    head_p = list(model.heads.parameters()) + (list(model.reader.proj.parameters()) if model.read else [])
    hp_ids = {id(p) for p in head_p}                  # a read arm's joint model holds the reader, whose heads are the graph heads
    globals_ = [p for p in head.parameters() if id(p) not in offsets and id(p) not in hp_ids]
    offs = [p for p in head.parameters() if id(p) in offsets]
    enc_p = [p for p in model.backbone.parameters() if p.requires_grad]
    opt = torch.optim.Adam([{"params": globals_, "lr": cfg["lr"], "weight_decay": 0.0}, {"params": offs, "lr": cfg["lr"] * 3},
                            {"params": enc_p, "lr": args.lr_encoder, "weight_decay": 0.01},
                            {"params": head_p, "lr": args.lr_heads, "weight_decay": 0.0}])
    tr = sp["tr"]
    rc_tr = d["rating_c"][torch.as_tensor(tr, device=device)].cpu().numpy()
    order = np.argsort(rc_tr, kind="stable")
    tr_sorted = torch.as_tensor(tr[order], device=device)
    tr_comments, start, cnts = np.unique(rc_tr[order], return_index=True, return_counts=True)
    if args.limit:
        tr_comments = tr_comments[: args.limit]
    first = {int(c): (int(s), int(k)) for c, s, k in zip(tr_comments, start, cnts)}
    have = T["have_given"].numpy()
    lens = T["len"].numpy()
    n_tr = len(tr)
    steps = args.epochs * int(np.ceil(len(tr_comments) / args.comments))
    sched = get_linear_schedule_with_warmup(opt, int(args.warmup * steps), steps)
    rng = np.random.default_rng(seed)
    lam = cfg["lam"]
    lw = {l: (1.0 if l == max(layers) else args.lower_weight) for l in layers}
    best, best_state, best_epoch, bad = float("inf"), None, -1, 0
    t0 = time.time()
    print(f"{arm} seed {seed}: lambda {lam}, layers {layers}, trainable from {args.train_from} ({sum(p.numel() for p in enc_p) / 1e6:.0f}M), "
          f"heads {sum(p.numel() for p in head_p) / 1e6:.1f}M, {len(tr_comments)} training comments, {int(have[tr_comments].sum())} labeled", flush=True)
    for ep in range(args.epochs):
        model.train()
        sums = {}
        for bi, idx in enumerate(batches(tr_comments, lens, args.comments, rng)):
            Tb, ib, input_ids, attn, valid = batch_tensors(T, idx, device)
            text, states = model.encode(input_ids, attn, valid, dtype)
            st = torch.as_tensor([first[int(k)][0] for k in idx], device=device)
            cnt = torch.as_tensor([first[int(k)][1] for k in idx], device=device)
            rc_local = torch.repeat_interleave(torch.arange(len(idx), device=device), cnt)
            offs_ = torch.arange(int(cnt.sum()), device=device) - torch.repeat_interleave(torch.cumsum(cnt, 0) - cnt, cnt)
            b = tr_sorted[torch.repeat_interleave(st, cnt) + offs_]
            db = {**d, "x": d["x"][ib.to(device)], "text": text, "h_tok": states[max(layers)], "valid": valid}
            u = head.utility(rc_local, d["rating_r"][b], db)
            g = head.grouped(u, head.comment_s(rc_local, db), d["items"][b], weights, rc_local, len(idx))
            loss = g["items"].sum() / len(b) + head.prior_penalty(cfg["lam_z"], cfg["lam_b"]) / n_tr + 1e-4 * sum((p ** 2).sum() for p in globals_) / n_tr
            sums["votes"] = sums.get("votes", 0.0) + loss.item()
            if lam > 0:
                labeled = torch.as_tensor(have[idx], device=device)
                bt = batch_targets(T, P, idx, Tb, valid & labeled[:, None], cls_map, device)
                for l in layers:
                    terms = graph_losses(model.heads[str(l)], states[l], valid & labeled[:, None], bt, True)
                    gl = sum(terms.values())
                    loss = loss + lam * lw[l] * gl
                    for k_, v in terms.items():
                        sums[f"{k_}@{l}"] = sums.get(f"{k_}@{l}", 0.0) + v.item()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(enc_p + head_p, 1.0)
            opt.step(); sched.step()
            if bi % 100 == 0:
                print(f"    epoch {ep} batch {bi}: " + " ".join(f"{k_} {v / (bi + 1):.3f}" for k_, v in sums.items()) + f" ({(time.time() - t0) / 60:.1f} min)", flush=True)
        dv = {**d, **encode_all(model, T, va_c, device, dtype)}
        va = J.evaluate(head, dv, sp["va"], weights, None)
        print(f"  epoch {ep} val vote nll {va['vote_nll_per_rating']:.4f} item nll {va['item_nll_per_rating']:.4f} ({(time.time() - t0) / 60:.1f} min)", flush=True)
        if va["vote_nll_per_rating"] < best - 1e-4:
            best, bad, best_epoch = va["vote_nll_per_rating"], 0, ep
            best_state = {k_: v.detach().to("cpu", copy=True) for k_, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience and ep + 1 >= args.min_epochs:
                break
    if best_state is None:
        raise RuntimeError(f"{arm} seed {seed}: no epoch had a finite validation vote NLL")
    model.load_state_dict(best_state)
    dt = {**d, **encode_all(model, T, sp["te_comments"], device, dtype)}
    res = J.evaluate(head, dt, sp["te"], weights, sp["te_comments"])
    pc = RJ.per_comment(head, dt, sp, cfg, device)
    te_lab = np.array([k for k in te_c if have[k]])
    hv = heads_eval(model, T, P, te_lab, cls_map, device, dtype)
    WORK.mkdir(parents=True, exist_ok=True)
    suffix = "_limit" if args.limit else ""   # smoke runs never take a full run's name, so fit skips and compare see only full runs
    np.savez(WORK / f"{arm}_seed{seed}{suffix}.npz", **pc)
    rec = {"config": arm, "seed": seed, "cfg": cfg, "limit": args.limit, "best_epoch": best_epoch, "val_vote_nll_per_rating": best,
           "minutes": round((time.time() - t0) / 60, 1), "test": res, "heads": hv, "node_classes": int(keep_cls.sum()), **describe(device)}
    (WORK / f"{arm}_seed{seed}{suffix}.json").write_text(json.dumps(rec, indent=1))
    top = hv[str(max(layers))]
    print(f"{arm} seed {seed}: test vote nll {res['vote_nll']:.4f} marginal {res['vote_nll_marginal']:.4f} auc {res['rating_auc']:.4f} "
          f"best epoch {best_epoch} ({rec['minutes']} min); heads@{max(layers)}: tags " + "/".join(f"{top['tag_f1'][t]:.3f}" for t in TAGS)
          + f" node {top['node_top1']:.3f} arcs {top['arc_hit']['arg']:.3f}/{top['arc_hit']['mod']:.3f} rel {top['relation_top1_in_batch']:.3f} "
          + " ".join(f"{nm} {top[f'{nm}_acc']:.3f}" for nm, _ in ATTRS), flush=True)
    if args.save:
        torch.save(model.state_dict(), WORK / f"{arm}_seed{seed}{suffix}.pt")
    del model, opt
    torch.cuda.empty_cache()
    return rec


def cmd_fit(args):
    device = pick_device()
    d, T, P = load_data(device)
    seeds = [int(s) for s in args.only.split(",")] if args.only else list(range(args.seeds))
    for arm in args.arms.split(","):
        for seed in seeds:
            if (WORK / f"{arm}_seed{seed}.json").exists() and not args.force and not args.limit:
                print(f"{arm} seed {seed}: done"); continue
            fit_arm(arm, seed, d, T, P, device, args)


def cmd_compare(args):
    fitted = re.compile(r"^[a-z0-9]+_seed\d+\.json$")
    recs = [json.loads(p.read_text()) for p in sorted(WORK.glob("*_seed*.json")) if fitted.match(p.name)]
    R = pd.DataFrame([{"config": r["config"], "seed": r["seed"], "vote": r["test"]["vote_nll"], "alone": r["test"]["vote_nll_marginal"],
                       "auc": r["test"]["rating_auc"], "epoch": r["best_epoch"], "minutes": r["minutes"]} for r in recs])
    S = R.groupby("config").agg(n=("seed", "size"), vote=("vote", "mean"), vote_sd=("vote", "std"), alone=("alone", "mean"),
                                auc=("auc", "mean"), epoch=("epoch", "mean"), minutes=("minutes", "mean"))
    print(S.round(4).to_string())
    top = {}
    for r in recs:
        l = str(max(int(x) for x in r["heads"]))
        hv = r["heads"][l]
        top.setdefault(r["config"], []).append([hv["tag_f1"][t] for t in TAGS] + [hv["node_top1"], hv["arc_hit"]["arg"], hv["arc_hit"]["mod"],
                                                                                   hv["relation_top1_in_batch"]] + [hv[f"{nm}_acc"] for nm, _ in ATTRS])
    cols = [f"tag_{t}" for t in TAGS] + ["node", "arc_arg", "arc_mod", "rel_top1"] + [nm for nm, _ in ATTRS]
    H = pd.DataFrame({k: np.mean(v, 0) for k, v in top.items()}, index=cols).T
    print("\nheads at the top supervised layer (test, mean over seeds):\n" + H.round(3).to_string())
    res = {"meta": {"protocol": "MHS 70/10/20 by comment, test comments with 3+ raters; ihl.joint rater scalar + global comment effect + the "
                                "mean-pooled text residual of ModernBERT-large fine-tuned on the votes, graph heads on the supervised layers",
                    "base_cfg": BASE, "configs": CONFIGS},
           "summary": [{k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in row.items()} for row in S.round(5).reset_index().to_dict("records")],
           "heads": H.round(5).reset_index().rename(columns={"index": "config"}).to_dict("records"), "pairs": {}, "runs": recs}

    def pair(a_files, b_files, label):
        pa, pb = [np.load(f) for f in a_files], [np.load(f) for f in b_files]
        for x, y in zip(pa, pb):
            assert np.array_equal(x["comments"], y["comments"])
        p = RJ.paired(pa, pb)
        res["pairs"][label] = p
        print(f"  {label:34s} together {p['together']['mean']:+.4f} [{p['together']['lo']:+.4f}, {p['together']['hi']:+.4f}]  "
              f"alone {p['alone']['mean']:+.4f} [{p['alone']['lo']:+.4f}, {p['alone']['hi']:+.4f}]  per seed "
              + " ".join(f"{v:+.3f}" for v in p["per_seed_together"]))

    for a, b in PAIRS:
        seeds = sorted(set(R[R.config == a].seed) & set(R[R.config == b].seed))
        if seeds:
            pair([WORK / f"{a}_seed{s}.npz" for s in seeds], [WORK / f"{b}_seed{s}.npz" for s in seeds], f"{b} - {a}")
    WG = ROOT / "outputs" / "word_graph"
    for other, folder in (("control@none", CEILING), ("wg_l01", WG), ("opus_text", WG), ("text", WG)):
        for arm in sorted(set(R.config)):
            seeds = sorted(s for s in set(R[R.config == arm].seed) if (folder / f"{other}_seed{s}.npz").exists())
            if seeds:
                pair([folder / f"{other}_seed{s}.npz" for s in seeds], [WORK / f"{arm}_seed{s}.npz" for s in seeds], f"{arm} - {other}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1, default=str))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("targets")
    p = sub.add_parser("fit")
    p.add_argument("--arms", default="control,aux1")
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--only", default="")
    p.add_argument("--layers", default="17,29", help="supervised state layers (1..28 the encoder layers, 29 the final norm)")
    p.add_argument("--train-from", type=int, default=14)
    p.add_argument("--lr-encoder", type=float, default=1e-5)
    p.add_argument("--lr-heads", type=float, default=1e-3)
    p.add_argument("--warmup", type=float, default=0.06)
    p.add_argument("--lower-weight", type=float, default=0.5)
    p.add_argument("--comments", type=int, default=64)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--min-epochs", type=int, default=5)
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--save", action="store_true")
    p.add_argument("--force", action="store_true")
    sub.add_parser("compare")
    args = ap.parse_args()
    {"targets": cmd_targets, "fit": cmd_fit, "compare": cmd_compare}[args.cmd](args)


if __name__ == "__main__":
    main()
