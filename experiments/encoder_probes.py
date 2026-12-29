"""Frozen probes of ModernBERT-large against the network labels (NEXT.md, "Graph heads inside the encoder").

Panels A and C of the arc readouts, as probes on the frozen backbone, at every layer, before any backbone training:

  tags    per token, from the layer's token states: is the token in a topic's words, a predicate's words, a modifier's
          words (three sigmoids; a token can be in more than one)
  nodes   per topic span, from the mean of the layer's states over the topic's words: which node (the label's node
          string, the inventory's name where it matches; classes with 20+ training spans)
  arcs A  biaffine over token pairs from the layer's token states (Dozat and Manning): for a row token (the first
          token of a predicate's words; the first token of a modifier) a softmax over the comment's other tokens, scored
          on the gold set (the argument topics' words; the modifier's predicate's words); loss -log of the gold mass.
          The row token is never its own target, so a modifier inside its predicate's words is scored on the rest of
          them. A label gives word strings, not positions: every occurrence is tagged and the row sits on the earliest
  arcs C  the same rows and loss, the score of a pair an MLP over the layer's attention logits for the pair in both
          directions, across the layer's heads (Clark et al. 2019, as a probe): does the attention already carry the arcs?
  heads   no parameters: each head's attention row at the row token, its argmax among the comment's tokens (the row
          token and the special tokens excluded) scored against the gold set; the best head per layer

The backbone runs once per epoch (frozen, eager attention so the logits are visible), and every layer's probes train
on the same pass. MHS 70/10/20 by comment (ihl.mhs.split, the joint model's split); the given-edges labels train and
test, the blind labels of test comments a second test. One seed unless --seeds says otherwise.

    uv run python experiments/encoder_probes.py targets              # labels -> token tags, arc rows, topic spans
    uv run python experiments/encoder_probes.py fit [--epochs 3] [--seed 0] [--limit N]
    uv run python experiments/encoder_probes.py report

Writes outputs/encoder_probes/mhs_targets.pt, outputs/encoder_probes/probes_seed<k>.pt, results/exp6/encoder_probes.json.
"""

import argparse
import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

# torch 2.14 swaps a Triton kernel in for rank-one batched matmuls (the backward of the biaffine), and building it
# needs Python headers this machine does not have; the stock kernels are fine here.
os.environ.setdefault("TORCH_DISABLE_NATIVE_JIT", "1")

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))

import joint_rater_edges as J  # noqa: E402

from ihl.device import autocast_dtype, describe, pick_device, seed_everything  # noqa: E402

WORK = ROOT / "outputs" / "encoder_probes"
TARGETS = WORK / "mhs_targets.pt"
OUT = ROOT / "results" / "exp6" / "encoder_probes.json"
LABELS = ROOT / "data" / "exp2" / "network_labels_mhs"
JOINT_DATA = ROOT / "outputs" / "joint" / "mhs_data.pt"
MODEL = "answerdotai/ModernBERT-large"
MAX_LEN = 192
TAGS = ("topic", "predicate", "modifier")
ARC_TYPES = ("arg", "mod")
MIN_NODE_TRAIN = 20
D_ARC = 128


# ---------------------------------------------------------------- targets

def norm_node(s):
    return re.sub(r"^(the|a|an) ", "", s.strip().lower())


def char_spans(text, s):
    """Every occurrence of the label's word string in the comment (case-insensitive, matched on the original text so
    the offsets agree with the tokenizer's), whole-word where any exists, else as a substring."""
    s = s.strip()
    if not s:
        return []
    pat = re.escape(s)
    out = [(m.start(), m.end()) for m in re.finditer(r"(?<!\w)" + pat + r"(?!\w)", text, re.IGNORECASE)]
    if not out:
        out = [(m.start(), m.end()) for m in re.finditer(pat, text, re.IGNORECASE)]
    return out


def token_mask(offs, spans, n_tok):
    m = np.zeros(n_tok, bool)
    for t, (a, b) in enumerate(offs):
        if b > a and any(a < e and s < b for s, e in spans):
            m[t] = True
    return m


def first_token(offs, spans):
    """The first token of the earliest occurrence, or -1 (beyond the truncation)."""
    if not spans:
        return -1
    s0, e0 = min(spans)
    for t, (a, b) in enumerate(offs):
        if b > a and a < e0 and s0 < b:
            return t
    return -1


def cmd_targets(args):
    from ihl import mhs
    d = torch.load(JOINT_DATA, weights_only=False)
    ids = [str(i) for i in d["ids"]]
    c = mhs.comments(mhs.load_ratings())
    assert ids == [str(i) for i in c.index]
    inventory = {n.lower() for n in d["nodes"]}
    node_of = {k: v for k, v in d["node_of"].items()}
    build_targets(ids, c.text.tolist(), LABELS, "mhs", inventory, node_of, TARGETS, MAX_LEN)


def build_targets(ids, texts, labels_dir, prefix, inventory, node_of, out_path, MAX_LEN):
    """The token-level targets of one corpus from its network labels (<labels_dir>/<prefix>_<id>.json, blind copies
    with ~blind): tags, arc rows, topic spans with their node class, for the given and the blind labelings."""
    from transformers import AutoTokenizer
    LABELS = labels_dir
    tok = AutoTokenizer.from_pretrained(MODEL)
    enc = tok(texts, truncation=True, max_length=MAX_LEN, return_offsets_mapping=True)
    n = len(ids)
    lens = np.array([len(x) for x in enc["input_ids"]])
    input_ids = np.zeros((n, MAX_LEN), np.int32)
    special = np.ones((n, MAX_LEN), bool)      # pads and the special tokens: not scored, not attended to as columns
    for k in range(n):
        input_ids[k, : lens[k]] = enc["input_ids"][k]
        special[k, : lens[k]] = [w is None for w in enc.word_ids(k)]
    stats = Counter()
    node_counter = Counter()
    rec = {"tags": {}, "rows": {}, "spans": {}}
    for source, suffix in (("given", ""), ("blind", "~blind")):
        tags = np.zeros((n, MAX_LEN, 3), np.uint8) if source == "given" else None
        tag_list, rows, spans = [], [], []
        have = np.zeros(n, bool)
        for k, cid in enumerate(ids):
            p = LABELS / f"{prefix}_{cid}{suffix}.json"
            if not p.exists():
                continue
            lab = json.loads(p.read_text())
            have[k] = True
            tl, offs = texts[k], enc["offset_mapping"][k]
            L = lens[k]
            tg = np.zeros((MAX_LEN, 3), np.uint8)
            topic_tokens = {}
            for t in lab["topics"]:
                sp = [x for w in t["words"] for x in char_spans(tl, w)]
                m = token_mask(offs, sp, L)
                stats[f"{source}_topics"] += 1
                stats[f"{source}_topics_with_words"] += bool(t["words"])
                stats[f"{source}_topics_found"] += bool(m.any())
                topic_tokens[t["t"]] = m
                if m.any():
                    tg[:L, 0] |= m
                    nm = norm_node(t["node"])
                    cls = nm if nm in inventory else node_of.get(f"{t['type']}\t{J.clean(t['name'])}", nm)   # the joint model's key
                    node_counter[cls] += source == "given"
                    spans.append((k, np.flatnonzero(m), cls))
            for pr in lab["predicates"]:
                sp = [x for w in pr["words"] for x in char_spans(tl, w)]
                pm = token_mask(offs, sp, L)
                stats[f"{source}_predicates"] += 1
                stats[f"{source}_predicates_found"] += bool(pm.any())
                if pm.any():
                    tg[:L, 1] |= pm
                    row = first_token(offs, sp)
                    gold = np.zeros(L, bool)
                    for a in pr["args"]:
                        gold |= topic_tokens.get(a, gold)
                    stats[f"{source}_arg_rows"] += 1
                    if row >= 0 and gold.any():
                        rows.append((k, row, 0, np.flatnonzero(gold)))
                        stats[f"{source}_arg_rows_kept"] += 1
                for w in pr["modifier_words"]:
                    msp = char_spans(tl, w)
                    mm = token_mask(offs, msp, L)
                    stats[f"{source}_modifiers"] += 1
                    if mm.any():
                        stats[f"{source}_modifiers_found"] += 1
                        tg[:L, 2] |= mm
                        row = first_token(offs, msp)
                        if row >= 0 and pm.any():
                            rows.append((k, row, 1, np.flatnonzero(pm)))
                            stats[f"{source}_mod_rows_kept"] += 1
            if source == "given":
                tags[k] = tg
            else:
                tag_list.append((k, tg))
        rec["rows"][source] = rows
        rec["spans"][source] = spans
        rec["tags"][source] = tags if source == "given" else tag_list
        rec[f"have_{source}"] = have
        print(f"{source}: {int(have.sum())} comments; " + ", ".join(f"{a} {b}" for a, b in sorted(stats.items()) if a.startswith(source)), flush=True)
    names = [nm for nm, cnt in node_counter.most_common()]
    cls_id = {nm: i for i, nm in enumerate(names)}

    def pack_rows(rows):
        gold = np.zeros((len(rows), MAX_LEN), bool)
        meta = np.zeros((len(rows), 3), np.int64)
        for r, (k, row, ty, g) in enumerate(rows):
            meta[r] = (k, row, ty)
            gold[r, g] = True
        return {"meta": torch.as_tensor(meta), "gold": torch.as_tensor(gold)}

    def pack_spans(spans):
        mask = np.zeros((len(spans), MAX_LEN), bool)
        meta = np.zeros((len(spans), 2), np.int64)
        for r, (k, toks, cls) in enumerate(spans):
            meta[r] = (k, cls_id[cls])
            mask[r, toks] = True
        return {"meta": torch.as_tensor(meta), "mask": torch.as_tensor(mask)}

    blind_tags = np.zeros((len(rec["tags"]["blind"]), MAX_LEN, 3), np.uint8)
    blind_idx = np.zeros(len(rec["tags"]["blind"]), np.int64)
    for r, (k, tg) in enumerate(rec["tags"]["blind"]):
        blind_idx[r], blind_tags[r] = k, tg
    in_inv = sum(cnt for nm, cnt in node_counter.items() if nm in inventory) / max(1, sum(node_counter.values()))
    print(f"node classes: {len(names)} strings, {in_inv:.3f} of given spans on an inventory name, "
          f"{sum(1 for nm in names if node_counter[nm] >= MIN_NODE_TRAIN)} with {MIN_NODE_TRAIN}+ spans overall", flush=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"ids": ids, "input_ids": torch.as_tensor(input_ids), "len": torch.as_tensor(lens), "special": torch.as_tensor(special),
                "tags": torch.as_tensor(rec["tags"]["given"]), "have_given": torch.as_tensor(rec["have_given"]),
                "blind_tags": torch.as_tensor(blind_tags), "blind_idx": torch.as_tensor(blind_idx),
                "rows": pack_rows(rec["rows"]["given"]), "blind_rows": pack_rows(rec["rows"]["blind"]),
                "spans": pack_spans(rec["spans"]["given"]), "blind_spans": pack_spans(rec["spans"]["blind"]),
                "node_names": names, "stats": dict(stats), "model": MODEL, "max_len": MAX_LEN}, out_path)
    print(f"wrote {out_path}", flush=True)


# ---------------------------------------------------------------- probes

class Biaffine(nn.Module):
    def __init__(self, d, d_arc, n_types):
        super().__init__()
        self.q = nn.Linear(d, d_arc * n_types)
        self.k = nn.Linear(d, d_arc * n_types)
        self.U = nn.Parameter(torch.randn(n_types, d_arc, d_arc) * d_arc ** -0.5)
        self.b = nn.Parameter(torch.zeros(n_types, d_arc))
        self.n_types, self.d_arc = n_types, d_arc

    def all_rows(self, h, ty):
        """Scores (B, T, T) of every token as a row of the given type."""
        B, T, _ = h.shape
        q = self.q(h).view(B, T, self.n_types, self.d_arc)[:, :, ty]
        k = self.k(h).view(B, T, self.n_types, self.d_arc)[:, :, ty]
        return torch.einsum("bid,de,bje->bij", q, self.U[ty], k) + torch.einsum("d,bjd->bj", self.b[ty], k)[:, None, :]

    def forward(self, h, bidx, ridx, ty):
        """h (B, T, d); rows (R,) comment index, token index, type -> scores (R, T)."""
        K = self.k(h).view(*h.shape[:2], self.n_types, self.d_arc)                       # B T Y d
        q = self.q(h[bidx, ridx]).view(-1, self.n_types, self.d_arc)[torch.arange(len(ty)), ty]   # R d
        Kr = K[bidx, :, ty]                                                                 # R T d
        return torch.einsum("rd,rde,rte->rt", q, self.U[ty], Kr) + torch.einsum("rd,rtd->rt", self.b[ty], Kr)


class HeadMLP(nn.Module):
    """Score of a pair from the layer's attention logits at (i, j) and (j, i) across heads."""

    def __init__(self, n_heads, n_types, hidden=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2 * n_heads, hidden), nn.GELU(), nn.Linear(hidden, n_types))

    def forward(self, logits, bidx, ridx, ty):
        """logits (B, H, T, T) -> scores (R, T)."""
        a = logits[bidx, :, ridx, :]                        # R H T
        b = logits[bidx, :, :, ridx]                        # R H T (columns attending to the row token)
        x = torch.cat([a, b], 1).transpose(1, 2).float().clamp(-30, 30) / 5.0    # R T 2H
        return self.net(x)[torch.arange(len(ty)), :, ty]


class LayerProbes(nn.Module):
    def __init__(self, d, n_nodes, n_heads, attention):
        super().__init__()
        self.tag = nn.Linear(d, len(TAGS))
        self.node = nn.Linear(d, n_nodes)
        self.arc = Biaffine(d, D_ARC, len(ARC_TYPES))
        self.head_mlp = HeadMLP(n_heads, len(ARC_TYPES)) if attention else None


def row_loss(scores, valid, gold):
    """Row softmax over the valid columns (the row token itself already excluded); -log of the gold mass. Returns per-row
    loss and hit (argmax in gold)."""
    s = scores.masked_fill(~valid, -1e4)
    logp = F.log_softmax(s, -1)
    nll = -torch.logsumexp(logp.masked_fill(~gold, -1e4), -1)
    hit = gold.gather(1, s.argmax(-1, keepdim=True)).squeeze(1)
    return nll, hit


class Capture:
    """Attention logits per layer, from a patched eager attention."""

    def __init__(self):
        self.logits = []

    def install(self):
        import transformers.models.modernbert.modeling_modernbert as mm
        cap = self

        def eager(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
            w = torch.matmul(query, key.transpose(2, 3)) * scaling
            if attention_mask is not None:
                w = w + attention_mask
            cap.logits.append(w)
            p = F.softmax(w, dim=-1, dtype=torch.float32).to(query.dtype)
            out = torch.matmul(p, value).transpose(1, 2).contiguous()
            return out, None
        mm.eager_attention_forward = eager


def load_backbone(device):
    from transformers import AutoModel
    cap = Capture()
    cap.install()
    model = AutoModel.from_pretrained(MODEL, attn_implementation="eager").to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    states = []
    model.embeddings.register_forward_hook(lambda m, i, o: states.append(o))
    for layer in model.layers:
        layer.register_forward_hook(lambda m, i, o: states.append(o[0] if isinstance(o, tuple) else o))
    return model, cap, states


def forward(model, cap, states, input_ids, attn, dtype):
    cap.logits.clear()
    states.clear()
    with torch.no_grad(), torch.autocast(input_ids.device.type, dtype=dtype or torch.float32, enabled=dtype is not None):
        out = model(input_ids=input_ids, attention_mask=attn)
    hs = list(states) + [out.last_hidden_state]      # embeddings, 28 layer outputs, the final norm's output
    return hs, list(cap.logits)


def batches(idx, lens, bs, rng):
    """Comments in buckets of similar length, the buckets shuffled."""
    order = idx[np.argsort(lens[idx], kind="stable")]
    chunks = [order[i: i + bs] for i in range(0, len(order), bs)]
    if rng is not None:
        rng.shuffle(chunks)
    return chunks


def batch_tensors(T, idx, device):
    """One batch of comments from the target tables: its padded length, the comment indices, input ids, attention mask and
    the mask of real word tokens (pads and special tokens excluded)."""
    lens = T["len"]
    ib = torch.as_tensor(np.asarray(idx))
    Tb = int(lens[ib].max())
    input_ids = T["input_ids"][ib, :Tb].long().to(device)
    attn = (torch.arange(Tb)[None] < lens[ib, None]).long().to(device)
    valid = ~T["special"][ib, :Tb].to(device)
    return Tb, ib, input_ids, attn, valid


def gather(tab, key, comment_set, pos):
    """Rows/spans of the given comments, their comment index replaced by the batch position."""
    meta = tab["meta"]
    keep = torch.isin(meta[:, 0], comment_set)
    m = meta[keep].clone()
    m[:, 0] = pos[m[:, 0]]
    return m, tab[key][keep]


def cmd_fit(args):
    device = pick_device()
    seed_everything(args.seed)
    from ihl import mhs
    T = torch.load(TARGETS, weights_only=False)
    n = len(T["ids"])
    lens = T["len"].numpy()
    tr, va, te = mhs.split(n, args.seed)
    have = T["have_given"].numpy()
    tr, te = tr[have[tr]], te[have[te]]
    if args.limit:
        tr, te = tr[: args.limit], te[: max(1, args.limit // 4)]
    blind_comments = set(T["blind_idx"].tolist())
    te_blind = np.array([k for k in te if k in blind_comments], int)
    # node classes with enough training spans
    sm = T["spans"]["meta"]
    tr_set = torch.as_tensor(np.sort(tr))
    counts = torch.bincount(sm[torch.isin(sm[:, 0], tr_set), 1], minlength=len(T["node_names"]))
    keep_cls = counts >= MIN_NODE_TRAIN
    cls_map = torch.full((len(T["node_names"]),), -1, dtype=torch.long)
    cls_map[keep_cls] = torch.arange(int(keep_cls.sum()))
    n_nodes = int(keep_cls.sum())
    print(f"seed {args.seed}: train {len(tr)} test {len(te)} comments ({len(te_blind)} with blind labels); "
          f"node classes {n_nodes} of {len(T['node_names'])} with {MIN_NODE_TRAIN}+ training spans "
          f"({float(counts[keep_cls].sum() / counts.sum()):.3f} of training spans)", flush=True)

    model, cap, states = load_backbone(device)
    dtype = autocast_dtype(device)
    H, n_heads = model.config.hidden_size, model.config.num_attention_heads
    n_state = model.config.num_hidden_layers + 2       # embeddings, layer outputs, final norm
    n_attn = model.config.num_hidden_layers
    probes = nn.ModuleList([LayerProbes(H, n_nodes, n_heads, attention=(l >= 1 and l <= n_attn)) for l in range(n_state)]).to(device)
    # state l>=1 pairs with attention layer l-1 (the layer that produced it), so attention index = l - 1
    opt = torch.optim.Adam(probes.parameters(), lr=args.lr)
    rng = np.random.default_rng(args.seed)
    blind_tag_of = {int(k): r for r, k in enumerate(T["blind_idx"].tolist())}

    def run(comments, train, source="given", epoch=0):
        probes.train(train)
        rows_tab = T["rows"] if source == "given" else T["blind_rows"]
        spans_tab = T["spans"] if source == "given" else T["blind_spans"]
        acc = {"tags": np.zeros((n_state, 3, 3)),          # tp, n_pred, n_gold per tag
               "arc_nll": np.zeros((n_state, 2, 2)), "arc_hit": np.zeros((n_state, 2, 2)),   # [sum, n] per type (A)
               "c_nll": np.zeros((n_state, 2, 2)), "c_hit": np.zeros((n_state, 2, 2)),
               "head_hit": np.zeros((n_attn, n_heads, 2, 2)), "chance": np.zeros(2),
               "node": np.zeros((n_state, 3)),              # top1, top5, n
               "n_tok": 0}
        t0 = time.time()
        for bi, idx in enumerate(batches(comments, lens, args.batch, rng if train else None)):
            Tb, ib, input_ids, attn, valid = batch_tensors(T, idx, device)
            hs, logits = forward(model, cap, states, input_ids, attn, dtype)
            assert len(logits) == n_attn, len(logits)
            pos = torch.full((n,), -1, dtype=torch.long)
            pos[ib] = torch.arange(len(idx))
            cset = ib.sort().values
            if source == "given":
                tags = T["tags"][ib, :Tb].to(device).float()
            else:
                tags = T["blind_tags"][torch.as_tensor([blind_tag_of[int(k)] for k in idx]), :Tb].to(device).float()
            rmeta, rgold = gather(rows_tab, "gold", cset, pos)
            rmeta, rgold = rmeta.to(device), rgold[:, :Tb].to(device)
            smeta, smask = gather(spans_tab, "mask", cset, pos)
            scls = cls_map[smeta[:, 1]]
            skeep = scls >= 0
            smeta, smask, scls = smeta[skeep].to(device), smask[skeep, :Tb].to(device).float(), scls[skeep].to(device)
            bidx, ridx, ty = rmeta[:, 0], rmeta[:, 1], rmeta[:, 2]
            row_valid = valid[bidx].clone()
            row_valid[torch.arange(len(ty)), ridx] = False        # the row token is never its own target (as for the heads)
            rgold = rgold & row_valid
            keep = rgold.any(-1)                                  # rows whose gold was only the token itself drop out
            bidx, ridx, ty, row_valid, rgold = bidx[keep], ridx[keep], ty[keep], row_valid[keep], rgold[keep]
            if not train:
                acc["n_tok"] += int(valid.sum())
                acc["chance"] += np.array([(rgold & row_valid).sum(-1).float().div(row_valid.sum(-1).float()).sum().item(), len(ty)])
                for la in range(n_attn):
                    L = logits[la].float()
                    a = L[bidx, :, ridx, :]                                           # R H T
                    a = a.masked_fill(~row_valid[:, None, :], -1e9)
                    hit = rgold[:, None, :].expand(-1, n_heads, -1).gather(2, a.argmax(-1, keepdim=True)).squeeze(2)   # R H
                    for t in range(2):
                        sel = ty == t
                        acc["head_hit"][la, :, t] += np.stack([hit[sel].sum(0).cpu().numpy(), np.full(n_heads, int(sel.sum()))], -1)
            total = 0.0
            for l in range(n_state):
                h = F.layer_norm(hs[l].float(), (H,))     # parameter-free, so the layers' scales do not set the probes' pace
                pr = probes[l]
                with torch.set_grad_enabled(train):
                    # tags
                    tl = pr.tag(h)
                    loss = F.binary_cross_entropy_with_logits(tl[valid], tags[valid])
                    # nodes
                    if len(scls):
                        pooled = (smask[:, :, None] * h[smeta[:, 0]]).sum(1) / smask.sum(1, keepdim=True)
                        nl = pr.node(pooled)
                        loss = loss + F.cross_entropy(nl, scls)
                    # arcs A
                    if len(ty):
                        sa = pr.arc(h, bidx, ridx, ty)
                        nll_a, hit_a = row_loss(sa, row_valid, rgold)
                        loss = loss + nll_a.mean()
                        if pr.head_mlp is not None:
                            sc = pr.head_mlp(logits[l - 1], bidx, ridx, ty)
                            nll_c, hit_c = row_loss(sc, row_valid, rgold)
                            loss = loss + nll_c.mean()
                if train:
                    total = total + loss
                else:
                    pred = (tl > 0)
                    for t in range(3):
                        g = tags[valid][:, t] > 0.5
                        p_ = pred[valid][:, t]
                        acc["tags"][l, t] += np.array([int((g & p_).sum()), int(p_.sum()), int(g.sum())])
                    if len(scls):
                        top5 = nl.topk(min(5, n_nodes), -1).indices
                        acc["node"][l] += np.array([int((top5[:, 0] == scls).sum()), int((top5 == scls[:, None]).any(-1).sum()), len(scls)])
                    if len(ty):
                        for t in range(2):
                            sel = ty == t
                            acc["arc_nll"][l, t] += np.array([nll_a[sel].sum().item(), int(sel.sum())])
                            acc["arc_hit"][l, t] += np.array([hit_a[sel].sum().item(), int(sel.sum())])
                            if pr.head_mlp is not None:
                                acc["c_nll"][l, t] += np.array([nll_c[sel].sum().item(), int(sel.sum())])
                                acc["c_hit"][l, t] += np.array([hit_c[sel].sum().item(), int(sel.sum())])
            if train:
                opt.zero_grad(set_to_none=True)
                total.backward()
                opt.step()
                if bi % 50 == 0:
                    print(f"  epoch {epoch} batch {bi}: loss/layer {total.item() / n_state:.3f}  {time.time() - t0:.0f}s", flush=True)
        return acc

    def summarize(acc):
        def prf(a):
            tp, npred, ngold = a
            p = tp / max(npred, 1); r = tp / max(ngold, 1)
            return {"p": p, "r": r, "f1": 2 * p * r / max(p + r, 1e-9)}
        res = {"layers": []}
        for l in range(n_state):
            e = {"layer": l, "tags": {TAGS[t]: prf(acc["tags"][l, t]) for t in range(3)},
                 "node_top1": float(acc["node"][l, 0] / max(acc["node"][l, 2], 1)), "node_top5": float(acc["node"][l, 1] / max(acc["node"][l, 2], 1)),
                 "arc_A": {ARC_TYPES[t]: {"nll": float(acc["arc_nll"][l, t, 0] / max(acc["arc_nll"][l, t, 1], 1)),
                                          "hit": float(acc["arc_hit"][l, t, 0] / max(acc["arc_hit"][l, t, 1], 1))} for t in range(2)}}
            if 1 <= l <= n_attn:
                e["arc_C"] = {ARC_TYPES[t]: {"nll": float(acc["c_nll"][l, t, 0] / max(acc["c_nll"][l, t, 1], 1)),
                                             "hit": float(acc["c_hit"][l, t, 0] / max(acc["c_hit"][l, t, 1], 1))} for t in range(2)}
                hh = acc["head_hit"][l - 1, :, :, 0] / np.maximum(acc["head_hit"][l - 1, :, :, 1], 1)    # H x 2
                e["heads"] = {ARC_TYPES[t]: {"best_hit": float(hh[:, t].max()), "best_head": int(hh[:, t].argmax()),
                                             "mean_hit": float(hh[:, t].mean())} for t in range(2)}
            res["layers"].append(e)
        res["chance_hit"] = float(acc["chance"][0] / max(acc["chance"][1], 1))
        res["n_rows"] = {ARC_TYPES[t]: int(acc["arc_hit"][0, t, 1]) for t in range(2)}
        res["n_spans"] = int(acc["node"][0, 2]); res["n_tokens"] = int(acc["n_tok"])
        return res

    out = {"seed": args.seed, "epochs": args.epochs, "lr": args.lr, "batch": args.batch, "limit": args.limit, "model": MODEL,
           "n_train": len(tr), "n_test": len(te), "n_test_blind": len(te_blind), "node_classes": n_nodes, "min_node_train": MIN_NODE_TRAIN,
           "d_arc": D_ARC, **describe(device), "by_epoch": []}
    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        run(tr, True, epoch=ep)
        with torch.no_grad():
            test = summarize(run(te, False))
            blind = summarize(run(te_blind, False, source="blind")) if len(te_blind) else None
        out["by_epoch"].append({"epoch": ep, "test": test, "blind": blind, "seconds": time.time() - t0})
        out["test"], out["blind"] = test, blind
        print(f"epoch {ep} ({time.time() - t0:.0f}s): " + layer_table(test, n_attn), flush=True)
        WORK.mkdir(parents=True, exist_ok=True)
        torch.save(probes.state_dict(), WORK / f"probes_seed{args.seed}{'_limit' if args.limit else ''}.pt")
        OUT.parent.mkdir(parents=True, exist_ok=True)
        res = json.loads(OUT.read_text()) if OUT.exists() else {}
        res[f"seed{args.seed}" + ("_limit" if args.limit else "")] = out
        OUT.write_text(json.dumps(res, indent=1))
    print(f"wrote {OUT}", flush=True)


def layer_table(test, n_attn):
    lines = ["\n layer  tag F1 topic/pred/mod   node top1/top5   arc A hit arg/mod   arc C hit arg/mod   best head arg/mod"]
    for e in test["layers"]:
        tg = "/".join(f"{e['tags'][t]['f1']:.3f}" for t in TAGS)
        a = "/".join(f"{e['arc_A'][t]['hit']:.3f}" for t in ARC_TYPES)
        c = "/".join(f"{e['arc_C'][t]['hit']:.3f}" for t in ARC_TYPES) if "arc_C" in e else "   -   "
        hd = "/".join(f"{e['heads'][t]['best_hit']:.3f}" for t in ARC_TYPES) if "heads" in e else "   -   "
        nm = f"{e['layer']:2d}" + ("n" if e["layer"] == n_attn + 1 else " ")
        lines.append(f"  {nm}   {tg}      {e['node_top1']:.3f}/{e['node_top5']:.3f}       {a}        {c}        {hd}")
    lines.append(f"  chance arc hit {test['chance_hit']:.3f}; rows {test['n_rows']}, spans {test['n_spans']}, tokens {test['n_tokens']}")
    return "\n".join(lines)


def cmd_report(args):
    res = json.loads(OUT.read_text())
    for key, out in res.items():
        print(f"== {key}: train {out['n_train']} test {out['n_test']} (blind {out['n_test_blind']}), {out['epochs']} epochs, {out['node_classes']} node classes")
        n_attn = len([e for e in out["test"]["layers"] if "arc_C" in e])
        print("test (given-edges labels)" + layer_table(out["test"], n_attn))
        if out.get("blind"):
            print("\nblind labels on test comments" + layer_table(out["blind"], n_attn))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("targets")
    p = sub.add_parser("fit")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--batch", type=int, default=48)
    p.add_argument("--limit", type=int, default=0, help="train on the first N training comments (a smoke test)")
    sub.add_parser("report")
    args = ap.parse_args()
    {"targets": cmd_targets, "fit": cmd_fit, "report": cmd_report}[args.cmd](args)


if __name__ == "__main__":
    main()
