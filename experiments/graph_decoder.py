"""The graph decoder, staged (report/graph-decoder.md; report/architecture-review.md section 8).

A small Transformer over the frozen ModernBERT-large final-norm token states (ihl.graphdecoder.GraphDecoder) that
outputs the entity-relation graph word by word, trained first on the graph alone and only then read by the raters:

  A  graph only, backbone frozen: tags, node links, arcs, relation vectors and edge attributes against the MHS network
     labels (word-anchored) and, through their stance links, the v8 own edges; no votes
  B  the stage-A decoder frozen; the joint model (the rater_scalar+comment reader, word-only as in word_graph.py) reads
     its soft graph; votes only, the edge MLP and the joint model's own parameters trained
  C  as B with the decoder unfrozen at a small rate and the stage-A graph loss kept at weight lam_graph (not run on
     this decoder; run as C2 on the ER decoder)
  D  as C with the backbone's top layers unfrozen (lr 1e-5, warm-up and decay as graph_heads.py) (not run)

The ER decoder (ihl.graphdecoder.ERDecoder; report/architecture-review.md section 9), in the section below stage B:

  A2  the stage-A decoder plus an embedding per entity span and per (predicate span, entity span) pair, graph loss only
  B2  A2 frozen, read by the raters' attention over the pair embeddings (JointModel rater_edges "attn"); votes only
  C2  as B2 with the decoder unfrozen (lr 1e-4) and the A2 loss kept at lam_graph 0.1 (ERDecoder.aux_fn)

MHS, 70/10/20 by comment (ihl.mhs.split, the joint model's split); stage A scores the test comments with network
labels, the same set as experiments/encoder_probes.py, so the probes are its floor.

    uv run python experiments/graph_decoder.py targets
    uv run python experiments/graph_decoder.py fit [--seed 0] [--epochs 12]
    uv run python experiments/graph_decoder.py read [--seed 0]          # stage B
    uv run python experiments/graph_decoder.py targets2                 # the ER decoder's span and pair targets
    uv run python experiments/graph_decoder.py fit2 [--seed 0] [--no-sev]            # stage A2
    uv run python experiments/graph_decoder.py probe [--seed 0] [--C 1.0]            # held-out severity probe
    uv run python experiments/graph_decoder.py read2 --stage B2|C2 [--seed 0]
    uv run python experiments/graph_decoder.py compare2                 # paired intervals of B2 and C2
    uv run python experiments/graph_decoder.py report

Reads outputs/word_graph/mhs_wordgraph.pt (frozen final-norm token states, word_graph.py data) and
outputs/encoder_probes/mhs_targets.pt (token tags). Writes outputs/graph_decoder/ (mhs_targets.pt, mhs_targets_er.pt,
tok_emb.pt, the checkpoints, per-comment predictions and records), results/exp6/graph_decoder.json.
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
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))

import joint_rater_edges as J  # noqa: E402

from ihl.device import autocast_dtype, describe, pick_device, seed_everything  # noqa: E402
from ihl.graphdecoder import GraphDecoder, row_loss  # noqa: E402
from ihl.wordgraph import gather_tokens  # noqa: E402

WORK = ROOT / "outputs" / "graph_decoder"
TARGETS = WORK / "mhs_targets.pt"
PROBE_TARGETS = ROOT / "outputs" / "encoder_probes" / "mhs_targets.pt"
WG = ROOT / "outputs" / "word_graph" / "mhs_wordgraph.pt"
LABELS = ROOT / "data" / "exp2" / "network_labels_mhs"
OUT = ROOT / "results" / "exp6" / "graph_decoder.json"
MODEL = "answerdotai/ModernBERT-large"
MAX_LEN = 192
DEVICES = ["literal", "metaphor", "irony", "coded_term", "question", "joke", "other"]
DECODER = {"d": 384, "layers": 2, "heads": 6, "d_arc": 128, "d_h": 32, "dropout": 0.1}
TAU = 0.05
# stages B-D: the reader of word_graph.py (rater_scalar+comment, a global comment draw, no Opus feature at test time)
READ = {**J.DEFAULTS, **J.CONFIGS["rater_scalar+comment"], "comment_effect": "global", "word_only": True, "lr_encoder": 1e-3}
STAGES = {
    "B": {**READ, "decoder_train": "out", "lam_graph": 0.0},
    "C": {**READ, "decoder_train": "all", "lr_decoder": 1e-4, "lam_graph": 0.1},
    "D": {**READ, "decoder_train": "all", "lr_decoder": 1e-4, "lam_graph": 0.1, "backbone_from_layer": 20, "lr_backbone": 1e-5},
}


def norm_node(s):
    return re.sub(r"^(the|a|an) ", "", s.strip().lower())


# ---------------------------------------------------------------------------------------------------------- targets

def cmd_targets(args):
    from transformers import AutoModel, AutoTokenizer

    from encoder_probes import char_spans, token_mask
    from ihl import mhs
    d = torch.load(J.DATA, weights_only=False)
    ids = [str(i) for i in d["ids"]]
    c = mhs.comments(mhs.load_ratings())
    assert ids == [str(i) for i in c.index]
    texts = c.text.tolist()
    P = torch.load(PROBE_TARGETS, weights_only=False)
    assert P["ids"] == ids and P["max_len"] == MAX_LEN
    node_index = {nm: k + 1 for k, nm in enumerate(d["nodes"])}
    node_of = dict(d["node_of"])
    en, er, ec = d["edge_node"].numpy(), d["edge_rel"].numpy(), d["edge_cat"].numpy()
    tok = AutoTokenizer.from_pretrained(MODEL)
    enc = tok(texts, truncation=True, max_length=MAX_LEN, return_offsets_mapping=True)
    node_rec, row_rec, row_gold, edge_rec, pred_rec = [], [], [], [], []
    stats = {"comments": 0, "topics_found": 0, "topics_noded": 0, "stance_edges": 0, "stance_edges_linked": 0, "valence_agree": 0,
             "type_agree": 0, "type_mapped": 0}
    span_id = 0
    for k, cid in enumerate(ids):
        p = LABELS / f"mhs_{cid}.json"
        if not p.exists():
            continue
        lab = json.loads(p.read_text())
        stats["comments"] += 1
        tl, offs, L = texts[k], enc["offset_mapping"][k], len(enc["input_ids"][k])
        topic_tok, pred_tok = {}, {}
        for t in lab["topics"]:
            m = token_mask(offs, [x for w in t["words"] for x in char_spans(tl, w)], L)
            topic_tok[t["t"]] = m
            if not m.any():
                continue
            stats["topics_found"] += 1
            nm = norm_node(t["node"])
            typ = t["type"] if t["type"] in J.TARGET_TYPES else None
            name = nm if nm in node_index else node_of.get(f"{t['type']}\t{J.clean(t['name'])}")
            ni = node_index.get(name) if name else (node_index.get(f"other:{typ}") if typ else None)
            if ni:
                stats["topics_noded"] += 1
                for tt in np.flatnonzero(m):
                    node_rec.append((k, tt, ni, span_id))
                span_id += 1
        for pr in lab["predicates"]:
            sp = [x for w in pr["words"] for x in char_spans(tl, w)]
            pm = token_mask(offs, sp, L)
            pred_tok[pr["p"]] = pm
            if not pm.any():
                continue
            gold = np.zeros(L, bool)
            for a in pr["args"]:
                gold |= topic_tok.get(a, np.zeros(L, bool))
            first = min(np.flatnonzero(pm))
            dev = DEVICES.index(pr.get("device", "other")) if pr.get("device") in DEVICES else DEVICES.index("other")
            for tt in np.flatnonzero(pm):
                pred_rec.append((k, tt, dev, span_id))
                g = gold.copy(); g[tt] = False
                if g.any():
                    row_rec.append((k, tt, 0, int(tt == first)))
                    row_gold.append(np.flatnonzero(g))
            span_id += 1
            for w in pr["modifier_words"]:
                msp = char_spans(tl, w)
                mm = token_mask(offs, msp, L)
                if mm.any() and pm.any():
                    mfirst = min(np.flatnonzero(mm))
                    for tt in np.flatnonzero(mm):
                        g = pm.copy(); g[tt] = False
                        if g.any():
                            row_rec.append((k, tt, 1, int(tt == mfirst)))
                            row_gold.append(np.flatnonzero(g))
        topic_type = {t["t"]: t["type"] for t in lab["topics"]}
        for st in lab["stance"]:
            for e in st.get("edges", []):
                stats["stance_edges"] += 1
                j = e - 1
                if not (0 <= j < en.shape[1]) or en[k, j] == 0:
                    continue
                m = np.zeros(L, bool)
                for pid in st.get("from", []):
                    m |= pred_tok.get(pid, np.zeros(L, bool))
                if not m.any():
                    continue
                stats["stance_edges_linked"] += 1
                val = int(ec[k, j, 4:7].argmax()); typ = int(ec[k, j, 7:14].argmax()); car = int(ec[k, j, 0:4].argmax())
                stats["valence_agree"] += int(J.VALENCE.get(st["valence"], 2) == val)
                if topic_type.get(st["topic"]) in J.TARGET_TYPES:
                    stats["type_mapped"] += 1
                    stats["type_agree"] += int(J.TARGET_TYPES.index(topic_type[st["topic"]]) == typ)
                for tt in np.flatnonzero(m):
                    edge_rec.append((k, tt, val, typ, car, int(er[k, j]), span_id))
                span_id += 1
    gold = np.zeros((len(row_gold), MAX_LEN), bool)
    for r, g in enumerate(row_gold):
        gold[r, g] = True
    # the node memory starts from the backbone's input embeddings of each node's name, mean over its tokens
    emb = AutoModel.from_pretrained(MODEL).embeddings.tok_embeddings.weight.detach()
    names = ["<pad>"] + [nm.replace("other:", "other ").replace("_", " ") for nm in d["nodes"]]
    node_init = torch.stack([emb[torch.as_tensor(tok(nm, add_special_tokens=False)["input_ids"] or [tok.unk_token_id])].mean(0) for nm in names])
    print(json.dumps(stats), flush=True)
    print(f"records: node tokens {len(node_rec)}, arc rows {len(row_rec)}, predicate tokens {len(pred_rec)}, edge tokens {len(edge_rec)}", flush=True)
    WORK.mkdir(parents=True, exist_ok=True)
    torch.save({"ids": ids, "tags": P["tags"], "have": P["have_given"], "node": torch.as_tensor(np.array(node_rec, np.int64)),
                "rows": torch.as_tensor(np.array(row_rec, np.int64)), "row_gold": torch.as_tensor(gold),
                "pred": torch.as_tensor(np.array(pred_rec, np.int64)), "edge": torch.as_tensor(np.array(edge_rec, np.int64)),
                "node_init": node_init, "stats": stats, "n_nodes": len(names)}, TARGETS)
    print(f"wrote {TARGETS}", flush=True)


# ------------------------------------------------------------------------------------------------------------ stage A

class ByComment:
    """Records of one table grouped by comment: rows(cset) returns the indices of the records of those comments."""

    def __init__(self, comment_col: torch.Tensor, n: int):
        order = torch.argsort(comment_col, stable=True)
        self.order = order.numpy()
        cnt = torch.bincount(comment_col, minlength=n).numpy()
        self.start = np.concatenate([[0], np.cumsum(cnt)[:-1]])
        self.cnt = cnt

    def rows(self, cs):
        parts = [self.order[self.start[c]: self.start[c] + self.cnt[c]] for c in cs if self.cnt[c]]
        return np.concatenate(parts) if parts else np.zeros(0, np.int64)


def load_wg(device):
    wg = torch.load(WG, weights_only=False)
    return {k: wg[k].to(device) for k in ("H", "start", "len")}


def batches(idx, lens, bs, rng):
    order = idx[np.argsort(lens[idx], kind="stable")]
    chunks = [order[i: i + bs] for i in range(0, len(order), bs)]
    if rng is not None:
        rng.shuffle(chunks)
    return chunks


def graph_loss(dec, out, T, tabs, idx, Zn, device, acc=None):
    """The stage-A loss of a batch of comments idx (their outputs out) and, with acc, the evaluation tallies."""
    n_b = len(idx)
    pos = np.full(len(T["ids"]), -1)
    pos[idx] = np.arange(n_b)
    word = out["word"]
    Lb = word.shape[1]
    tags = T["tags"][torch.as_tensor(idx), :Lb].to(device).float()
    lt = F.binary_cross_entropy_with_logits(out["tag"][word], tags[word])
    losses = {"tag": lt}
    if acc is not None:
        pred = out["tag"][word] > 0
        g = tags[word] > 0.5
        acc["tags"] += torch.stack([(pred & g).sum(0), pred.sum(0), g.sum(0)], 0).cpu().numpy()

    def sel(name):
        r = tabs[name].rows(idx)
        rec = T[name][torch.as_tensor(r)] if len(r) else None
        return r, rec

    r, rec = sel("node")
    if rec is not None:
        b = torch.as_tensor(pos[rec[:, 0].numpy()], device=device); t = rec[:, 1].to(device)
        logit = out["link"][b, t]
        y = rec[:, 2].to(device)
        losses["node"] = F.cross_entropy(logit, y)
        if acc is not None:
            acc["node"].append((rec[:, 3].numpy(), y.cpu().numpy(), logit.float().log_softmax(-1).cpu()))
    r, rec = sel("rows")
    if rec is not None:
        b = torch.as_tensor(pos[rec[:, 0].numpy()], device=device); t = rec[:, 1].to(device); ty = rec[:, 2].to(device)
        gold = T["row_gold"][torch.as_tensor(r), :Lb].to(device)
        valid = word[b].clone()
        valid[torch.arange(len(t), device=device), t] = False
        gold = gold & valid
        keep = gold.any(-1)
        s = dec.arc.rows(out["h"], b[keep], t[keep], ty[keep])
        nll, hit = row_loss(s, valid[keep], gold[keep])
        losses["arc"] = nll.mean()
        if acc is not None:
            first = rec[:, 3].to(device)[keep].bool(); tyk = ty[keep]
            for a in range(2):
                for f_, key in ((first, "first"), (torch.ones_like(first), "all")):
                    m = (tyk == a) & f_
                    acc[f"arc_{a}_{key}"] += np.array([hit[m].sum().item(), int(m.sum())])
    r, rec = sel("pred")
    if rec is not None:
        b = torch.as_tensor(pos[rec[:, 0].numpy()], device=device); t = rec[:, 1].to(device)
        logit = out["dev"][b, t]; y = rec[:, 2].to(device)
        losses["dev"] = F.cross_entropy(logit, y)
        if acc is not None:
            acc["dev"].append((rec[:, 3].numpy(), y.cpu().numpy(), logit.float().log_softmax(-1).cpu()))
    r, rec = sel("edge")
    if rec is not None:
        b = torch.as_tensor(pos[rec[:, 0].numpy()], device=device); t = rec[:, 1].to(device)
        for key, col in (("val", 2), ("type", 3), ("car", 4)):
            losses[key] = F.cross_entropy(out[key][b, t], rec[:, col].to(device))
        rho = out["rho"][b, t]
        rel = rec[:, 5].to(device)
        uniq, inv = torch.unique(rel, return_inverse=True)
        losses["rel"] = F.cross_entropy(rho @ Zn[uniq].T / TAU, inv)
        if acc is not None:
            acc["edge"].append((rec[:, 6].numpy(), rec[:, 2:6].numpy(),
                                *(out[key][b, t].float().log_softmax(-1).cpu() for key in ("val", "type", "car")), rho.float().cpu()))
    return losses


def span_argmax(parts):
    """Span-level predictions: per span id, the mean over its tokens of the log-probabilities, then the argmax."""
    sid = np.concatenate([p[0] for p in parts]); y = np.concatenate([p[1] for p in parts])
    lp = torch.cat([p[2] for p in parts])
    u, inv = np.unique(sid, return_inverse=True)
    S = torch.zeros(len(u), lp.shape[1]).index_add_(0, torch.as_tensor(inv), lp)
    ys = np.zeros(len(u), np.int64); ys[inv] = y
    return S, ys


def summarize(acc, Zn_cpu, train_node_counts):
    def prf(a):
        tp, npred, ng = a
        p, r = tp / max(npred, 1), tp / max(ng, 1)
        return {"p": float(p), "r": float(r), "f1": float(2 * p * r / max(p + r, 1e-9))}
    res = {"tags": {nm: prf(acc["tags"][:, i]) for i, nm in enumerate(("topic", "predicate", "modifier"))}}
    for a, nm in enumerate(("arg", "mod")):
        res[f"arc_{nm}"] = {key: float(acc[f"arc_{a}_{key}"][0] / max(acc[f"arc_{a}_{key}"][1], 1)) for key in ("first", "all")}
        res[f"arc_{nm}"]["n_first"] = int(acc[f"arc_{a}_first"][1])
    S, ys = span_argmax(acc["node"])
    top = S.topk(5, -1).indices.numpy()
    frequent = train_node_counts[ys] >= 20
    res["node"] = {"spans": int(len(ys)), "top1": float((top[:, 0] == ys).mean()), "top5": float((top == ys[:, None]).any(-1).mean()),
                   "top1_frequent": float((top[frequent, 0] == ys[frequent]).mean()), "n_frequent": int(frequent.sum()),
                   "majority": float((ys == np.bincount(ys).argmax()).mean())}
    S, ys = span_argmax(acc["dev"])
    res["device"] = {"spans": int(len(ys)), "acc": float((S.argmax(-1).numpy() == ys).mean()), "majority": float((ys == np.bincount(ys).argmax()).mean()),
                     "irony_recall": float((S.argmax(-1).numpy()[ys == 2] == 2).mean()) if (ys == 2).any() else None}
    sid = np.concatenate([p[0] for p in acc["edge"]]); y = np.concatenate([p[1] for p in acc["edge"]])
    u, inv = np.unique(sid, return_inverse=True)
    ys = np.zeros((len(u), 4), np.int64); ys[inv] = y
    for key, i in (("val", 2), ("type", 3), ("car", 4)):
        lp = torch.cat([p[i] for p in acc["edge"]])
        S = torch.zeros(len(u), lp.shape[1]).index_add_(0, torch.as_tensor(inv), lp)
        pred = S.argmax(-1).numpy(); g = ys[:, i - 2]
        res[f"edge_{key}"] = {"acc": float((pred == g).mean()), "majority": float((g == np.bincount(g).argmax()).mean())}
    rho = torch.cat([p[5] for p in acc["edge"]])
    R = F.normalize(torch.zeros(len(u), rho.shape[1]).index_add_(0, torch.as_tensor(inv), rho), dim=-1)
    phr = np.unique(ys[:, 3])
    loc = {p: i for i, p in enumerate(phr)}
    sc = R @ Zn_cpu[torch.as_tensor(phr)].T
    gi = torch.as_tensor([loc[p] for p in ys[:, 3]])
    rank = (sc > sc.gather(1, gi[:, None])).sum(1)
    res["edge_relation"] = {"edges": int(len(u)), "phrases": int(len(phr)), "top1": float((rank == 0).float().mean()),
                            "top10": float((rank < 10).float().mean()), "median_rank": float(rank.float().median())}
    return res


def new_acc():
    return {"tags": np.zeros((3, 3)), "node": [], "dev": [], "edge": [],
            **{f"arc_{a}_{k}": np.zeros(2) for a in range(2) for k in ("first", "all")}}


def cmd_fit(args):
    from ihl import mhs
    device = pick_device()
    seed_everything(args.seed)
    T = torch.load(TARGETS, weights_only=False)
    n = len(T["ids"])
    wg = load_wg(device)
    lens = wg["len"].cpu().numpy()
    have = T["have"].numpy()
    tr, va, te = mhs.split(n, args.seed)
    tr, va, te = tr[have[tr]], va[have[va]], te[have[te]]
    if args.limit:
        tr, va, te = tr[: args.limit], va[: args.limit // 4], te[: args.limit // 4]
    tabs = {name: ByComment(T[name][:, 0], n) for name in ("node", "rows", "pred", "edge")}
    d = J.load_data(torch.device("cpu"))
    Zn = F.normalize(d["rel"].float(), dim=-1)
    Zn_dev = Zn.to(device)
    tr_nodes = T["node"][torch.as_tensor(tabs["node"].rows(tr))]
    _, first = np.unique(tr_nodes[:, 3].numpy(), return_index=True)
    train_node_counts = np.bincount(tr_nodes[first, 2].numpy(), minlength=T["n_nodes"])
    dec = GraphDecoder(d_in=wg["H"].shape[1], node_init=T["node_init"], d_rel=Zn.shape[1], **DECODER).to(device)
    opt = torch.optim.AdamW(dec.body(), lr=args.lr, weight_decay=0.01)
    steps = args.epochs * int(np.ceil(len(tr) / args.batch))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.05)
    dtype = autocast_dtype(device)
    rng = np.random.default_rng(args.seed)
    print(f"seed {args.seed}: train {len(tr)} val {len(va)} test {len(te)} comments; params {sum(p.numel() for p in dec.body()):,}", flush=True)

    def run(comments, train, acc=None):
        dec.train(train)
        tot, nb = {}, 0
        for idx in batches(comments, lens, args.batch, rng if train else None):
            with torch.set_grad_enabled(train), torch.autocast(device.type, dtype=dtype or torch.float32, enabled=dtype is not None):
                out = dec(*gather_tokens(wg, torch.as_tensor(idx, device=device)))
            out = {k: (v.float() if v.is_floating_point() else v) for k, v in out.items()}
            with torch.set_grad_enabled(train):
                losses = graph_loss(dec, out, T, tabs, idx, Zn_dev, device, acc)
                loss = sum(losses.values())
            if train:
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(dec.body(), 1.0)
                opt.step(); sched.step()
            for k, v in losses.items():
                tot[k] = tot.get(k, 0.0) + float(v.detach())
            nb += 1
        return {k: v / max(nb, 1) for k, v in tot.items()}

    best, best_state, hist = None, None, []
    t0 = time.time()
    for ep in range(args.epochs):
        trl = run(tr, True)
        val = run(va, False)
        vs = sum(val.values())
        hist.append({"epoch": ep, "train": trl, "val": val, "val_total": vs, "minutes": round((time.time() - t0) / 60, 1)})
        print(f"epoch {ep}: train {sum(trl.values()):.3f} val {vs:.3f} (" + " ".join(f"{k} {v:.3f}" for k, v in val.items()) +
              f") {time.time() - t0:.0f}s", flush=True)
        if best is None or vs < best:
            best, best_state, best_ep = vs, {k: v.detach().clone() for k, v in dec.state_dict().items()}, ep
    dec.load_state_dict(best_state)
    acc = new_acc()
    run(te, False, acc)
    res = summarize(acc, Zn, train_node_counts)
    rec = {"stage": "A", "seed": args.seed, "decoder": DECODER, "lr": args.lr, "batch": args.batch, "epochs": args.epochs, "best_epoch": best_ep,
           "minutes": round((time.time() - t0) / 60, 1), "n": {"train": len(tr), "val": len(va), "test": len(te)}, "history": hist,
           "test": res, "input": "final-norm token states (outputs/word_graph/mhs_wordgraph.pt)", "device": describe(device), "limit": args.limit}
    print(json.dumps(res, indent=1), flush=True)
    if not args.limit:
        WORK.mkdir(parents=True, exist_ok=True)
        torch.save(best_state, WORK / f"stageA_seed{args.seed}.pt")
        (WORK / f"stageA_seed{args.seed}.json").write_text(json.dumps(rec, indent=1, default=str))


# ------------------------------------------------------------------------------------------------------------ stage B

def cmd_read(args):
    import word_graph as WGX
    device = pick_device()
    cfg = dict(STAGES[args.stage])
    if args.stage != "B":
        raise SystemExit(f"stage {args.stage} is configured (STAGES) but not run here; see report/graph-decoder.md for its cost")
    T = torch.load(TARGETS, weights_only=False)
    d0 = WGX.load(device)
    d = WGX.run_data(d0, cfg)
    state = torch.load(WORK / f"stageA_seed{args.seed}.pt")

    def builder(cfg, d, device):
        dec = GraphDecoder(d_in=d["wg"]["H"].shape[1], node_init=T["node_init"], d_rel=d["rel"].shape[1], **DECODER)
        dec.load_state_dict(state)
        for p in dec.body():
            p.requires_grad_(False)
        from ihl.joint import JointModel
        return JointModel(n_nodes=1, d_rel=1, n_cat=1, d_x=d["x"].shape[1], n_raters=len(d["rater_ids"]), d_demog=d["demog"].shape[1],
                          item_levels=d.get("levels", J.LEVELS), hate_item=0, yes_from=d.get("yes_from"), d_h=DECODER["d_h"], d_z=cfg["d_z"],
                          use_edges=True, rater_bias=cfg["rater_bias"], demographics=cfg["demographics"], d_text=0,
                          comment_effect=cfg.get("comment_effect", "none"), encoder=dec.to(device)).to(device)
    name = f"stage{args.stage}"
    model, res, sp = J.fit(cfg, d, args.seed, device, lr=cfg["lr"], verbose=args.verbose, builder=builder)
    import relation_joint as RJ
    np.savez(WORK / f"{name}_seed{args.seed}.npz", **RJ.per_comment(model, d, sp, cfg, device))
    t = res["test"]
    print(f"{name} seed {args.seed}: test vote nll {t['vote_nll']:.4f} auc {t['rating_auc']:.4f} best epoch {res['best_epoch']} ({res['minutes']} min)", flush=True)
    (WORK / f"{name}_seed{args.seed}.json").write_text(json.dumps({"stage": args.stage, "seed": args.seed, "cfg": cfg, **res,
                                                                    "device": describe(device)}, indent=1, default=str))


# ----------------------------------------------------------------------------------------------- stage A2: the ER decoder
#
# Targets per labeled comment: topic spans (at most S_TOPIC) and predicate spans (at most S_PRED) as token sets; every
# (predicate, topic) pair of the comment with exists = the topic is one of the predicate's args; and, for the pairs a
# stance links to a v8 own edge (the predicate in the stance's "from", the stance's topic), that edge's valence, target
# type, carriage, canonical relation and family (outputs/graphs/edges_relations.parquet) and its per-edge harm,
# mobilization and violence (data/exp2/edge_severity; -1 where the edge has no label).

TARGETS2 = WORK / "mhs_targets_er.pt"
ER = {"d_pair": 128}
STAGES2 = {
    "B2": {**READ, "decoder_train": "none", "lam_graph": 0.0, "rater_edges": "attn", "attn_heads": 4, "attn_dk": 32},
    "C2": {**READ, "decoder_train": "all", "lr_encoder": 1e-4, "lam_graph": 0.1, "rater_edges": "attn", "attn_heads": 4, "attn_dk": 32},
}
PAIR_COLS = ("k", "p", "t", "val", "type", "car", "harm", "mob", "viol", "canon", "fam", "slot")


def cmd_targets2(args):
    import pandas as pd
    from transformers import AutoModel, AutoTokenizer

    import edge_severity as ES
    from encoder_probes import char_spans, token_mask
    from ihl import mhs
    from ihl.graphdecoder import S_PRED, S_TOPIC
    d = torch.load(J.DATA, weights_only=False)
    ids = [str(i) for i in d["ids"]]
    c = mhs.comments(mhs.load_ratings())
    texts = c.text.tolist()
    T = torch.load(TARGETS, weights_only=False)
    wg = torch.load(WG, weights_only=False)
    node_index = {nm: k + 1 for k, nm in enumerate(d["nodes"])}
    node_of = dict(d["node_of"])
    en, er, ec = d["edge_node"].numpy(), d["edge_rel"].numpy(), d["edge_cat"].numpy()
    E = pd.read_parquet(ROOT / "outputs" / "graphs" / "edges_relations.parquet")
    E = E[(E.domain == "mhs") & E.own]
    canons = sorted(E.rel_canon.unique()); fams = sorted(E.rel_family.unique())
    canon_of = dict(zip(E.relation, E.rel_canon.map({c_: i for i, c_ in enumerate(canons)})))
    fam_of = dict(zip(E.relation, E.rel_family.map({f: i for i, f in enumerate(fams)})))
    S = ES.labels()
    sev = {(r.id, r.slot): (r.harm, r.mob, r.violence) for r in S.itertuples(index=False)}
    tok = AutoTokenizer.from_pretrained(MODEL)
    enc = tok(texts, truncation=True, max_length=MAX_LEN, return_offsets_mapping=True)
    lens = wg["len"].numpy()
    assert all(len(enc["input_ids"][k]) == lens[k] for k in range(len(ids))), "token ids do not align with the frozen states"
    tok_ids = torch.as_tensor(np.concatenate([enc["input_ids"][k] for k in range(len(ids))]), dtype=torch.int32)
    assert len(tok_ids) == wg["H"].shape[0]
    span_rec, node_rec, exist_rec, pair_rec = [], [], [], []
    stats = {"comments": 0, "topic_spans": 0, "pred_spans": 0, "topics_capped": 0, "preds_capped": 0, "pairs": 0, "arg_pairs": 0,
             "edge_pairs": 0, "edge_pairs_sev": 0}
    for k, cid in enumerate(ids):
        if not T["have"][k]:
            continue
        lab = json.loads((LABELS / f"mhs_{cid}.json").read_text())
        stats["comments"] += 1
        tl, offs, L = texts[k], enc["offset_mapping"][k], len(enc["input_ids"][k])
        tloc, ploc = {}, {}
        for t in lab["topics"]:
            m = token_mask(offs, [x for w in t["words"] for x in char_spans(tl, w)], L)
            m[0] = m[L - 1] = False
            if not m.any():
                continue
            if len(tloc) >= S_TOPIC:
                stats["topics_capped"] += 1; continue
            j = tloc[t["t"]] = len(tloc)
            for tt in np.flatnonzero(m):
                span_rec.append((k, 0, j, tt))
            nm = norm_node(t["node"])
            typ = t["type"] if t["type"] in J.TARGET_TYPES else None
            name = nm if nm in node_index else node_of.get(f"{t['type']}\t{J.clean(t['name'])}")
            ni = node_index.get(name) if name else (node_index.get(f"other:{typ}") if typ else None)
            if ni:
                node_rec.append((k, j, ni))
        args_of = {}
        for pr in lab["predicates"]:
            m = token_mask(offs, [x for w in pr["words"] for x in char_spans(tl, w)], L)
            m[0] = m[L - 1] = False
            if not m.any():
                continue
            if len(ploc) >= S_PRED:
                stats["preds_capped"] += 1; continue
            j = ploc[pr["p"]] = len(ploc)
            for tt in np.flatnonzero(m):
                span_rec.append((k, 1, j, tt))
            args_of[j] = {tloc[a] for a in pr["args"] if a in tloc}
        for pj, targs in args_of.items():
            for tj in targs:
                exist_rec.append((k, pj, tj))
        stats["topic_spans"] += len(tloc); stats["pred_spans"] += len(ploc); stats["pairs"] += len(tloc) * len(ploc)
        stats["arg_pairs"] += sum(len(v) for v in args_of.values())
        seen = set()
        for st in lab["stance"]:
            tj = tloc.get(st["topic"])
            if tj is None:
                continue
            for e in st.get("edges", []):
                j = e - 1
                if not (0 <= j < en.shape[1]) or en[k, j] == 0:
                    continue
                phrase = d["rels"][er[k, j]]
                hv = sev.get((cid, j), (-1, -1, -1))
                for pid in st.get("from", []):
                    pj = ploc.get(pid)
                    if pj is None or (pj, tj, j) in seen:
                        continue
                    seen.add((pj, tj, j))
                    pair_rec.append((k, pj, tj, int(ec[k, j, 4:7].argmax()), int(ec[k, j, 7:14].argmax()), int(ec[k, j, 0:4].argmax()),
                                     *hv, canon_of.get(phrase, -1), fam_of.get(phrase, -1), j))
                    stats["edge_pairs"] += 1; stats["edge_pairs_sev"] += int(hv[0] >= 0)
    emb = AutoModel.from_pretrained(MODEL).embeddings.tok_embeddings.weight.detach()
    def name_emb(names):
        return torch.stack([emb[torch.as_tensor(tok(nm, add_special_tokens=False)["input_ids"] or [tok.unk_token_id])].mean(0) for nm in names])
    print(json.dumps(stats), f"canonical relations {len(canons)}, families {len(fams)}", flush=True)
    torch.save({"ids": ids, "span": torch.as_tensor(np.array(span_rec, np.int64)), "node": torch.as_tensor(np.array(node_rec, np.int64)),
                "exist": torch.as_tensor(np.array(exist_rec, np.int64)), "pair": torch.as_tensor(np.array(pair_rec, np.int64)),
                "tok_ids": tok_ids, "rel_init": name_emb(canons), "fam_init": name_emb(fams), "canons": canons, "fams": fams,
                "stats": stats}, TARGETS2)
    torch.save(emb.to(torch.bfloat16), WORK / "tok_emb.pt")
    print(f"wrote {TARGETS2}", flush=True)


def er_batch(T2, tabs2, idx, L, device):
    """The gold spans of the comments idx as (B, S, L) masks, and their node, exists and pair records in batch coordinates."""
    from ihl.graphdecoder import S_PRED, S_TOPIC
    pos = np.full(len(T2["ids"]), -1); pos[idx] = np.arange(len(idx))
    B = len(idx)
    Mt = torch.zeros(B, S_TOPIC, L, dtype=torch.bool, device=device)
    Mp = torch.zeros(B, S_PRED, L, dtype=torch.bool, device=device)
    r = tabs2["span"].rows(idx)
    if len(r):
        rec = T2["span"][torch.as_tensor(r)]
        b = torch.as_tensor(pos[rec[:, 0].numpy()], device=device); kind, j, t = (rec[:, i].to(device) for i in (1, 2, 3))
        keep = t < L
        Mt[b[keep & (kind == 0)], j[keep & (kind == 0)], t[keep & (kind == 0)]] = True
        Mp[b[keep & (kind == 1)], j[keep & (kind == 1)], t[keep & (kind == 1)]] = True
    out = {"Mt": Mt, "Mp": Mp}
    for name in ("node", "exist", "pair"):
        r = tabs2[name].rows(idx)
        if len(r):
            rec = T2[name][torch.as_tensor(r)].clone()
            rec[:, 0] = torch.as_tensor(pos[rec[:, 0].numpy()])
            out[name] = rec.to(device)
    return out


def er_loss(dec, out, pr, gb, acc=None):
    """The A2 losses on the gold spans' pair embeddings pr (dec.pairs of the gold masks); acc collects test tallies."""
    losses = {}
    valid = pr["valid"]
    y = torch.zeros_like(pr["exists"])
    if "exist" in gb:
        e = gb["exist"]; y[e[:, 0], e[:, 1], e[:, 2]] = 1.0
    if valid.any():
        losses["exists"] = F.binary_cross_entropy_with_logits(pr["exists"][valid], y[valid])
        if acc is not None:
            acc["exists"].append((pr["exists"][valid].float().cpu().numpy(), y[valid].cpu().numpy()))
    if "node" in gb:
        n = gb["node"]
        logit = pr["e_link"][n[:, 0], n[:, 1]]
        losses["e_node"] = F.cross_entropy(logit, n[:, 2])
        if acc is not None:
            acc["e_node"].append((logit.float().topk(5, -1).indices.cpu().numpy(), n[:, 2].cpu().numpy()))
    if "pair" in gb:
        P = gb["pair"]
        b, pj, tj = P[:, 0], P[:, 1], P[:, 2]
        heads = [("val", 3), ("type", 4), ("car", 5), ("canon", 9), ("fam", 10)]
        if dec.sev:
            heads += [("harm", 6), ("mob", 7), ("viol", 8)]
        for key, col in heads:
            yk = P[:, col]
            m = yk >= 0
            if m.any():
                logit = pr[key][b[m], pj[m], tj[m]]
                losses[f"p_{key}"] = F.cross_entropy(logit.float(), yk[m])
                if acc is not None:
                    acc[f"p_{key}"].append((logit.float().topk(min(5, logit.shape[-1]), -1).indices.cpu().numpy(), yk[m].cpu().numpy()))
        if acc is not None:
            acc["r"].append((P[:, [0, 6, 7, 8, 11]].cpu().numpy(), pr["r"][b, pj, tj].float().cpu().numpy()))
    return losses


def er_summary(acc):
    from sklearn.metrics import f1_score, roc_auc_score
    res = {}
    if acc["exists"]:
        s = np.concatenate([a for a, _ in acc["exists"]]); y = np.concatenate([b for _, b in acc["exists"]])
        pred = s > 0
        tp = (pred & (y > 0)).sum()
        p_, r_ = tp / max(pred.sum(), 1), tp / max((y > 0).sum(), 1)
        res["exists"] = {"pairs": int(len(y)), "positive": float(y.mean()), "auc": float(roc_auc_score(y, s)), "f1": float(2 * p_ * r_ / max(p_ + r_, 1e-9))}
    for key, parts in acc.items():
        if key in ("exists", "r") or not parts:
            continue
        top = np.concatenate([a for a, _ in parts]); y = np.concatenate([b for _, b in parts])
        res[key] = {"n": int(len(y)), "acc": float((top[:, 0] == y).mean()), "majority": float((y == np.bincount(y).argmax()).mean()),
                    "macro_f1": float(f1_score(y, top[:, 0], average="macro"))}
        if top.shape[1] >= 5:
            res[key]["top5"] = float((top == y[:, None]).any(-1).mean())
    return res


def new_acc2():
    return {k: [] for k in ("exists", "e_node", "p_val", "p_type", "p_car", "p_canon", "p_fam", "p_harm", "p_mob", "p_viol", "r")}


def er_setup(device, no_sev=False):
    from ihl.graphdecoder import ERDecoder
    T = torch.load(TARGETS, weights_only=False)
    T2 = torch.load(TARGETS2, weights_only=False)
    tok_emb = torch.load(WORK / "tok_emb.pt")
    n = len(T["ids"])
    tabs = {name: ByComment(T[name][:, 0], n) for name in ("node", "rows", "pred", "edge")}
    tabs2 = {name: ByComment(T2[name][:, 0], n) for name in ("span", "node", "exist", "pair")}

    def make(d_in, d_rel):
        dec = ERDecoder(d_in=d_in, node_init=T["node_init"], rel_init=T2["rel_init"], fam_init=T2["fam_init"], tok_emb=tok_emb, sev=not no_sev,
                        d_rel=d_rel, **DECODER, **ER)
        dec.tok_ids = T2["tok_ids"].long()
        return dec
    return T, T2, tabs, tabs2, make


def er_forward(dec, wg, idx, device, T2, tabs2):
    cu = torch.as_tensor(idx, device=device)
    H, lens = gather_tokens(wg, cu)
    out = dec(H, lens)
    gb = er_batch(T2, tabs2, idx, H.shape[1], device)
    pr = dec.pairs(out, gb["Mt"], gb["Mp"], dec.token_embeddings(wg, cu, H.shape[1]))
    return out, pr, gb


def cmd_fit2(args):
    from ihl import mhs
    device = pick_device()
    seed_everything(args.seed)
    T, T2, tabs, tabs2, make = er_setup(device, args.no_sev)
    n = len(T["ids"])
    wg = load_wg(device)
    lens = wg["len"].cpu().numpy()
    have = T["have"].numpy()
    tr, va, te = mhs.split(n, args.seed)
    tr, va, te = tr[have[tr]], va[have[va]], te[have[te]]
    if args.limit:
        tr, va, te = tr[: args.limit], va[: args.limit // 4], te[: args.limit // 4]
    d = J.load_data(torch.device("cpu"))
    Zn = F.normalize(d["rel"].float(), dim=-1)
    Zn_dev = Zn.to(device)
    tr_nodes = T["node"][torch.as_tensor(tabs["node"].rows(tr))]
    _, first = np.unique(tr_nodes[:, 3].numpy(), return_index=True)
    train_node_counts = np.bincount(tr_nodes[first, 2].numpy(), minlength=T["n_nodes"])
    dec = make(wg["H"].shape[1], Zn.shape[1]).to(device)
    dec.tok_ids = dec.tok_ids.to(device)
    opt = torch.optim.AdamW(dec.body(), lr=args.lr, weight_decay=0.01)
    steps = args.epochs * int(np.ceil(len(tr) / args.batch))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.05)
    dtype = autocast_dtype(device)
    rng = np.random.default_rng(args.seed)
    name = "stageA2" + ("_nosev" if args.no_sev else "")
    print(f"{name} seed {args.seed}: train {len(tr)} val {len(va)} test {len(te)} comments; params {sum(p.numel() for p in dec.body()):,}", flush=True)

    def run(comments, train, acc=None, acc2=None):
        dec.train(train)
        tot, nb = {}, 0
        for idx in batches(comments, lens, args.batch, rng if train else None):
            with torch.set_grad_enabled(train), torch.autocast(device.type, dtype=dtype or torch.float32, enabled=dtype is not None):
                out, pr, gb = er_forward(dec, wg, idx, device, T2, tabs2)
            out = {k: (v.float() if v.is_floating_point() else v) for k, v in out.items()}
            pr = {k: (v.float() if v.is_floating_point() else v) for k, v in pr.items()}
            with torch.set_grad_enabled(train):
                losses = graph_loss(dec, out, T, tabs, idx, Zn_dev, device, acc)
                losses.update(er_loss(dec, out, pr, gb, acc2))
                loss = sum(losses.values())
            if train:
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(dec.body(), 1.0)
                opt.step(); sched.step()
            for k, v in losses.items():
                tot[k] = tot.get(k, 0.0) + float(v.detach())
            nb += 1
        return {k: v / max(nb, 1) for k, v in tot.items()}

    best, best_state, hist = None, None, []
    t0 = time.time()
    for ep in range(args.epochs):
        trl = run(tr, True)
        val = run(va, False)
        vs = sum(val.values())
        hist.append({"epoch": ep, "train": trl, "val": val, "val_total": vs, "minutes": round((time.time() - t0) / 60, 1)})
        print(f"epoch {ep}: train {sum(trl.values()):.3f} val {vs:.3f} (" + " ".join(f"{k} {v:.3f}" for k, v in val.items()) +
              f") {time.time() - t0:.0f}s", flush=True)
        if best is None or vs < best:
            best, best_state, best_ep = vs, {k: v.detach().clone() for k, v in dec.state_dict().items()}, ep
    dec.load_state_dict(best_state)
    acc, acc2 = new_acc(), new_acc2()
    run(te, False, acc, acc2)
    res = summarize(acc, Zn, train_node_counts) | {"er": er_summary(acc2)}
    rec = {"stage": name, "seed": args.seed, "decoder": DECODER, "er": ER, "no_sev": args.no_sev, "lr": args.lr, "batch": args.batch,
           "epochs": args.epochs, "best_epoch": best_ep, "minutes": round((time.time() - t0) / 60, 1),
           "n": {"train": len(tr), "val": len(va), "test": len(te)}, "history": hist, "test": res, "device": describe(device), "limit": args.limit}
    print(json.dumps(res, indent=1), flush=True)
    if not args.limit:
        torch.save(best_state, WORK / f"{name}_seed{args.seed}.pt")
        (WORK / f"{name}_seed{args.seed}.json").write_text(json.dumps(rec, indent=1, default=str))


def cmd_probe(args):
    """Held-out severity: a linear probe for per-edge harm and violence on the frozen pair embeddings of a decoder trained
    without the severity heads (and of the full A2), against the same probe on the backbone's final states (the mean over
    the predicate span and over the entity span, concatenated). Gold spans; train and test comments of the seed's split."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import f1_score
    from sklearn.preprocessing import StandardScaler

    from ihl import mhs
    device = pick_device()
    wg = load_wg(device)
    lens = wg["len"].cpu().numpy()
    out = {}
    for variant in ("stageA2_nosev", "stageA2"):
        T, T2, tabs, tabs2, make = er_setup(device, variant.endswith("nosev"))
        n = len(T["ids"]); have = T["have"].numpy()
        tr, _, te = mhs.split(n, args.seed)
        tr, te = tr[have[tr]], te[have[te]]
        dec = make(wg["H"].shape[1], 128).to(device)
        dec.load_state_dict(torch.load(WORK / f"{variant}_seed{args.seed}.pt"))
        dec.tok_ids = dec.tok_ids.to(device)
        dec.eval()

        def feats(comments):
            R, Bk, Y = [], [], []
            with torch.no_grad():
                for idx in batches(comments, lens, 128, None):
                    o, pr, gb = er_forward(dec, wg, idx, device, T2, tabs2)
                    if "pair" not in gb:
                        continue
                    P = gb["pair"]
                    m = P[:, 6] >= 0
                    P = P[m]
                    b, pj, tj = P[:, 0], P[:, 1], P[:, 2]
                    R.append(pr["r"][b, pj, tj].float().cpu())
                    H, _ = gather_tokens(wg, torch.as_tensor(idx, device=device))
                    wp = gb["Mp"][b, pj].float(); wt = gb["Mt"][b, tj].float()
                    hp = (wp[:, :, None] * H[b]).sum(1) / wp.sum(1, keepdim=True)
                    ht = (wt[:, :, None] * H[b]).sum(1) / wt.sum(1, keepdim=True)
                    Bk.append(torch.cat([hp, ht], -1).float().cpu())
                    Y.append(P[:, 6:9].cpu())
            return torch.cat(R).numpy(), torch.cat(Bk).numpy(), torch.cat(Y).numpy()
        Rtr, Btr, Ytr = feats(tr); Rte, Bte, Yte = feats(te)
        rng = np.random.default_rng(0)
        sub = rng.choice(len(Ytr), min(len(Ytr), args.max_train), replace=False)
        res = {"n_train": int(len(sub)), "n_test": int(len(Yte))}
        feats_sets = {"pair_embedding": (Rtr, Rte)} | ({"backbone_states": (Btr, Bte)} if variant.endswith("nosev") else {})
        for fname, (Xa, Xb) in feats_sets.items():
            sc = StandardScaler().fit(Xa[sub])
            for col, key in ((0, "harm"), (2, "violence"), (1, "mob")):
                clf = LogisticRegression(max_iter=2000, C=args.C).fit(sc.transform(Xa[sub]), Ytr[sub, col])
                pred = clf.predict(sc.transform(Xb))
                y = Yte[:, col]
                res[f"{fname}:{key}"] = {"acc": float((pred == y).mean()), "macro_f1": float(f1_score(y, pred, average="macro")),
                                         "majority": float((y == np.bincount(y).argmax()).mean()), "dim": int(Xa.shape[1])}
                print(variant, fname, key, res[f"{fname}:{key}"], flush=True)
        out[variant] = res
        del dec; torch.cuda.empty_cache()
    (WORK / f"probe{args.tag}_seed{args.seed}.json").write_text(json.dumps({"seed": args.seed, "C": args.C, **out}, indent=1))


def cmd_read2(args):
    import relation_joint as RJ
    import word_graph as WGX
    from ihl.joint import JointModel
    device = pick_device()
    cfg = dict(STAGES2[args.stage])
    T, T2, tabs, tabs2, make = er_setup(device)
    have = torch.as_tensor(T["have"].numpy(), device=device)
    d0 = WGX.load(device)
    d = WGX.run_data(d0, cfg)
    state = torch.load(WORK / f"stageA2_seed{args.seed}.pt")
    Zn_dev = F.normalize(d["rel"].float(), dim=-1)

    def builder(cfg, d, device):
        dec = make(d["wg"]["H"].shape[1], 128)
        dec.load_state_dict(state)
        dec.tok_ids = dec.tok_ids.to(device)
        if cfg["decoder_train"] == "none":
            for p in dec.parameters():
                p.requires_grad_(False)
        if cfg.get("lam_graph"):
            def aux(cu, out):   # the A2 graph loss of the batch's labeled comments, on the decoder's current states
                keep = have[cu]
                if not keep.any():
                    return torch.zeros((), device=device)
                idx = cu[keep].cpu().numpy()
                o = {k: (v[keep] if torch.is_tensor(v) and v.dim() and v.shape[0] == len(cu) else v) for k, v in out.items()}
                o = {k: (v.float() if v.is_floating_point() else v) for k, v in o.items()}
                L = o["h"].shape[1]
                gb = er_batch(T2, tabs2, idx, L, device)
                pr = dec.pairs(o, gb["Mt"], gb["Mp"], dec.token_embeddings(d["wg"], cu[keep], L))
                losses = graph_loss(dec, o, T, tabs, idx, Zn_dev, device)
                losses.update(er_loss(dec, o, pr, gb))
                return sum(losses.values())
            dec.aux_fn = aux
        return JointModel(n_nodes=1, d_rel=1, n_cat=1, d_x=d["x"].shape[1], n_raters=len(d["rater_ids"]), d_demog=d["demog"].shape[1],
                          item_levels=d.get("levels", J.LEVELS), hate_item=0, yes_from=d.get("yes_from"), d_h=ER["d_pair"], d_z=cfg["d_z"],
                          use_edges=True, rater_bias=cfg["rater_bias"], demographics=cfg["demographics"], d_text=0,
                          comment_effect=cfg.get("comment_effect", "none"), encoder=dec.to(device), rater_edges="attn",
                          attn_heads=cfg["attn_heads"], attn_dk=cfg["attn_dk"]).to(device)
    name = f"stage{args.stage}"
    model, res, sp = J.fit(cfg, d, args.seed, device, lr=cfg["lr"], verbose=args.verbose, builder=builder)
    np.savez(WORK / f"{name}_seed{args.seed}.npz", **RJ.per_comment(model, d, sp, cfg, device))
    rec = {"stage": args.stage, "seed": args.seed, "cfg": cfg, **res, "device": describe(device)}
    if args.stage == "C2":   # how far the graph heads moved: the A2 test tallies on the fine-tuned decoder
        dec = model.encoder
        dec.aux_fn = None
        dec.eval()
        from ihl import mhs
        n = len(T["ids"]); hv = T["have"].numpy()
        _, _, te = mhs.split(n, args.seed)
        te = te[hv[te]]
        wg = d["wg"]
        lens = wg["len"].cpu().numpy()
        tr_nodes = T["node"][torch.as_tensor(tabs["node"].rows(mhs.split(n, args.seed)[0]))]
        _, first = np.unique(tr_nodes[:, 3].numpy(), return_index=True)
        tnc = np.bincount(tr_nodes[first, 2].numpy(), minlength=T["n_nodes"])
        acc, acc2 = new_acc(), new_acc2()
        with torch.no_grad():
            for idx in batches(te, lens, 64, None):
                out, pr, gb = er_forward(dec, wg, idx, device, T2, tabs2)
                out = {k: (v.float() if v.is_floating_point() else v) for k, v in out.items()}
                pr = {k: (v.float() if v.is_floating_point() else v) for k, v in pr.items()}
                graph_loss(dec, out, T, tabs, idx, Zn_dev, device, acc)
                er_loss(dec, out, pr, gb, acc2)
        rec["graph_test"] = summarize(acc, Zn_dev.cpu(), tnc) | {"er": er_summary(acc2)}
        torch.save(model.state_dict(), WORK / f"{name}_seed{args.seed}.pt")
    t = res["test"]
    print(f"{name} seed {args.seed}: test vote nll {t['vote_nll']:.4f} auc {t['rating_auc']:.4f} best epoch {res['best_epoch']} ({res['minutes']} min)", flush=True)
    (WORK / f"{name}_seed{args.seed}.json").write_text(json.dumps(rec, indent=1, default=str))


def cmd_compare2(args):
    """Paired intervals of the stage B2 and C2 arms against stage B and the word_graph.py arms (test vote NLL per comment)."""
    import relation_joint as RJ
    WGW = ROOT / "outputs" / "word_graph"
    arms = {"stageB": WORK, "stageB2": WORK, "stageC2": WORK, "wg_l0": WGW, "wg_l01": WGW, "words_l01": WGW, "text": WGW, "opus_text": WGW}
    have = {a: {s for s in range(5) if (p / f"{a}_seed{s}.npz").exists()} for a, p in arms.items()}
    res = {"means": {}, "pairs": {}}
    for a in arms:
        if have[a]:
            res["means"][a] = {"seeds": sorted(have[a]), "vote_nll": float(np.mean([np.load(arms[a] / f"{a}_seed{s}.npz")["vote"].mean() for s in have[a]]))}
    for new in ("stageB2", "stageC2"):
        for base in ("stageB", "stageB2", "wg_l0", "wg_l01", "words_l01", "text", "opus_text"):
            if base == new:
                continue
            seeds = sorted(have[new] & have[base])
            if not seeds:
                continue
            pa = [np.load(arms[base] / f"{base}_seed{s}.npz") for s in seeds]
            pb = [np.load(arms[new] / f"{new}_seed{s}.npz") for s in seeds]
            for x, y in zip(pa, pb):
                assert np.array_equal(x["comments"], y["comments"])
            p = RJ.paired(pa, pb)
            res["pairs"][f"{new} - {base}"] = {**p, "seeds": seeds}
            print(f"{new + ' - ' + base:28s} {p['together']['mean']:+.4f} [{p['together']['lo']:+.4f}, {p['together']['hi']:+.4f}] seeds {seeds}", flush=True)
    for a, m in res["means"].items():
        print(f"  {a:12s} {m['vote_nll']:.4f} ({len(m['seeds'])} seeds)")
    (WORK / "compare2.json").write_text(json.dumps(res, indent=1))


# ------------------------------------------------------------------------------------------------------------ report

def cmd_report(args):
    recs = [json.loads(p.read_text()) for p in sorted(WORK.glob("stage*_seed*.json"))]
    A = [r for r in recs if r["stage"] == "A"]
    B = [r for r in recs if r["stage"] == "B"]
    out = {"stage_A": {str(r["seed"]): r["test"] | {"best_epoch": r["best_epoch"], "minutes": r["minutes"]} for r in A},
           "stage_B": {str(r["seed"]): {"vote_nll": r["test"]["vote_nll"], "rating_auc": r["test"]["rating_auc"], "best_epoch": r["best_epoch"],
                                        "minutes": r["minutes"]} for r in B},
           "decoder": DECODER, "stages": STAGES, "targets": json.loads(json.dumps(torch.load(TARGETS, weights_only=False)["stats"]))}
    if len(A) > 1:
        def mean(f):
            v = [f(r["test"]) for r in A]
            return {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1))}
        out["stage_A_mean"] = {"tag_topic_f1": mean(lambda t: t["tags"]["topic"]["f1"]), "tag_predicate_f1": mean(lambda t: t["tags"]["predicate"]["f1"]),
                               "tag_modifier_f1": mean(lambda t: t["tags"]["modifier"]["f1"]), "arc_arg_first": mean(lambda t: t["arc_arg"]["first"]),
                               "arc_mod_first": mean(lambda t: t["arc_mod"]["first"]), "node_top1": mean(lambda t: t["node"]["top1"]),
                               "edge_val": mean(lambda t: t["edge_val"]["acc"]), "edge_type": mean(lambda t: t["edge_type"]["acc"]),
                               "edge_car": mean(lambda t: t["edge_car"]["acc"]), "relation_top10": mean(lambda t: t["edge_relation"]["top10"])}
    # the ER decoder: A2 (with and without the severity heads), B2, C2, the held-out severity probe, the paired intervals
    for st in ("A2", "A2_nosev", "B2", "C2"):
        rs = [json.loads(p.read_text()) for p in sorted(WORK.glob(f"stage{st}_seed*.json"))]
        if not rs:
            continue
        if st.startswith("A2"):
            out[f"stage_{st}"] = {str(r["seed"]): {"er": r["test"]["er"], "best_epoch": r["best_epoch"], "minutes": r["minutes"]} for r in rs}
        else:
            out[f"stage_{st}"] = {str(r["seed"]): {"vote_nll": r["test"]["vote_nll"], "rating_auc": r["test"]["rating_auc"],
                                                   "best_epoch": r["best_epoch"], "minutes": r["minutes"]}
                                  | ({"graph_test_er": r["graph_test"]["er"]} if "graph_test" in r else {}) for r in rs}
    probes = sorted(WORK.glob("probe*_seed*.json"))
    if probes:
        out["severity_probe"] = {p.stem: json.loads(p.read_text()) for p in probes}
    if (WORK / "compare2.json").exists():
        out["compare2"] = json.loads((WORK / "compare2.json").read_text())
    out["er"], out["stages2"] = ER, STAGES2
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "stages"}, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(required=True)
    p = sub.add_parser("targets"); p.set_defaults(fn=cmd_targets)
    p = sub.add_parser("fit")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--limit", type=int, default=0)
    p.set_defaults(fn=cmd_fit)
    p = sub.add_parser("read")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--stage", default="B", choices=list(STAGES))
    p.add_argument("--verbose", action="store_true")
    p.set_defaults(fn=cmd_read)
    p = sub.add_parser("report"); p.set_defaults(fn=cmd_report)
    p = sub.add_parser("targets2"); p.set_defaults(fn=cmd_targets2)
    p = sub.add_parser("fit2")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--no-sev", dest="no_sev", action="store_true")
    p.set_defaults(fn=cmd_fit2)
    p = sub.add_parser("probe")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--C", type=float, default=1.0)
    p.add_argument("--max-train", dest="max_train", type=int, default=30000)
    p.add_argument("--tag", default="", help="suffix of the output file, e.g. _C0.01 for a regularization check")
    p.set_defaults(fn=cmd_probe)
    p = sub.add_parser("read2")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--stage", default="B2", choices=list(STAGES2))
    p.add_argument("--verbose", action="store_true")
    p.set_defaults(fn=cmd_read2)
    p = sub.add_parser("compare2"); p.set_defaults(fn=cmd_compare2)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
