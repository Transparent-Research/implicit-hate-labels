"""The panel B ceiling (NEXT.md, "Graph heads inside the encoder"): does routing along the labeled arcs change the vote
prediction, before any head is trained to predict them?

ModernBERT-large fine-tuned on the MHS votes through the joint rater model (ihl.joint, rater scalar + global comment
effect + the mean-pooled text residual, no Opus feature: the "text" arm of experiments/word_graph.py with the backbone
trainable from layer --train-from up). At one layer and one head, the attention rows of the tokens that have an arc
in the network labels (a predicate's first token, a modifier's first token) are replaced by the gold distribution
over the arc's targets (the argument topics' tokens, the modifier's predicate's tokens); other rows and heads keep
the model's own attention. Arms, each a fine-tune:

  control   no replacement in training; tested as trained, and with the gold rows put in at test time only (the
            literal reading of the plan: fine-tuned on votes only, gold at test)
  gold      the gold rows in training and at test (the routing ceiling: the arcs for free, both times); also tested
            without them
  uniform   the same rows replaced by a uniform distribution over the comment's tokens, in training and at test: what
            any change to those rows does, whatever it routes

The layer and head default to where the frozen probes peak (results/exp6/encoder_probes.json: the layer with the best
arc C hit on arguments, and the head whose own argmax does best there). Vote NLL per rating averaged per test comment,
MHS 70/10/20 by comment, paired over test comments (per-comment scores in outputs/encoder_ceiling/<arm>@<test>_seed<k>.npz).

    uv run python experiments/encoder_ceiling.py fit --arms control,gold,uniform [--seeds 3 | --only 0] [--layer L --head H]
    uv run python experiments/encoder_ceiling.py compare
"""

import argparse
import json
import os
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

import joint_rater_edges as J  # noqa: E402
import relation_joint as RJ  # noqa: E402
from encoder_probes import MODEL, OUT as PROBES, TARGETS  # noqa: E402

from ihl import mhs  # noqa: E402
from ihl.device import autocast_dtype, describe, pick_device, seed_everything  # noqa: E402

WORK = ROOT / "outputs" / "encoder_ceiling"
OUT = ROOT / "results" / "exp6" / "encoder_ceiling.json"
BASE = {**J.DEFAULTS, **J.CONFIGS["rater_scalar+comment"], "comment_effect": "global", "word_only": True, "text": True, "use_edges": False}
ARMS = {"control": {"train": "none", "tests": ["none", "gold", "uniform"]},
        "gold": {"train": "gold", "tests": ["gold", "none"]},
        "uniform": {"train": "uniform", "tests": ["uniform"]}}
PAIRS = [("control@none", "gold@gold"), ("control@none", "uniform@uniform"), ("control@none", "control@gold"),
         ("control@none", "control@uniform"), ("gold@gold", "gold@none"), ("uniform@uniform", "gold@gold")]


# ------------------------------------------------------------------------------------------------ the replacement

class Inject:
    """What the patched eager attention puts in place of one head's rows: mode none / gold / uniform."""

    def __init__(self):
        self.layer, self.head, self.mode = None, None, "none"
        self.rows, self.gold, self.valid = None, None, None     # (B, T) bool, (B, T, T) float, (B, T) bool

    def install(self):
        import transformers.models.modernbert.modeling_modernbert as mm
        inj = self

        def eager(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
            w = torch.matmul(query, key.transpose(2, 3)) * scaling
            if attention_mask is not None:
                w = w + attention_mask
            p = F.softmax(w, dim=-1, dtype=torch.float32).to(query.dtype)
            if inj.mode != "none" and module.layer_idx == inj.layer and inj.rows is not None:
                rep = inj.gold if inj.mode == "gold" else (inj.valid.float() / inj.valid.sum(-1, keepdim=True).clamp_min(1))[:, None, :].expand_as(inj.gold)
                head = p[:, inj.head]                                                      # B T T
                head = torch.where(inj.rows[:, :, None], rep.to(head.dtype), head)
                p = torch.cat([p[:, : inj.head], head[:, None], p[:, inj.head + 1:]], 1)
            p = F.dropout(p, p=dropout, training=module.training)
            out = torch.matmul(p, value).transpose(1, 2).contiguous()
            return out, None
        mm.eager_attention_forward = eager


def gold_rows(T, comments, Tb):
    """(B, T, T) row-stochastic gold matrix over the arc rows of the given comments, and the row mask."""
    meta, gold = T["rows"]["meta"], T["rows"]["gold"]
    pos = {int(k): b for b, k in enumerate(comments)}
    M = torch.zeros(len(comments), Tb, Tb)
    rows = torch.zeros(len(comments), Tb, dtype=torch.bool)
    keep = torch.isin(meta[:, 0], torch.as_tensor(comments))
    for (k, i, ty), g in zip(meta[keep].tolist(), gold[keep]):
        if i < Tb:
            g = g[:Tb].float()
            if g.sum() > 0:
                M[pos[k], i] += g / g.sum()
                rows[pos[k], i] = True
    s = M.sum(-1, keepdim=True)
    M = torch.where(s > 0, M / s.clamp_min(1e-9), M)
    return M, rows


# ------------------------------------------------------------------------------------------------------ the model

class EncoderVotes(nn.Module):
    def __init__(self, cfg, d, device, train_from):
        super().__init__()
        from transformers import AutoModel
        self.backbone = AutoModel.from_pretrained(MODEL, attn_implementation="eager")
        for name, p in self.backbone.named_parameters():
            layer = int(name.split(".")[1]) if name.startswith("layers.") else None
            p.requires_grad_(layer is not None and layer >= train_from or name.startswith("final_norm"))
        self.head = J.build(cfg, {**d, "text": torch.zeros(1, self.backbone.config.hidden_size)}, device)
        self.to(device)

    def encode(self, input_ids, attn, valid, dtype):
        with torch.autocast(input_ids.device.type, dtype=dtype or torch.float32, enabled=dtype is not None):
            h = self.backbone(input_ids=input_ids, attention_mask=attn).last_hidden_state
        h = h.float()
        return (h * valid[:, :, None]).sum(1) / valid.sum(1, keepdim=True).clamp_min(1)


def load_data(device):
    d = J.load_data(device)
    d["x"] = torch.zeros(d["x"].shape[0], 1, device=device)      # word-only: no Opus feature
    T = torch.load(TARGETS, weights_only=False)
    return d, T


def batches(idx, lens, bs, rng):
    order = idx[np.argsort(lens[idx], kind="stable")]
    chunks = [order[i: i + bs] for i in range(0, len(order), bs)]
    if rng is not None:
        rng.shuffle(chunks)
    return chunks


def encode_all(model, T, inj, mode, comments, device, dtype, bs=128):
    """The text residual of the given comments under a test condition, into a full (n, d) table (zeros elsewhere)."""
    model.eval()
    lens = T["len"].numpy()
    out = torch.zeros(len(T["ids"]), model.backbone.config.hidden_size, device=device)
    inj.mode = mode
    with torch.no_grad():
        for idx in batches(np.asarray(comments), lens, bs, None):
            Tb = int(lens[idx].max())
            ib = torch.as_tensor(idx)
            input_ids = T["input_ids"][ib, :Tb].long().to(device)
            attn = (torch.arange(Tb)[None] < T["len"][ib, None]).long().to(device)
            valid = ~T["special"][ib, :Tb].to(device)
            if mode != "none":
                M, rows = gold_rows(T, idx, Tb)
                inj.gold, inj.rows, inj.valid = M.to(device), rows.to(device), valid
            out[ib.to(device)] = model.encode(input_ids, attn, valid, dtype)
    inj.mode = "none"
    return out


def fit_arm(arm, seed, d, T, device, args, inj):
    cfg = {**BASE, "arm": arm, "layer": args.layer, "head": args.head, "train_from": args.train_from, "lr_encoder": args.lr_encoder,
           "comments_per_batch": args.comments, "epochs": args.epochs, "min_epochs": args.min_epochs}
    seed_everything(seed)
    sp = J.rating_splits(d, seed)
    model = EncoderVotes(cfg, d, device, args.train_from)
    inj.layer, inj.head = args.layer, args.head
    dtype = autocast_dtype(device)
    head = model.head
    weights = J.item_weights(cfg, device, d["items"].shape[1])
    offsets = {id(getattr(head, n)) for n in ("eps_z", "eps_b") if hasattr(head, n)}
    globals_ = [p for p in head.parameters() if id(p) not in offsets]
    offs = [p for p in head.parameters() if id(p) in offsets]
    enc_p = [p for p in model.backbone.parameters() if p.requires_grad]
    opt = torch.optim.Adam([{"params": globals_, "lr": cfg["lr"], "weight_decay": 0.0}, {"params": offs, "lr": cfg["lr"] * 3},
                            {"params": enc_p, "lr": args.lr_encoder, "weight_decay": 0.01}])
    tr = sp["tr"]
    rc_tr = d["rating_c"][torch.as_tensor(tr, device=device)].cpu().numpy()
    order = np.argsort(rc_tr, kind="stable")
    tr_sorted = torch.as_tensor(tr[order], device=device)
    tr_comments, start, counts = np.unique(rc_tr[order], return_index=True, return_counts=True)
    if args.limit:
        tr_comments = tr_comments[: args.limit]
    first = {int(c): (int(s), int(n)) for c, s, n in zip(tr_comments, start, counts)}
    lens = T["len"].numpy()
    n_tr = len(tr)
    rng = np.random.default_rng(seed)
    train_mode = ARMS[arm]["train"]
    best, best_state, best_epoch, bad = float("inf"), None, -1, 0
    t0 = time.time()
    print(f"{arm} seed {seed}: layer {args.layer} head {args.head}, trainable from layer {args.train_from} "
          f"({sum(p.numel() for p in enc_p) / 1e6:.0f}M encoder params), {len(tr_comments)} training comments", flush=True)
    for ep in range(args.epochs):
        model.train()
        inj.mode = train_mode
        for bi, idx in enumerate(batches(tr_comments, lens, args.comments, rng)):
            Tb = int(lens[idx].max())
            ib = torch.as_tensor(idx)
            input_ids = T["input_ids"][ib, :Tb].long().to(device)
            attn = (torch.arange(Tb)[None] < T["len"][ib, None]).long().to(device)
            valid = ~T["special"][ib, :Tb].to(device)
            if train_mode != "none":
                M, rows = gold_rows(T, idx, Tb)
                inj.gold, inj.rows, inj.valid = M.to(device), rows.to(device), valid
            text = model.encode(input_ids, attn, valid, dtype)                      # B d
            st = torch.as_tensor([first[int(k)][0] for k in idx], device=device)
            cnt = torch.as_tensor([first[int(k)][1] for k in idx], device=device)
            rc_local = torch.repeat_interleave(torch.arange(len(idx), device=device), cnt)
            offs_ = torch.arange(int(cnt.sum()), device=device) - torch.repeat_interleave(torch.cumsum(cnt, 0) - cnt, cnt)
            b = tr_sorted[torch.repeat_interleave(st, cnt) + offs_]
            db = {**d, "x": d["x"][ib.to(device)], "text": text}
            u = head.utility(rc_local, d["rating_r"][b], db)
            g = head.grouped(u, head.comment_s(rc_local, db), d["items"][b], weights, rc_local, len(idx))
            loss = g["items"].sum() / len(b) + head.prior_penalty(cfg["lam_z"], cfg["lam_b"]) / n_tr + 1e-4 * sum((p ** 2).sum() for p in globals_) / n_tr
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(enc_p, 1.0)
            opt.step()
            if bi % 100 == 0:
                print(f"    epoch {ep} batch {bi}: loss {loss.item():.4f} ({(time.time() - t0) / 60:.1f} min)", flush=True)
        inj.mode = "none"
        va_c = mhs.split(len(d["ids"]), seed)[1]
        dv = {**d, "text": encode_all(model, T, inj, train_mode, va_c, device, dtype)}
        va = J.evaluate(head, dv, sp["va"], weights, None)
        print(f"  epoch {ep} val vote nll {va['vote_nll_per_rating']:.4f} item nll {va['item_nll_per_rating']:.4f} ({(time.time() - t0) / 60:.1f} min)", flush=True)
        if va["vote_nll_per_rating"] < best - 1e-4:
            best, bad, best_epoch = va["vote_nll_per_rating"], 0, ep
            best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience and ep + 1 >= args.min_epochs:
                break
    model.load_state_dict(best_state)
    WORK.mkdir(parents=True, exist_ok=True)
    recs = []
    for mode in ARMS[arm]["tests"]:
        dt = {**d, "text": encode_all(model, T, inj, mode, sp["te_comments"], device, dtype)}
        res = J.evaluate(head, dt, sp["te"], weights, sp["te_comments"])
        pc = RJ.per_comment(head, dt, sp, cfg, device)
        name = f"{arm}@{mode}"
        np.savez(WORK / f"{name}_seed{seed}.npz", **pc)
        rec = {"config": name, "arm": arm, "test_mode": mode, "seed": seed, "cfg": cfg, "best_epoch": best_epoch, "val_vote_nll_per_rating": best,
               "minutes": round((time.time() - t0) / 60, 1), "test": res, **describe(device)}
        (WORK / f"{name}_seed{seed}.json").write_text(json.dumps(rec, indent=1))
        print(f"{name} seed {seed}: test vote nll {res['vote_nll']:.4f} marginal {res['vote_nll_marginal']:.4f} auc {res['rating_auc']:.4f} "
              f"best epoch {best_epoch} ({rec['minutes']} min)", flush=True)
        recs.append(rec)
    if args.save:
        torch.save(model.state_dict(), WORK / f"{arm}_seed{seed}.pt")
    del model, opt
    torch.cuda.empty_cache()
    return recs


def score(model, arm, seed, d, T, device, cfg, sp, best_epoch, minutes, modes, inj, suffix=""):
    """Test the fitted model under each test condition; per-comment scores and a record per condition."""
    dtype = autocast_dtype(device)
    head, weights = model.head, J.item_weights(cfg, device, d["items"].shape[1])
    recs = []
    for mode in modes:
        dt = {**d, "text": encode_all(model, T, inj, mode, sp["te_comments"], device, dtype)}
        res = J.evaluate(head, dt, sp["te"], weights, sp["te_comments"])
        pc = RJ.per_comment(head, dt, sp, cfg, device)
        name = f"{arm}@{mode}{suffix}"
        np.savez(WORK / f"{name}_seed{seed}.npz", **pc)
        rec = {"config": name, "arm": arm, "test_mode": mode, "seed": seed, "cfg": cfg, "best_epoch": best_epoch, "minutes": minutes,
               "test": res, **describe(device)}
        (WORK / f"{name}_seed{seed}.json").write_text(json.dumps(rec, indent=1))
        print(f"{name} seed {seed}: test vote nll {res['vote_nll']:.4f} marginal {res['vote_nll_marginal']:.4f} auc {res['rating_auc']:.4f} "
              f"best epoch {best_epoch} ({minutes} min)", flush=True)
        recs.append(rec)
    return recs


def cmd_eval(args):
    """Re-score a saved arm (fit --save) with the rows replaced at another layer and head: the arm's own test
    conditions, written as <arm>@<mode>_L<layer>H<head>_seed<k>."""
    device = pick_device()
    d, T = load_data(device)
    inj = Inject()
    inj.install()
    for seed in ([int(s) for s in args.only.split(",")] if args.only else range(args.seeds)):
        path = WORK / f"{args.arm}_seed{seed}.pt"
        rec = json.loads((WORK / f"{args.arm}@{ARMS[args.arm]['tests'][0]}_seed{seed}.json").read_text())
        cfg = {**rec["cfg"], "layer": args.layer, "head": args.head}
        model = EncoderVotes(cfg, d, device, cfg["train_from"])
        model.load_state_dict(torch.load(path, map_location=device))
        inj.layer, inj.head = args.layer, args.head
        sp = J.rating_splits(d, seed)
        score(model, args.arm, seed, d, T, device, cfg, sp, rec["best_epoch"], rec["minutes"], ARMS[args.arm]["tests"], inj,
              suffix=f"_L{args.layer}H{args.head}")
        del model
        torch.cuda.empty_cache()


def peak_from_probes():
    """The layer where the frozen arc C probe peaks on arguments, and the best head there (attention layer index)."""
    res = json.loads(PROBES.read_text())
    key = "seed0" if "seed0" in res else sorted(res)[0]
    layers = [e for e in res[key]["test"]["layers"] if "arc_C" in e]
    best = max(layers, key=lambda e: e["arc_C"]["arg"]["hit"])
    return best["layer"] - 1, best["heads"]["arg"]["best_head"], best


def cmd_fit(args):
    device = pick_device()
    if args.layer is None or args.head is None:
        layer, head, e = peak_from_probes()
        args.layer = layer if args.layer is None else args.layer
        args.head = head if args.head is None else args.head
        print(f"from the probes: state layer {e['layer']} (attention layer {layer}), arc C arg hit {e['arc_C']['arg']['hit']:.3f}, "
              f"best head {head} at {e['heads']['arg']['best_hit']:.3f}", flush=True)
    if args.train_from is None:
        args.train_from = min(args.layer, 20)
    d, T = load_data(device)
    inj = Inject()
    inj.install()
    seeds = [int(s) for s in args.only.split(",")] if args.only else list(range(args.seeds))
    for arm in args.arms.split(","):
        for seed in seeds:
            done = all((WORK / f"{arm}@{m}_seed{seed}.json").exists() for m in ARMS[arm]["tests"])
            if done and not args.force:
                print(f"{arm} seed {seed}: done"); continue
            fit_arm(arm, seed, d, T, device, args, inj)


def cmd_compare(args):
    recs = [json.loads(p.read_text()) for p in sorted(WORK.glob("*_seed*.json"))]
    R = pd.DataFrame([{"config": r["config"], "seed": r["seed"], "vote": r["test"]["vote_nll"], "alone": r["test"]["vote_nll_marginal"],
                       "auc": r["test"]["rating_auc"], "epoch": r["best_epoch"], "minutes": r["minutes"]} for r in recs])
    S = R.groupby("config").agg(n=("seed", "size"), vote=("vote", "mean"), vote_sd=("vote", "std"), alone=("alone", "mean"),
                                auc=("auc", "mean"), epoch=("epoch", "mean"), minutes=("minutes", "mean"))
    print(S.round(4).to_string())
    cfg0 = recs[0]["cfg"] if recs else {}
    res = {"meta": {"protocol": "MHS 70/10/20 by comment, test comments with 3+ raters; ihl.joint rater scalar + global comment effect + the "
                                "mean-pooled text residual of ModernBERT-large fine-tuned on the votes; one head's arc rows replaced",
                    "layer": cfg0.get("layer"), "head": cfg0.get("head"), "train_from": cfg0.get("train_from"), "base_cfg": BASE, "arms": ARMS},
           "summary": S.round(5).reset_index().to_dict("records"), "pairs": {}, "runs": recs}
    for a, b in PAIRS:
        seeds = sorted(set(R[R.config == a].seed) & set(R[R.config == b].seed))
        if not seeds:
            continue
        pa = [np.load(WORK / f"{a}_seed{s}.npz") for s in seeds]
        pb = [np.load(WORK / f"{b}_seed{s}.npz") for s in seeds]
        for x, y in zip(pa, pb):
            assert np.array_equal(x["comments"], y["comments"])
        p = RJ.paired(pa, pb)
        res["pairs"][f"{b} - {a}"] = {**p, "seeds": seeds}
        print(f"  {b + ' - ' + a:34s} together {p['together']['mean']:+.4f} [{p['together']['lo']:+.4f}, {p['together']['hi']:+.4f}]  "
              f"alone {p['alone']['mean']:+.4f} [{p['alone']['lo']:+.4f}, {p['alone']['hi']:+.4f}]  per seed "
              + " ".join(f"{v:+.3f}" for v in p["per_seed_together"]))
    # the fine-tuned text model against the word-graph arms (experiments/word_graph.py), the same split and test comments
    WG = ROOT / "outputs" / "word_graph"
    res["vs_word_graph"] = {}
    for other in ("text", "wg_l01", "tree_l01", "opus_text"):
        seeds = sorted(s for s in set(R[R.config == "control@none"].seed) if (WG / f"{other}_seed{s}.npz").exists())
        if not seeds:
            continue
        pa = [np.load(WG / f"{other}_seed{s}.npz") for s in seeds]
        pb = [np.load(WORK / f"control@none_seed{s}.npz") for s in seeds]
        for x, y in zip(pa, pb):
            assert np.array_equal(x["comments"], y["comments"])
        p = RJ.paired(pa, pb)
        res["vs_word_graph"][f"control@none - {other}"] = {**p, "seeds": seeds, "other_vote": float(np.mean([x["vote"].mean() for x in pa]))}
        print(f"  {'control@none - ' + other:34s} together {p['together']['mean']:+.4f} [{p['together']['lo']:+.4f}, {p['together']['hi']:+.4f}]  "
              f"alone {p['alone']['mean']:+.4f} [{p['alone']['lo']:+.4f}, {p['alone']['hi']:+.4f}]  per seed "
              + " ".join(f"{v:+.3f}" for v in p["per_seed_together"]))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1, default=str))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("fit")
    p.add_argument("--arms", default="control,gold,uniform")
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--only", default="", help="these seeds only, comma-separated")
    p.add_argument("--layer", type=int, default=None, help="attention layer index (0-based); default from the probes")
    p.add_argument("--head", type=int, default=None)
    p.add_argument("--train-from", type=int, default=None, help="first trainable layer; default min(layer, 20)")
    p.add_argument("--lr-encoder", type=float, default=2e-5)
    p.add_argument("--comments", type=int, default=64, help="comments per batch (with all their training ratings)")
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--min-epochs", type=int, default=4)
    p.add_argument("--patience", type=int, default=2)
    p.add_argument("--save", action="store_true")
    p.add_argument("--force", action="store_true")
    p.add_argument("--limit", type=int, default=0, help="train on this many comments (a smoke test)")
    sub.add_parser("compare")
    e = sub.add_parser("eval")
    e.add_argument("--arm", required=True)
    e.add_argument("--layer", type=int, required=True)
    e.add_argument("--head", type=int, required=True)
    e.add_argument("--seeds", type=int, default=3)
    e.add_argument("--only", default="")
    args = ap.parse_args()
    {"fit": cmd_fit, "compare": cmd_compare, "eval": cmd_eval}[args.cmd](args)


if __name__ == "__main__":
    main()
