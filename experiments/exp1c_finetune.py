"""Experiment 1c: does fine-tuning the encoder change the picture from frozen embeddings?

ModernBERT-large fine-tuned end to end with each head of ihl.heads (masked mean pooling, then the head),
and with the soft and probit heads plus leak-free rater severity (ihl.raters; heads "soft+sev",
"probit+sev"), scored given each comment's actual raters.
Same comments, splits, coding and test set as exp1_disagreement.py; the best epoch by validation vote NLL
is kept. Writes results/exp1/finetune.json (aggregates only).

    uv run python experiments/exp1c_finetune.py --seeds 3 [--heads soft probit] [--epochs 2]
"""

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from ihl import heads, mhs, raters
from ihl.device import autocast_dtype, describe, pick_device, seed_everything

sys_path = Path(__file__).resolve().parent
import sys  # noqa: E402

sys.path.insert(0, str(sys_path))
from exp1_disagreement import MIN_RATERS, score  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "results" / "exp1"


class Encoder(torch.nn.Module):
    def __init__(self, name: str, kind: str):
        super().__init__()
        self.enc = AutoModel.from_pretrained(name)
        self.drop = torch.nn.Dropout(0.1)
        self.head = torch.nn.Linear(self.enc.config.hidden_size, heads.OUT_DIM[kind.removesuffix("+sev")])
        self.beta = torch.nn.Parameter(torch.zeros(()))  # weight on rater severity (+sev heads only)

    def forward(self, ids, mask):
        h = self.enc(input_ids=ids, attention_mask=mask).last_hidden_state.float()
        m = mask.unsqueeze(-1).float()
        return self.head(self.drop((h * m).sum(1) / m.sum(1)))


def batches(idx, batch_size, shuffle, rng, lengths):
    """Length-bucketed batches: sort by token length (after a shuffle, so ties vary), cut into batches,
    and shuffle the batch order. Each batch pads only to its own longest comment."""
    idx = rng.permutation(idx) if shuffle else np.asarray(idx)
    idx = idx[np.argsort(lengths[idx], kind="stable")]
    out = [idx[i:i + batch_size] for i in range(0, len(idx), batch_size)]
    return [out[i] for i in rng.permutation(len(out))] if shuffle else out


def run(kind, name, tok_ids, tok_mask, k, m, y_major, tr, va, te, device, args, seed, rt=None):
    """rt: (rating comment index, y, severity) tensors, used by the +sev heads."""
    base, sev = kind.removesuffix("+sev"), kind.endswith("+sev")
    seed_everything(seed)
    rng = np.random.default_rng(seed)
    lengths = tok_mask.sum(1).cpu().numpy()
    model = Encoder(name, kind).to(device)
    dtype = autocast_dtype(device)
    opt = torch.optim.AdamW([
        {"params": model.enc.parameters(), "lr": args.lr},
        {"params": model.head.parameters(), "lr": 50 * args.lr},
        {"params": [model.beta], "lr": 1e-2, "weight_decay": 0.0},
    ], weight_decay=0.01)
    steps = args.epochs * -(-len(tr) // args.batch_size)
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)

    def forward(b):
        b = torch.as_tensor(b, device=device)
        ids, mask = tok_ids[b], tok_mask[b]
        L = int(mask.sum(1).max())  # trim padding to the batch's longest
        with torch.autocast(device.type, dtype=dtype or torch.float32, enabled=dtype is not None):
            return model(ids[:, :L], mask[:, :L]), b

    def evaluate(idx):
        model.eval()
        out, order = [], []
        with torch.no_grad():
            for b in batches(idx, 128, False, rng, lengths):
                raw, _ = forward(b)
                out.append(raw.float())
                order.append(b)
        order = np.concatenate(order)  # bucketing reorders: map back to the order of idx
        sorter = np.argsort(order)
        return torch.cat(out)[torch.as_tensor(sorter[np.searchsorted(order, idx, sorter=sorter)], device=device)]

    def vote_terms(raw, b):
        """(per-vote NLL, P(split), D) for comments b: per rater for +sev heads, else from (k, m)."""
        if sev:
            r_c, r_y, r_s = rt
            ri, rc = raters.gather(r_c, b)
            return raters.terms_from_raw(base, raw, model.beta, rc, r_y[ri], r_s[ri])
        p = heads.predict(base, raw, m[b])
        return heads.vote_nll(base, raw, k[b], m[b]) / m[b], p["P_split"], p["D"]

    best, best_state, best_epoch = float("inf"), None, -1
    for epoch in range(args.epochs):
        model.train()
        for b in batches(tr, args.batch_size, True, rng, lengths):
            raw, b = forward(b)
            loss = (vote_terms(raw.float(), b)[0].mean() if sev
                    else heads.train_loss(base, raw.float(), k[b], m[b], y_major[b]))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
        vt = torch.as_tensor(va, device=device)
        with torch.no_grad():
            v = vote_terms(evaluate(va), vt)[0].mean().item()
        print(f"    {kind} epoch {epoch} val nll {v:.4f}", flush=True)
        if v < best:
            best, best_epoch = v, epoch
            best_state = copy.deepcopy({n: t.detach().cpu() for n, t in model.state_dict().items()})
    model.load_state_dict(best_state)
    tt = torch.as_tensor(te, device=device)
    raw = evaluate(te)
    with torch.no_grad():
        nll, p_split, D = vote_terms(raw, tt)
        pred = {"nll": nll, "P_split": p_split, "D": D,
                "Ep": heads.predict(base, raw, m[tt])["Ep"]}  # Ep ignores raters, so ECE is comparable
    return {n: v.double().cpu().numpy() for n, v in pred.items()}, best_epoch, model.beta.item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--heads", nargs="+", default=list(heads.KINDS),
                    choices=list(heads.KINDS) + ["soft+sev", "probit+sev"])
    ap.add_argument("--coding", default="unclear_is_no", choices=mhs.CODINGS)
    ap.add_argument("--encoder", default="answerdotai/ModernBERT-large")
    ap.add_argument("--epochs", type=int, default=2)  # 3 overfit in the first run (best epoch 2 of 3)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-5)
    args = ap.parse_args()

    device = pick_device()
    t0 = time.time()
    ratings = mhs.load_ratings()
    c = mhs.comments(ratings)
    rtab = raters.ratings_table(ratings, c.index, args.coding)
    r_c = torch.tensor(rtab.c.to_numpy(), device=device)
    r_y = torch.tensor(rtab.y.to_numpy(), dtype=torch.float32, device=device)
    tok = AutoTokenizer.from_pretrained(args.encoder)
    enc = tok(c.text.tolist(), padding="max_length", truncation=True, max_length=256, return_tensors="pt")
    tok_ids, tok_mask = enc["input_ids"].to(device), enc["attention_mask"].to(device)
    groups = {g: c[g].to_numpy() for g in mhs.FOCUS_GROUPS}

    k_all, m_all = mhs.votes(c, args.coding)
    k = torch.tensor(k_all, dtype=torch.float32, device=device)
    m = torch.tensor(m_all, dtype=torch.float32, device=device)

    out_path = OUT / "finetune.json"
    runs = json.loads(out_path.read_text())["runs"] if out_path.exists() else []
    for seed in range(args.seeds):
        tr, va, te = mhs.split(len(c), seed)
        tr, va, te = (s[m_all[s] >= 1] for s in (tr, va, te))
        te = te[m_all[te] >= MIN_RATERS]
        frac = k / m.clamp(min=1)
        g = torch.Generator(device="cpu").manual_seed(seed)
        tie = (torch.rand(len(c), generator=g) < 0.5).float().to(device)
        y_major = torch.where(frac == 0.5, tie, (frac > 0.5).float())
        r_s = torch.tensor(raters.residual_severity(rtab, tr), dtype=torch.float32, device=device)
        for kind in args.heads:
            t1 = time.time()
            pred, best_epoch, beta = run(kind, args.encoder, tok_ids, tok_mask, k, m, y_major, tr, va, te,
                                         device, args, seed, rt=(r_c, r_y, r_s))
            kt, mt = k_all[te], m_all[te]
            row = {"coding": args.coding, "seed": seed, "head": kind, "best_epoch": best_epoch, "beta": beta,
                   "minutes": round((time.time() - t1) / 60, 1), "all": score(pred, kt, mt)}
            for gname, flag in groups.items():
                sel = flag[te]
                row[gname] = score({n: v[sel] for n, v in pred.items()}, kt[sel], mt[sel])
            runs = [r for r in runs if (r["coding"], r["seed"], r["head"]) != (args.coding, seed, kind)]
            runs.append(row)
            a = row["all"]
            print(f"{args.coding} seed {seed} {kind:9s} nll {a['nll']:.4f}  ece {a['ece']:.4f}  "
                  f"split_auc {a['split_auc']:.3f}  rho {a['spread_rho']:.3f}  ({row['minutes']} min)", flush=True)
            meta = {"encoder": args.encoder, "epochs": args.epochs, "batch_size": args.batch_size,
                    "lr": args.lr, "max_length": 256, **describe(device)}
            OUT.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps({"meta": meta, "runs": runs}, indent=1))


if __name__ == "__main__":
    main()
