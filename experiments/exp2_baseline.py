"""Experiment 2, arm 1: ModernBERT-large fine-tuned on Latent Hatred's human labels (implicit hate against
not hate), the published baseline with a newer encoder. Same binary task and 60/20/20 splits as the paper
(ihl.latent); the best epoch by validation loss is kept; scored on the human test labels. No model API.
Writes results/exp2/baseline.json (aggregates only).

    uv run python experiments/exp2_baseline.py --seeds 5
    uv run python experiments/exp2_baseline.py --seeds 3 --frac 0.8,0.1,0.1   # the split the later literature uses
"""

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from ihl import latent
from ihl.device import autocast_dtype, describe, pick_device, seed_everything

OUT = Path(__file__).resolve().parents[1] / "results" / "exp2"


class Classifier(torch.nn.Module):
    def __init__(self, name: str):
        super().__init__()
        self.enc = AutoModel.from_pretrained(name)
        self.drop = torch.nn.Dropout(0.1)
        self.head = torch.nn.Linear(self.enc.config.hidden_size, 1)

    def forward(self, ids, mask):
        h = self.enc(input_ids=ids, attention_mask=mask).last_hidden_state.float()
        m = mask.unsqueeze(-1).float()
        return self.head(self.drop((h * m).sum(1) / m.sum(1))).squeeze(-1)


def ece(p, y, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    return float(sum(abs(p[idx == b].mean() - y[idx == b].mean()) * (idx == b).mean()
                     for b in range(bins) if (idx == b).any()))


def score(p, y):
    yhat = (p >= 0.5).astype(int)
    return {"n": len(y), "f1": f1_score(y, yhat), "macro_f1": f1_score(y, yhat, average="macro"),
            "precision": precision_score(y, yhat), "recall": recall_score(y, yhat), "auc": roc_auc_score(y, p),
            "ece": ece(p, y)}


def run(name, ids, mask, y, tr, va, te, device, args, seed, save_to=None):
    """save_to: a path for the best epoch's state dict, for callers that score more texts later."""
    seed_everything(seed)
    rng = np.random.default_rng(seed)
    lengths = mask.sum(1).cpu().numpy()
    model = Classifier(name).to(device)
    dtype = autocast_dtype(device)
    opt = torch.optim.AdamW([{"params": model.enc.parameters(), "lr": args.lr},
                             {"params": model.head.parameters(), "lr": 50 * args.lr}], weight_decay=0.01)
    steps = args.epochs * -(-len(tr) // args.batch_size)
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
    loss_fn = torch.nn.BCEWithLogitsLoss()

    def batches(idx, size, shuffle):
        idx = rng.permutation(idx) if shuffle else np.asarray(idx)
        idx = idx[np.argsort(lengths[idx], kind="stable")]
        out = [idx[i:i + size] for i in range(0, len(idx), size)]
        return [out[i] for i in rng.permutation(len(out))] if shuffle else out

    def forward(b):
        b = torch.as_tensor(b, device=device)
        L = int(mask[b].sum(1).max())
        with torch.autocast(device.type, dtype=dtype or torch.float32, enabled=dtype is not None):
            return model(ids[b, :L], mask[b, :L]), b

    def predict(idx):
        model.eval()
        out = np.empty(len(idx))
        pos = {j: i for i, j in enumerate(idx)}
        with torch.no_grad():
            for b in batches(idx, 128, False):
                logit, _ = forward(b)
                out[[pos[j] for j in b]] = torch.sigmoid(logit.float()).cpu().numpy()
        return out

    best, best_state, best_epoch = float("inf"), None, -1
    for epoch in range(args.epochs):
        model.train()
        for b in batches(tr, args.batch_size, True):
            logit, bt = forward(b)
            loss = loss_fn(logit.float(), y[bt])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
        pv = np.clip(predict(va), 1e-6, 1 - 1e-6)
        yv = y[torch.as_tensor(va, device=device)].cpu().numpy()
        v = float(-(yv * np.log(pv) + (1 - yv) * np.log(1 - pv)).mean())
        print(f"    seed {seed} epoch {epoch} val loss {v:.4f}", flush=True)
        if v < best:
            best, best_epoch = v, epoch
            best_state = copy.deepcopy({n: t.detach().cpu() for n, t in model.state_dict().items()})
    model.load_state_dict(best_state)
    if save_to is not None:
        torch.save(best_state, save_to)
    return predict(te), best_epoch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--encoder", default="answerdotai/ModernBERT-large")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--frac", default="0.6,0.2,0.2", help="train,val,test fractions; the literature since "
                    "ImpCon (Kim et al., 2022) uses 0.8,0.1,0.1")
    args = ap.parse_args()
    frac = tuple(float(x) for x in args.frac.split(","))
    if len(frac) != 3 or abs(sum(frac) - 1) > 1e-9:
        ap.error(f"--frac needs three fractions summing to 1, got {args.frac}")
    frac_name = "_".join(str(round(100 * f)) for f in frac)

    device = pick_device()
    df = latent.load_binary()
    tok = AutoTokenizer.from_pretrained(args.encoder)
    enc = tok(df.post.tolist(), padding="max_length", truncation=True, max_length=128, return_tensors="pt")
    ids, mask = enc["input_ids"].to(device), enc["attention_mask"].to(device)
    y = torch.tensor(df.y.to_numpy(), dtype=torch.float32, device=device)

    out_path = OUT / ("baseline.json" if frac == (0.6, 0.2, 0.2) else f"baseline_{frac_name}.json")
    runs = json.loads(out_path.read_text())["runs"] if out_path.exists() else []
    for seed in range(args.seeds):
        tr, va, te = latent.split(df.y.to_numpy(), seed, frac)
        t1 = time.time()
        p, best_epoch = run(args.encoder, ids, mask, y, tr, va, te, device, args, seed)
        row = {"seed": seed, "best_epoch": best_epoch, "minutes": round((time.time() - t1) / 60, 1),
               "test": score(p, df.y.to_numpy()[te])}
        runs = [r for r in runs if r["seed"] != seed] + [row]
        t = row["test"]
        print(f"seed {seed}  f1 {t['f1']:.3f}  p {t['precision']:.3f}  r {t['recall']:.3f}  auc {t['auc']:.3f}  "
              f"ece {t['ece']:.3f}  ({row['minutes']} min)", flush=True)
        meta = {"encoder": args.encoder, "epochs": args.epochs, "batch_size": args.batch_size, "lr": args.lr,
                "max_length": 128, "task": f"latent hatred implicit_hate vs not_hate, {frac_name.replace('_', '/')} by seed",
                **describe(device)}
        OUT.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps({"meta": meta, "runs": runs}, indent=1))


if __name__ == "__main__":
    main()
