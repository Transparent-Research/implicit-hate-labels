"""The fine-tuned backbone as the joint model's text residual (NEXT.md "One graph, many readers", item 1).

The backbone fine-tuned on the votes alone (graph_heads.py's control: ModernBERT-large from layer 14, mean-pooled text
residual through the joint rater model, no graph) reaches 0.362 nats per vote; the joint model with Opus's edges and a
frozen text residual 0.358. Here the fine-tuned backbone's own residual (its mean-pooled final state per comment, one
inference pass per seed with the saved control model) replaces the frozen embedding in the joint model, beside Opus's
edges and the dimensions. If the edges still add beside a residual that was trained on the votes, the graph beats the
fine-tune and explains it; if not, it matches it with every rating explained by named edges.

  encode    the five control models over every comment -> outputs/graph_heads/control_text_seed<k>.npy
  fit       per seed: ft_text+comment (edges + dimensions + the fine-tuned residual, one rater axis, comment effect) and
            ft_text_only+comment (the fine-tuned residual alone, no edges, no dimensions), CPU or GPU, a few minutes each
  compare   paired over test comments against the control itself (its saved per-comment NLL) and against the joint model
            with the frozen residual (rater_scalar+text+comment)

    HF_HUB_OFFLINE=1 uv run python experiments/finetune_residual.py encode
    uv run python experiments/finetune_residual.py fit --seeds 5
    uv run python experiments/finetune_residual.py compare          -> results/exp5/finetune_residual.json
"""

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("TORCH_DISABLE_NATIVE_JIT", "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))

import joint_rater_edges as J  # noqa: E402
from ihl.device import autocast_dtype, describe, pick_device  # noqa: E402

GH = ROOT / "outputs" / "graph_heads"
OUT = ROOT / "results" / "exp5" / "finetune_residual.json"
CONFIGS = {"ft_text+comment": {"d_z": 1, "text": True, "comment_effect": "graph"},
           "ft_text_only+comment": {"d_z": 1, "use_edges": False, "text": True, "comment_effect": "global", "zero_x": True}}


def text_path(seed):
    return GH / f"control_text_seed{seed}.npy"


def cmd_encode(args):
    import graph_heads as GHm
    device = pick_device()
    d, T, P = GHm.load_data(device)
    dtype = autocast_dtype(device)
    for seed in range(args.seeds):
        if text_path(seed).exists() and not args.force:
            print(f"seed {seed}: encoded"); continue
        rec = json.loads((GH / f"control_seed{seed}.json").read_text())
        cfg = rec["cfg"]
        layers = [int(x) for x in cfg["layers"].split(",")]
        model = GHm.GraphHeadsModel(cfg, d, device, cfg["train_from"], layers, rec["node_classes"], P["E"].shape[1])
        model.load_state_dict(torch.load(GH / f"control_seed{seed}.pt", map_location=device))
        enc = GHm.encode_all(model, T, np.arange(len(d["ids"])), device, dtype, bs=args.bs)
        X = enc["text"].cpu().numpy().astype(np.float32)
        np.save(text_path(seed), X)
        print(f"seed {seed}: {X.shape} fine-tuned residuals written; row norm median {np.median(np.linalg.norm(X, axis=1)):.2f}", flush=True)
        del model
        torch.cuda.empty_cache()


def data_with(d, seed, device):
    X = torch.as_tensor(np.load(text_path(seed)), device=device)
    assert X.shape[0] == len(d["ids"])
    return {**d, "text": X}


def cmd_fit(args):
    device = pick_device()
    d = J.load_data(device)
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    res.setdefault("runs", [])
    res["meta"] = {"protocol": "70/10/20 by comment (ihl.mhs.split), test comments with 3+ raters; text residual = the control backbone of graph_heads.py "
                              "(fine-tuned on the votes of the same seed's training split), mean-pooled final state", **describe(device)}
    for name in args.configs.split(","):
        cfg = {**J.DEFAULTS, **CONFIGS[name]}
        for seed in range(args.seeds):
            if any(r["config"] == name and r["seed"] == seed for r in res["runs"]) and not args.force:
                print(f"{name} seed {seed}: done"); continue
            dd = data_with(d, seed, device)
            model, r, sp = J.fit(cfg, dd, seed, device, lr=cfg["lr"], verbose=args.verbose)
            t = r["test"]
            print(f"{name} seed {seed}: val {r['val']['vote_nll_per_rating']:.4f} test vote nll {t['vote_nll']:.4f} (each alone {t['vote_nll_marginal']:.4f}) "
                  f"auc {t['rating_auc']:.4f} epoch {r['best_epoch']} ({r['minutes']} min)", flush=True)
            weights = J.item_weights(cfg, device, d["items"].shape[1])
            with torch.no_grad():
                g = J.grouped_eval(model, J.zero_x(dd) if cfg.get("zero_x") else dd, sp["te"], weights)
            np.savez(J.JOINT / f"{name}_seed{seed}_percomment.npz", comments=g["comments"], vote=g["vote"] / g["counts"])
            res["runs"] = [x for x in res["runs"] if not (x["config"] == name and x["seed"] == seed)] + [{"config": name, "seed": seed, "cfg": cfg, **r}]
            OUT.parent.mkdir(parents=True, exist_ok=True)
            OUT.write_text(json.dumps(res, indent=1))
            if args.save:
                J.save_checkpoint(model, cfg, J.JOINT / f"{name}_seed{seed}.pt")


def per_comment_of(name, seed, d, device):
    """Per test comment vote NLL (votes together) of a fitted model: a saved table, or the saved checkpoint evaluated."""
    npz = J.JOINT / f"{name}_seed{seed}_percomment.npz"
    if npz.exists():
        z = np.load(npz)
        return pd.Series(z["vote"], index=z["comments"])
    if name == "control":
        z = np.load(GH / f"control_seed{seed}.npz")
        return pd.Series(z["vote"], index=z["comments"])
    dd = data_with(d, seed, device) if name.startswith("ft_") else d   # the features the arm was fitted on
    model, cfg, _ = J.load_checkpoint(J.JOINT / f"{name}_seed{seed}.pt", dd, device)
    if cfg.get("zero_x"):
        dd = J.zero_x(dd)
    sp = J.rating_splits(dd, seed)
    weights = J.item_weights(cfg, device, dd["items"].shape[1])
    with torch.no_grad():
        g = J.grouped_eval(model, dd, sp["te"], weights)
    return pd.Series(g["vote"] / g["counts"], index=g["comments"])


def paired(a, b, seeds, n_boot=2000, seed=0):
    """Mean difference a - b paired over test comments, pooled over seeds (resampling within seed), with the per-seed means."""
    rng = np.random.default_rng(seed)
    per_seed, pooled = [], []
    for s in seeds:
        x = (a[s] - b[s]).dropna().to_numpy()
        per_seed.append(float(x.mean()))
        pooled.append(x)
    boots = [np.mean(np.concatenate([x[rng.integers(0, len(x), len(x))] for x in pooled])) for _ in range(n_boot)]
    allx = np.concatenate(pooled)
    return {"mean": float(allx.mean()), "lo": float(np.percentile(boots, 2.5)), "hi": float(np.percentile(boots, 97.5)), "per_seed": per_seed}


def cmd_compare(args):
    device = pick_device()
    d = J.load_data(device)
    res = json.loads(OUT.read_text())
    seeds = sorted({r["seed"] for r in res["runs"] if r["config"] == "ft_text+comment"})
    names = ["ft_text+comment", "ft_text_only+comment", "control", "rater_scalar+text+comment", "rater_scalar+comment"]
    pc = {n: {s: per_comment_of(n, s, d, device) for s in seeds} for n in names}
    for n in names:
        for s in seeds:
            pc[n][s] = pc[n][s].reindex(pc["ft_text+comment"][s].index)
    out = {"seeds": seeds, "means": {n: {"mean": float(np.mean([pc[n][s].mean() for s in seeds])), "sd": float(np.std([pc[n][s].mean() for s in seeds]))} for n in names},
           "paired": {"ft_text+comment vs control": paired(pc["ft_text+comment"], pc["control"], seeds),
                      "ft_text+comment vs ft_text_only+comment": paired(pc["ft_text+comment"], pc["ft_text_only+comment"], seeds),
                      "ft_text+comment vs rater_scalar+text+comment (frozen residual)": paired(pc["ft_text+comment"], pc["rater_scalar+text+comment"], seeds),
                      "ft_text_only+comment vs control": paired(pc["ft_text_only+comment"], pc["control"], seeds),
                      "rater_scalar+text+comment vs control": paired(pc["rater_scalar+text+comment"], pc["control"], seeds)}}
    res["compare"] = out
    OUT.write_text(json.dumps(res, indent=1))
    print(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("encode"); p.add_argument("--seeds", type=int, default=5); p.add_argument("--bs", type=int, default=64); p.add_argument("--force", action="store_true"); p.set_defaults(fn=cmd_encode)
    p = sub.add_parser("fit"); p.add_argument("--configs", default="ft_text+comment,ft_text_only+comment"); p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--force", action="store_true"); p.add_argument("--verbose", action="store_true"); p.add_argument("--save", action="store_true"); p.set_defaults(fn=cmd_fit)
    p = sub.add_parser("compare"); p.set_defaults(fn=cmd_compare)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
