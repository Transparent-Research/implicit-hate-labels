"""Edge-set models fitted on Latent Hatred's crowd labels (experiments 1 and 3 of NEXT.md's relation-embeddings plan).

No earlier model learns a weight per edge from Latent Hatred's labels: the crowd query reads the 45 columns. Here the
crowd's verdict is a probit of u = a . x + sum_e w(h_e) + b (ihl.edgeset.EdgeSetProbit), x the 16 non-edge graph
features, h_e the edge's embedding from ihl.edgeset.EdgeEncoder over the post's edges (experiments/edge_data.py). The
configurations add one part at a time:

  types              carriage, valence, target type and source only: a weight per kind of edge, every edge counted
  own_full           + the target node and the relation phrase, own edges only (the MHS joint model's encoder)
  full               the same over every edge, quoted speakers' included
  canon              + the canonical relation and its family (relation_inventory.py)
  canon_only         node + canonical relation, no phrase embedding
  canon_bilinear     canon + the factorized relation x target term
  context            full + two attention layers over the post's edges and a post token
  canon_bilinear_context
  canon_aux, canon_bilinear_aux   with the stage-2 implicit category of train implicit posts as an auxiliary head

Fitted per seed of the 80/10/10 protocol (graph_benchmark.py) on the graphed train posts, early stopping on the
validation NLL; scored on the graphed test posts against the 45-column probit and XGBoost, alone and stacked with the
cached fine-tune (stack_lib: a probit on the parts' logits fitted on validation posts). Writes
results/exp6/edge_set_lh.json and outputs/preds/edge_set_lh_seed<k>.npz (ids, no text).

    uv run python experiments/edge_set_lh.py [--configs types,own_full,full,context] [--seeds 3]
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import edge_data  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy.stats import norm  # noqa: E402
from stack_lib import PREDS, combine, corpus, pairs, print_pairs, print_part, probit_all, scores, splits, summarize, summarize_pairs, text_preds, xgb_all  # noqa: E402,E501

from ihl.device import describe, pick_device, seed_everything  # noqa: E402
from ihl.edgeset import EdgeEncoder, EdgeSetProbit, probit_nll  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "exp6" / "edge_set_lh.json"

CONFIGS = {
    "types": {"use_node": False, "use_phrase": False},
    "own_full": {"own_only": True},
    "full": {},
    "canon": {"use_canon": True},
    "canon_only": {"use_canon": True, "use_phrase": False},
    "canon_bilinear": {"use_canon": True, "bilinear": 16},
    "context": {"context": 2},
    "canon_bilinear_context": {"use_canon": True, "bilinear": 16, "context": 2},
    # the stage-2 implicit category (train implicit posts only) as an auxiliary head beside the crowd's verdict
    "canon_aux": {"use_canon": True, "aux": 0.3},
    "canon_bilinear_aux": {"use_canon": True, "bilinear": 16, "aux": 0.3},
    # selection on seed-0 validation NLL: the read of the non-edge features and the regularization
    "full_x0": {"x_hidden": 0},
    "full_x_d16": {"x_hidden": 64, "d_h": 16},
    "full_x_drop3": {"x_hidden": 64, "dropout": 0.3},
    "full_x_wd1": {"x_hidden": 64, "wd": 0.1},
    "types_x0": {"use_node": False, "use_phrase": False, "x_hidden": 0},
}
DEFAULTS = {"use_node": True, "use_phrase": True, "use_canon": False, "bilinear": 0, "context": 0, "own_only": False, "d_h": 32,
            "lr": 2e-3, "wd": 0.01, "batch": 256, "epochs": 80, "patience": 10, "dropout": 0.1, "x_hidden": 64, "aux": 0.0}


def x_features(X, feats, tr):
    cols = [k for k, f in enumerate(feats) if not f.startswith("edge:") and f != "n_hostile_edges"]
    x = np.nan_to_num(X[:, cols])
    mu, sd = x[tr].mean(0), x[tr].std(0) + 1e-6
    return ((x - mu) / sd).astype(np.float32), [feats[k] for k in cols]


def to_device(T, x, Zrel, device):
    t = {k: torch.as_tensor(T[k], device=device) for k in ("node", "rel", "canon", "family", "cat", "struct", "mask")}
    t["x"] = torch.as_tensor(x, device=device)
    t["Z"] = torch.as_tensor(Zrel, device=device)
    return t


def batch_of(t, idx):
    b = {k: t[k][idx] for k in ("node", "rel", "canon", "family", "cat", "struct", "mask", "x")}
    b["relv"] = t["Z"][t["rel"][idx]]
    return b


STAGE2 = ("white_grievance", "incitement", "stereotypical", "inferiority", "irony", "threatening", "other")


def stage2_labels(ids):
    """The stage-2 implicit class of each post (-1 where it has none)."""
    from ihl import latent
    s2 = latent.load_stage2()
    return np.array([STAGE2.index(s2[i]) if i in s2.index and s2[i] in STAGE2 else -1 for i in ids])


def build(cfg, n_nodes, n_canon, n_family, d_x, canon_init=None):
    enc = EdgeEncoder(n_nodes=n_nodes, d_rel=edge_data.D_REL, n_canon=n_canon, n_family=n_family, d_h=cfg["d_h"],
                      use_node=cfg["use_node"], use_phrase=cfg["use_phrase"], use_canon=cfg["use_canon"], bilinear=cfg["bilinear"],
                      context=cfg["context"], d_x=d_x if cfg["context"] else 0, dropout=cfg["dropout"], canon_init=canon_init)
    return EdgeSetProbit(enc, d_x, cfg["d_h"], x_hidden=cfg["x_hidden"], n_aux=len(STAGE2) if cfg["aux"] else 0)


@torch.no_grad()
def predict(model, t, idx, chunk=4096):
    model.eval()
    out = []
    for s in range(0, len(idx), chunk):
        out.append(model(batch_of(t, idx[s: s + chunk]))["u"])
    return torch.cat(out)


def fit(cfg, t, y, tr, va, seed, sizes, canon_init=None, verbose=False, aux_y=None):
    seed_everything(seed)
    device = t["x"].device
    model = build(cfg, *sizes, t["x"].shape[1], canon_init).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    yt = torch.as_tensor(y, dtype=torch.float32, device=device)
    tr_t, va_t = torch.as_tensor(tr, device=device), torch.as_tensor(va, device=device)
    best, best_state, bad, best_ep = float("inf"), None, 0, -1
    for ep in range(cfg["epochs"]):
        model.train()
        perm = tr_t[torch.randperm(len(tr_t), device=device)]
        for s in range(0, len(perm), cfg["batch"]):
            b = perm[s: s + cfg["batch"]]
            out = model(batch_of(t, b))
            loss = probit_nll(out["u"], yt[b]).mean()
            if cfg["aux"]:
                a = aux_y[b]
                if (a >= 0).any():
                    loss = loss + cfg["aux"] * torch.nn.functional.cross_entropy(out["aux"][a >= 0], a[a >= 0])
            opt.zero_grad(); loss.backward(); opt.step()
        v = probit_nll(predict(model, t, va_t), yt[va_t]).mean().item()
        if verbose:
            print(f"    epoch {ep} val nll {v:.4f}", flush=True)
        if v < best - 1e-4:
            best, bad, best_ep = v, 0, ep
            best_state = {k: p.detach().clone() for k, p in model.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg["patience"]:
                break
    model.load_state_dict(best_state)
    return model, {"best_epoch": best_ep, "val_nll": best}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", default="types,own_full,full,context")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    device = pick_device()
    xdev = "cuda" if device.type == "cuda" else "cpu"
    configs = args.configs.split(",")
    df, Xh, feats, has_graph = corpus()
    y = df.y.to_numpy()
    ids = df.id.astype(str).tolist()
    _, Z = edge_data.phrases()
    rels, fams, _, _, gloss = edge_data.canon_tables()
    if any(CONFIGS[c].get("use_canon") for c in configs) and not rels:
        raise SystemExit("no relation inventory yet: run relation_inventory.py export first")
    canon_init = None
    if rels:
        from ihl.embed import embed
        G = embed(gloss, max_length=64)
        canon_init = torch.as_tensor((G - G.mean(0)) / (G.std(0) + 1e-6), dtype=torch.float32)
    sizes = (len(edge_data.nodes()), len(rels), len(fams))
    tabs = {own: edge_data.tables("lh", ids, own_only=own) for own in {CONFIGS[c].get("own_only", False) for c in configs}}
    for own, T in tabs.items():
        print(f"edge tables (own_only={own}): {json.dumps(edge_data.describe_tables(T))}", flush=True)
    runs = []
    for seed in range(args.seeds):
        t0 = time.time()
        tr, va, te = splits(y, seed)
        trg, vag, teg = tr[has_graph[tr]], va[has_graph[va]], te[has_graph[te]]
        x, x_cols = x_features(Xh, feats, trg)
        p_text = text_preds(seed)
        models = {"text": p_text}
        models["graph_probit"], _, _ = probit_all(Xh[trg], y[trg], Xh)
        models["graph_xgb"], _ = xgb_all(Xh[trg], y[trg], Xh[vag], y[vag], Xh, seed, xdev)
        weights = {}
        models["stack"], weights["stack"] = combine([p_text, models["graph_xgb"]], vag, y)
        pair_list, fits = [], {}
        all_idx = torch.arange(len(df), device=device)
        for c in configs:
            cfg = {**DEFAULTS, **CONFIGS[c]}
            t = to_device(tabs[cfg["own_only"]], x, Z, device)
            aux_y = None
            if cfg["aux"]:   # train posts only: the test posts' categories are never read
                a = stage2_labels(ids)
                a[np.setdiff1d(np.arange(len(a)), trg)] = -1
                aux_y = torch.as_tensor(a, device=device)
            model, info = fit(cfg, t, y, trg, vag, seed, sizes, canon_init if cfg["use_canon"] else None, aux_y=aux_y)
            u = predict(model, t, all_idx).cpu().numpy()
            models[c] = norm.cdf(u)
            models[f"stack_{c}"], weights[f"stack_{c}"] = combine([p_text, models[c]], vag, y)
            models[f"stack3_{c}"], weights[f"stack3_{c}"] = combine([p_text, models["graph_xgb"], models[c]], vag, y)
            fits[c] = {**info, "params": int(sum(p.numel() for p in model.parameters()))}
            pair_list += [("graph_probit", c), ("graph_xgb", c), ("stack", f"stack_{c}"), ("stack", f"stack3_{c}")]
            print(f"  seed {seed} {c:24} best epoch {info['best_epoch']:3d} val nll {info['val_nll']:.4f} "
                  f"test auc {scores({c: models[c]}, teg, y)[c]['auc']:.4f}", flush=True)
            del model, t
            torch.cuda.empty_cache() if device.type == "cuda" else None
        run = {"seed": seed, "n": {"train_graphed": int(len(trg)), "val_graphed": int(len(vag)), "test_graphed": int(len(teg))},
               "x_cols": x_cols, "fits": fits, "graphed_test": scores(models, teg, y), "paired_bootstrap_graphed": pairs(models, pair_list, teg, y),
               "combiner_weights": weights, "minutes": round((time.time() - t0) / 60, 1)}
        runs.append(run)
        for k, d in run["paired_bootstrap_graphed"].items():
            print(f"  {k:36} auc {d['auc']['mean']:+.4f} [{d['auc']['lo']:+.4f}, {d['auc']['hi']:+.4f}]  nll {d['nll']['mean']:+.4f}", flush=True)
        np.savez(PREDS / f"edge_set_lh_seed{seed}.npz", ids=df.id.to_numpy()[te], y=y[te], **{k: p[te] for k, p in models.items()})
    summary, psum = summarize(runs, "graphed_test"), summarize_pairs(runs, "paired_bootstrap_graphed")
    out = {"protocol": "Latent Hatred implicit_hate vs not_hate, 80/10/10 by seed (graph_benchmark.py); edge-set probit "
                       "(ihl.edgeset) fitted on the graphed train posts, early stopping on validation NLL",
           "configs": {c: {**DEFAULTS, **CONFIGS[c]} for c in configs}, **describe(device), "summary": summary, "paired": psum, "runs": runs}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1))
    print_part("graphed test", summary)
    print_pairs("graphed test", psum)


if __name__ == "__main__":
    main()
