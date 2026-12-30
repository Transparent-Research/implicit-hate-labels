"""Latent Hatred's crowd read through the joint model's full edge reading (NEXT.md "One graph, many readers", item 1;
report/one-graph-many-readers.md, refutation 1).

The 45-column probit query reads the graph as indicators of (target type x carriage) over hostile edges plus the
dimensions, and scores 0.836 AUC against the crowd on the final-assessment split; Opus told who the annotators were
and asked what their majority said scores 0.857 with no labels. Here the same split's crowd labels fit the edge model
of ihl.joint with one shared reader (no raters): every own edge enters through its inventory node, relation phrase,
carriage, valence and target type with a learned weight, beside the 16 dimensions. If the full reading closes the gap
to 0.857, the judge-aware reading was weights on the one graph; if not, something Opus does when it knows the judge is
not a weight on the graph as drawn.

Arms: full edges; hard edges (carriage, valence, type only); no edges (the 16 dimensions). Each fitted from five
initializations on the train split with early stopping on validation, scored alone and as the five-way average, on
the 3,985 test posts every system in final-assessment.md has, paired against the 45-column query and against Opus
predicting the crowd.

    uv run python experiments/lh_edges_query.py --inits 5   -> results/exp5/lh_edges_query.json
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))

import joint_rater_edges as J  # noqa: E402
import opus_direct  # noqa: E402

from ihl import latent  # noqa: E402
from ihl.device import describe, pick_device, seed_everything  # noqa: E402
from ihl.joint import JointModel  # noqa: E402

OUT = ROOT / "results" / "exp5" / "lh_edges_query.json"
PREDS = ROOT / "outputs" / "preds"
ARMS = {"full_edges": {"edge_mode": "full", "use_edges": True}, "hard_edges": {"edge_mode": "carriage", "use_edges": True},
        "no_edges": {"edge_mode": "full", "use_edges": False},
        # the edge network (node embeddings, relation map, categorical map, weight read, dimensions read) started from the MHS
        # joint model's (rater_scalar+comment, seed 0) and trained on at a lower rate: the MHS pool's weights as a prior
        "full_edges_warm": {"edge_mode": "full", "use_edges": True, "warm": True, "lr": 1e-3}}
WARM_FROM = J.JOINT / "rater_scalar+comment_seed0.pt"
WARM_KEYS = ("node.weight", "rel.weight", "cat.weight", "cat.bias", "w.weight", "w.bias", "a.weight", "a.bias")


def lh_data(device):
    dm = torch.load(J.DATA, weights_only=False)
    lh = dm["lh"]
    n = len(lh["ids"])
    data = {"ids": lh["ids"], "x": lh["x"].to(device), "edge_node": lh["edge_node"].to(device), "edge_rel": lh["edge_rel"].to(device),
            "edge_cat": lh["edge_cat"].to(device), "rel": dm["rel"].to(device), "demog": torch.zeros(1, 1, device=device), "nodes": dm["nodes"],
            "y": lh["y"].numpy().astype(int), "text": None}
    return data, n


def fit_arm(arm, data, tr, va, device, init, epochs=60, patience=8, lr=3e-3, batch=1024):
    seed_everything(init)
    cfg = ARMS[arm]
    model = JointModel(n_nodes=len(data["nodes"]), d_rel=J.D_REL, n_cat=data["edge_cat"].shape[-1], d_x=data["x"].shape[1], n_raters=1, d_demog=1,
                       item_levels=[2], hate_item=0, d_h=32, d_z=0, edge_mode=cfg["edge_mode"], use_edges=cfg["use_edges"], rater_bias=False,
                       demographics=False).to(device)
    if cfg.get("warm"):
        state = torch.load(WARM_FROM, map_location=device)
        with torch.no_grad():
            for k in WARM_KEYS:
                dict(model.named_parameters())[k].copy_(state[k])
    opt = torch.optim.Adam(model.parameters(), lr=cfg.get("lr", lr))
    y = torch.as_tensor(data["y"], device=device)
    items = y[:, None]
    weights = torch.ones(1, device=device)
    tr_t, va_t = torch.as_tensor(tr, device=device), torch.as_tensor(va, device=device)
    zero = torch.zeros(1, dtype=torch.long, device=device)

    def nll_of(idx):
        u = model.utility(idx, zero.expand(len(idx)), data)
        total, _ = model.nll(u, items[idx], weights)
        return total

    best, best_state, bad = float("inf"), None, 0
    n_tr = len(tr)
    for ep in range(epochs):
        model.train()
        perm = tr_t[torch.randperm(n_tr, device=device)]
        for s in range(0, n_tr, batch):
            b = perm[s: s + batch]
            loss = nll_of(b).mean() + 1e-4 * sum((p ** 2).sum() for p in model.parameters()) / n_tr
            opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            v = nll_of(va_t).mean().item()
        if v < best - 1e-4:
            best, bad, best_state = v, 0, {k: t.detach().clone() for k, t in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        all_idx = torch.arange(len(data["ids"]), device=device)
        u = model.utility(all_idx, zero.expand(len(all_idx)), data)
        p = model.p_yes(u).cpu().numpy()
    return p, best


def paired_auc(a, b, y, n_boot, rng):
    n = len(y)
    d = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        d.append(roc_auc_score(y[i], a[i]) - roc_auc_score(y[i], b[i]))
    return {"mean": float(roc_auc_score(y, a) - roc_auc_score(y, b)), "lo": float(np.percentile(d, 2.5)), "hi": float(np.percentile(d, 97.5))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inits", type=int, default=5)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--arms", default=",".join(ARMS))
    args = ap.parse_args()
    device = pick_device()
    data, n = lh_data(device)
    ids = np.array(data["ids"]).astype(str)
    y = data["y"]
    df = latent.load_binary()
    assert list(df.id.astype(str)) == list(ids), "the joint data's Latent Hatred order differs from load_binary"
    tr, va, te = latent.split(df.y.to_numpy(), 0)
    z = np.load(PREDS / "lh_pool_seed0.npz", allow_pickle=True)
    assert set(z["ids"].astype(str)) == set(ids[te]), "lh_pool_seed0's test posts differ from latent.split seed 0"
    query45 = pd.Series(z["direct_query_full"], index=z["ids"].astype(str))
    C = opus_direct.records(opus_direct.LH_CROWD_DIR)
    crowd = pd.Series(C.p_crowd.to_numpy(float) / 100, index=C.index.astype(str))
    L = opus_direct.records(opus_direct.LH_DIR)
    direct = pd.Series(L.p_hate.to_numpy(float) / 100, index=L.index.astype(str))
    common = np.array([i for i in ids[te] if i in crowd.index and i in direct.index and i in query45.index])
    pos = pd.Series(np.arange(n), index=ids)
    ci = pos[common].to_numpy()
    yc = y[ci]
    print(f"{len(tr)} train, {len(va)} validation, {len(te)} test posts; {len(common)} common posts (base rate {yc.mean():.3f}); "
          f"{int((data['edge_node'][ci] > 0).sum())} own edges on them", flush=True)
    rng = np.random.default_rng(0)
    out = {"n_common": int(len(common)), "base_rate": float(yc.mean()), "inits": args.inits, **describe(device), "arms": {},
           "reference": {"query45": float(roc_auc_score(yc, query45[common])), "opus_crowd": float(roc_auc_score(yc, crowd[common])),
                         "opus_direct": float(roc_auc_score(yc, direct[common]))}}
    preds = {}
    if OUT.exists():   # a partial rerun (--arms) keeps every earlier arm and comparison
        prev = json.loads(OUT.read_text())
        out = {**prev, **out, "arms": prev.get("arms", {})}
    for arm in args.arms.split(","):
        P, vals = [], []
        for init in range(args.inits):
            p, v = fit_arm(arm, data, tr, va, device, init)
            P.append(p[ci]); vals.append(v)
            print(f"  {arm} init {init}: val nll {v:.4f} test auc {roc_auc_score(yc, p[ci]):.4f}", flush=True)
        P = np.stack(P)
        avg = P.mean(0)
        preds[arm] = avg
        out["arms"][arm] = {"auc_each": [float(roc_auc_score(yc, p)) for p in P], "auc_mean_of_inits": float(np.mean([roc_auc_score(yc, p) for p in P])),
                            "auc_average": float(roc_auc_score(yc, avg)), "macro_f1_average": float(f1_score(yc, (avg >= 0.5).astype(int), average="macro")),
                            "nll_average": float(-np.mean(yc * np.log(np.clip(avg, 1e-6, 1)) + (1 - yc) * np.log(np.clip(1 - avg, 1e-6, 1)))),
                            "val_nll": vals,
                            "vs_query45": paired_auc(avg, query45[common].to_numpy(), yc, args.boot, rng),
                            "vs_opus_crowd": paired_auc(avg, crowd[common].to_numpy(), yc, args.boot, rng)}
        print(f"{arm}: average of {args.inits} inits AUC {out['arms'][arm]['auc_average']:.4f}; against the 45-column query {out['arms'][arm]['vs_query45']}; "
              f"against Opus predicting the crowd {out['arms'][arm]['vs_opus_crowd']}", flush=True)
    for a_, b_ in (("full_edges", "hard_edges"), ("full_edges", "no_edges"), ("full_edges_warm", "full_edges"), ("full_edges_warm", "hard_edges")):
        if a_ in preds and b_ in preds:
            out[f"{a_}_vs_{b_}"] = paired_auc(preds[a_], preds[b_], yc, args.boot, rng)
    for arm, p in preds.items():
        np.save(PREDS / f"lh_edges_query_{arm}.npy", np.column_stack([ci, p]))
    if "full_edges" not in preds:
        OUT.write_text(json.dumps(out, indent=1)); print(json.dumps({k: v for k, v in out.items() if k != "arms"}, indent=1)); return
    # the full reading beside the crowd prediction: does it add to what Opus knows of the judge? a logistic stack by cross-validation
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import KFold
    from scipy.special import logit
    X = np.column_stack([logit(np.clip(preds["full_edges"], 1e-4, 1 - 1e-4)), logit(np.clip(crowd[common].to_numpy(), 1e-4, 1 - 1e-4))])
    stack = np.zeros(len(yc))
    for tr_i, te_i in KFold(5, shuffle=True, random_state=0).split(X):
        stack[te_i] = LogisticRegression(C=10.0).fit(X[tr_i], yc[tr_i]).predict_proba(X[te_i])[:, 1]
    out["stack_full_edges_plus_opus_crowd"] = {"auc": float(roc_auc_score(yc, stack)), "vs_opus_crowd": paired_auc(stack, crowd[common].to_numpy(), yc, args.boot, rng)}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "arms"}, indent=1))


if __name__ == "__main__":
    main()
