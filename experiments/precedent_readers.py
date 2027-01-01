"""Readers over flat item features, from shared to independent (NEXT.md "The paper and its positioning", item 1c).

Oesterling et al. (FAccT 2026) fit an independent logistic reader per annotator over flat LLM-mined concepts; the
random-weights LLTM (Rijmen and De Boeck 2002) pools the weights and gives each person a full-rank deviation; the
joint model gives each rater a threshold and one axis. Here all of them read the same features, the 45 graph columns
of ihl.graph_features (no edge embeddings), so the only thing that changes between arms is the reader:

    pooled        logit = c + w . f
    threshold     logit = c + w . f + b_j
    axis          logit = c + w . f + z_j (v . f) + b_j                 (rank one: the joint model's form over flat features)
    rwlltm        logit = c + (w + D_j) . f + b_j                        (pooled weights, each worker's own deviation)
    independent   logit = c_j + W_j . f                                  (each worker alone, as Oesterling et al.)

Each penalty is chosen on validation, averaged over the seeds' splits, from a grid. The joint model's saved checkpoints
(experiments/joint_wikitalk.py: the graph with its edges, a threshold, one axis and a comment draw) are scored on the
same test votes, each vote alone. Votes are scored by worker depth (training ratings) because the question is at
what depth, if any, independent readers overtake one axis.

    uv run python experiments/precedent_readers.py fit --task attack
    uv run python experiments/precedent_readers.py report --task attack
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

import joint_rater_edges as J  # noqa: E402
import joint_wikitalk as W  # noqa: E402

OUT = ROOT / "results" / "exp5" / "precedent_readers.json"
SEEDS_OUT = ROOT / "outputs" / "exp5" / "precedent_readers_seeds.json"  # per-vote test NLLs (too large for results/)
ARMS = ("pooled", "threshold", "axis", "rwlltm", "independent")
GRID = (0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0)
JOINT_ARMS = ("rater_scalar+comment", "rater_threshold+comment", "no_rater+comment")
DEPTH = (0, 50, 200, 500, 10 ** 9)


def flat_features(d) -> np.ndarray:
    """The 45 graph columns of each comment in the task's order, standardized on all comments (no labels used)."""
    F, _ = W.graphs()
    F = F.reindex(d["ids"])
    assert not F.isna().any().any(), "a comment without a graph"
    X = F.to_numpy(np.float64)
    sd = X.std(0)
    return ((X - X.mean(0)) / np.where(sd > 0, sd, 1.0)).astype(np.float32)


class Reader(torch.nn.Module):
    def __init__(self, arm: str, p: int, R: int):
        super().__init__()
        self.arm = arm
        self.c = torch.nn.Parameter(torch.zeros(1))
        if arm != "independent":
            self.w = torch.nn.Parameter(torch.zeros(p))
        if arm in ("threshold", "axis", "rwlltm"):
            self.b = torch.nn.Parameter(torch.zeros(R))
        if arm == "axis":
            self.z = torch.nn.Parameter(0.1 * torch.randn(R))
            self.v = torch.nn.Parameter(0.1 * torch.randn(p))
        if arm == "rwlltm":
            self.D = torch.nn.Parameter(torch.zeros(R, p))
        if arm == "independent":
            self.W = torch.nn.Parameter(torch.zeros(R, p))
            self.cj = torch.nn.Parameter(torch.zeros(R))

    def forward(self, f: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
        if self.arm == "independent":
            return self.c + self.cj[r] + (self.W[r] * f).sum(1)
        out = self.c + f @ self.w
        if self.arm in ("threshold", "axis", "rwlltm"):
            out = out + self.b[r]
        if self.arm == "axis":
            out = out + self.z[r] * (f @ self.v)
        if self.arm == "rwlltm":
            out = out + (self.D[r] * f).sum(1)
        return out

    def penalty(self, lam: float) -> torch.Tensor:
        """The rater terms are shrunk with lam; the pooled weights carry a small fixed ridge."""
        pen = 1e-3 * (self.w ** 2).sum() if self.arm != "independent" else 0.0
        for name in ("b", "z", "D", "W", "cj"):
            if hasattr(self, name):
                pen = pen + lam * (getattr(self, name) ** 2).sum()
        if self.arm == "axis":
            pen = pen + 1e-3 * (self.v ** 2).sum()
        return pen


def fit_reader(arm, lam, f, r, y, R, seed, iters=300):
    torch.manual_seed(seed)
    model = Reader(arm, f.shape[1], R)
    opt = torch.optim.LBFGS(model.parameters(), lr=1.0, max_iter=iters, history_size=20, line_search_fn="strong_wolfe")
    n = len(y)

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(model(f, r), y) + 0.5 * model.penalty(lam) / n
        loss.backward()
        return loss

    opt.step(closure)
    return model


def vote_nll(p, y):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def joint_p(d, name, seed, idx, task, device):
    """Each vote alone under a saved joint checkpoint: P(yes) averaged over the comment's draw."""
    path = W.WORK / f"{task}_{name}_seed{seed}.pt"
    if not path.exists():
        return None
    model, _, dm = J.load_checkpoint(path, d, device)
    model.eval()
    ii = torch.as_tensor(idx, device=device)
    out = []
    with torch.no_grad():
        for s in range(0, len(ii), 16384):
            b = ii[s: s + 16384]
            ci = dm["rating_c"][b]
            u = model.utility(ci, dm["rating_r"][b], dm)
            out.append(model.p_yes(u, model.comment_s(ci, dm)).cpu().numpy())
    return np.concatenate(out)


def cmd_fit(args):
    torch.set_num_threads(args.threads)
    device = torch.device("cpu")
    d = W.load_data(args.task, device)
    F = torch.as_tensor(flat_features(d))
    rc, rr = d["rating_c"].numpy(), d["rating_r"].numpy()
    y_all = (d["items"][:, 0] >= d["yes_from"]).float().numpy()
    R = len(d["rater_ids"])
    seeds = range(args.seeds)
    splits = {s: J.rating_splits(d, s) for s in seeds}
    sel = lambda ix: (F[rc[ix]], torch.as_tensor(rr[ix]), torch.as_tensor(y_all[ix]))  # noqa: E731
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    task = res.setdefault(args.task, {"val": {}, "choice": {}})
    store = json.loads(SEEDS_OUT.read_text()) if SEEDS_OUT.exists() else {}
    seed_rows = store.setdefault(args.task, {})
    for arm in ARMS:
        grid = (0.0,) if arm == "pooled" else GRID
        for lam in grid:
            key = f"{arm}@{lam}"
            if key in task["val"] and not args.force:
                continue
            vals = []
            for s in seeds:
                sp = splits[s]
                m = fit_reader(arm, lam, *sel(sp["tr"]), R, s)
                fv, rv, yv = sel(sp["va"])
                with torch.no_grad():
                    vals.append(float(vote_nll(torch.sigmoid(m(fv, rv)).numpy(), yv.numpy()).mean()))
            task["val"][key] = {"mean": float(np.mean(vals)), "per_seed": vals}
            print(f"{args.task} {arm} lam {lam}: val {np.mean(vals):.4f}", flush=True)
            OUT.write_text(json.dumps(res, indent=1))
        task["choice"][arm] = min(grid, key=lambda v: task["val"][f"{arm}@{v}"]["mean"])
    # test: every arm at its chosen penalty, and the joint checkpoints, per test vote
    for s in seeds:
        sp = splits[s]
        te = sp["te"]
        depth = np.bincount(rr[sp["tr"]], minlength=R)[rr[te]]
        rows = {"comment": rc[te].tolist(), "rater": rr[te].tolist(), "depth": depth.tolist(), "y": y_all[te].tolist(), "nll": {}}
        for arm in ARMS:
            m = fit_reader(arm, task["choice"][arm], *sel(sp["tr"]), R, s)
            ft, rt, yt = sel(te)
            with torch.no_grad():
                rows["nll"][arm] = vote_nll(torch.sigmoid(m(ft, rt)).numpy(), yt.numpy()).tolist()
        for name in JOINT_ARMS:
            p = joint_p(d, name, s, te, args.task, device)
            if p is not None:
                rows["nll"]["joint " + name] = vote_nll(p, y_all[te]).tolist()
        seed_rows[str(s)] = rows
        print(f"{args.task} seed {s}: " + " ".join(f"{k} {np.mean(v):.4f}" for k, v in rows["nll"].items()), flush=True)
        SEEDS_OUT.parent.mkdir(parents=True, exist_ok=True)
        SEEDS_OUT.write_text(json.dumps(store))
        OUT.write_text(json.dumps(res, indent=1))


def cmd_report(args):
    res = json.loads(OUT.read_text())[args.task]
    seed_rows = json.loads(SEEDS_OUT.read_text())[args.task]
    ref = args.ref
    bins = list(zip(DEPTH[:-1], DEPTH[1:]))
    table, paired = {}, {}
    for s, rows in seed_rows.items():
        df = pd.DataFrame({"comment": rows["comment"], "depth": rows["depth"], **rows["nll"]})
        df["bin"] = pd.cut(df.depth, [b[0] for b in bins] + [bins[-1][1]], right=False, labels=[f"{a}-{b}" if b < 10 ** 9 else f"{a}+" for a, b in bins])
        for arm in rows["nll"]:
            table.setdefault(arm, {}).setdefault("all", []).append(float(df[arm].mean()))
            for b, g in df.groupby("bin", observed=True):
                table[arm].setdefault(str(b), []).append(float(g[arm].mean()))
            if arm != ref and ref in rows["nll"]:
                paired.setdefault(arm, []).append((df[arm] - df[ref]).groupby(df.comment).mean())
    out = {"choice": res["choice"], "ref": ref, "nll": {a: {b: float(np.mean(v)) for b, v in t.items()} for a, t in table.items()},
           "votes_per_bin": {}, "paired_vs_ref": {a: J.pooled_paired_ci(v) for a, v in paired.items()}}
    df0 = pd.DataFrame({"depth": seed_rows["0"]["depth"]})
    for a, b in bins:
        out["votes_per_bin"][f"{a}-{b}" if b < 10 ** 9 else f"{a}+"] = int(((df0.depth >= a) & (df0.depth < b)).sum())
    full = json.loads(OUT.read_text())
    full.setdefault("reports", {})[args.task] = out
    OUT.write_text(json.dumps(full, indent=1))
    cols = ["all"] + list(out["votes_per_bin"])
    print(f"{'arm':34}" + "".join(f"{c:>11}" for c in cols))
    print(f"{'votes (seed 0)':34}" + f"{'':>11}" + "".join(f"{out['votes_per_bin'][c]:>11}" for c in cols[1:]))
    for a, t in sorted(out["nll"].items(), key=lambda kv: kv[1]["all"]):
        print(f"{a:34}" + "".join(f"{t.get(c, float('nan')):>11.4f}" for c in cols))
    print(f"\npaired against {ref} (per comment, pooled over seeds):")
    for a, ci in out["paired_vs_ref"].items():
        print(f"  {a:32} {ci}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("fit"); p.add_argument("--task", default="attack", choices=list(W.TASK_CORPUS)); p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--threads", type=int, default=4); p.add_argument("--force", action="store_true"); p.set_defaults(fn=cmd_fit)
    p = sub.add_parser("report"); p.add_argument("--task", default="attack", choices=list(W.TASK_CORPUS))
    p.add_argument("--ref", default="joint rater_scalar+comment"); p.set_defaults(fn=cmd_report)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
