"""Explanations that can be wrong (NEXT.md "One graph, many readers", item 4; report/explanations.md).

A rater's utility in the joint model (ihl.joint) is a sum over the comment's edges, so the gap between two raters'
predicted votes splits exactly into per-edge terms, an axis term and a threshold difference. That decomposition is
an identity of the model; this script tests whether it is also a finding.

  bootstrap   B refits of the one-axis model with the comment effect (rater_scalar+comment, seed 0) on bootstrap
              resamples of the training comments; each replicate's edge weights, loadings, rater positions and the
              other terms of u for every comment and rater -> outputs/joint/boot_seed<seed>/rep<b>.npz
  intervals   from the replicates: an interval on every edge's pool weight and on every term of the figure's
              decomposition; how many per-edge explanations of a rater pair's gap keep their sign and rank
  pairs       observational counterfactuals, no new labels: pairs of comments whose graphs differ by one edge (the
              same inventory nodes, one edge's carriage or valence changed; or one edge added), both held out on a
              seed. The model predicts how the vote shares differ, and how much of that is the differing edge; the
              raters who rated them say how they did. Against the same model without edges, text alone, and edges
              beside the text residual.

    uv run python experiments/explanations.py bootstrap --reps 20
    uv run python experiments/explanations.py intervals
    uv run python experiments/explanations.py pairs --seeds 5
    -> results/exp5/explanations.json
"""

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr, spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))

import joint_rater_edges as J  # noqa: E402
from ihl.device import describe, pick_device  # noqa: E402
from ihl.joint import cuts_from  # noqa: E402

OUT = ROOT / "results" / "exp5" / "explanations.json"


def boot_dir(seed):
    """The replicates of one split seed: a resample and its intervals never mix seeds."""
    return J.JOINT / f"boot_seed{seed}"
FIGURE = ROOT / "results" / "exp5" / "one_graph_figure.json"
CONFIG = "rater_scalar+comment"
CARRIAGE = ["stated", "implied_none", "implied_plausible", "implied_high"]
VALENCE = ["hostile", "supportive", "neutral"]


def load(path=OUT):
    return json.loads(path.read_text()) if path.exists() else {}


def save(res, path=OUT):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(res, indent=1, default=float))


# ------------------------------------------------------------------------------------------------------- terms

@torch.no_grad()
def terms(model, d):
    """Every additive piece of u for every comment and rater, from which any rating's utility is rebuilt:
    w (N, E) edge weights, Mh (N, E) axis loadings, mask (N, E), ax (N,) a . x, Nx (N,) the axis read of x,
    s (N,) the draw's sd, z (R,), b (R,), cut (2,) the hate item's cutpoints; u_ij = ax_i + sum_e mask w exp(z_j Mh) + z_j Nx_i + b_j."""
    model.eval()
    N, R = len(d["ids"]), len(d["rater_ids"])
    dev = d["x"].device
    cc = torch.arange(N, device=dev)
    h, mask = model.edges(cc, d)
    w = model.w(h).squeeze(-1)
    Mh = model.M(h).squeeze(-1)
    x = d["x"]
    rr = torch.arange(R, device=dev)
    return {"w": w.cpu().numpy(), "Mh": Mh.cpu().numpy(), "mask": mask.cpu().numpy(), "ax": model.a(x).squeeze(-1).cpu().numpy(),
            "Nx": model.N(x).squeeze(-1).cpu().numpy(), "s": model.comment_s(cc, d).cpu().numpy(),
            "z": model.rater_z(rr, d["demog"])[:, 0].cpu().numpy(), "b": model.rater_b(rr, d["demog"]).cpu().numpy(),
            "cut": cuts_from(model.theta[model.hate_item]).cpu().numpy()}


def edge_terms(T, c, r):
    """(E,) per-edge terms of u for comment c and rater r under the terms T."""
    f = np.exp(np.clip(T["z"][r] * T["Mh"][c], -3, 3))
    return T["mask"][c] * T["w"][c] * f


def u_of(T, c, r):
    return T["ax"][c] + edge_terms(T, c, r).sum() + T["z"][r] * T["Nx"][c] + T["b"][r]


def p_yes(T, u, c, gh=20):
    """P(hate) at utility u for comment c, averaged over its draw (Gauss-Hermite, as the model)."""
    from scipy.special import ndtr
    x, w = np.polynomial.hermite.hermgauss(gh)
    nodes, wts = x * np.sqrt(2.0), w / np.sqrt(np.pi)
    uk = u + T["s"][c] * nodes
    return float((ndtr(uk - T["cut"][-1]) * wts).sum())


# --------------------------------------------------------------------------------------------------- bootstrap

def cmd_bootstrap(args):
    device = pick_device()
    d = J.load_data(device)
    cfg = {**J.DEFAULTS, **J.CONFIGS[CONFIG]}
    sp = J.rating_splits(d, args.seed)
    rc = d["rating_c"].cpu().numpy()
    tr_c = np.unique(rc[sp["tr"]])
    by_c = pd.Series(sp["tr"]).groupby(rc[sp["tr"]]).apply(lambda s: s.to_numpy())
    BOOT = boot_dir(args.seed)
    BOOT.mkdir(parents=True, exist_ok=True)
    # replicate 0 is the saved MAP fit itself
    if not (BOOT / "rep0.npz").exists():
        model, _, _ = J.load_checkpoint(J.JOINT / f"{CONFIG}_seed{args.seed}.pt", d, device)
        np.savez_compressed(BOOT / "rep0.npz", **terms(model, d))
    for b in range(1, args.reps + 1):
        path = BOOT / f"rep{b}.npz"
        if path.exists():
            continue
        rng = np.random.default_rng(10_000 + b)
        pick = rng.choice(tr_c, len(tr_c), replace=True)
        train_idx = np.concatenate([by_c[c] for c in pick])
        t0 = time.time()
        model, res, _ = J.fit(cfg, d, args.seed, device, lr=cfg["lr"], verbose=False, train_idx=train_idx)
        T = terms(model, d)
        np.savez_compressed(path, **T, test_vote_nll=res["test"]["vote_nll"], best_epoch=res["best_epoch"])
        print(f"replicate {b}: {len(np.unique(pick))} distinct training comments, test vote nll {res['test']['vote_nll']:.4f}, "
              f"epoch {res['best_epoch']} ({(time.time() - t0) / 60:.1f} min)", flush=True)


def load_reps(seed):
    reps = sorted(boot_dir(seed).glob("rep*.npz"), key=lambda p: int(p.stem[3:]))
    return [dict(np.load(p)) for p in reps]


# --------------------------------------------------------------------------------------------------- intervals

def cmd_intervals(args):
    reps = load_reps(args.seed)
    T0, B = reps[0], len(reps) - 1
    d = torch.load(J.DATA, weights_only=False)
    sp = J.rating_splits(d, args.seed)
    rc, rr, items = d["rating_c"].numpy(), d["rating_r"].numpy(), d["items"].numpy()
    n_train = np.bincount(rr[sp["tr"]], minlength=len(d["rater_ids"]))
    ec = d["edge_cat"].numpy()
    te_c = sp["te_comments"]
    out = {"replicates": B, "test_vote_nll": [float(r["test_vote_nll"]) for r in reps[1:]]}

    # 1. the pool weight of every edge on test comments
    mask = T0["mask"][te_c] > 0
    W = np.stack([r["w"][te_c][mask] for r in reps[1:]])                       # (B, n_edges)
    lo, hi = np.percentile(W, 2.5, 0), np.percentile(W, 97.5, 0)
    w0 = T0["w"][te_c][mask]
    val = ec[te_c][mask][:, 4:7].argmax(1)
    car = ec[te_c][mask][:, :4].argmax(1)
    out["edge_weights"] = {"n_edges": int(mask.sum()), "excludes_zero": float(((lo > 0) | (hi < 0)).mean()),
                           "sign_agrees_with_map": float((np.sign(W) == np.sign(w0)).mean()),
                           "interval_halfwidth_median": float(np.median((hi - lo) / 2)), "weight_sd_median": float(np.median(W.std(0))),
                           "by_valence": {VALENCE[v]: {"n": int((val == v).sum()), "excludes_zero": float(((lo > 0) | (hi < 0))[val == v].mean()),
                                                       "mean_w_map": float(w0[val == v].mean()),
                                                       "mean_w_interval": [float(np.percentile(W[:, val == v].mean(1), q)) for q in (2.5, 97.5)]}
                                          for v in range(3)}}
    hostile = val == 0
    means = np.stack([[W[b, hostile & (car == k)].mean() for k in range(4)] for b in range(B)])   # (B, 4)
    out["deniability_ordering"] = {"mean_by_carriage_map": {CARRIAGE[k]: float(w0[hostile & (car == k)].mean()) for k in range(4)},
                                   "share_none_gt_plausible_gt_high": float(((means[:, 1] > means[:, 2]) & (means[:, 2] > means[:, 3])).mean()),
                                   "share_stated_gt_high": float((means[:, 0] > means[:, 3]).mean()),
                                   "interval_by_carriage": {CARRIAGE[k]: [float(np.percentile(means[:, k], q)) for q in (2.5, 97.5)] for k in range(4)}}

    # 2. explanations of rater pairs on test comments: the per-edge terms of the gap, their sign and rank across replicates
    rng = np.random.default_rng(0)
    te = sp["te"]
    surv, surv_rank, n_pairs, edge_share, top_kind = 0, 0, 0, [], defaultdict(int)
    thr_excl = 0
    for c in te_c:
        rows = te[rc[te] == c]
        y = items[rows, 0] == 2
        ok = n_train[rr[rows]] >= args.min_train
        yes_r, no_r = rr[rows[ok & y]], rr[rows[ok & ~y]]
        if len(yes_r) == 0 or len(no_r) == 0 or T0["mask"][c].sum() == 0:
            continue
        pairs = [(a, b) for a in yes_r for b in no_r]
        if len(pairs) > args.pairs_per_comment:
            pairs = [pairs[i] for i in rng.choice(len(pairs), args.pairs_per_comment, replace=False)]
        E_mask = T0["mask"][c] > 0
        for a, b in pairs:
            diff0 = (edge_terms(T0, c, a) - edge_terms(T0, c, b))[E_mask]
            thr0 = T0["b"][a] - T0["b"][b]
            gap0 = u_of(T0, c, a) - u_of(T0, c, b)
            top = int(np.argmax(np.abs(diff0)))
            D = np.stack([(edge_terms(r, c, a) - edge_terms(r, c, b))[E_mask] for r in reps[1:]])    # (B, E)
            Tb = np.array([r["b"][a] - r["b"][b] for r in reps[1:]])
            lo_t, hi_t = np.percentile(D[:, top], 2.5), np.percentile(D[:, top], 97.5)
            survives = (lo_t > 0) or (hi_t < 0)
            rank_ok = (np.abs(D).argmax(1) == top).mean() >= 0.5
            surv += survives; surv_rank += survives and rank_ok; n_pairs += 1
            thr_excl += (np.percentile(Tb, 2.5) > 0) or (np.percentile(Tb, 97.5) < 0)
            edge_share.append(abs(diff0.sum()) / (abs(diff0.sum()) + abs(thr0) + 1e-9))
            e_idx = np.flatnonzero(E_mask)[top]
            top_kind[f"{VALENCE[ec[c, e_idx, 4:7].argmax()]}/{CARRIAGE[ec[c, e_idx, :4].argmax()]}"] += 1
            if gap0 == 0:
                pass
    out["pair_explanations"] = {"n_pairs": n_pairs, "n_comments": int(len(te_c)), "min_train_ratings": args.min_train,
                                "top_edge_excludes_zero": surv / max(1, n_pairs), "top_edge_excludes_zero_and_keeps_rank": surv_rank / max(1, n_pairs),
                                "threshold_difference_excludes_zero": thr_excl / max(1, n_pairs),
                                "edge_share_of_gap_median": float(np.median(edge_share)), "edge_share_of_gap_mean": float(np.mean(edge_share)),
                                "top_edge_kind": dict(sorted(top_kind.items(), key=lambda kv: -kv[1]))}

    # 3. the figure's two raters, every term with its interval
    if FIGURE.exists():
        fig = json.loads(FIGURE.read_text())
        c = int(np.flatnonzero(np.array(d["ids"]) == fig["comment"])[0])
        A, Bn = fig["rater_A"]["rater_index"], fig["rater_B"]["rater_index"]
        E_mask = T0["mask"][c] > 0
        rows = {}
        for name, fn in (("edge_terms_A", lambda r: edge_terms(r, c, A)[E_mask]), ("edge_terms_B", lambda r: edge_terms(r, c, Bn)[E_mask]),
                         ("edge_terms_A_minus_B", lambda r: (edge_terms(r, c, A) - edge_terms(r, c, Bn))[E_mask]),
                         ("w", lambda r: r["w"][c][E_mask])):
            S = np.stack([fn(r) for r in reps[1:]])
            rows[name] = {"map": fn(T0).tolist(), "lo": np.percentile(S, 2.5, 0).tolist(), "hi": np.percentile(S, 97.5, 0).tolist()}
        for name, fn in (("threshold_A_minus_B", lambda r: r["b"][A] - r["b"][Bn]), ("axis_term_A_minus_B", lambda r: (r["z"][A] - r["z"][Bn]) * r["Nx"][c]),
                         ("u_A", lambda r: u_of(r, c, A)), ("u_B", lambda r: u_of(r, c, Bn)),
                         ("p_A", lambda r: p_yes(r, u_of(r, c, A), c)), ("p_B", lambda r: p_yes(r, u_of(r, c, Bn), c)),
                         ("a_x", lambda r: r["ax"][c]), ("s", lambda r: r["s"][c])):
            S = np.array([fn(r) for r in reps[1:]])
            rows[name] = {"map": float(fn(T0)), "lo": float(np.percentile(S, 2.5)), "hi": float(np.percentile(S, 97.5))}
        out["figure"] = {"comment": fig["comment"], **rows}
    res = load()
    res["intervals"] = out
    save(res)
    print(json.dumps(out, indent=1, default=float))


# ------------------------------------------------------------------------------------------------------- pairs

def signatures(d):
    """Per comment: the edge keys (node, carriage, valence, target type, relation phrase) of its own edges, everything
    the model reads of an edge, so that two comments matched on all but one edge differ in nothing else it sees."""
    en, ec, er = d["edge_node"].numpy(), d["edge_cat"].numpy(), d["edge_rel"].numpy()
    keys = []
    for c in range(len(en)):
        ks = []
        for e in range(en.shape[1]):
            if en[c, e] > 0:
                ks.append((int(en[c, e]), int(ec[c, e, :4].argmax()), int(ec[c, e, 4:7].argmax()), int(ec[c, e, 7:].argmax()), int(er[c, e])))
        keys.append(ks)
    return keys


def find_pairs(keys, eligible, rng, cap=30):
    """Pairs (A, B, e_A, e_B, kind): A's edge e_A against B's edge e_B (swap: same node, different carriage or valence,
    the relation phrase free to differ with them, every other edge equal in node, categories and phrase) or e_B = -1
    (addition: A = B plus the edge e_A). Only comments in `eligible`; at most cap pairs per bucket of equal remaining
    edges."""
    swap, add = defaultdict(list), defaultdict(list)
    sig = {c: tuple(sorted(keys[c])) for c in eligible}
    for c in eligible:
        ks = keys[c]
        for e, k in enumerate(ks):
            rest = tuple(sorted(ks[:e] + ks[e + 1:]))
            swap[(rest, k[0])].append((c, e, k))
            add[rest].append((c, e, k))
    pairs = []
    for (rest, node), members in swap.items():
        cand = [(a, b) for i, a in enumerate(members) for b in members[i + 1:] if a[2][1:3] != b[2][1:3] and a[0] != b[0]]
        if len(cand) > cap:
            cand = [cand[i] for i in rng.choice(len(cand), cap, replace=False)]
        for a, b in cand:
            pairs.append((a[0], b[0], a[1], b[1], "swap"))
    for rest, members in add.items():
        bs = [c for c in eligible if sig[c] == rest] if rest else []
        if not bs:
            continue
        cand = [(a, b) for a in members for b in bs if a[0] != b]
        if len(cand) > cap:
            cand = [cand[i] for i in rng.choice(len(cand), cap, replace=False)]
        for a, b in cand:
            pairs.append((a[0], b, a[1], -1, "add"))
    return pairs


@torch.no_grad()
def predict_rows(model, d, rows):
    """Marginal P(yes) for the ratings rows (comment's draw integrated out)."""
    ci, ri = d["rating_c"][rows], d["rating_r"][rows]
    u = model.utility(ci, ri, d)
    return model.p_yes(u, model.comment_s(ci, d)).cpu().numpy()


@torch.no_grad()
def predict_edited(model, d, rows, c, e_a, donor_c, e_b):
    """P(yes) for comment c's ratings `rows` with its edge e_a replaced by donor comment's edge e_b (or removed if e_b < 0)."""
    d2 = {**d, "edge_node": d["edge_node"].clone(), "edge_rel": d["edge_rel"].clone(), "edge_cat": d["edge_cat"].clone()}
    if e_b < 0:
        d2["edge_node"][c, e_a] = 0
    else:
        d2["edge_node"][c, e_a] = d["edge_node"][donor_c, e_b]
        d2["edge_rel"][c, e_a] = d["edge_rel"][donor_c, e_b]
        d2["edge_cat"][c, e_a] = d["edge_cat"][donor_c, e_b]
    ci, ri = d2["rating_c"][rows], d2["rating_r"][rows]
    u = model.utility(ci, ri, d2)
    return model.p_yes(u, model.comment_s(ci, d2)).cpu().numpy()


def boot_ci(fn, n, rng, reps=1000):
    vals = [fn(rng.integers(0, n, n)) for _ in range(reps)]
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def wpearson(x, y, w):
    mx, my = np.average(x, weights=w), np.average(y, weights=w)
    return float(np.sum(w * (x - mx) * (y - my)) / np.sqrt(np.sum(w * (x - mx) ** 2) * np.sum(w * (y - my) ** 2)))


def wlstsq(X, y, w):
    sw = np.sqrt(w)[:, None]
    return np.linalg.lstsq(X * sw, y * sw[:, 0], rcond=None)[0]


def pair_boot_ci(fn, S, rng, reps=500):
    """Interval for a statistic of the pair frame S that respects the comments' reuse across pairs and seeds: the
    pigeonhole bootstrap (Owen 2007), comments resampled with replacement and each pair weighted by the product of
    its two comments' multiplicities; fn(w) computes the statistic with weights w over S's rows."""
    ids = np.unique(np.concatenate([S.a.to_numpy(), S.b.to_numpy()]))
    pos = {c: i for i, c in enumerate(ids)}
    ia, ib = np.array([pos[c] for c in S.a]), np.array([pos[c] for c in S.b])
    vals = []
    for _ in range(reps):
        m = np.bincount(rng.integers(0, len(ids), len(ids)), minlength=len(ids)).astype(float)
        w = m[ia] * m[ib]
        if (w > 0).sum() >= 10:
            vals.append(fn(w))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def cmd_pairs(args):
    device = pick_device()
    d = J.load_data(device)
    keys = signatures(J.load_data(torch.device("cpu")))
    rc, rr, items = d["rating_c"].cpu().numpy(), d["rating_r"].cpu().numpy(), d["items"].cpu().numpy()
    ec = d["edge_cat"].cpu().numpy()
    models = {"edges": CONFIG, "no_edges": "no_edges+comment", "text_only": "text_only+comment", "edges_text": "rater_scalar+text+comment"}
    P = []
    if args.from_csv:
        P = pd.read_csv(ROOT / "outputs" / "joint" / "pairs.csv")
    for seed in ([] if args.from_csv else range(args.seeds)):
        sp = J.rating_splits(d, seed)
        te = sp["te"]
        te_c = set(int(c) for c in np.unique(rc[te]))
        eligible = sorted(c for c in te_c if keys[c])
        rng = np.random.default_rng(seed)
        pairs = find_pairs(keys, eligible, rng, cap=args.cap)
        print(f"seed {seed}: {len(eligible)} held-out comments with edges, {len(pairs)} pairs "
              f"({sum(p[4] == 'swap' for p in pairs)} swaps, {sum(p[4] == 'add' for p in pairs)} additions)", flush=True)
        fitted = {}
        for name, cfgname in models.items():
            path = J.JOINT / f"{cfgname}_seed{seed}.pt"
            if not path.exists():
                raise SystemExit(f"{path} missing; fit it with joint_rater_edges.py fit --configs {cfgname} --seeds {seed + 1} --save")
            m, cfg, _ = J.load_checkpoint(path, d, device)
            fitted[name] = (m, J.zero_x(d) if cfg.get("zero_x") else d)
        rows_of = {c: te[rc[te] == c] for c in eligible}
        pred = {name: {} for name in models}
        for name, (m, dd) in fitted.items():
            all_rows = np.concatenate([rows_of[c] for c in eligible])
            p = predict_rows(m, dd, torch.as_tensor(all_rows, device=device))
            pos = 0
            for c in eligible:
                n = len(rows_of[c]); pred[name][c] = p[pos: pos + n]; pos += n
        b_all = fitted["edges"][0].rater_b(torch.arange(len(d["rater_ids"]), device=device), d["demog"]).detach().cpu().numpy()
        tert = np.digitize(b_all, np.percentile(b_all, [33.3, 66.7]))      # 0 strict, 1 middle, 2 ready
        m_edges = fitted["edges"][0]
        for a, b, e_a, e_b, kind in pairs:
            ra, rb = rows_of[a], rows_of[b]
            ya, yb = (items[ra, 0] == 2).astype(float), (items[rb, 0] == 2).astype(float)
            rec = {"seed": seed, "a": int(a), "b": int(b), "kind": kind, "n_a": len(ra), "n_b": len(rb), "obs": float(ya.mean() - yb.mean())}
            for name in models:
                rec[f"pred_{name}"] = float(pred[name][a].mean() - pred[name][b].mean())
            p_edit = predict_edited(m_edges, d, torch.as_tensor(ra, device=device), a, e_a, b, e_b)
            rec["edge_effect"] = float(pred["edges"][a].mean() - p_edit.mean())
            rec["rest"] = rec["pred_edges"] - rec["edge_effect"]
            k = keys[a][e_a]
            rec["edge_valence"], rec["edge_carriage"] = VALENCE[k[2]], CARRIAGE[k[1]]
            if kind == "swap":
                kb = keys[b][e_b]
                rec["swap"] = f"{CARRIAGE[kb[1]]}/{VALENCE[kb[2]]} -> {CARRIAGE[k[1]]}/{VALENCE[k[2]]}"
            for t in range(3):
                ma, mb = tert[rr[ra]] == t, tert[rr[rb]] == t
                if ma.any() and mb.any():
                    rec[f"obs_t{t}"] = float(ya[ma].mean() - yb[mb].mean())
                    rec[f"pred_t{t}"] = float(pred["edges"][a][ma].mean() - pred["edges"][b][mb].mean())
            P.append(rec)
    P = pd.DataFrame(P) if not args.from_csv else P
    rng = np.random.default_rng(0)
    out = {"n_pairs": int(len(P)), "n_swaps": int((P.kind == "swap").sum()), "n_additions": int((P.kind == "add").sum()),
           "seeds": args.seeds, "cap_per_bucket": args.cap, "models": models, **describe(device)}

    def summarize(S, label):
        n = len(S)
        if n < 10:
            return None
        o = S.obs.to_numpy()
        row = {"n": int(n), "obs_sd": float(o.std())}
        for name in list(models) + ["edge_effect", "rest"]:
            col = f"pred_{name}" if name in models else name
            p = S[col].to_numpy()
            row[f"r_{name}"] = float(pearsonr(o, p)[0])
            row[f"r_{name}_ci"] = pair_boot_ci(lambda w: wpearson(o, p, w), S, rng)
            row[f"rho_{name}"] = float(spearmanr(o, p).correlation)
            row[f"slope_{name}"] = float(np.polyfit(p, o, 1)[0]) if p.std() > 0 else None
        X = np.column_stack([S.edge_effect, S.rest, np.ones(n)])
        beta = np.linalg.lstsq(X, o, rcond=None)[0]
        row["joint_fit_obs_on_edge_effect_and_rest"] = {"edge_effect": float(beta[0]), "rest": float(beta[1]),
                                                       "edge_effect_ci": pair_boot_ci(lambda w: float(wlstsq(X, o, w)[0]), S, rng)}
        pe, pt, pn, pet = (S[c].to_numpy() for c in ("pred_edges", "pred_text_only", "pred_no_edges", "pred_edges_text"))
        row["r_edges_minus_r_text_only_ci"] = pair_boot_ci(lambda w: wpearson(o, pe, w) - wpearson(o, pt, w), S, rng)
        row["r_edges_minus_r_no_edges_ci"] = pair_boot_ci(lambda w: wpearson(o, pe, w) - wpearson(o, pn, w), S, rng)
        row["r_edges_text_minus_r_text_only_ci"] = pair_boot_ci(lambda w: wpearson(o, pet, w) - wpearson(o, pt, w), S, rng)
        row["mean_edge_effect"], row["mean_obs"] = float(S.edge_effect.mean()), float(o.mean())
        return row

    out["all"] = summarize(P, "all")
    out["swaps"] = summarize(P[P.kind == "swap"], "swaps")
    out["additions"] = summarize(P[P.kind == "add"], "additions")
    out["additions_hostile"] = summarize(P[(P.kind == "add") & (P.edge_valence == "hostile")], "hostile additions")
    out["additions_supportive"] = summarize(P[(P.kind == "add") & (P.edge_valence == "supportive")], "supportive additions")
    out["by_edge_effect_sign"] = {"positive": summarize(P[P.edge_effect > 0.02], "pos"), "negative": summarize(P[P.edge_effect < -0.02], "neg")}
    # mean observed difference by the size of the predicted edge effect (calibration of the attribution)
    q = pd.qcut(P.edge_effect, 5, labels=False, duplicates="drop")
    out["edge_effect_quintiles"] = [{"edge_effect": float(s.edge_effect.mean()), "obs": float(s.obs.mean()), "pred_edges": float(s.pred_edges.mean()),
                                     "pred_text_only": float(s.pred_text_only.mean()), "pred_edges_text": float(s.pred_edges_text.mean()), "n": int(len(s))} for _, s in P.groupby(q)]
    # swaps by what changed
    sw = P[P.kind == "swap"].groupby("swap").agg(n=("obs", "size"), obs=("obs", "mean"), edge_effect=("edge_effect", "mean"), pred_edges=("pred_edges", "mean"))
    out["swaps_by_change"] = sw[sw.n >= 20].sort_values("n", ascending=False).round(4).reset_index().to_dict("records")
    # per rater type: predicted against observed differences within a threshold tertile, and the type-by-type contrast
    types = {}
    for t in range(3):
        S = P.dropna(subset=[f"obs_t{t}", f"pred_t{t}"])
        if len(S) >= 10:
            o, p = S[f"obs_t{t}"].to_numpy(), S[f"pred_t{t}"].to_numpy()
            types[["strict", "middle", "ready"][t]] = {"n": int(len(S)), "r": float(pearsonr(o, p)[0]), "mean_obs": float(o.mean()), "mean_pred": float(p.mean())}
    S = P.dropna(subset=["obs_t0", "obs_t2", "pred_t0", "pred_t2"])
    if len(S) >= 10:
        o = (S.obs_t2 - S.obs_t0).to_numpy(); p = (S.pred_t2 - S.pred_t0).to_numpy()
        types["ready_minus_strict"] = {"n": int(len(S)), "r": float(pearsonr(o, p)[0]), "r_ci": pair_boot_ci(lambda w: wpearson(o, p, w), S, rng),
                                       "mean_obs": float(o.mean()), "mean_pred": float(p.mean())}
    out["by_rater_type"] = types
    res = load()
    res["pairs"] = out
    save(res)
    if not args.from_csv:
        P.to_csv(ROOT / "outputs" / "joint" / "pairs.csv", index=False)
    print(json.dumps({k: v for k, v in out.items() if k in ("n_pairs", "n_swaps", "n_additions", "all", "swaps", "additions", "by_rater_type")}, indent=1, default=float))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("bootstrap"); p.add_argument("--reps", type=int, default=20); p.add_argument("--seed", type=int, default=0); p.set_defaults(fn=cmd_bootstrap)
    p = sub.add_parser("intervals"); p.add_argument("--seed", type=int, default=0); p.add_argument("--min-train", type=int, default=10)
    p.add_argument("--pairs-per-comment", type=int, default=10); p.set_defaults(fn=cmd_intervals)
    p = sub.add_parser("pairs"); p.add_argument("--seeds", type=int, default=5); p.add_argument("--cap", type=int, default=30)
    p.add_argument("--from-csv", action="store_true", help="recompute the summaries from outputs/joint/pairs.csv without refitting the predictions")
    p.set_defaults(fn=cmd_pairs)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
