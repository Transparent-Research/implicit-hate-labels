"""A rater term per target group (NEXT.md "One graph, many readers", item 3), on D3CODE first.

joint-d3code.md section 4: the population reweighted to each region reproduces regional verdicts at r = 0.99, except
that Arab-culture and Indian-sphere raters call comments about Muslims offensive about eleven points more often than
the one rater axis predicts. Here each rater gets, beside the axis, a log factor per target group (ihl.joint n_groups:
the G inventory nodes with the most hostile edges in the corpus; edges at other nodes carry none), shrunk toward zero
with precision lam_g chosen on seed-0 validation. Scored as every joint model (vote NLL per rating averaged per test
comment, five seeds, paired against the one-axis model), and on the miss itself: per region, the predicted against
the observed offensive share on held-out comments about each group.

Three arms (--arm): offsets, a free factor per rater and group; demog, the factor plus a read of the rater's survey
columns; additive, the demog arm's term added to the utility instead of scaling the edge weight (D3CODE's pool weighs
edges at nothing, and a factor on zero is zero).

    uv run python experiments/joint_groups.py --corpus d3code --groups 20 --seeds 5                       (grid, offsets)
    uv run python experiments/joint_groups.py --corpus d3code --groups 20 --seeds 5 --lam-g 30 --arm demog
    uv run python experiments/joint_groups.py --corpus d3code --groups 20 --seeds 5 --lam-g 30 --arm additive
    -> results/exp5/joint_groups.json
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))

import joint_d3code as D3  # noqa: E402
import joint_rater_edges as J  # noqa: E402
from ihl.device import describe, pick_device  # noqa: E402

OUT = ROOT / "results" / "exp5" / "joint_groups.json"
BASE = "rater_scalar+comment"


def node_groups(d, n_groups):
    """Group index per inventory node (0 = none): the n_groups nodes with the most hostile own edges in the corpus."""
    en, ec = d["edge_node"].cpu().numpy(), d["edge_cat"].cpu().numpy()
    hostile = (ec[..., 4] > 0.5) & (en > 0)
    cnt = Counter(int(i) for i in en[hostile])
    top = [n for n, _ in cnt.most_common(n_groups)]
    ng = torch.zeros(len(d["nodes"]) + 1, dtype=torch.long)
    for k, n in enumerate(top):
        ng[n] = k + 1
    return ng, [d["nodes"][n - 1] for n in top], [cnt[n] for n in top]


def per_comment(model, d, sp, cfg, device):
    weights = J.item_weights(cfg, device, d["items"].shape[1])
    with torch.no_grad():
        g = J.grouped_eval(model, d, sp["te"], weights)
    return pd.Series(g["vote"] / g["counts"], index=g["comments"])


def group_check(model, d, te_c, device, strata, regions, groups_of_interest):
    """Per region x stratum of test comments: predicted (MAP, the region's raters) against observed offensive share."""
    region_members = {r: np.flatnonzero(regions == r) for r in sorted(set(regions))}
    obs = D3.region_shares(d, te_c, region_members)
    rows = []
    for r, members in region_members.items():
        p = J.population_p_yes(model, d, te_c, device, rater_subset=members)
        o, n_ = obs[r]
        for s_ in sorted(set(strata)):
            sel = (strata == s_) & (n_ > 0)
            if sel.sum() >= 20:
                rows.append({"region": r, "stratum": s_, "pred": float(p[sel].mean()), "obs": float(np.nanmean(o[sel])), "n_comments": int(sel.sum()), "n_ratings": int(n_[sel].sum())})
    T = pd.DataFrame(rows)
    return {"cells": T.to_dict("records"), "r": float(pearsonr(T.pred, T.obs)[0]), "mae": float((T.pred - T.obs).abs().mean()),
            "by_stratum_mae": {s_: float((g.pred - g.obs).abs().mean()) for s_, g in T.groupby("stratum")},
            "focus": {s_: T[T.stratum == s_][["region", "pred", "obs"]].round(3).to_dict("records") for s_ in groups_of_interest if s_ in set(T.stratum)}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="d3code", choices=["d3code"])
    ap.add_argument("--groups", type=int, default=20)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--lam-grid", default="10,30,100,300")
    ap.add_argument("--lam-g", type=float, default=None, help="skip the grid and use this precision")
    ap.add_argument("--arm", default="offsets", choices=["offsets", "demog", "additive"],
                    help="offsets: a factor per rater and group; demog: plus the factor read from the rater columns; additive: the demog arm's term added to the utility instead of scaling the edge weight")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    device = pick_device()
    d = D3.load_data(device)
    ng, names, counts = node_groups(d, args.groups)
    d = {**d, "node_group": ng.to(device)}
    base_cfg = json.loads((D3.WORK / f"{BASE}_seed0.cfg.json").read_text())
    dd = D3.with_demog(d, base_cfg)
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    if "seeds" in res and "arms" not in res:   # the first run wrote the offsets arm at the top level
        res = {"setup": res.get("setup"), "lam_g_grid": res.get("lam_g_grid", {}),
               "arms": {"offsets": {k: res[k] for k in ("lam_g", "seeds", "paired_groups_minus_one_axis", "check_mean") if k in res}}}
    res.setdefault("arms", {})
    extra = {"demog": {"group_demog": True}, "additive": {"group_demog": True, "group_mode": "additive"}}.get(args.arm, {})
    res["setup"] = {"corpus": args.corpus, "n_groups": args.groups, "groups": names, "hostile_edges_per_group": counts, "base_cfg": base_cfg, **describe(device)}
    # lam_g on seed-0 validation, cached per arm and group count; the choice is among the requested candidates only
    grids = res.get("lam_g_grid", {})
    if grids and all(isinstance(v, dict) and "val" in v for v in grids.values()):   # the first run's flat grid was the offsets arm's
        grids = {f"offsets/groups{args.groups}": grids}
    grid_key = f"{args.arm}/groups{args.groups}"
    grid = grids.setdefault(grid_key, {})
    candidates = [] if args.lam_g is not None else [float(x) for x in args.lam_grid.split(",")]
    for lam in candidates:
        if str(lam) in grid:
            continue
        cfg = {**base_cfg, "n_groups": args.groups, "lam_g": lam, **extra}
        _, r, _ = J.fit(cfg, dd, 0, device, lr=cfg["lr"], verbose=args.verbose)
        grid[str(lam)] = {"val": r["val"]["vote_nll_per_rating"], "test": r["test"]["vote_nll"], "epoch": r["best_epoch"]}
        print(f"lam_g {lam}: val {r['val']['vote_nll_per_rating']:.4f} test {r['test']['vote_nll']:.4f} (epoch {r['best_epoch']})", flush=True)
    lam_g = args.lam_g if args.lam_g is not None else min(candidates, key=lambda lam: grid[str(lam)]["val"])
    res["lam_g_grid"] = grids
    cfg_g = {**base_cfg, "n_groups": args.groups, "lam_g": lam_g, **extra}
    # five seeds, paired against the saved one-axis model; the regional check on both
    diffs, seeds_out = [], {}
    for seed in range(args.seeds):
        sp = J.rating_splits(d, seed)
        m0, cfg0, _ = J.load_checkpoint(D3.WORK / f"{BASE}_seed{seed}.pt", d, device, prepare=lambda c: D3.with_demog(d, c))
        d0 = D3.with_demog(d, cfg0)
        mg, rg, _ = J.fit(cfg_g, dd, seed, device, lr=cfg_g["lr"], verbose=args.verbose)
        pc0, pcg = per_comment(m0, d0, sp, cfg0, device), per_comment(mg, dd, sp, cfg_g, device)
        diff = (pcg - pc0.reindex(pcg.index)).dropna().to_numpy()
        diffs.append(diff)
        te_c = sp["te_comments"]
        strata = d["subcategory"][te_c]
        chk0 = group_check(m0, d0, te_c, device, strata, d["region"], ("muslim", "jewish", "christian", "LGB", "transgender"))
        chkg = group_check(mg, dd, te_c, device, strata, d["region"], ("muslim", "jewish", "christian", "LGB", "transgender"))
        with torch.no_grad():
            eg = mg.eps_g.detach().cpu().numpy()
        by_group_sd = {names[k]: float(eg[:, k + 1].std()) for k in range(args.groups)}
        mus = [k for k, n in enumerate(names) if n in ("muslims", "islam")]
        by_region_muslim = {r: float(np.mean([eg[d["region"] == r, k + 1].mean() for k in mus])) for r in sorted(set(d["region"]))} if mus else {}
        r0 = J.evaluate(m0, d0, sp["te"], J.item_weights(cfg0, device, d0["items"].shape[1]), sp["te_comments"])
        seeds_out[str(seed)] = {"one_axis": r0 | {"vote_nll_one_axis": float(pc0.mean())}, "groups": rg["test"], "paired_diff": float(diff.mean()),
                                "check_one_axis": {k: v for k, v in chk0.items() if k != "cells"}, "check_groups": {k: v for k, v in chkg.items() if k != "cells"},
                                "cells_one_axis": chk0["cells"], "cells_groups": chkg["cells"], "eps_g_sd_by_group": by_group_sd, "eps_g_muslims_by_region": by_region_muslim}
        print(f"seed {seed}: groups {rg['test']['vote_nll']:.4f} against one axis {pc0.mean():.4f} (paired {diff.mean():+.4f}); "
              f"region x stratum r {chk0['r']:.3f} -> {chkg['r']:.3f}, mae {chk0['mae']:.3f} -> {chkg['mae']:.3f}; muslim cells mae "
              f"{chk0['by_stratum_mae'].get('muslim', float('nan')):.3f} -> {chkg['by_stratum_mae'].get('muslim', float('nan')):.3f}", flush=True)
        print("  muslim stratum, one axis / groups: " + "; ".join(f"{a['region']}: {a['pred']:.2f}/{b['pred']:.2f} obs {a['obs']:.2f}"
                                                                   for a, b in zip(chk0["focus"].get("muslim", []), chkg["focus"].get("muslim", []))), flush=True)
    rng = np.random.default_rng(0)
    allx = np.concatenate(diffs)
    boots = [np.mean(np.concatenate([x[rng.integers(0, len(x), len(x))] for x in diffs])) for _ in range(2000)]
    arm = {"lam_g": lam_g, "seeds": seeds_out,
           "paired_groups_minus_one_axis": {"mean": float(allx.mean()), "lo": float(np.percentile(boots, 2.5)), "hi": float(np.percentile(boots, 97.5)),
                                            "per_seed": [float(x.mean()) for x in diffs]},
           "check_mean": {m: {"r": float(np.mean([s[f"check_{m}"]["r"] for s in seeds_out.values()])), "mae": float(np.mean([s[f"check_{m}"]["mae"] for s in seeds_out.values()])),
                              "muslim_mae": float(np.mean([s[f"check_{m}"]["by_stratum_mae"].get("muslim", np.nan) for s in seeds_out.values()]))}
                          for m in ("one_axis", "groups")}}
    if OUT.exists():   # another arm may have written meanwhile
        res = {**json.loads(OUT.read_text()), "setup": res["setup"], "lam_g_grid": grids}
        res.setdefault("arms", {})
    res["arms"][args.arm] = arm
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({"arm": args.arm, "lam_g": lam_g, "paired": arm["paired_groups_minus_one_axis"], "check_mean": arm["check_mean"]}, indent=1))


if __name__ == "__main__":
    main()
