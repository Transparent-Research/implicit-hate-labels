"""The joint rater-edge model (report/joint-rater-edges.md) on a second corpus with per-rater labels: D3CODE
(ihl.d3code; 4,554 comments, 4,309 raters from 21 countries in eight regions, 35 ratings each, offensiveness 0-4).

The questions, after the Measuring Hate Speech results: does the joint model beat the rating-level boosted probit
with the rater's severity on another corpus and another question (offensive, not hate); is the per-edge weight again
worth more than the edge type; with 35 ratings per rater (MHS: 17) does more than one rater dimension appear; do
region and moral foundations place a new rater, where MHS demographics did not; does the population, reweighted by
region, reproduce how regions differ on held-out comments; and how far do weights learned on one corpus carry to
the other.

Protocol as MHS: 70/10/20 by comment (ihl.mhs.split), seeds 0-4; a rating of -1 (did not understand) is dropped;
the vote is offensive (2 to 4, the release's own binary); the headline is the vote NLL per rating averaged per
comment over the test comments; the five-level rating is the one item of the ordered probit. The comments are
graphed with the v8 prompt (d3code_graph.py); targets are placed in the MHS / Latent Hatred node inventory, with
an Opus map pass for target strings the inventory has not seen; relation phrases go through the MHS relation PCA,
so models fitted on either corpus read the other's graphs.

    uv run python experiments/joint_d3code.py map [--dry-run]       # new target strings -> inventory nodes (subscription lane)
    uv run python experiments/joint_d3code.py data                  # -> outputs/joint_d3code/d3code_data.pt
    uv run python experiments/joint_d3code.py baseline --seeds 5    # booster + severity, per-comment NLL
    uv run python experiments/joint_d3code.py fit --configs rater_scalar,... --seeds 5 [--holdout-raters 0.1] [--save]
    uv run python experiments/joint_d3code.py collect | compare | sample | weights | transfer
    -> results/exp5/joint_d3code.json
"""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import roc_auc_score

from ihl import boost, d3code, graph_features, mhs, raters
from ihl.device import describe, pick_device, seed_everything
from ihl.embed import embed
from ihl.joint import sample_raters

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
import joint_rater_edges as J  # noqa: E402
from joint_baseline_percomment import marginal_nll  # noqa: E402

CAMPAIGN = ROOT / "data" / "d3code" / "d3code_v8"
MAP_DIR = ROOT / "data" / "d3code" / "node_inventory_map"
WORK = ROOT / "outputs" / "joint_d3code"
DATA = WORK / "d3code_data.pt"
OUT = ROOT / "results" / "exp5" / "joint_d3code.json"
MIN_RATERS = 3

CONFIGS = {**J.CONFIGS,
           "rater_scalar_basic": {"d_z": 1, "demog_set": "basic"},     # age, gender, region, country, SES
           "rater_scalar_moral": {"d_z": 1, "demog_set": "moral"},     # the six moral-foundation scores
           "rater_threshold_basic": {"d_z": 0, "demog_set": "basic"},
           "rater_threshold_moral": {"d_z": 0, "demog_set": "moral"}}


def load(path=None):
    return json.loads((path or OUT).read_text()) if (path or OUT).exists() else {}


def save(res, path=None):
    (path or OUT).parent.mkdir(parents=True, exist_ok=True)
    (path or OUT).write_text(json.dumps(res, indent=1, default=float))


# ----------------------------------------------------------------------------------------------- graphs and nodes

def graphs():
    """Graph features and every edge (own flag as ihl.graph_features.own_edges) of each graphed D3CODE comment."""
    rows, edges = {}, []
    for p in sorted(CAMPAIGN.glob("*.json")):
        g = json.loads(p.read_text())
        rows[str(g["id"])] = graph_features.features(g)
        own = {id(e) for e in graph_features.own_edges(g)}
        for e in g["edges"]:
            edges.append({"id": str(g["id"]), "own": id(e) in own, "relation": e["relation"], "target": e["target"],
                          "target_type": e["target_type"], "stated": bool(e["stated"]), "deniability": e["deniability"],
                          "valence": e["valence"]})
    return pd.DataFrame.from_dict(rows, orient="index").astype(np.float32), pd.DataFrame(edges)


def covered_names():
    """(type, name) pairs the MHS / Latent Hatred inventory already places: proposed members and every mapped name."""
    prop = json.loads((J.INV / "proposed.json").read_text())
    cov = {(t, m) for t, nodes in prop.items() for n in nodes for m in n["members"]}
    for p in J.MAP_DIR.glob("*.json"):
        d = json.loads(p.read_text())
        typ = d["id"].rsplit("_", 1)[0]
        cov |= {(typ, a["name"].strip().lower()) for a in d["assignments"]}
    return prop, cov


def map_items():
    """Chunks of 40 D3CODE hostile-edge target strings of one type that the inventory has not seen, filtered as
    node_inventory.py filters (every string for group-like types, two or more edges for the rest)."""
    import node_inventory as NI
    prop, cov = covered_names()
    _, E = graphs()
    E = E[E.own & (E.valence == "hostile")].copy()
    E["t"] = E.target.map(J.clean)
    E = E[E.t.str.len() > 0]
    C = E.groupby(["target_type", "t"]).size().rename("n").reset_index().sort_values("n", ascending=False)
    its = []
    for typ, g in C.groupby("target_type"):
        if typ not in prop:
            continue
        g = g[[(typ, t) not in cov for t in g.t]]
        if typ not in NI.GROUP_TYPES:
            g = g[g.n >= 2]
        names = g.t.tolist()
        for i in range(0, len(names), 40):
            chunk = names[i:i + 40]
            key = hashlib.sha1(("\x00".join(chunk) + typ).encode()).hexdigest()[:16]
            its.append({"id": f"{typ}_{key}", "target_type": typ, "inventory": [n["name"] for n in prop[typ]], "names": chunk})
    return its, C


def cmd_map(args):
    import graph_local
    import node_inventory as NI
    its, C = map_items()
    print(f"{len(its)} chunks, {sum(len(it['names']) for it in its)} new names to place "
          f"({len(C)} distinct hostile target strings on D3CODE)")
    render = lambda it: (f"target type: {it['target_type']}\ninventory: " + "; ".join(it["inventory"])  # noqa: E731
                         + "\nnames to assign:\n" + "\n".join(f"- {t}" for t in it["names"]))
    meta = {"model_id": args.model, "prompt_version": NI.PROMPT_VERSION, "effort": "default", "lane": "cli", "dataset": "d3code"}
    stats = graph_local.run(its, MAP_DIR, system=NI.MAP_SYSTEM, schema=NI.MAP_SCHEMA, render=render, keep=("id", "assignments"),
                            meta=meta, pack=1, workers=args.workers, model=args.model, limit=args.limit, dry_run=args.dry_run)
    print(json.dumps({**stats, "usage": graph_local.usage(MAP_DIR)}, indent=1))
    sys.exit(stats["exit"])


def node_map():
    """The MHS node map plus the D3CODE map pass, restricted to inventory nodes."""
    node_of = J.node_map()
    prop = json.loads((J.INV / "proposed.json").read_text())
    inventory = {t: {n["name"] for n in nodes} for t, nodes in prop.items()}
    for p in MAP_DIR.glob("*.json"):
        d = json.loads(p.read_text())
        typ = d["id"].rsplit("_", 1)[0]
        for a in d["assignments"]:
            node = a["node"].strip().lower()
            if node in inventory.get(typ, set()):
                node_of.setdefault((typ, a["name"].strip().lower()), node)
    return node_of


# ------------------------------------------------------------------------------------------------------------ data

def mhs_x_raw():
    """MHS comments' non-edge features, unstandardized, in the joint MHS data's comment order (J.cmd_data)."""
    from mhs_graph_heads import mhs_graphs
    c = mhs.comments(mhs.load_ratings())
    X = mhs_graphs()
    X.index = X.index.astype(str)
    x_cols = [f for f in X.columns if not f.startswith("edge:") and f != "n_hostile_edges"]
    return np.nan_to_num(X.reindex([str(i) for i in c.index])[x_cols].to_numpy(np.float32)), x_cols


def cmd_data(args):
    from sklearn.decomposition import PCA
    I, R, X = d3code.items(), d3code.raters(), d3code.ratings()
    n_unclear = int((X.rating < 0).sum())
    X = X[X.rating >= 0]
    ids = I.item_id.tolist()
    G, E = graphs()
    Xm, x_cols_m = mhs_x_raw()
    x_cols = [f for f in G.columns if not f.startswith("edge:") and f != "n_hostile_edges"]
    assert x_cols == x_cols_m, "D3CODE and MHS graph features differ"
    Xr = G.reindex(ids)[x_cols].to_numpy(np.float32)
    missing = ~np.isfinite(Xr[:, 0])
    Xr = np.nan_to_num(Xr)
    mu, sd = Xr.mean(0), Xr.std(0) + 1e-6
    mu_m, sd_m = Xm.mean(0), Xm.std(0) + 1e-6
    print(f"{len(ids)} comments, {missing.sum()} without a graph; {n_unclear} ratings of -1 dropped")
    # relation phrases through the MHS relation PCA (refit exactly as J.cmd_data, checked against the saved table)
    Eall = pd.read_parquet(J.EDGES)
    Eall = Eall[Eall.own]
    rels_all = sorted(Eall.relation.unique())
    Z = embed(rels_all, max_length=32)
    pca = PCA(J.D_REL, random_state=0).fit(Z[np.isin(rels_all, Eall[Eall.domain == "mhs"].relation.unique())])
    dm = torch.load(J.DATA, weights_only=False)
    assert dm["rels"] == rels_all
    err = float(np.abs(pca.transform(Z[:500]) - dm["rel"][:500].numpy()).max())
    print(f"MHS relation PCA refit: max difference from the saved table {err:.1e}")
    Ed = E[E.own].copy()
    rels = sorted(Ed.relation.unique())
    Zr = pca.transform(embed(rels, max_length=32)).astype(np.float32)
    rel_index = {r_: k for k, r_ in enumerate(rels)}
    # nodes: the MHS inventory's indices, so models fitted on either corpus read the other's graphs
    nodes = dm["nodes"]
    node_index = {n: k + 1 for k, n in enumerate(nodes)}
    node_of = {k: v for k, v in node_map().items() if v in node_index}
    en, er, ec, fill = J.edge_tables(Ed, node_of, node_index, rel_index, ids)
    hostile = Ed[Ed.valence == "hostile"]
    placed = np.mean([(t if t in J.TARGET_TYPES else "none", J.clean(s)) in node_of for t, s in zip(hostile.target_type, hostile.target)])
    print(f"{fill.sum()} own edges placed ({(fill == 0).sum()} comments without one); {placed:.2f} of hostile edges on an inventory node")
    # ratings and raters
    cpos = pd.Series(np.arange(len(ids)), index=ids)
    rater_ids = sorted(X.rater_id.unique())
    assert set(rater_ids) <= set(R.rater_id), "ratings by raters missing from the raters file"
    rpos = pd.Series(np.arange(len(rater_ids)), index=rater_ids)
    rc, rr = cpos[X.item_id].to_numpy(), rpos[X.rater_id].to_numpy()
    rating = X.rating.to_numpy(np.int64)
    n = len(ids)
    m = np.bincount(rc, minlength=n)
    k = np.bincount(rc, weights=(rating >= 2).astype(float), minlength=n)
    mean_rating = np.bincount(rc, weights=rating.astype(float), minlength=n) / np.maximum(m, 1)
    Rr = R.drop_duplicates("rater_id").set_index("rater_id").reindex(rater_ids)
    parts, cols, groups = [], [], {"basic": [], "moral": []}
    for col in ("Age", "Gender", "Region", "Country"):
        dm_ = pd.get_dummies(Rr[col].astype(str), prefix=col)
        groups["basic"] += list(range(len(cols), len(cols) + dm_.shape[1]))
        parts.append(dm_.to_numpy(np.float32)); cols += list(dm_.columns)
    ses = Rr.SES.to_numpy(np.float32)
    parts.append(((ses - ses.mean()) / ses.std())[:, None]); groups["basic"].append(len(cols)); cols.append("SES_z")
    moral = Rr[list(d3code.MORAL)].to_numpy(np.float32)
    parts.append((moral - moral.mean(0)) / moral.std(0)); groups["moral"] += list(range(len(cols), len(cols) + 6)); cols += [f"{c}_z" for c in d3code.MORAL]
    demog = np.hstack(parts).astype(np.float32)
    T = embed(I.text.tolist())                   # 512 tokens, the same embeddings the booster reads
    # the MHS and Latent Hatred comment sides, restandardized with D3CODE's feature scale, for D3CODE models
    lh = dm["lh"]
    x_lh_raw = lh["x"].numpy() * sd_m + mu_m
    data = {"corpus": "d3code", "ids": ids, "x": torch.tensor((Xr - mu) / sd), "x_cols": x_cols, "has_graph": torch.tensor(~missing),
            "x_in_mhs_scale": torch.tensor((Xr - mu_m) / sd_m),
            "edge_node": torch.tensor(en), "edge_rel": torch.tensor(er), "edge_cat": torch.tensor(ec), "rel": torch.tensor(Zr), "rels": rels,
            "nodes": nodes, "text": torch.tensor(T), "rating_c": torch.tensor(rc), "rating_r": torch.tensor(rr),
            "items": torch.tensor(rating[:, None]), "levels": [5], "yes_from": 2, "demog": torch.tensor(demog), "demog_cols": cols,
            "demog_groups": groups, "rater_ids": rater_ids, "k": torch.tensor(k), "m": torch.tensor(m), "irt": torch.tensor(mean_rating.astype(np.float32)),
            "region": Rr.Region.astype(str).to_numpy(), "country": Rr.Country.astype(str).to_numpy(), "gender": Rr.Gender.astype(str).to_numpy(),
            "age": Rr.Age.astype(str).to_numpy(), "moral": moral, "category": I.category.to_numpy(), "subcategory": I.subcategory.to_numpy(),
            "mhs_x_in_d3_scale": torch.tensor((Xm - mu) / sd), "lh_x_in_d3_scale": torch.tensor(((x_lh_raw - mu) / sd).astype(np.float32)),
            "meta": {"n_unclear_dropped": n_unclear, "relation_pca_refit_err": err, "hostile_on_node": float(placed)}}
    WORK.mkdir(parents=True, exist_ok=True)
    torch.save(data, DATA)
    print(f"{len(rating)} ratings by {len(rater_ids)} raters; {demog.shape[1]} rater columns; offensive share {(rating >= 2).mean():.3f}; wrote {DATA}")


def load_data(device):
    d = torch.load(DATA, weights_only=False)
    for key in ("x", "edge_node", "edge_rel", "edge_cat", "rel", "text", "rating_c", "rating_r", "items", "demog"):
        d[key] = d[key].to(device)
    return d


def with_demog(d, cfg):
    s = cfg.get("demog_set", "all")
    return d if s == "all" else {**d, "demog": d["demog"][:, d["demog_groups"][s]]}


def splits(d, seed):
    tr, va, te = mhs.split(len(d["ids"]), seed)
    return tr, va, te[d["m"].numpy()[te] >= MIN_RATERS]


# --------------------------------------------------------------------------------------------------------- baseline

def cmd_baseline(args):
    """The rating-level boosted probit with the rater's leak-free severity (mhs_graph_heads.py, head probit+sev), on
    the graph, the graph plus the rater columns, and embeddings plus graph; per-comment test NLL saved for pairing."""
    device = pick_device()
    xdev = "cuda" if device.type == "cuda" else "cpu"
    d = torch.load(DATA, weights_only=False)
    I = d3code.items()
    full = graphs()[0].reindex(d["ids"]).fillna(0.0).to_numpy(np.float32)       # all 45 features, as the MHS booster
    emb = embed(I.text.tolist())
    feats = {"graph": full, "emb+graph": np.hstack([emb, full]), "emb": emb}
    soft_path = ROOT / "outputs" / "graph_heads" / "export_d3code.npz"      # the soft graph of graph_export.py (no D3CODE labels of any kind)
    if soft_path.exists():
        z = np.load(soft_path, allow_pickle=True)
        soft = pd.DataFrame(z["F"], index=z["ids"].astype(str)).reindex([str(i) for i in d["ids"]])
        assert not soft.isna().any().any(), "export_d3code.npz does not cover every D3CODE item"
        feats["soft"] = soft.to_numpy(np.float32)
        feats["emb+soft"] = np.hstack([emb, feats["soft"]])
    rc, rr = d["rating_c"].numpy(), d["rating_r"].numpy()
    y = (d["items"].numpy()[:, 0] >= 2).astype(float)
    rt = pd.DataFrame({"c": rc, "annotator": rr, "y": y})
    demog = d["demog"].numpy()
    res = load()
    res.setdefault("baseline", {})
    for seed in range(args.seeds):
        seed_everything(seed)
        tr, va, te = splits(d, seed)
        sev = raters.residual_severity(rt, tr)
        for fs in args.sets.split(","):
            base = feats["graph" if fs == "graph+raters" else fs]
            Fr = np.hstack([base[rc], sev[:, None]] + ([demog[rr]] if fs == "graph+raters" else [])).astype(np.float32)
            rows = {s_: np.flatnonzero(np.isin(rc, idx)) for s_, idx in (("tr", tr), ("va", va), ("te", te))}
            b = boost.fit_ratings(Fr, y, rc, rows["tr"], rows["va"], device=xdev)
            raw = boost.margins(b, Fr[rows["te"]])
            pos = np.searchsorted(te, rc[rows["te"]], sorter=np.argsort(te))
            rci = torch.tensor(np.argsort(te)[pos])
            with torch.no_grad():
                nll, _, _ = raters.rating_terms("probit", raw, 0.0, rci, torch.tensor(y[rows["te"]], dtype=torch.float64), len(te))
            nll = nll.numpy()
            marg = marginal_nll(raw, torch.tensor(y[rows["te"]], dtype=torch.float64), rci, len(te))
            (WORK / "baseline").mkdir(parents=True, exist_ok=True)
            np.savez(WORK / "baseline" / f"{fs.replace('+', '_')}_seed{seed}.npz", te=te, nll=nll, nll_marginal=marg)
            res["baseline"].setdefault(fs, {})[str(seed)] = float(nll.mean())
            res.setdefault("baseline_marginal", {}).setdefault(fs, {})[str(seed)] = float(marg.mean())
            print(f"seed {seed} {fs:13s} vote nll {nll.mean():.4f}, each vote alone {marg.mean():.4f}, on {len(te)} comments", flush=True)
            save(res)


# -------------------------------------------------------------------------------------------------------------- fit

def cmd_fit(args):
    device = pick_device()
    d = load_data(device)
    out_path = WORK / "runs" / f"{args.tag or 'runs'}.json"
    prev = load(out_path) or {"runs": []}
    prev["meta"] = {"protocol": "70/10/20 by comment (ihl.mhs.split), test comments with 3+ raters, rating -1 dropped, vote = rating 2-4",
                    "d_rel": J.D_REL, "e_max": J.E_MAX, **describe(device)}
    for name in args.configs.split(","):
        cfg = {**J.DEFAULTS, **CONFIGS[name]}
        for key in ("lam_z", "lam_b", "lr", "d_z"):
            v = getattr(args, key)
            if v is not None:
                cfg[key] = v
        dd = with_demog(d, cfg)
        for seed in range(args.seeds):
            key = {"config": name, "seed": seed, "holdout_raters": args.holdout_raters, "lam_z": cfg["lam_z"], "lam_b": cfg["lam_b"], "lr": cfg["lr"], "d_z": cfg["d_z"]}
            if any(all(r.get(k_) == v for k_, v in key.items()) for r in prev["runs"]) and not args.force:
                print(f"{name} seed {seed}: done"); continue
            model, res, sp = J.fit(cfg, dd, seed, device, lr=cfg["lr"], holdout_raters=args.holdout_raters, verbose=args.verbose)
            t = res["test"]
            print(f"{name} seed {seed}: val {res['val']['vote_nll_per_rating']:.4f} test vote nll {t['vote_nll']:.4f} rating auc {t['rating_auc']:.4f} "
                  f"item nll {t['item_nll_per_rating']:.4f} rho(mean rating) {t['severity_rho']:.3f} epoch {res['best_epoch']} ({res['minutes']} min)"
                  + (f"; held-out raters: demographics {res['held_out_raters']['demographics']['vote_nll']:.4f}, population "
                     f"{res['held_out_raters']['population']['vote_nll']:.4f}" if "held_out_raters" in res else ""), flush=True)
            prev["runs"] = [r for r in prev["runs"] if not all(r.get(k_) == v for k_, v in key.items())] + [{**key, "tag": args.tag, "cfg": cfg, **res}]
            save(prev, out_path)
            if args.holdout_raters == 0 and args.save:
                J.save_checkpoint(model, cfg, WORK / f"{name}_seed{seed}.pt")


def cmd_collect(args):
    runs = []
    for f in sorted((WORK / "runs").glob("*.json")):
        runs += [r for r in json.loads(f.read_text())["runs"] if not r.get("tag", "").startswith("tune")]
    res = load()
    arms = {}
    for r in runs:
        arms.setdefault(r["config"] + (" [10% raters held out]" if r["holdout_raters"] else ""), {})[r["seed"]] = r
    summary = []
    for name, by in arms.items():
        s_ = sorted(by)
        v = [by[s]["test"]["vote_nll"] for s in s_]
        row = {"arm": name, "seeds": s_, "vote_nll_mean": float(np.mean(v)), "vote_nll_sd": float(np.std(v, ddof=1)) if len(v) > 1 else None,
               "vote_nll_marginal": float(np.mean([by[s]["test"].get("vote_nll_marginal", by[s]["test"]["vote_nll"]) for s in s_])),
               "rating_auc": float(np.mean([by[s]["test"]["rating_auc"] for s in s_])), "item_nll": float(np.mean([by[s]["test"]["item_nll_per_rating"] for s in s_])),
               "rho_mean_rating": float(np.mean([by[s]["test"]["severity_rho"] for s in s_]))}
        if "held_out_raters" in by[s_[0]]:
            h = [by[s]["held_out_raters"] for s in s_]
            dem = [x["demographics"].get("vote_nll_marginal", x["demographics"]["vote_nll"]) for x in h]
            row["held_out"] = {"demographics": float(np.mean(dem)), "population": float(np.mean([x["population"]["vote_nll"] for x in h])),
                               "diff": [float(a - x["population"]["vote_nll"]) for a, x in zip(dem, h)], "scored": "each vote alone"}
            if all("demographics_mixture" in x for x in h):
                row["held_out"]["demographics_mixture"] = float(np.mean([x["demographics_mixture"]["vote_nll"] for x in h]))
                row["held_out"]["diff_mixture"] = [float(x["demographics_mixture"]["vote_nll"] - x["population"]["vote_nll"]) for x in h]
        summary.append(row)
    for fs, by in res.get("baseline", {}).items():
        v = [by[s] for s in sorted(by)]
        bm = res.get("baseline_marginal", {}).get(fs, {})
        summary.append({"arm": f"booster+severity ({fs})", "seeds": sorted(int(s) for s in by), "vote_nll_mean": float(np.mean(v)),
                        "vote_nll_sd": float(np.std(v, ddof=1)) if len(v) > 1 else None,
                        "vote_nll_marginal": float(np.mean(list(bm.values()))) if bm else None})
    res.update({"runs": runs, "summary": sorted(summary, key=lambda r: r["vote_nll_mean"])})
    save(res)
    for r in res["summary"]:
        sd = f"({r['vote_nll_sd']:.4f})" if r["vote_nll_sd"] is not None else ""
        extra = f"  auc {r['rating_auc']:.4f} item {r['item_nll']:.4f} rho {r['rho_mean_rating']:.3f}" if "rating_auc" in r else ""
        mg = f" alone {r['vote_nll_marginal']:.4f}" if r.get("vote_nll_marginal") is not None else ""
        print(f"  {r['arm']:42} {r['vote_nll_mean']:.4f} {sd:9}{mg}{extra}  seeds {len(r['seeds'])}")
        if "held_out" in r:
            print(f"  {'':42} held-out raters: demographics {r['held_out']['demographics']:.4f} population {r['held_out']['population']:.4f} "
                  "diff " + " ".join(f"{x:+.4f}" for x in r["held_out"]["diff"]))
            if "demographics_mixture" in r["held_out"]:
                print(f"  {'':42} demographics with the spread of individuals {r['held_out']['demographics_mixture']:.4f} diff "
                      + " ".join(f"{x:+.4f}" for x in r["held_out"]["diff_mixture"]))


# ---------------------------------------------------------------------------------------------------------- compare

def model_for(name, seed, d, device):
    """The saved model with the configuration it was fitted with (D3CODE's priors differ from the MHS defaults)."""
    model, cfg, dd = J.load_checkpoint(WORK / f"{name}_seed{seed}.pt", d, device, prepare=lambda c: with_demog(d, c))
    return model, dd, cfg


def paired(pc, pairs, seeds, n_boot=2000):
    rng = np.random.default_rng(0)
    out = []
    for a, b in pairs:
        diffs, per_seed = [], []
        for seed in range(seeds):
            if (a, seed) not in pc or (b, seed) not in pc:
                continue
            common = sorted(set(pc[(a, seed)]) & set(pc[(b, seed)]))
            dd = np.array([pc[(a, seed)][c] - pc[(b, seed)][c] for c in common])
            boot = [dd[rng.integers(0, len(dd), len(dd))].mean() for _ in range(n_boot)]
            per_seed.append({"seed": seed, "n": len(dd), "diff": float(dd.mean()), "lo": float(np.percentile(boot, 2.5)), "hi": float(np.percentile(boot, 97.5))})
            diffs.append(dd)
        if not diffs:
            continue
        pooled = [np.mean([x[rng.integers(0, len(x), len(x))].mean() for x in diffs]) for _ in range(n_boot)]
        row = {"a": a, "b": b, "per_seed": per_seed, "pooled": {"diff": float(np.mean([x.mean() for x in diffs])),
               "lo": float(np.percentile(pooled, 2.5)), "hi": float(np.percentile(pooled, 97.5))}}
        out.append(row)
        print(f"{a} minus {b}: pooled {row['pooled']['diff']:+.4f} [{row['pooled']['lo']:+.4f}, {row['pooled']['hi']:+.4f}]; per seed "
              + " ".join(f"{x['diff']:+.4f}" for x in per_seed))
    return out


def cmd_compare(args):
    device = pick_device()
    d = load_data(device)
    pc, calib = {}, {}
    for name in args.configs.split(","):
        for seed in range(args.seeds):
            if not (WORK / f"{name}_seed{seed}.pt").exists():
                continue
            model, dd, _ = model_for(name, seed, d, device)
            sp = J.rating_splits(dd, seed)
            r = J.percomment_nll(model, dd, sp)
            pc[(name, seed)], pc[(name + " marginal", seed)], pc[(name + " recal", seed)] = r["joint"], r["marginal"], r["recal"]
            calib.setdefault(name, []).append(r["theta"])
    for fs in ("graph", "graph_raters", "emb_graph"):
        for seed in range(args.seeds):
            f = WORK / "baseline" / f"{fs}_seed{seed}.npz"
            if f.exists():
                z = np.load(f)
                pc[(f"booster ({fs})", seed)] = dict(zip(z["te"], z["nll"]))
                if "nll_marginal" in z:
                    pc[(f"booster ({fs}) marginal", seed)] = dict(zip(z["te"], z["nll_marginal"]))
    pairs = [tuple(p.split("|")) for p in args.pairs.split(";")]
    out = paired(pc, pairs, args.seeds)
    means = {}
    for (name, seed), v in pc.items():
        means.setdefault(name, []).append(float(np.mean(list(v.values()))))
    print("\nper-arm test vote NLL (mean over comments, then seeds):")
    for name, v in sorted(means.items(), key=lambda kv: np.mean(kv[1])):
        print(f"  {name:44} {np.mean(v):.4f} ({np.std(v, ddof=1) if len(v) > 1 else 0:.4f}) n_seeds {len(v)}")
    res = load()
    res["paired"] = out
    res["percomment_means"] = {k: {"mean": float(np.mean(v)), "per_seed": v} for k, v in means.items()}
    res["recalibration"] = calib
    save(res)


# ------------------------------------------------------------------------------------------- sample and population

def region_shares(d, comments, rater_groups):
    """Per comment and rater group: the group's offensive share among its raters of that comment (nan if none)."""
    rc, rr = d["rating_c"].cpu().numpy(), d["rating_r"].cpu().numpy()
    y = (d["items"].cpu().numpy()[:, 0] >= 2).astype(float)
    pos = {c: i for i, c in enumerate(comments)}
    out = {}
    for g, members in rater_groups.items():
        sel = np.isin(rr, members) & np.isin(rc, comments)
        num, den = np.zeros(len(comments)), np.zeros(len(comments))
        idx = np.array([pos[c] for c in rc[sel]])
        np.add.at(num, idx, y[sel]); np.add.at(den, idx, 1)
        out[g] = (np.where(den > 0, num / np.maximum(den, 1), np.nan), den)
    return out


def cmd_sample(args):
    """Metropolis-within-Gibbs over the rater offsets; MAP against posterior predictive on test ratings; the population
    reweighted to each region (and to the top and bottom quarter of each moral foundation), against the same groups'
    observed offensive shares on held-out comments, overall and by the comment's sampling stratum."""
    device = pick_device()
    d = load_data(device)
    model, dd, cfg = model_for(args.config, args.seed, d, device)
    sp = J.rating_splits(dd, args.seed)
    w = J.item_weights(cfg, device, 1)
    tr = torch.tensor(sp["tr"], device=device)
    t0 = time.time()
    ez, eb, acc = sample_raters(model, dd, dd["rating_c"][tr], dd["rating_r"][tr], dd["items"][tr], w, lam_z=cfg["lam_z"], lam_b=cfg["lam_b"],
                                steps=args.steps, burn=args.burn, thin=args.thin, seed=args.seed)
    print(f"{len(ez)} posterior samples per rater in {(time.time() - t0) / 60:.1f} min, acceptance {acc:.2f}")
    te = sp["te"]
    ci, ri, items = dd["rating_c"][te], dd["rating_r"][te], dd["items"][te]
    with torch.no_grad():
        p_map = model.p_yes(model.utility(ci, ri, dd))
        p_post = torch.stack([model.p_yes(model.utility(ci, ri, dd, eps_z=ez[s], eps_b=eb[s])) for s in range(len(ez))]).mean(0)
    y = J.vote_y(dd, items)

    def vote_nll(p):
        v = -(y * torch.log(p.clamp(min=1e-7)) + (1 - y) * torch.log((1 - p).clamp(min=1e-7)))
        return float(pd.Series(v.cpu().numpy()).groupby(ci.cpu().numpy()).mean().mean())
    res = {"config": args.config, "seed": args.seed, "priors": {"lam_z": cfg["lam_z"], "lam_b": cfg["lam_b"]}, "mh": {"samples": int(len(ez)), "acceptance": acc, "posterior_sd_mean": float(ez.std(0).mean()) if ez.numel() else None},
           "test_vote_nll": {"map": vote_nll(p_map), "posterior": vote_nll(p_post)}}
    te_c = sp["te_comments"]
    share = d["k"].numpy()[te_c] / d["m"].numpy()[te_c]
    ezs, ebs = ez[:: max(1, len(ez) // 10)], eb[:: max(1, len(ez) // 10)]
    p_pop = J.population_p_yes(model, dd, te_c, device, ezs, ebs)
    res["population"] = {"n_test_comments": int(len(te_c)), "mae_share": float(np.abs(p_pop - share).mean()), "rho_share": float(spearmanr(p_pop, share).correlation),
                         "auc_majority": float(roc_auc_score(share > 0.5, p_pop)), "mean_p": float(p_pop.mean()), "mean_share": float(share.mean())}
    # reweighting: regions, and the top and bottom quarter of each moral foundation
    groups = {f"region:{r_}": np.flatnonzero(d["region"] == r_) for r_ in sorted(set(d["region"]))}
    for j, f in enumerate(d3code.MORAL):
        q1, q3 = np.quantile(d["moral"][:, j], [0.25, 0.75])
        groups[f"{f}:low"] = np.flatnonzero(d["moral"][:, j] <= q1)
        groups[f"{f}:high"] = np.flatnonzero(d["moral"][:, j] >= q3)
    obs = region_shares(d, te_c, groups)
    strata = d["subcategory"][te_c]
    rows = {}
    for g, members in groups.items():
        p_g = J.population_p_yes(model, dd, te_c, device, ezs, ebs, rater_subset=members)
        o, n_ = obs[g]
        ok = n_ > 0
        rows[g] = {"n_raters": int(len(members)), "pred": float(p_g[ok].mean()), "obs": float(np.nanmean(o)), "n_ratings": int(n_.sum()),
                   "by_stratum": {s_: {"pred": float(p_g[ok & (strata == s_)].mean()), "obs": float(np.nanmean(o[ok & (strata == s_)]))}
                                  for s_ in sorted(set(strata)) if (ok & (strata == s_)).sum() >= 20}}
        print(f"  {g:28} pred {rows[g]['pred']:.3f} obs {rows[g]['obs']:.3f} ({rows[g]['n_ratings']} test ratings)")
    reg = [g for g in rows if g.startswith("region:")]
    pr, ob = np.array([rows[g]["pred"] for g in reg]), np.array([rows[g]["obs"] for g in reg])
    cells = [(rows[g]["by_stratum"][s_]["pred"], rows[g]["by_stratum"][s_]["obs"]) for g in reg for s_ in rows[g]["by_stratum"]]
    cp, co = np.array(cells).T
    res["reweighting"] = {"groups": rows, "regions_pred_obs_r": float(pearsonr(pr, ob)[0]),
                          "regions_spread": {"pred_sd": float(pr.std()), "obs_sd": float(ob.std())},
                          "region_by_stratum_r": float(pearsonr(cp, co)[0]), "n_cells": int(len(cp))}
    print(f"regions: predicted against observed offensive share r = {res['reweighting']['regions_pred_obs_r']:.2f} "
          f"(spread sd pred {pr.std():.3f}, obs {ob.std():.3f}); region x stratum cells r = {res['reweighting']['region_by_stratum_r']:.2f}")
    out = load()
    out.setdefault("sample", {})[f"{args.config}/seed{args.seed}"] = res
    save(out)


# ---------------------------------------------------------------------------------------------------------- weights

def edge_frame(model, d, comments, device):
    with torch.no_grad():
        cc = torch.as_tensor(comments, device=device)
        en, er, ec = d["edge_node"][cc], d["rel"][d["edge_rel"][cc]], d["edge_cat"][cc]
        h = model.edge_h(en, er, ec)
        w = model.w(h).squeeze(-1).cpu().numpy()
        Mh = model.M(h).cpu().numpy() if model.d_z else None
    en_np, ec_np = en.cpu().numpy(), ec.cpu().numpy()
    kk, jj = np.nonzero(en_np > 0)
    W = pd.DataFrame({"node": [d["nodes"][i - 1] for i in en_np[kk, jj]], "w": w[kk, jj],
                      "carriage": pd.Series(ec_np[kk, jj, :4].argmax(1)).map({0: "stated", 1: "implied_none", 2: "implied_plausible", 3: "implied_high"}).to_numpy(),
                      "valence": pd.Series(ec_np[kk, jj, 4:7].argmax(1)).map({0: "hostile", 1: "supportive", 2: "neutral"}).to_numpy(),
                      "target_type": [J.TARGET_TYPES[t] for t in ec_np[kk, jj, 7:].argmax(1)]})
    if Mh is not None and Mh.shape[-1] == 1:
        W["loading"] = Mh[kk, jj, 0]
    return W


def cmd_weights(args):
    """D3CODE's learned edge weights (hostile edges by carriage, target type, node), the rater axis by region and
    moral foundation, and the node weights set beside the MHS model's (same inventory, same relation space)."""
    device = pick_device()
    d = load_data(device)
    model, dd, cfg = model_for(args.config, args.seed, d, device)
    sp = J.rating_splits(dd, args.seed)
    tr_c = np.setdiff1d(np.arange(len(d["ids"])), sp["te_comments"])
    W = edge_frame(model, dd, tr_c, device)
    H = W[W.valence == "hostile"]
    by_node = H.groupby("node").agg(n=("w", "size"), w=("w", "mean"), **({"loading": ("loading", "mean")} if "loading" in W else {}))
    out = {"config": args.config, "seed": args.seed, "n_edges": int(len(W)),
           "by_valence": W.groupby("valence").w.agg(["size", "mean", "std"]).round(4).to_dict("index"),
           "hostile_by_carriage": H.groupby("carriage").w.agg(["size", "mean", "std"]).round(4).to_dict("index"),
           "hostile_by_target_type": H.groupby("target_type").w.agg(["size", "mean"]).round(4).to_dict("index"),
           "hostile_nodes_top": by_node[by_node.n >= 15].sort_values("w", ascending=False).head(15).round(3).reset_index().to_dict("records"),
           "hostile_nodes_bottom": by_node[by_node.n >= 15].sort_values("w").head(10).round(3).reset_index().to_dict("records"),
           "within_node_sd": float(H.groupby("node").w.std().dropna().mean()), "between_node_sd": float(by_node[by_node.n >= 15].w.std())}
    print(W.groupby("valence").w.agg(["size", "mean", "std"]).round(3).to_string())
    print(H.groupby("carriage").w.agg(["size", "mean", "std"]).round(3).to_string())
    print(H.groupby("target_type").w.agg(["size", "mean"]).round(3).to_string())
    print(by_node[by_node.n >= 15].sort_values("w", ascending=False).head(12).round(3).to_string())
    print(by_node[by_node.n >= 15].sort_values("w").head(8).round(3).to_string())
    # rater axis and thresholds by region and moral foundation
    R = torch.arange(len(d["rater_ids"]), device=device)
    with torch.no_grad():
        b = model.rater_b(R, dd["demog"]).cpu().numpy()
        z = model.rater_z(R, dd["demog"]).cpu().numpy()[:, 0] if model.d_z else None
    out["threshold_by_region"] = {r_: float(b[d["region"] == r_].mean()) for r_ in sorted(set(d["region"]))}
    out["threshold_corr_moral"] = {f: float(np.corrcoef(b, d["moral"][:, j])[0, 1]) for j, f in enumerate(d3code.MORAL)}
    if z is not None:
        out["axis"] = {"z_sd": float(z.std()), "z_by_region": {r_: float(z[d["region"] == r_].mean()) for r_ in sorted(set(d["region"]))},
                       "z_corr_moral": {f: float(np.corrcoef(z, d["moral"][:, j])[0, 1]) for j, f in enumerate(d3code.MORAL)}}
        if "loading" in W:
            out["axis"]["amplified_by_high_z"] = by_node[by_node.n >= 15].sort_values("loading", ascending=False).head(10).round(3).reset_index().to_dict("records")
            out["axis"]["amplified_by_low_z"] = by_node[by_node.n >= 15].sort_values("loading").head(10).round(3).reset_index().to_dict("records")
        print("axis by region: " + ", ".join(f"{k} {v:+.3f}" for k, v in out["axis"]["z_by_region"].items()))
        print("axis corr with moral foundations: " + ", ".join(f"{k} {v:+.2f}" for k, v in out["axis"]["z_corr_moral"].items()))
    print("threshold by region: " + ", ".join(f"{k} {v:+.3f}" for k, v in out["threshold_by_region"].items()))
    print("threshold corr with moral foundations: " + ", ".join(f"{k} {v:+.2f}" for k, v in out["threshold_corr_moral"].items()))
    # the MHS model's node weights on MHS training comments, beside D3CODE's
    dm = J.load_data(device)
    mpath = J.JOINT / f"{args.config}_seed{args.seed}.pt"
    if mpath.exists():
        mm, _, _ = J.load_checkpoint(mpath, dm, device)
        spm = J.rating_splits(dm, args.seed)
        Wm = edge_frame(mm, dm, np.setdiff1d(np.arange(len(dm["ids"])), spm["te_comments"]), device)
        Hm = Wm[Wm.valence == "hostile"].groupby("node").agg(n=("w", "size"), w=("w", "mean"))
        both = by_node.join(Hm, rsuffix="_mhs", how="inner")
        both = both[(both.n >= 15) & (both.n_mhs >= 15) & ~both.index.str.startswith("other:")]
        out["vs_mhs"] = {"n_nodes": int(len(both)), "pearson": float(pearsonr(both.w, both.w_mhs)[0]), "spearman": float(spearmanr(both.w, both.w_mhs).correlation),
                         "type_level": {t: {"d3code": float(H[H.target_type == t].w.mean()), "mhs": float(Wm[(Wm.valence == "hostile") & (Wm.target_type == t)].w.mean())}
                                        for t in J.TARGET_TYPES},
                         "carriage_level": {c: {"d3code": float(H[H.carriage == c].w.mean()), "mhs": float(Wm[(Wm.valence == "hostile") & (Wm.carriage == c)].w.mean())}
                                            for c in ("stated", "implied_none", "implied_plausible", "implied_high")},
                         "largest_gaps": (both.assign(gap=both.w - both.w_mhs).sort_values("gap").iloc[np.r_[0:8, -8:0]].round(3).reset_index()
                                          .to_dict("records"))}
        print(f"node weights against MHS on {len(both)} shared nodes: pearson {out['vs_mhs']['pearson']:.2f} spearman {out['vs_mhs']['spearman']:.2f}")
    res = load()
    res.setdefault("weights", {})[f"{args.config}/seed{args.seed}"] = out
    save(res)


# --------------------------------------------------------------------------------------------------------- transfer

def cmd_transfer(args):
    """Across corpora with no label of the target corpus: the MHS raters' expected hate vote on D3CODE's graphs, and
    the D3CODE raters' expected offensive vote on MHS's and Latent Hatred's graphs (MAP raters, population average)."""
    device = pick_device()
    d = load_data(device)
    dm = J.load_data(device)
    res = load()
    rows = []
    te_d3 = {s: splits(d, s)[2] for s in range(args.seeds)}
    share_d3 = d["k"].numpy() / np.maximum(d["m"].numpy(), 1)
    mhs_m, mhs_k = dm["m"].numpy(), dm["k"].numpy()
    multi = np.flatnonzero(mhs_m >= MIN_RATERS)
    y_lh = dm["lh"]["y"].numpy()
    for name in args.configs.split(","):
        for seed in range(args.seeds):
            row = {"config": name, "seed": seed}
            # MHS model -> D3CODE
            mp = J.JOINT / f"{name}_seed{seed}.pt"
            if mp.exists():
                mm, _, _ = J.load_checkpoint(mp, dm, device)
                mm.text = None
                side = {**dm, "x": d["x_in_mhs_scale"].to(device), "edge_node": d["edge_node"], "edge_rel": d["edge_rel"], "edge_cat": d["edge_cat"],
                        "rel": d["rel"], "text": None}
                p = J.population_p_yes(mm, side, te_d3[seed], device)
                sh = share_d3[te_d3[seed]]
                row["mhs_to_d3code"] = {"auc_majority": float(roc_auc_score(sh > 0.5, p)), "rho_share": float(spearmanr(p, sh).correlation)}
            # D3CODE model -> MHS and Latent Hatred
            if (WORK / f"{name}_seed{seed}.pt").exists():
                model, dd, _ = model_for(name, seed, d, device)
                model.text = None
                side_m = {**dd, "x": d["mhs_x_in_d3_scale"].to(device), "edge_node": dm["edge_node"], "edge_rel": dm["edge_rel"], "edge_cat": dm["edge_cat"],
                          "rel": dm["rel"], "text": None}
                p = J.population_p_yes(model, side_m, multi, device)
                row["d3code_to_mhs"] = {"auc_majority": float(roc_auc_score(mhs_k[multi] / mhs_m[multi] > 0.5, p)),
                                        "rho_share": float(spearmanr(p, mhs_k[multi] / mhs_m[multi]).correlation), "n": int(len(multi))}
                lh = dm["lh"]
                side_l = {**dd, "x": d["lh_x_in_d3_scale"].to(device), "edge_node": lh["edge_node"].to(device), "edge_rel": lh["edge_rel"].to(device),
                          "edge_cat": lh["edge_cat"].to(device), "rel": dm["rel"], "text": None}
                p = J.population_p_yes(model, side_l, np.arange(len(y_lh)), device)
                row["d3code_to_lh"] = {"auc": float(roc_auc_score(y_lh, p))}
                # in-corpus reference: the D3CODE population on its own test comments
                p_own = J.population_p_yes(model, dd, te_d3[seed], device)
                row["d3code_own"] = {"auc_majority": float(roc_auc_score(share_d3[te_d3[seed]] > 0.5, p_own))}
            rows.append(row)
            print(json.dumps(row))
    summ = {}
    for name in args.configs.split(","):
        rs = [r for r in rows if r["config"] == name]
        summ[name] = {k: float(np.mean([r[k][m] for r in rs if k in r])) for k, m in
                      (("mhs_to_d3code", "auc_majority"), ("d3code_to_mhs", "auc_majority"), ("d3code_to_lh", "auc"), ("d3code_own", "auc_majority"))
                      if any(k in r for r in rs)}
        print(f"{name:26} " + "  ".join(f"{k} {v:.3f}" for k, v in summ[name].items()))
    res["transfer"] = {"rows": rows, "summary": summ}
    save(res)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("map")
    p.add_argument("--model", default="claude-opus-5-5"); p.add_argument("--workers", type=int, default=4)
    p.add_argument("--limit", type=int, default=0); p.add_argument("--dry-run", action="store_true")
    p.set_defaults(fn=cmd_map)
    sub.add_parser("data").set_defaults(fn=cmd_data)
    sub.add_parser("collect").set_defaults(fn=cmd_collect)
    p = sub.add_parser("baseline")
    p.add_argument("--seeds", type=int, default=5); p.add_argument("--sets", default="graph,graph+raters,emb+graph")
    p.set_defaults(fn=cmd_baseline)
    p = sub.add_parser("fit")
    p.add_argument("--configs", default="rater_scalar"); p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--holdout-raters", type=float, default=0.0); p.add_argument("--tag", default="")
    for k in ("lam_z", "lam_b", "lr"):
        p.add_argument(f"--{k.replace('_', '-')}", dest=k, type=float, default=None)
    p.add_argument("--d-z", dest="d_z", type=int, default=None)
    p.add_argument("--save", action="store_true"); p.add_argument("--force", action="store_true"); p.add_argument("--verbose", action="store_true")
    p.set_defaults(fn=cmd_fit)
    p = sub.add_parser("compare")
    p.add_argument("--configs", default="rater_scalar,rater_threshold,no_rater,hard_edges,no_edges,full,rater_scalar+text")
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--pairs", default="rater_scalar|booster (graph);rater_scalar recal|booster (graph);rater_scalar+text|booster (emb_graph);"
                                      "rater_scalar|booster (graph_raters);hard_edges|rater_scalar;no_edges|rater_scalar;rater_threshold|rater_scalar;"
                                      "no_rater|rater_threshold;full|rater_scalar")
    p.set_defaults(fn=cmd_compare)
    p = sub.add_parser("sample")
    p.add_argument("--config", default="rater_scalar"); p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=3000); p.add_argument("--burn", type=int, default=1000); p.add_argument("--thin", type=int, default=10)
    p.set_defaults(fn=cmd_sample)
    p = sub.add_parser("weights")
    p.add_argument("--config", default="rater_scalar"); p.add_argument("--seed", type=int, default=0)
    p.set_defaults(fn=cmd_weights)
    p = sub.add_parser("transfer")
    p.add_argument("--configs", default="rater_scalar,full,no_rater,hard_edges,no_edges"); p.add_argument("--seeds", type=int, default=5)
    p.set_defaults(fn=cmd_transfer)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
