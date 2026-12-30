"""The joint rater-edge model on Wikipedia Talk (NEXT.md "One graph, many readers", item 2; ihl.wikitalk,
wikitalk_graph.py for the sample and its graphs).

Is a reader's transformation of the graph more than one axis? MHS raters average 17 ratings, too few for a second
dimension to show. The Wikipedia Talk sample concentrates ratings on heavy workers (several hundred with a hundred
or more ratings in a corpus), with toxicity on one set of comments and attack + aggression (the same worker answering
both questions on the same comment) on a disjoint set. The two corpora's worker ids do not name the same people
(ihl.wikitalk), so each corpus has its own worker index: wt_toxicity (one five-level item, toxic at score <= -1),
wt_attack (items attack and aggression, vote = attack) and wt_aggression (items aggression and attack, vote =
aggressive at score <= -1), the last two sharing the attack corpus's index.

  map       Opus places the hostile-edge target names the MHS inventory has not seen (node_inventory.py's map prompt)
  data      graph features, edges on the MHS inventory, relation PCA, ratings, workers, demographics, embeddings
  fit       the joint model, K = 0 (threshold) / 1 / 2 / 4 / 8 rater dimensions, with the comment effect, per task
  cross     the cross-question test within the attack corpus: an aggression model whose rater parameters are copied
            from the attack model and frozen (or the reverse), against free raters and against no raters; and the
            correlation of the rater parameters fitted independently on the two questions
  depth     the rater models' gain over no raters by the worker's number of training ratings
  collect   tables -> results/exp5/joint_wikitalk.json

    uv run python experiments/joint_wikitalk.py map [--dry-run]
    uv run python experiments/joint_wikitalk.py data
    uv run python experiments/joint_wikitalk.py fit --task toxicity --configs rater_scalar+comment,rater_2d+comment --seeds 3 --save
    uv run python experiments/joint_wikitalk.py cross --from attack --to aggression --seeds 3
    uv run python experiments/joint_wikitalk.py depth --task toxicity
    uv run python experiments/joint_wikitalk.py collect
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))

import joint_rater_edges as J  # noqa: E402

from ihl import graph_features, mhs, wikitalk  # noqa: E402
from ihl.device import describe, pick_device  # noqa: E402
from ihl.embed import embed  # noqa: E402

CAMPAIGN = ROOT / "data" / "wikitalk" / "wikitalk_v8"
MAP_DIR = ROOT / "data" / "wikitalk" / "node_inventory_map"
SAMPLE = ROOT / "data" / "wikitalk" / "sample.json"
WORK = ROOT / "outputs" / "joint_wikitalk"
OUT = ROOT / "results" / "exp5" / "joint_wikitalk.json"
MIN_RATERS = 3
TASK_CORPUS = {"toxicity": "toxicity", "attack": "attack", "aggression": "attack"}
TASK_ITEMS = {"toxicity": ["toxicity"], "attack": ["attack", "aggression"], "aggression": ["aggression", "attack"]}
CONFIGS = {**J.CONFIGS,
           "rater_2d+comment": {"d_z": 2, "comment_effect": "graph"},
           "rater_8d+comment": {"d_z": 8, "comment_effect": "graph"},
           "no_rater+comment": {"d_z": 0, "rater_bias": False, "demographics": False, "comment_effect": "graph"},
           "rater_scalar+comment_nodemog": {"d_z": 1, "demographics": False, "comment_effect": "graph"},
           # the same without the auxiliary item (aux_weight 0): one question's ratings alone; the cross-question test's models
           "rater_scalar+comment_single": {"d_z": 1, "comment_effect": "graph", "aux_weight": 0.0},
           "rater_2d+comment_single": {"d_z": 2, "comment_effect": "graph", "aux_weight": 0.0},
           "rater_4d+comment_single": {"d_z": 4, "comment_effect": "graph", "aux_weight": 0.0},
           "rater_8d+comment_single": {"d_z": 8, "comment_effect": "graph", "aux_weight": 0.0},
           "no_rater+comment_single": {"d_z": 0, "rater_bias": False, "demographics": False, "comment_effect": "graph", "aux_weight": 0.0},
           # the group term of report/group-axis.md over the protected-group nodes (n_groups set by fit --groups)
           "group_offsets+comment": {"d_z": 1, "comment_effect": "graph", "lam_g": 30.0},
           "group_additive+comment": {"d_z": 1, "comment_effect": "graph", "lam_g": 30.0, "group_demog": True, "group_mode": "additive"}}


def data_path(task):
    return WORK / f"wt_{task}_data.pt"


def load(path=None):
    p = path or OUT
    return json.loads(p.read_text()) if p.exists() else {}


def save(res, path=None):
    p = path or OUT
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(res, indent=1, default=float))


# ----------------------------------------------------------------------------------------------- graphs and nodes

def graphs():
    """Graph features and every edge of each graphed comment; ids carry the corpus prefix (tox_<rev>, att_<rev>)."""
    rows, edges = {}, []
    for p in sorted(CAMPAIGN.glob("*.json")):
        g = json.loads(p.read_text())
        rows[str(g["id"])] = graph_features.features(g)
        own = {id(e) for e in graph_features.own_edges(g)}
        for e in g["edges"]:
            edges.append({"id": str(g["id"]), "own": id(e) in own, "relation": e["relation"], "target": e["target"],
                          "target_type": e["target_type"], "stated": bool(e["stated"]), "deniability": e["deniability"], "valence": e["valence"]})
    return pd.DataFrame.from_dict(rows, orient="index").astype(np.float32), pd.DataFrame(edges)


def covered_names():
    prop = json.loads((J.INV / "proposed.json").read_text())
    cov = {(t, m) for t, nodes in prop.items() for n in nodes for m in n["members"]}
    for folder in (J.MAP_DIR, ROOT / "data" / "d3code" / "node_inventory_map"):
        for p in folder.glob("*.json"):
            d = json.loads(p.read_text())
            typ = d["id"].rsplit("_", 1)[0]
            cov |= {(typ, a["name"].strip().lower()) for a in d["assignments"]}
    return prop, cov


def map_items():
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
    print(f"{len(its)} chunks, {sum(len(it['names']) for it in its)} new names to place ({len(C)} distinct hostile target strings)")
    render = lambda it: (f"target type: {it['target_type']}\ninventory: " + "; ".join(it["inventory"])  # noqa: E731
                         + "\nnames to assign:\n" + "\n".join(f"- {t}" for t in it["names"]))
    meta = {"model_id": args.model, "prompt_version": NI.PROMPT_VERSION, "effort": "default", "lane": "cli", "dataset": "wikitalk"}
    stats = graph_local.run(its, MAP_DIR, system=NI.MAP_SYSTEM, schema=NI.MAP_SCHEMA, render=render, keep=("id", "assignments"),
                            meta=meta, pack=1, workers=args.workers, model=args.model, limit=args.limit, dry_run=args.dry_run)
    print(json.dumps({**stats, "usage": graph_local.usage(MAP_DIR)}, indent=1))
    sys.exit(stats["exit"])


def node_map():
    """The MHS node map plus the D3CODE and Wikipedia Talk map passes, restricted to inventory nodes."""
    node_of = J.node_map()
    prop = json.loads((J.INV / "proposed.json").read_text())
    inventory = {t: {n["name"] for n in nodes} for t, nodes in prop.items()}
    for folder in (ROOT / "data" / "d3code" / "node_inventory_map", MAP_DIR):
        for p in folder.glob("*.json"):
            d = json.loads(p.read_text())
            typ = d["id"].rsplit("_", 1)[0]
            for a in d["assignments"]:
                node = a["node"].strip().lower()
                if node in inventory.get(typ, set()):
                    node_of.setdefault((typ, a["name"].strip().lower()), node)
    return node_of


# ------------------------------------------------------------------------------------------------------------ data

def cmd_data(args):
    from sklearn.decomposition import PCA
    sample = json.loads(SAMPLE.read_text())
    G, E = graphs()
    dm = torch.load(J.DATA, weights_only=False)
    x_cols = [f for f in G.columns if not f.startswith("edge:") and f != "n_hostile_edges"]
    assert x_cols == dm["x_cols"], "Wikipedia Talk and MHS graph features differ"
    # relation phrases through the MHS relation PCA (refit as joint_d3code.cmd_data does, checked against the saved table)
    Eall = pd.read_parquet(J.EDGES)
    Eall = Eall[Eall.own]
    rels_all = sorted(Eall.relation.unique())
    Z = embed(rels_all, max_length=32)
    pca = PCA(J.D_REL, random_state=0).fit(Z[np.isin(rels_all, Eall[Eall.domain == "mhs"].relation.unique())])
    assert dm["rels"] == rels_all
    err = float(np.abs(pca.transform(Z[:500]) - dm["rel"][:500].numpy()).max())
    print(f"MHS relation PCA refit: max difference from the saved table {err:.1e}")
    Ew = E[E.own].copy()
    rels = sorted(Ew.relation.unique())
    Zr = pca.transform(embed(rels, max_length=32)).astype(np.float32)
    rel_index = {r_: k for k, r_ in enumerate(rels)}
    nodes = dm["nodes"]
    node_index = {n: k + 1 for k, n in enumerate(nodes)}
    node_of = {k: v for k, v in node_map().items() if v in node_index}
    # one worker index per corpus: the toxicity and attack files number their workers independently (ihl.wikitalk)
    ann = {t: wikitalk.annotations(t) for t in ("toxicity", "attack", "aggression")}
    index = {}
    for corpus in ("toxicity", "attack"):
        ids = set(sample["corpora"][corpus]["ids"])
        workers = sorted(set(ann[corpus][ann[corpus].rev_id.isin(ids)].worker_id))
        demog, demog_cols = wikitalk.demographic_columns(wikitalk.demographics(corpus), workers)
        index[corpus] = (workers, pd.Series(np.arange(len(workers)), index=workers), demog, demog_cols)
        print(f"{corpus}: {len(workers)} workers in the sample, {int(demog[:, -1].sum())} without a survey; {demog.shape[1]} rater columns")
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / "workers.json").write_text(json.dumps({c: [int(w) for w in index[c][0]] for c in index}))
    for task, corpus in TASK_CORPUS.items():
        workers, wpos, demog, demog_cols = index[corpus]
        prefix = corpus[:3]
        rev_ids = sample["corpora"][corpus]["ids"]
        gids = [f"{prefix}_{r}" for r in rev_ids]
        have = [g in G.index for g in gids]
        if not all(have):
            print(f"{task}: {len(gids) - sum(have)} of {len(gids)} comments not graphed yet; using the graphed ones")
        rev_ids = [r for r, h in zip(rev_ids, have) if h]
        gids = [g for g, h in zip(gids, have) if h]
        Xr = G.reindex(gids)[x_cols].to_numpy(np.float32)
        mu, sd = Xr.mean(0), Xr.std(0) + 1e-6
        en, er, ec, fill = J.edge_tables(Ew, node_of, node_index, rel_index, gids)
        hostile = Ew[Ew.id.isin(gids) & (Ew.valence == "hostile")]
        placed = float(np.mean([(t if t in J.TARGET_TYPES else "none", J.clean(s)) in node_of for t, s in zip(hostile.target_type, hostile.target)])) if len(hostile) else 0.0
        # ratings: the primary item first; on the attack corpus both items for each (comment, worker)
        names = TASK_ITEMS[task]
        A = ann[names[0]][ann[names[0]].rev_id.isin(set(rev_ids))][["rev_id", "worker_id", "level", "raw"]].rename(columns={"level": names[0], "raw": "raw0"})
        if len(names) > 1:
            B = ann[names[1]][["rev_id", "worker_id", "level"]].rename(columns={"level": names[1]})
            A = A.merge(B, on=["rev_id", "worker_id"], how="inner")
        cpos = pd.Series(np.arange(len(rev_ids)), index=rev_ids)
        rc, rr = cpos[A.rev_id].to_numpy(), wpos[A.worker_id].to_numpy()
        items = A[names].to_numpy(np.int64)
        levels = [wikitalk.TASKS[n]["levels"] for n in names]
        yes_from = wikitalk.TASKS[names[0]]["yes_from"]
        n = len(rev_ids)
        m = np.bincount(rc, minlength=n)
        k = np.bincount(rc, weights=(items[:, 0] >= yes_from).astype(float), minlength=n)
        # severity oriented so that higher is worse: the attack flag as is, the toxicity and aggression scores negated
        sign = 1.0 if names[0] == "attack" else -1.0
        sev = sign * np.bincount(rc, weights=A.raw0.to_numpy(float), minlength=n) / np.maximum(m, 1)
        per_worker = np.bincount(rr, minlength=len(workers))
        C = wikitalk.comments(corpus).loc[rev_ids]
        T = embed(C.text.tolist())
        data = {"corpus": f"wikitalk_{task}", "task": task, "ids": gids, "rev_ids": rev_ids, "x": torch.tensor((Xr - mu) / sd), "x_cols": x_cols,
                "edge_node": torch.tensor(en), "edge_rel": torch.tensor(er), "edge_cat": torch.tensor(ec), "rel": torch.tensor(Zr), "rels": rels, "nodes": nodes,
                "text": torch.tensor(T), "rating_c": torch.tensor(rc), "rating_r": torch.tensor(rr), "items": torch.tensor(items), "item_names": names,
                "levels": levels, "yes_from": yes_from, "demog": torch.tensor(demog), "demog_cols": demog_cols, "rater_ids": [int(w) for w in workers],
                "k": torch.tensor(k), "m": torch.tensor(m), "irt": torch.tensor(sev.astype(np.float32)),
                "sample": C["sample"].to_numpy(), "ns": C["ns"].to_numpy(), "year": C["year"].to_numpy(),
                "meta": {"relation_pca_refit_err": err, "hostile_on_node": placed, "edges_placed": int(fill.sum()), "no_edge_comments": int((fill == 0).sum()),
                         "workers_100_plus": int((per_worker >= 100).sum()), "workers_20_to_99": int(((per_worker >= 20) & (per_worker < 100)).sum()),
                         "ratings_by_100_plus": float(per_worker[per_worker >= 100].sum() / len(items))}}
        torch.save(data, data_path(task))
        print(f"{task}: {n} comments, {len(items)} ratings by {len(np.unique(rr))} workers (median {np.median(per_worker[per_worker > 0]):.0f} per worker, "
              f"{data['meta']['workers_100_plus']} with 100 or more holding {data['meta']['ratings_by_100_plus']:.2f} of the ratings); "
              f"{fill.sum()} own edges placed ({(fill == 0).sum()} comments without one; {placed:.2f} of hostile edges on an inventory node); "
              f"vote share {(items[:, 0] >= yes_from).mean():.3f}; wrote {data_path(task)}")


def load_data(task, device):
    d = torch.load(data_path(task), weights_only=False)
    for key in ("x", "edge_node", "edge_rel", "edge_cat", "rel", "text", "rating_c", "rating_r", "items", "demog"):
        d[key] = d[key].to(device)
    return d


# -------------------------------------------------------------------------------------------------------------- fit

def run_key(name, seed, cfg, extra=None):
    return {"config": name, "seed": seed, "lam_z": cfg["lam_z"], "lam_b": cfg["lam_b"], "lr": cfg["lr"], "d_z": cfg["d_z"], **(extra or {})}


def normalize(r):
    """A run record with every identity field present: records written before aux_weight and holdout_raters joined the
    key carry them from the stored configuration (aux_weight) and the protocol (no raters held out)."""
    source = json.dumps([r.get("source_task"), r.get("source_cfg")], sort_keys=True) if "source_cfg" in r else None   # a frozen run's source fit
    return {"aux_weight": r["cfg"]["aux_weight"], "holdout_raters": 0.0, "n_groups": r["cfg"].get("n_groups", 0), "source": source, **r}


def matches(r, key):
    return all(normalize(r).get(k_) == v for k_, v in key.items())


def init_cuts_builder(d, seed, inner=None, holdout_raters=0.0):
    """A model whose cutpoints start at the level frequencies of the seed's training ratings (JointModel.init_cuts; the
    same split the fit trains on, held-out raters excluded): the aggression scale has seven levels with two thirds of
    the ratings on one, and from the default spread the fit spends its first dozen epochs on the cutpoints alone,
    where early stopping can leave it."""
    tr = J.rating_splits(d, seed, holdout_raters)["tr"]
    items = d["items"][torch.as_tensor(tr, device=d["items"].device)].cpu().numpy()
    counts = [np.bincount(items[:, k], minlength=lv) for k, lv in enumerate(d["levels"])]

    def builder(cfg, dd, device):
        m = (inner or J.build)(cfg, dd, device)
        m.init_cuts(counts)
        return m
    return builder


def fit_and_record(name, cfg, d, seed, device, runs_path, tag, save_as=None, builder=None, verbose=False, extra=None, holdout_raters=0.0):
    prev = load(runs_path) or {"runs": []}
    key = run_key(name, seed, cfg, {**(extra or {}), "holdout_raters": holdout_raters, "aux_weight": cfg["aux_weight"]})
    recorded = any(matches(r, key) for r in prev["runs"])
    artifacts = save_as is None or (Path(save_as).exists() and J.cfg_path(save_as).exists() and Path(str(save_as).replace(".pt", "_percomment.npz")).exists()
                                    and json.loads(J.cfg_path(save_as).read_text()) == cfg)
    if recorded and artifacts:   # a cached fit is skipped only when everything asked for exists and matches
        print(f"{name} seed {seed}: done"); return None
    model, res, sp = J.fit(cfg, d, seed, device, lr=cfg["lr"], verbose=verbose, builder=init_cuts_builder(d, seed, builder, holdout_raters),
                           holdout_raters=holdout_raters)
    t = res["test"]
    print(f"{name} seed {seed}: val {res['val']['vote_nll_per_rating']:.4f} test vote nll {t['vote_nll']:.4f} (each alone {t['vote_nll_marginal']:.4f}) "
          f"rating auc {t['rating_auc']:.4f} item nll {t['item_nll_per_rating']:.4f} rho(mean score) {t['severity_rho']:.3f} epoch {res['best_epoch']} ({res['minutes']} min)"
          + (f"; held-out raters: demographics {res['held_out_raters']['demographics']['vote_nll']:.4f}, population "
             f"{res['held_out_raters']['population']['vote_nll']:.4f}" if "held_out_raters" in res else ""), flush=True)
    prev["runs"] = [r for r in prev["runs"] if not matches(r, key)] + [{**key, "tag": tag, "cfg": cfg, **res}]
    prev["meta"] = {"protocol": "70/10/20 by comment (ihl.mhs.split) within the task's sample, test comments with 3+ raters", **describe(device)}
    save(prev, runs_path)
    if save_as:
        J.save_checkpoint(model, cfg, save_as)
        weights = J.item_weights(cfg, device, d["items"].shape[1])
        dd = J.zero_x(d) if cfg.get("zero_x") else d   # the data as the model was fitted on it (J.fit applies zero_x itself)
        with torch.no_grad():
            g = J.grouped_eval(model, dd, sp["te"], weights)
        np.savez(Path(str(save_as).replace(".pt", "_percomment.npz")), comments=g["comments"], vote=g["vote"] / g["counts"])
    return model


def protected_group_nodes(d, n_groups):
    """Group index per inventory node (0 = none): the n_groups protected-group nodes with the most hostile own edges in
    the task's comments (joint_groups.node_groups takes the top nodes of any type; here the top node would be
    Wikipedia itself and most of the rest individual editors)."""
    from collections import Counter
    prop = json.loads((J.INV / "proposed.json").read_text())
    protected = {n["name"] for n in prop.get("protected_group", [])}
    en, ec = d["edge_node"].cpu().numpy(), d["edge_cat"].cpu().numpy()
    hostile = (ec[..., 4] > 0.5) & (en > 0)
    cnt = Counter(int(i) for i in en[hostile])
    top = [n for n, _ in cnt.most_common() if d["nodes"][n - 1] in protected][:n_groups]
    ng = torch.zeros(len(d["nodes"]) + 1, dtype=torch.long)
    for k, n in enumerate(top):
        ng[n] = k + 1
    return ng, [d["nodes"][n - 1] for n in top], [cnt[n] for n in top]


SWEEP_LAM_B = (3.0, 10.0, 30.0, 100.0, 300.0, 1000.0)
SWEEP_LAM_Z = (30.0, 100.0, 300.0, 1000.0)
SWEEP_K = ("rater_scalar+comment", "rater_2d+comment", "rater_4d+comment", "rater_8d+comment")


def cmd_sweep(args):
    """Priors on validation, per task: lam_b for the one-axis model at lam_z 300, then lam_z for each K at the chosen
    lam_b, each candidate's validation vote NLL averaged over the seeds' splits (a choice on seed 0 alone left the
    toxicity one-axis model at a prior that fitted two of five seeds badly). MHS's priors (lam_b 10, lam_z 300) were
    chosen at 17 ratings per rater; here the thresholds of workers with hundreds of ratings are fitted, not shrunk,
    and the right prior differs by task. The choice goes to results/exp5/joint_wikitalk.json under priors, where fit
    reads it."""
    device = pick_device()
    d = load_data(args.task, device)
    runs_path = WORK / "sweep" / f"{args.task}.json"
    seeds = range(args.seeds)
    base = CONFIGS["rater_scalar+comment"]
    grid_b = {}
    for lam_b in SWEEP_LAM_B:
        cfg = {**J.DEFAULTS, **base, "lam_b": lam_b}
        for seed in seeds:
            fit_and_record("rater_scalar+comment", cfg, d, seed, device, runs_path, "sweep")
        grid_b[str(lam_b)] = val_of(runs_path, "rater_scalar+comment", cfg, seeds)
    lam_b = min(SWEEP_LAM_B, key=lambda v: grid_b[str(v)]["mean"])
    grid_z, lam_z = {}, {}
    for name in SWEEP_K:
        grid_z[name] = {}
        for lz in SWEEP_LAM_Z:
            cfg = {**J.DEFAULTS, **CONFIGS[name], "lam_b": lam_b, "lam_z": lz}
            for seed in seeds:
                fit_and_record(name, cfg, d, seed, device, runs_path, "sweep")
            grid_z[name][str(lz)] = val_of(runs_path, name, cfg, seeds)
        lam_z[name] = min(SWEEP_LAM_Z, key=lambda v: grid_z[name][str(v)]["mean"])
    res = load()
    res.setdefault("priors", {})[args.task] = {"seeds": args.seeds, "lam_b": lam_b, "lam_z": lam_z, "val_lam_b": grid_b, "val_lam_z": grid_z}
    save(res)
    print(json.dumps({k: res["priors"][args.task][k] for k in ("lam_b", "lam_z")}, indent=1))


def val_of(runs_path, name, cfg, seeds):
    """Validation vote NLL of a swept configuration: the mean over seeds and the per-seed values."""
    vals = {}
    for r in load(runs_path)["runs"]:
        if r["config"] == name and r["seed"] in seeds and r["lam_z"] == cfg["lam_z"] and r["lam_b"] == cfg["lam_b"]:
            vals[r["seed"]] = r["val"]["vote_nll_per_rating"]
    if len(vals) != len(seeds):
        raise KeyError(f"{name} lam_z {cfg['lam_z']} lam_b {cfg['lam_b']}: {len(vals)} of {len(seeds)} seeds")
    return {"mean": float(np.mean(list(vals.values()))), "per_seed": [vals[s] for s in seeds]}


def priors_for(task, name, cfg):
    """The task's swept priors (cmd_sweep) applied to a configuration: lam_b for every rater model, lam_z for the K it
    was chosen for (the group configurations take the one-axis model's)."""
    pri = load().get("priors", {}).get(task)
    if not pri:
        return cfg
    k_name = name.replace("_single", "")
    if name.startswith("group_") or k_name not in pri["lam_z"]:
        k_name = "rater_scalar+comment"
    return {**cfg, "lam_b": pri["lam_b"], "lam_z": pri["lam_z"][k_name]}


def cmd_fit(args):
    device = pick_device()
    d = load_data(args.task, device)
    runs_path = WORK / "runs" / f"{args.task}.json"
    for name in args.configs.split(","):
        cfg = priors_for(args.task, name, {**J.DEFAULTS, **CONFIGS[name]})
        for key in ("lam_z", "lam_b", "lr"):
            v = getattr(args, key)
            if v is not None:
                cfg[key] = v
        extra, dd = None, d
        if name.startswith("group_"):
            ng, names, counts = protected_group_nodes(d, args.groups)
            cfg["n_groups"], cfg["groups"] = len(names), names   # saved with the checkpoint; data_for rebuilds the mapping from them
            dd = {**d, "node_group": ng.to(device)}
            extra = {"groups": names, "hostile_edges_per_group": counts}
            print(f"{name}: {len(names)} protected-group nodes, {sum(counts)} hostile edges ({names[:5]} ...)")
        for seed in range(args.seeds):
            fit_and_record(name, cfg, dd, seed, device, runs_path, args.tag, save_as=WORK / f"{args.task}_{name}_seed{seed}.pt" if args.save and not args.holdout_raters else None,
                           verbose=args.verbose, holdout_raters=args.holdout_raters, extra=extra)


# ------------------------------------------------------------------------------------------------------------ cross

def cmd_cross(args):
    """Rater parameters fitted on one question, frozen, read another: the model on `to` with eps_z, eps_b, A and c copied
    from the `from` model (same worker index) and never trained, against free raters and against no raters; and the
    correlation of independently fitted rater positions and thresholds across the two questions. Every model here
    is fitted to one question alone (aux_weight 0: the other question's ratings, the auxiliary item of the main
    tables, carry no loss), so the source model has never seen the destination question's labels; the single-question
    fits are saved under <config>_single."""
    if TASK_CORPUS[args.frm] != TASK_CORPUS[args.to]:
        raise SystemExit(f"{args.frm} and {args.to} are rated by differently numbered workers; the cross-question test needs one worker index")
    device = pick_device()
    d_to = load_data(args.to, device)
    d_from = load_data(args.frm, device)
    runs_path = WORK / "runs" / f"cross_{args.frm}_to_{args.to}.json"
    base = args.config
    single = f"{base}_single"
    cfg_free = {**priors_for(args.to, base, {**J.DEFAULTS, **CONFIGS[base]}), "aux_weight": 0.0}
    cfg_src = {**priors_for(args.frm, base, {**J.DEFAULTS, **CONFIGS[base]}), "aux_weight": 0.0}
    res = load()
    res.setdefault("cross", {})
    key = f"{args.frm}->{args.to}/{single}"   # one entry per direction and configuration
    res["cross"].setdefault(key, {"config": single, "frm": args.frm, "to": args.to, "seeds": {}})
    for seed in range(args.seeds):
        src = WORK / f"{args.frm}_{single}_seed{seed}.pt"
        m_from = fit_and_record(single, cfg_src, d_from, seed, device, WORK / "runs" / f"{args.frm}.json", args.tag, save_as=src, verbose=args.verbose)
        if m_from is None:
            m_from = J.load_checkpoint(src, d_from, device)[0]
        state = m_from.state_dict()

        def frozen_builder(cfg, d, device, state=state):
            m = J.build(cfg, d, device)
            with torch.no_grad():
                for name in ("eps_z", "eps_b", "A.weight", "c.weight"):
                    if name in state and name in dict(m.named_parameters()):
                        dict(m.named_parameters())[name].copy_(state[name])
            for name, p in m.named_parameters():
                if name in ("eps_z", "eps_b", "A.weight", "c.weight"):
                    p.requires_grad_(False)
            return m

        cfg_frozen = {**cfg_free, "freeze_offsets": True}
        # the frozen run depends on the source fit: its identity is in the key, so a re-chosen source prior refits it
        source = {"source_task": args.frm, "source_cfg": {k: cfg_src[k] for k in ("lam_z", "lam_b", "lr", "d_z", "aux_weight")}}
        fit_and_record(f"{single}@frozen_from_{args.frm}", cfg_frozen, d_to, seed, device, runs_path, args.tag, builder=frozen_builder, verbose=args.verbose, extra=source)
        dst = WORK / f"{args.to}_{single}_seed{seed}.pt"
        m_free = fit_and_record(single, cfg_free, d_to, seed, device, runs_path, args.tag, save_as=dst, verbose=args.verbose)
        cfg_none = {**priors_for(args.to, "no_rater+comment", {**J.DEFAULTS, **CONFIGS["no_rater+comment"]}), "aux_weight": 0.0}
        fit_and_record("no_rater+comment_single", cfg_none, d_to, seed, device, runs_path, args.tag, verbose=args.verbose)
        # independently fitted rater parameters, across questions, on workers with ratings in both training splits
        m_to = m_free if m_free is not None else J.load_checkpoint(dst, d_to, device)[0]
        with torch.no_grad():
            R = len(d_to["rater_ids"])
            rr = torch.arange(R, device=device)
            z_f, b_f = m_from.rater_z(rr, d_from["demog"]), m_from.rater_b(rr, d_from["demog"])
            z_t, b_t = m_to.rater_z(rr, d_to["demog"]), m_to.rater_b(rr, d_to["demog"])
        sp_f, sp_t = J.rating_splits(d_from, seed), J.rating_splits(d_to, seed)
        n_f = np.bincount(d_from["rating_r"].cpu().numpy()[sp_f["tr"]], minlength=R)
        n_t = np.bincount(d_to["rating_r"].cpu().numpy()[sp_t["tr"]], minlength=R)
        from scipy.stats import pearsonr, spearmanr
        rec = {}
        for min_train in (20, 100):
            both = (n_f >= min_train) & (n_t >= min_train)
            bf, bt = b_f.cpu().numpy()[both], b_t.cpu().numpy()[both]
            r_ = {"n_workers_both": int(both.sum()), "threshold_r": float(pearsonr(bf, bt)[0]), "threshold_rho": float(spearmanr(bf, bt).correlation)}
            if z_f is not None and z_t is not None:
                zf, zt = z_f.cpu().numpy()[both], z_t.cpu().numpy()[both]
                if zf.shape[1] == 1:
                    r_["axis_r"] = float(pearsonr(zf[:, 0], zt[:, 0])[0]); r_["axis_rho"] = float(spearmanr(zf[:, 0], zt[:, 0]).correlation)
                else:   # canonical correlations between the two embeddings
                    from sklearn.cross_decomposition import CCA
                    k = zf.shape[1]
                    cca = CCA(n_components=k, max_iter=2000).fit(zf, zt)
                    U, V = cca.transform(zf, zt)
                    r_["axis_canonical_r"] = [float(np.corrcoef(U[:, i], V[:, i])[0, 1]) for i in range(k)]
            rec[f"min_train_{min_train}"] = r_
        res["cross"][key]["seeds"][str(seed)] = rec
        save(res)
        print(f"seed {seed}: {rec}", flush=True)


def data_for(cfg, d, device):
    """The data a saved configuration was fitted on: with the group-node mapping rebuilt from the configuration's group
    count, checked against the group names it recorded, for a group_* checkpoint (J.load_checkpoint's prepare hook)."""
    if not cfg.get("n_groups"):
        return d
    ng, names, _ = protected_group_nodes(d, cfg["n_groups"])
    if "groups" in cfg and names != cfg["groups"]:
        raise ValueError(f"the data's protected-group nodes {names[:3]}... differ from the checkpoint's {cfg['groups'][:3]}...")
    return {**d, "node_group": ng.to(device)}


# ------------------------------------------------------------------------------------------------------------ depth

DEPTH_BINS = [(0, 20), (20, 100), (100, 10 ** 9)]


def cmd_depth(args):
    """Each rater model against no raters, by the worker's depth: test ratings binned by the worker's number of training
    ratings (under 20, 20 to 99, 100 or more), the vote NLL of each rating scored alone (the comment's draw integrated
    out), the paired difference against no_rater+comment pooled over seeds with a bootstrap over comments."""
    device = pick_device()
    d = load_data(args.task, device)
    names = args.configs.split(",")
    per = {}   # name -> seed -> DataFrame(comment, worker, n_train, nll)
    for seed in range(args.seeds):
        sp = J.rating_splits(d, seed)
        n_train = np.bincount(d["rating_r"].cpu().numpy()[sp["tr"]], minlength=len(d["rater_ids"]))
        idx = np.asarray(sp["te"])
        order = np.argsort(d["rating_c"][torch.as_tensor(idx, device=device)].cpu().numpy(), kind="stable")
        rr = d["rating_r"].cpu().numpy()[idx[order]]
        for name in ["no_rater+comment"] + names:
            path = WORK / f"{args.task}_{name}_seed{seed}.pt"
            if not path.exists():
                print(f"{path.name} missing; skipped"); continue
            m, cfg, dd = J.load_checkpoint(path, d, device, prepare=lambda cfg, d=d: data_for(cfg, d, device))
            with torch.no_grad():
                g = J.grouped_eval(m, dd, idx, J.item_weights(cfg, device, d["items"].shape[1]))
            p = np.clip(g["p"], 1e-7, 1 - 1e-7)
            nll = -(g["y"] * np.log(p) + (1 - g["y"]) * np.log(1 - p))
            per.setdefault(name, {})[seed] = pd.DataFrame({"comment": g["rc"], "worker": rr, "n_train": n_train[rr], "nll": nll})
    out = {"task": args.task, "bins": [], "configs": {}}
    base = per.get("no_rater+comment", {})
    for lo, hi in DEPTH_BINS:
        label = f"{lo}+" if hi > 10 ** 8 else f"{lo}-{hi - 1}"
        sel = lambda f: f[(f.n_train >= lo) & (f.n_train < hi)]  # noqa: E731
        n_r = int(np.mean([len(sel(f)) for f in base.values()])) if base else 0
        n_w = int(np.mean([sel(f).worker.nunique() for f in base.values()])) if base else 0
        row = {"bin": label, "test_ratings_per_seed": n_r, "workers_per_seed": n_w,
               "no_rater_nll": float(np.mean([sel(f).nll.mean() for f in base.values()])) if base else None}
        for name in names:
            diffs = []
            for seed, f in per.get(name, {}).items():
                if seed not in base:
                    continue
                a, b = sel(f), sel(base[seed])
                # one row per rating, indexed by its comment: the mean is the difference of the two rating-weighted NLLs in
                # the row, and the bootstrap still resamples comments (every rating of a comment shares its multiplicity)
                diffs.append(pd.Series(a.nll.to_numpy() - b.nll.to_numpy(), index=a.comment.to_numpy()))
            if diffs:
                row[name] = {"nll": float(np.mean([sel(f).nll.mean() for s, f in per[name].items() if s in base])), **J.pooled_paired_ci(diffs)}
        out["bins"].append(row)
        print(json.dumps(row, default=float), flush=True)
    res = load()
    res.setdefault("depth", {})[args.task] = out
    save(res)


# ---------------------------------------------------------------------------------------------------------- collect

HP = ("lam_z", "lam_b", "lr", "aux_weight", "holdout_raters", "n_groups", "source")


def table_rows(runs):
    """Runs grouped into table rows, one per fitted configuration: the name with its priors, learning rate, auxiliary
    weight and held-out-rater fraction. A second setting of the same name (fit --lam_z ..., or --holdout-raters) is
    its own row, labeled with the values that differ, so two models never average into one."""
    groups = {}
    for r in runs:
        r = normalize(r)
        groups.setdefault((r["config"], *(r[k] for k in HP)), []).append(r)
    by_name = {}
    for key in groups:
        by_name.setdefault(key[0], []).append(key)
    rows = {}
    for key, rs in groups.items():
        label, keys = key[0], by_name[key[0]]
        differ = [i for i in range(len(HP)) if len({k[1 + i] for k in keys}) > 1]
        if differ:
            label += " [" + ", ".join(f"{HP[i]}={key[1 + i]}" for i in differ) + "]"
        elif key[1 + HP.index("holdout_raters")]:
            label += f" [{key[1 + HP.index('holdout_raters')]:.0%} raters held out]"
        rows[label] = rs
    return rows


def cmd_collect(args):
    res = load()
    tables = {}
    for f in sorted((WORK / "runs").glob("*.json")):
        runs = load(f).get("runs", [])
        rows = table_rows(runs)
        held = lambda rs: {k_: float(np.mean([r["held_out_raters"][k_]["vote_nll"] for r in rs]))  # noqa: E731
                           for k_, v in rs[0]["held_out_raters"].items() if isinstance(v, dict)}   # n_raters and n_ratings are counts, not metrics
        tables[f.stem] = {name: {"seeds": len(rs), "vote_nll": float(np.mean([r["test"]["vote_nll"] for r in rs])), "vote_nll_sd": float(np.std([r["test"]["vote_nll"] for r in rs])),
                                 "each_vote_alone": float(np.mean([r["test"]["vote_nll_marginal"] for r in rs])),
                                 "rating_auc": float(np.mean([r["test"]["rating_auc"] for r in rs])), "severity_rho": float(np.mean([r["test"]["severity_rho"] for r in rs])),
                                 "best_epoch": [r["best_epoch"] for r in rs], "lam_z": rs[0]["lam_z"], "lam_b": rs[0]["lam_b"],
                                 **({"held_out_raters": held(rs)} if "held_out_raters" in rs[0] else {})}
                          for name, rs in rows.items()}
    # paired differences against the one-axis model, per task; a *_single model (no auxiliary item) against the one-axis
    # model fitted the same way, and the single one-axis model against the ordinary one
    paired = {}
    for task in TASK_CORPUS:
        refs = {}
        for suffix in ("", "_single"):
            for p in sorted(WORK.glob(f"{task}_rater_scalar+comment{suffix}_seed*_percomment.npz")):   # every saved seed
                s = int(p.stem.rsplit("_seed", 1)[1].split("_")[0])
                z = np.load(p); refs.setdefault(suffix, {})[s] = pd.Series(z["vote"], index=z["comments"])
        if "" not in refs:
            continue
        for p in sorted(WORK.glob(f"{task}_*_percomment.npz")):
            name = p.stem[len(task) + 1:].rsplit("_seed", 1)[0]
            s = int(p.stem.rsplit("_seed", 1)[1].split("_")[0])
            suffix = "_single" if name.endswith("_single") and name != "rater_scalar+comment_single" else ""
            ref = refs.get(suffix, {})
            if name == "rater_scalar+comment" or s not in ref:
                continue
            z = np.load(p); other = pd.Series(z["vote"], index=z["comments"]).reindex(ref[s].index)
            paired.setdefault(task, {}).setdefault(name, []).append((other - ref[s]).dropna())
    # the bootstrap resamples comments once for all seeds (a comment in several seeds' test splits carries one multiplicity)
    out_paired = {task: {name: J.pooled_paired_ci(diffs) for name, diffs in names.items()} for task, names in paired.items()}
    res["tables"], res["paired_vs_one_axis"] = tables, out_paired
    for task in TASK_CORPUS:
        if data_path(task).exists():
            d = torch.load(data_path(task), weights_only=False)
            rr = d["rating_r"].numpy()
            cnt = np.bincount(rr)[np.bincount(rr) > 0]
            res.setdefault("data", {})[task] = {"comments": len(d["ids"]), "ratings": int(len(rr)), "workers": int(len(cnt)), "median_ratings_per_worker": float(np.median(cnt)),
                                                 "ratings_per_comment": float(len(rr) / len(d["ids"])), "vote_share": float((d["items"][:, 0] >= d["yes_from"]).float().mean()),
                                                 **d["meta"]}
    save(res)
    print(json.dumps({"tables": tables, "paired_vs_one_axis": out_paired, "data": res.get("data"), "cross": res.get("cross")}, indent=1, default=float))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("map"); p.add_argument("--model", default="claude-opus-5-5"); p.add_argument("--workers", type=int, default=4)
    p.add_argument("--limit", type=int, default=0); p.add_argument("--dry-run", action="store_true"); p.set_defaults(fn=cmd_map)
    sub.add_parser("data").set_defaults(fn=cmd_data)
    p = sub.add_parser("fit"); p.add_argument("--task", required=True, choices=list(TASK_CORPUS)); p.add_argument("--configs", default="rater_scalar+comment")
    p.add_argument("--seeds", type=int, default=3); p.add_argument("--save", action="store_true"); p.add_argument("--verbose", action="store_true")
    p.add_argument("--tag", default=""); p.add_argument("--holdout-raters", type=float, default=0.0)
    p.add_argument("--groups", type=int, default=12, help="protected-group nodes carrying a term in the group_* configurations")
    for key in ("lam_z", "lam_b", "lr"):
        p.add_argument(f"--{key}", type=float, default=None)
    p.set_defaults(fn=cmd_fit)
    p = sub.add_parser("cross"); p.add_argument("--from", dest="frm", default="attack"); p.add_argument("--to", default="aggression")
    p.add_argument("--config", default="rater_scalar+comment"); p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--verbose", action="store_true"); p.add_argument("--tag", default=""); p.set_defaults(fn=cmd_cross)
    p = sub.add_parser("sweep"); p.add_argument("--task", required=True, choices=list(TASK_CORPUS)); p.add_argument("--seeds", type=int, default=5); p.set_defaults(fn=cmd_sweep)
    p = sub.add_parser("depth"); p.add_argument("--task", required=True, choices=list(TASK_CORPUS)); p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--configs", default="rater_scalar+comment,rater_2d+comment,rater_4d+comment,rater_8d+comment"); p.set_defaults(fn=cmd_depth)
    sub.add_parser("collect").set_defaults(fn=cmd_collect)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
