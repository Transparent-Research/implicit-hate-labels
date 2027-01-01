"""Raters and edges modeled jointly on Measuring Hate Speech (ihl.joint; report/joint-rater-edges.md).

Every rating is an ordered-probit read of one latent utility: the comment's edges, each with a continuous weight
learned from the ratings and multiplied by a rater-specific factor, plus the comment's non-edge graph features,
plus the rater's threshold. Rater embeddings are demographics plus a per-rater offset under a Gaussian prior, so a
rater seen only through demographics still gets a prediction. The ten survey items share the utility.

Protocol as experiments/mhs_graph_heads.py: 70/10/20 splits by comment (ihl.mhs.split), seeds 0-4, "unclear" is
no, the headline is the hate-vote NLL per rating averaged per comment over the test comments with three or more
raters (the rating-level boosted probit with the rater's leak-free severity: graph 0.412, embeddings + graph
0.383). Held-out raters: a tenth of the raters' ratings never enter training; their ratings of test comments are
scored with the demographic embedding alone, against no rater information.

    uv run python experiments/joint_rater_edges.py data                      # edges, nodes, relation PCA, items, demographics -> outputs/joint/mhs_data.pt
    uv run python experiments/joint_rater_edges.py fit --configs full,no_rater,... --seeds 5
    uv run python experiments/joint_rater_edges.py sample --seed 0           # MH over the rater offsets; population averages; reweighting; LH transfer
    uv run python experiments/joint_rater_edges.py weights --seed 0          # the learned edge weights and rater factors, as aggregates
    -> results/exp5/joint_rater_edges.json
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from ihl import mhs
from ihl.device import describe, pick_device, seed_everything
from ihl.embed import embed
from ihl.joint import JointModel, sample_raters

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
OUT = ROOT / "results" / "exp5" / "joint_rater_edges.json"
JOINT = ROOT / "outputs" / "joint"
DATA = JOINT / "mhs_data.pt"
EDGES = ROOT / "outputs" / "graphs" / "edges.parquet"
INV = ROOT / "outputs" / "inventory"
MAP_DIR = ROOT / "data" / "exp2" / "node_inventory_map"
ITEMS = ["hatespeech", "sentiment", "respect", "insult", "humiliate", "status", "dehumanize", "violence", "genocide", "attack_defend"]
LEVELS = [3] + [5] * 9
CARRIAGE = {"none": 1, "plausible": 2, "high": 3}
VALENCE = {"hostile": 0, "supportive": 1, "neutral": 2}
TARGET_TYPES = ("protected_group", "political_group", "institution", "individual", "criminal_category", "abstract_idea", "none")
E_MAX = 10
D_REL = 128

HARM_DIMS = ["harm_pathway", "harm_pathway_mildest", "political_extremism", "empathy_stance", "mobilization"]
CONFIGS = {
    "full": {},
    "full+text": {"text": True},
    "no_rater": {"d_z": 0, "rater_bias": False, "demographics": False},
    "rater_threshold": {"d_z": 0},
    "rater_scalar": {"d_z": 1},
    "demog_only": {"freeze_offsets": True},
    "hard_edges": {"edge_mode": "carriage"},
    "no_edges": {"use_edges": False},
    "hate_only": {"aux_weight": 0.0},
    "full+xmlp": {"x_hidden": 64},
    "full+xmlp+text": {"x_hidden": 64, "text": True},
    "rater_scalar+text": {"d_z": 1, "text": True},
    "rater_2d": {"d_z": 2},
    "rater_4d": {"d_z": 4},
    "rater_scalar+hard_edges": {"d_z": 1, "edge_mode": "carriage"},
    # a shared draw per comment, its sd a function of the comment's features (ihl.joint, comment_effect)
    "rater_scalar+comment": {"d_z": 1, "comment_effect": "graph"},
    "rater_scalar+comment_global": {"d_z": 1, "comment_effect": "global"},
    "rater_scalar+text+comment": {"d_z": 1, "text": True, "comment_effect": "graph"},
    "rater_threshold+comment": {"d_z": 0, "comment_effect": "graph"},
    "rater_scalar+hard_edges+comment": {"d_z": 1, "edge_mode": "carriage", "comment_effect": "graph"},
    "no_edges+comment": {"d_z": 1, "use_edges": False, "comment_effect": "graph"},
    "rater_4d+comment": {"d_z": 4, "comment_effect": "graph"},
    # text alone: no edges and the non-edge features zeroed (zero_x), so the comment enters only through its embedding
    "text_only+comment": {"d_z": 1, "use_edges": False, "text": True, "comment_effect": "global", "zero_x": True},
    # the precedent forms (report/prior-art.md): the rater axis reads the graph as Matchbox's item trait, linear in the summed
    # edges with no per-edge gating; or reads only the non-edge features
    "matchbox+comment": {"d_z": 1, "rater_edges": "linear", "comment_effect": "graph"},
    "axis_x_only+comment": {"d_z": 1, "rater_edges": "none", "comment_effect": "graph"},
    # the pool weight constrained (report/architecture-review.md section 7): its sign set by the edge's valence; the node
    # taken out of it; both; hostile edges alone held non-negative
    "signed+comment": {"d_z": 1, "comment_effect": "graph", "edge_sign": "valence"},
    "nonode+comment": {"d_z": 1, "comment_effect": "graph", "w_node": False},
    "signed_nonode+comment": {"d_z": 1, "comment_effect": "graph", "edge_sign": "valence", "w_node": False},
    "signed_hostile+comment": {"d_z": 1, "comment_effect": "graph", "edge_sign": "hostile"},
    # one attention step among a comment's edges before they are weighed (report/residuals.md section 10), free sign and
    # with hostile edges non-negative
    "ctx+comment": {"d_z": 1, "comment_effect": "graph", "edge_ctx": 4},
    "ctx_signed_hostile+comment": {"d_z": 1, "comment_effect": "graph", "edge_ctx": 4, "edge_sign": "hostile"},
    # the comment-level harm dimensions taken out, so the edges must carry the severity they now leave to a . x
    "dims_out+comment": {"d_z": 1, "comment_effect": "graph", "zero_x": HARM_DIMS},
    "dims_out_signed_hostile+comment": {"d_z": 1, "comment_effect": "graph", "zero_x": HARM_DIMS, "edge_sign": "hostile"},
    # the severity written per edge (experiments/edge_severity.py): harm, mobilization and violence on each own edge; with
    # the comment-level harm dimensions out; with a flag on a supportive edge that serves a hostile edge and that act's harm
    "edge_sev+comment": {"d_z": 1, "comment_effect": "graph", "edge_sev": "sev"},
    "edge_sev_dims_out+comment": {"d_z": 1, "comment_effect": "graph", "edge_sev": "sev", "zero_x": HARM_DIMS},
    "edge_sev_serves+comment": {"d_z": 1, "comment_effect": "graph", "edge_sev": "serves"},
}
DEFAULTS = {"d_z": 16, "d_h": 32, "edge_mode": "full", "use_edges": True, "rater_bias": True, "demographics": True, "text": False,
            "aux_weight": 0.5, "freeze_offsets": False, "lam_z": 300.0, "lam_b": 10.0, "lr": 3e-3}   # priors and aux weight chosen on seed-0 validation (report)


# ----------------------------------------------------------------------------------------------------------- data

def node_map():
    """(type, cleaned target) -> node: the proposed inventory's members, the map pass, then (node_inventory.py) the
    all-edges map pass and the extension's nodes, each only where an earlier source left the name unplaced."""
    import node_inventory as NI
    prop = json.loads((INV / "proposed.json").read_text())
    ext = json.loads((INV / "extended.json").read_text()) if (INV / "extended.json").exists() else {}
    node_of, inventory = {}, {}
    for typ, nodes in prop.items():
        inventory[typ] = {n["name"] for n in nodes}
        for n in nodes:
            for m in n["members"]:
                node_of[(typ, m)] = n["name"]
    for d_ in (MAP_DIR, NI.MAP_ALL_DIR):
        for p in sorted(d_.glob("*.json")):
            d = json.loads(p.read_text())
            typ = d["id"].rsplit("_", 1)[0]
            for a in d["assignments"]:
                node = a["node"].strip().lower()
                if node in inventory.get(typ, set()):
                    if d_ == MAP_DIR:
                        node_of[(typ, a["name"].strip().lower())] = node
                    else:
                        node_of.setdefault((typ, a["name"].strip().lower()), node)
    for typ, nodes in ext.items():
        for n in nodes:
            for m in n["members"]:
                node_of.setdefault((typ, m), n["name"])
    return node_of


def extended_nodes() -> list[str]:
    """Node names node_inventory.py extend added beyond the proposed inventory."""
    if not (INV / "extended.json").exists():
        return []
    prop = {n["name"] for v in json.loads((INV / "proposed.json").read_text()).values() for n in v}
    return sorted({n["name"] for v in json.loads((INV / "extended.json").read_text()).values() for n in v} - prop)


def clean(t):
    return str(t).lower().strip().strip("\"'.,;:!?()[]")


def edge_tables(E, node_of, node_index, rel_index, ids):
    """Padded per-comment edge tensors in the order of ids: node idx (0 = pad), relation idx, categorical one-hots."""
    pos = {i: k for k, i in enumerate(ids)}
    n = len(ids)
    en = np.zeros((n, E_MAX), np.int64)
    er = np.zeros((n, E_MAX), np.int64)
    ec = np.zeros((n, E_MAX, 4 + 3 + len(TARGET_TYPES)), np.float32)
    fill = np.zeros(n, int)
    for row in E.itertuples(index=False):
        k = pos.get(row.id)
        if k is None or fill[k] >= E_MAX:
            continue
        j = fill[k]; fill[k] += 1
        typ = row.target_type if row.target_type in TARGET_TYPES else "none"
        node = node_of.get((typ, clean(row.target)), f"other:{typ}")
        en[k, j] = node_index[node]
        er[k, j] = rel_index[row.relation]
        ec[k, j, 0 if row.stated else CARRIAGE.get(row.deniability, 2)] = 1
        ec[k, j, 4 + VALENCE.get(row.valence, 2)] = 1
        ec[k, j, 7 + TARGET_TYPES.index(typ)] = 1
    return en, er, ec, fill


def cmd_data(args):
    from mhs_graph_heads import mhs_graphs
    from stack_lib import corpus
    r = mhs.load_ratings()
    c = mhs.comments(r)
    ids = [str(i) for i in c.index]
    X = mhs_graphs()
    X.index = X.index.astype(str)
    feats = list(X.columns)
    x_cols = [f for f in feats if not f.startswith("edge:") and f != "n_hostile_edges"]
    Xc = X.reindex(ids)[x_cols].to_numpy(np.float32)
    missing = ~np.isfinite(Xc[:, 0])
    Xc = np.nan_to_num(Xc)
    mu, sd = Xc.mean(0), Xc.std(0) + 1e-6
    Xc = (Xc - mu) / sd
    print(f"{len(ids)} comments, {len(x_cols)} non-edge features, {missing.sum()} comments without a graph")
    # edges of both corpora, one relation table
    E = pd.read_parquet(EDGES)
    E = E[E.own].copy()
    rels = sorted(E.relation.unique())
    print(f"{len(rels)} distinct relation phrases to embed")
    Z = embed(rels, max_length=32)
    from sklearn.decomposition import PCA
    pca = PCA(D_REL, random_state=0).fit(Z[np.isin(rels, E[E.domain == "mhs"].relation.unique())])
    Zr = pca.transform(Z).astype(np.float32)
    print(f"relation PCA {D_REL} explains {pca.explained_variance_ratio_.sum():.2f}")
    rel_index = {r_: k for k, r_ in enumerate(rels)}
    node_of = node_map()
    nodes = sorted({n for n in node_of.values()} | {f"other:{t}" for t in TARGET_TYPES})
    node_index = {n: k + 1 for k, n in enumerate(nodes)}
    en, er, ec, fill = edge_tables(E[E.domain == "mhs"], node_of, node_index, rel_index, ids)
    print(f"MHS: {fill.sum()} edges placed, {(fill == 0).sum()} comments without own edges, {len(nodes)} nodes")
    # Latent Hatred, for the transfer test
    df, Xl, feats_l, has_graph = corpus()
    assert feats_l == feats
    Xl = np.nan_to_num(pd.DataFrame(Xl, columns=feats)[x_cols].to_numpy(np.float32))
    Xl = (Xl - mu) / sd
    lids = df.id.tolist()
    enl, erl, ecl, filll = edge_tables(E[E.domain == "lh"], node_of, node_index, rel_index, lids)
    print(f"LH: {filll.sum()} edges placed on {len(lids)} posts")
    # ratings, items, raters, demographics
    cpos = pd.Series(np.arange(len(ids)), index=c.index)
    raters = sorted(r.annotator_id.unique())
    rpos = pd.Series(np.arange(len(raters)), index=raters)
    demog_cols = [col for col in r.columns if col.startswith("annotator_") and r[col].dtype == bool]
    D = r.drop_duplicates("annotator_id").set_index("annotator_id").reindex(raters)
    demog = D[demog_cols].to_numpy(np.float32)
    age = D.annotator_age.to_numpy(np.float32)
    age_missing = ~np.isfinite(age)
    age = np.where(age_missing, 0.0, (age - np.nanmean(age)) / np.nanstd(age))
    demog = np.hstack([demog, age[:, None], age_missing[:, None].astype(np.float32)])
    items = r[ITEMS].to_numpy(np.int64)
    # text embeddings of the comments, for the residual arm: the booster's cached ModernBERT-large embeddings (512 tokens)
    T = embed(c.text.tolist())
    data = {"ids": ids, "x": torch.tensor(Xc), "x_cols": x_cols, "edge_node": torch.tensor(en), "edge_rel": torch.tensor(er), "edge_cat": torch.tensor(ec),
            "rel": torch.tensor(Zr), "rels": rels, "nodes": nodes, "node_of": {f"{t}\t{m}": n for (t, m), n in node_of.items()},
            "text": torch.tensor(T), "rating_c": torch.tensor(cpos[r.comment_id].to_numpy()), "rating_r": torch.tensor(rpos[r.annotator_id].to_numpy()),
            "items": torch.tensor(items), "demog": torch.tensor(demog), "demog_cols": demog_cols + ["age_z", "age_missing"],
            "rater_ids": raters, "k": torch.tensor(c.k.to_numpy()), "m": torch.tensor(c.m.to_numpy()),
            "irt": torch.tensor(r.groupby("comment_id").hate_speech_score.first().reindex(c.index).to_numpy(np.float32)),
            "focus": {g: torch.tensor(c[g].to_numpy()) for g in mhs.FOCUS_GROUPS},
            "lh": {"ids": lids, "x": torch.tensor(Xl), "edge_node": torch.tensor(enl), "edge_rel": torch.tensor(erl), "edge_cat": torch.tensor(ecl),
                   "y": torch.tensor(df.y.to_numpy())}}
    JOINT.mkdir(parents=True, exist_ok=True)
    torch.save(data, DATA)
    print(f"{len(r)} ratings by {len(raters)} raters; demographics {demog.shape[1]} columns; wrote {DATA}")


# ------------------------------------------------------------------------------------------------------------ fit

def load_data(device):
    d = torch.load(DATA, weights_only=False)
    for k in ("x", "edge_node", "edge_rel", "edge_cat", "rel", "text", "rating_c", "rating_r", "items", "demog"):
        d[k] = d[k].to(device)
    return d


def vote_y(d, items):
    """The yes vote: the first item at yes_from or above (MHS: the hate item's top level, 2; D3CODE: offensive, 2 to 4)."""
    return (items[:, 0] >= d.get("yes_from", 2)).float()


def build(cfg, d, device):
    return JointModel(n_nodes=len(d["nodes"]), d_rel=D_REL, n_cat=d["edge_cat"].shape[-1], d_x=d["x"].shape[1], n_raters=len(d["rater_ids"]),
                      d_demog=d["demog"].shape[1], item_levels=d.get("levels", LEVELS), hate_item=0, yes_from=d.get("yes_from"), d_h=cfg["d_h"], d_z=cfg["d_z"], edge_mode=cfg["edge_mode"],
                      use_edges=cfg["use_edges"], rater_bias=cfg["rater_bias"], demographics=cfg["demographics"],
                      d_text=d["text"].shape[1] if cfg["text"] else 0, x_hidden=cfg.get("x_hidden", 0),
                      comment_effect=cfg.get("comment_effect", "none"), n_groups=cfg.get("n_groups", 0), lam_g=cfg.get("lam_g", 100.0),
                      group_demog=bool(cfg.get("group_demog", False)), group_mode=cfg.get("group_mode", "factor"),
                      rater_edges=cfg.get("rater_edges", "factor"), item_latent=bool(cfg.get("item_latent", False)),
                      n_comments=len(d["ids"]), lam_item=cfg.get("lam_item", 10.0), edge_sign=cfg.get("edge_sign", "free"),
                      w_node=cfg.get("w_node", True), edge_ctx=cfg.get("edge_ctx", 0)).to(device)


def cfg_path(path):
    return Path(path).with_suffix(".cfg.json")


def save_checkpoint(model, cfg, path):
    """The weights and, beside them, the configuration they were fitted with (priors and learning rate included), so
    a loader rebuilds the model as fitted rather than from the defaults."""
    torch.save(model.state_dict(), path)
    cfg_path(path).write_text(json.dumps(cfg, indent=1))


def load_checkpoint(path, d, device, prepare=None):
    """Rebuild a saved model with its own configuration. prepare(cfg) returns the data the model is built on, for
    callers whose data depends on the configuration (D3CODE's rater columns); returns (model, cfg, data)."""
    side = cfg_path(path)
    if not side.exists():
        raise FileNotFoundError(f"{side} missing: {Path(path).name} has no saved configuration; refit it with --save")
    cfg = json.loads(side.read_text())
    dd = prepare(cfg) if prepare else d
    if cfg.get("zero_x"):   # the data as the model was fitted on it; callers evaluate with the returned data
        dd = zero_x(dd, cfg["zero_x"])
    if cfg.get("edge_sev"):
        dd = edge_sev(dd, cfg["edge_sev"])
    model = build(cfg, dd, device)
    model.load_state_dict(torch.load(path))
    model.eval()
    return model, cfg, dd


def pooled_paired_ci(diffs, n_boot=2000, seed=0):
    """Mean of per-comment differences pooled over seeds, with a bootstrap that resamples comments once for all seeds
    (a comment held out on several seeds carries one multiplicity in every replicate): diffs is a list of Series
    indexed by comment. Returns mean, lo, hi and the per-seed means."""
    rng = np.random.default_rng(seed)
    ids = np.unique(np.concatenate([x.index.to_numpy() for x in diffs]))
    pos = {c: i for i, c in enumerate(ids)}
    locs = [np.array([pos[c] for c in x.index]) for x in diffs]
    vals = [x.to_numpy() for x in diffs]
    allv, allpos = np.concatenate(vals), np.concatenate(locs)
    boots = []
    for _ in range(n_boot):
        m = np.bincount(rng.integers(0, len(ids), len(ids)), minlength=len(ids)).astype(float)
        w = m[allpos]
        boots.append(float((w * allv).sum() / w.sum()))
    return {"mean": float(allv.mean()), "lo": float(np.percentile(boots, 2.5)), "hi": float(np.percentile(boots, 97.5)),
            "per_seed": [float(v.mean()) for v in vals]}


def item_weights(cfg, device, n_items=len(ITEMS)):
    w = torch.full((n_items,), cfg["aux_weight"] / max(1, n_items - 1), device=device)
    w[0] = 1.0
    return w


def rating_splits(d, seed, holdout_raters=0.0):
    """Rating indices: train, val, test (test = ratings of test comments with 3+ raters), plus held-out raters' test ratings."""
    n_c = len(d["ids"])
    tr_c, va_c, te_c = mhs.split(n_c, seed)
    m = d["m"].numpy()
    te_c = te_c[m[te_c] >= 3]
    rc = d["rating_c"].cpu().numpy()
    rr = d["rating_r"].cpu().numpy()
    in_tr, in_va, in_te = (np.isin(rc, s) for s in (tr_c, va_c, te_c))
    held = np.zeros(len(rr), bool)
    held_raters = np.array([], int)
    if holdout_raters:
        rng = np.random.default_rng(1000 + seed)
        held_raters = rng.choice(len(d["rater_ids"]), int(holdout_raters * len(d["rater_ids"])), replace=False)
        held = np.isin(rr, held_raters)
    return {"tr": np.flatnonzero(in_tr & ~held), "va": np.flatnonzero(in_va & ~held), "te": np.flatnonzero(in_te & ~held),
            "te_held": np.flatnonzero(in_te & held), "te_comments": te_c, "held_raters": held_raters}


def grouped_eval(model, d, idx, weights, eps_z=None, eps_b=None, max_ratings=16384):
    """The ratings idx grouped by comment, in chunks of whole comments: per comment the vote NLL and the weighted item
    NLL of its ratings together (summed; with a comment effect, integrated over the comment's draw), per rating the
    marginal P(yes), the vote and the utility, in the order of idx sorted by comment."""
    idx = np.asarray(idx)
    rc_all = d["rating_c"][torch.as_tensor(idx, device=d["rating_c"].device)].cpu().numpy()
    order = np.argsort(rc_all, kind="stable")
    idx, rc_sorted = idx[order], rc_all[order]
    comments, start, counts = np.unique(rc_sorted, return_index=True, return_counts=True)
    chunk_of = (np.cumsum(counts) - counts) // max_ratings
    dev = d["rating_c"].device
    vote, items_nll, p, u_all, y = [], [], [], [], []
    for ch in np.unique(chunk_of):
        cs = np.flatnonzero(chunk_of == ch)
        sl = torch.as_tensor(idx[start[cs[0]]: start[cs[-1]] + counts[cs[-1]]], device=dev)
        rc_local = torch.as_tensor(np.repeat(np.arange(len(cs)), counts[cs]), device=dev)
        ci, ri, it = d["rating_c"][sl], d["rating_r"][sl], d["items"][sl]
        u = model.utility(ci, ri, d, eps_z=eps_z, eps_b=eps_b)
        g = model.grouped(u, model.comment_s(ci, d), it, weights, rc_local, len(cs))
        vote.append(g["vote"]); items_nll.append(g["items"]); p.append(g["p_yes"]); u_all.append(u); y.append(vote_y(d, it))
    cpu = lambda ts: torch.cat(ts).cpu().numpy()  # noqa: E731
    return {"comments": comments, "counts": counts, "rc": rc_sorted, "vote": cpu(vote), "items": cpu(items_nll), "p": cpu(p),
            "u": cpu(u_all), "y": cpu(y)}


def evaluate(model, d, idx, weights, te_comments, eps_z=None, eps_b=None):
    """Headline: vote NLL per rating averaged per comment over test comments, the comment's votes scored together (the
    booster's metric; without a comment effect, the mean of the per-rating NLL); vote_nll_marginal scores each vote
    alone. Plus rating AUC, item NLL and the Spearman of the comment's mean utility with the dataset's severity."""
    model.eval()
    with torch.no_grad():
        g = grouped_eval(model, d, idx, weights, eps_z, eps_b)
    m = g["counts"]
    pm = np.clip(g["p"], 1e-7, 1 - 1e-7)
    marg = -(g["y"] * np.log(pm) + (1 - g["y"]) * np.log(1 - pm))
    marg_c = pd.Series(marg).groupby(g["rc"]).mean()
    u_c = pd.Series(g["u"]).groupby(g["rc"]).mean()
    irt = d["irt"].numpy()[g["comments"]]
    y = g["y"]
    return {"n_ratings": int(m.sum()), "n_comments": int(len(m)), "vote_nll": float((g["vote"] / m).mean()),
            "vote_nll_marginal": float(marg_c.mean()), "vote_nll_per_rating": float(g["vote"].sum() / m.sum()),
            "item_nll_per_rating": float(g["items"].sum() / m.sum()),
            "rating_auc": float(roc_auc_score(y, g["p"])) if 0 < y.mean() < 1 else None,
            "severity_rho": float(spearmanr(u_c.to_numpy(), irt).correlation)}


def encoder_loss(model, cfg, d):
    """lam_graph x the encoder's own loss on the comments it just encoded (ihl.wordgraph's weak alignment to the graph)."""
    enc = getattr(model, "encoder", None)
    if enc is None or not hasattr(enc, "aux_loss"):
        return 0.0
    if not cfg.get("lam_graph") or enc.last is None:
        enc.last = None
        return 0.0
    return cfg["lam_graph"] * enc.aux_loss(d)


def zero_x(d, spec=True):
    """The data with the non-edge graph features zeroed (configs with zero_x): a . x and the comment draw's sd become constants.
    spec a list of column names (d["x_cols"]) zeroes those columns only."""
    if spec is True:
        return {**d, "x": torch.zeros_like(d["x"])}
    keep = torch.tensor([c not in spec for c in d["x_cols"]], dtype=d["x"].dtype, device=d["x"].device)
    return {**d, "x": d["x"] * keep}


def edge_sev(d, spec):
    """The per-edge severity appended to edge_cat (experiments/edge_severity.py, configs edge_sev*)."""
    import edge_severity
    return edge_severity.with_edge_sev(d, spec)


def fit(cfg, d, seed, device, *, epochs=40, batch=2048, lr=3e-3, patience=6, min_epochs=12, holdout_raters=0.0, verbose=True, builder=None,
        train_idx=None, splits=None):
    """Early stopping on validation vote NLL, but never before min_epochs: the curve is non-monotone (good at epoch 1,
    worse while the rater offsets fit, better again from epoch 10 or so), and a short patience stops at the first dip.
    train_idx replaces the training ratings (a bootstrap resample of training comments, repeats included): a rating
    drawn k times enters the loss with weight k, so a comment's ratings still share one draw and one marginal
    likelihood, counted k times, rather than being merged into one group of 2k ratings. splits replaces the
    protocol's split by comment (a split of each comment's ratings, for the item_latent configurations)."""
    seed_everything(seed)
    if cfg.get("zero_x"):
        d = zero_x(d, cfg["zero_x"])
    if cfg.get("edge_sev"):
        d = edge_sev(d, cfg["edge_sev"])
    sp = dict(splits) if splits is not None else rating_splits(d, seed, holdout_raters)
    mult = None
    if train_idx is not None:
        uniq, cnt = np.unique(np.asarray(train_idx), return_counts=True)
        sp["tr"] = uniq
        mult = torch.zeros(len(d["rating_c"]), device=device)
        mult[torch.as_tensor(uniq, device=device)] = torch.as_tensor(cnt, device=device, dtype=torch.float32)
    model = (builder or build)(cfg, d, device)
    weights = item_weights(cfg, device, d["items"].shape[1])
    offset_params = [getattr(model, n) for n in ("eps_z", "eps_b", "eps_g") if hasattr(model, n)]
    if cfg["freeze_offsets"]:
        for q in offset_params:
            q.requires_grad_(False)
    offsets = {id(q) for q in offset_params}
    # a fine-tuned phrase encoder (ihl.edgeset.PhraseEncoder) trains at its own small rate and outside the L2 penalty
    phrase = {id(p) for n, p in model.named_parameters() if n.startswith("encoder.phrase_encoder.model.")}
    # an encoder of the words (ihl.wordgraph) at its own rate (lr_encoder), likewise outside the penalty
    enc_p = {id(p) for n, p in model.named_parameters() if n.startswith("encoder.") and cfg.get("lr_encoder") and id(p) not in phrase}
    globals_ = [p for p in model.parameters() if id(p) not in offsets and id(p) not in phrase and id(p) not in enc_p and p.requires_grad]
    offs = [p for p in model.parameters() if id(p) in offsets and p.requires_grad]
    groups = ([{"params": globals_, "lr": lr, "weight_decay": 0.0}] + ([{"params": offs, "lr": lr * 3}] if offs else [])
              + ([{"params": [p for p in model.parameters() if id(p) in phrase], "lr": cfg.get("lr_phrase", 2e-5), "weight_decay": 0.01}] if phrase else [])
              + ([{"params": [p for p in model.parameters() if id(p) in enc_p], "lr": cfg["lr_encoder"], "weight_decay": 0.0}] if enc_p else []))
    opt = torch.optim.Adam(groups)
    tr = torch.tensor(sp["tr"], device=device)
    n_tr = len(tr) if mult is None else int(mult.sum().item())
    latent = cfg.get("comment_effect", "none") != "none"
    if latent:   # batches of whole comments: a comment's ratings share its draw
        rc_tr = d["rating_c"][tr].cpu().numpy()
        order = np.argsort(rc_tr, kind="stable")
        tr_sorted = tr[torch.as_tensor(order, device=device)]
        _, start, counts = np.unique(rc_tr[order], return_index=True, return_counts=True)
        start_t, counts_t = torch.as_tensor(start, device=device), torch.as_tensor(counts, device=device)
        per_batch = max(1, int(batch / counts.mean()))
    best, best_state, bad, best_epoch = float("inf"), None, 0, -1
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        if latent:
            permc = torch.randperm(len(counts), device=device)
            for s in range(0, len(permc), per_batch):
                cb = permc[s: s + per_batch]
                cnt, st = counts_t[cb], start_t[cb]
                rc_local = torch.repeat_interleave(torch.arange(len(cb), device=device), cnt)
                offs = torch.arange(int(cnt.sum()), device=device) - torch.repeat_interleave(torch.cumsum(cnt, 0) - cnt, cnt)
                b = tr_sorted[torch.repeat_interleave(st, cnt) + offs]
                ci = d["rating_c"][b]
                u = model.utility(ci, d["rating_r"][b], d)
                g = model.grouped(u, model.comment_s(ci, d), d["items"][b], weights, rc_local, len(cb))
                if mult is None:
                    fit_loss = g["items"].sum() / len(b)
                else:   # each comment's marginal NLL counted as often as the resample drew it
                    wc = mult[tr_sorted[st]]
                    fit_loss = (wc * g["items"]).sum() / mult[b].sum()
                loss = fit_loss + model.prior_penalty(cfg["lam_z"], cfg["lam_b"]) / n_tr + 1e-4 * sum((p ** 2).sum() for p in globals_) / n_tr
                loss = loss + encoder_loss(model, cfg, d)
                opt.zero_grad(); loss.backward(); opt.step()
        else:
            perm = tr[torch.randperm(len(tr), device=device)]   # the unique ratings; n_tr counts multiplicities
            for s in range(0, len(tr), batch):
                b = perm[s: s + batch]
                u = model.utility(d["rating_c"][b], d["rating_r"][b], d)
                total, _ = model.nll(u, d["items"][b], weights)
                fit_loss = total.mean() if mult is None else (mult[b] * total).sum() / mult[b].sum()
                loss = fit_loss + model.prior_penalty(cfg["lam_z"], cfg["lam_b"]) / n_tr + 1e-4 * sum((p ** 2).sum() for p in globals_) / n_tr
                loss = loss + encoder_loss(model, cfg, d)
                opt.zero_grad(); loss.backward(); opt.step()
        va = evaluate(model, d, sp["va"], weights, None)
        if verbose:
            print(f"    epoch {ep} val vote nll {va['vote_nll_per_rating']:.4f} item nll {va['item_nll_per_rating']:.4f} ({(time.time() - t0) / 60:.1f} min)", flush=True)
        if va["vote_nll_per_rating"] < best - 1e-4:
            best, bad, best_epoch = va["vote_nll_per_rating"], 0, ep
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience and ep + 1 >= min_epochs:
                break
    model.load_state_dict(best_state)
    res = {"val": evaluate(model, d, sp["va"], weights, None), "test": evaluate(model, d, sp["te"], weights, sp["te_comments"]),
           "best_epoch": best_epoch, "minutes": round((time.time() - t0) / 60, 1),
           "n_train_ratings": int(n_tr)}
    if holdout_raters:
        held = sp["te_held"]
        zero = lambda name: torch.zeros_like(getattr(model, name)) if hasattr(model, name) else None  # noqa: E731
        res["held_out_raters"] = {"n_raters": int(len(sp["held_raters"])), "n_ratings": int(len(held)),
                                  "demographics": evaluate(model, d, held, weights, None, eps_z=zero("eps_z"), eps_b=zero("eps_b")),
                                  "demographics_mixture": population_vote_nll(model, d, held, sp["held_raters"], seed, own_demographics=True),
                                  "population": population_vote_nll(model, d, held, sp["held_raters"], seed)}
    return model, res, sp


def population_vote_nll(model, d, idx, exclude, seed, n_raters=300, own_demographics=False):
    """No information about the rater: P(yes) averaged over a sample of training raters (their full embeddings).
    With own_demographics, the rated rater's own demographic mean plus each sampled rater's offsets: the prediction
    from demographics that keeps the spread of individuals around them (the demographics-only point estimate,
    offsets at zero, is one rater at the group's center and is overconfident where raters differ widely)."""
    rng = np.random.default_rng(seed)
    pool = np.setdiff1d(np.arange(len(d["rater_ids"])), exclude)
    pick = torch.as_tensor(rng.choice(pool, n_raters, replace=False), device=d["rating_c"].device)
    ci = d["rating_c"][idx]
    y = vote_y(d, d["items"][idx])
    p = torch.zeros(len(idx), device=ci.device)
    model.eval()
    with torch.no_grad():
        if own_demographics:
            ri = d["rating_r"][idx]
            ez = model.eps_z.detach().clone() if hasattr(model, "eps_z") else None
            eb = model.eps_b.detach().clone() if hasattr(model, "eps_b") else None
            for k in pick:
                if ez is not None:
                    ez[ri] = model.eps_z[k]
                if eb is not None:
                    eb[ri] = model.eps_b[k]
                for s in range(0, len(idx), 8192):
                    u = model.utility(ci[s: s + 8192], ri[s: s + 8192], d, eps_z=ez, eps_b=eb)
                    p[s: s + 8192] += model.p_yes(u, model.comment_s(ci[s: s + 8192], d))
            p /= n_raters
        else:
            for s in range(0, len(idx), 512):
                cc = ci[s: s + 512]
                cr = cc.repeat_interleave(n_raters)
                u = model.utility(cr, pick.repeat(len(cc)), d)
                p[s: s + 512] = model.p_yes(u, model.comment_s(cr, d)).view(len(cc), n_raters).mean(1)
    v = -(y * torch.log(p.clamp(min=1e-7)) + (1 - y) * torch.log((1 - p).clamp(min=1e-7)))
    per_comment = pd.Series(v.cpu().numpy()).groupby(ci.cpu().numpy()).mean()
    return {"vote_nll": float(per_comment.mean()), "vote_nll_marginal": float(per_comment.mean()), "vote_nll_per_rating": float(v.mean()),
            "n_comments": int(len(per_comment))}


def cmd_fit(args):
    device = pick_device()
    d = load_data(device)
    out_path = Path(args.out) if args.out else OUT
    prev = json.loads(out_path.read_text()) if out_path.exists() else {"meta": {}, "runs": []}
    prev["meta"] = {"protocol": "70/10/20 by comment (ihl.mhs.split), test comments with 3+ raters, coding unclear_is_no", "items": ITEMS,
                    "levels": LEVELS, "d_rel": D_REL, "e_max": E_MAX, **describe(device)}
    for name in args.configs.split(","):
        cfg = {**DEFAULTS, **CONFIGS[name]}
        for k in ("lam_z", "lam_b", "aux_weight", "lr", "d_z"):
            v = getattr(args, k)
            if v is not None:
                cfg[k] = v
        for seed in range(args.seeds):
            key = {"config": name, "seed": seed, "holdout_raters": args.holdout_raters, "lam_z": cfg["lam_z"], "lam_b": cfg["lam_b"],
                   "aux_weight": cfg["aux_weight"], "lr": cfg["lr"], "d_z": cfg["d_z"]}
            if any(all(r.get(k) == v for k, v in key.items()) for r in prev["runs"]) and not args.force:
                print(f"{name} seed {seed}: done"); continue
            print(f"{name} seed {seed}: {json.dumps({k: v for k, v in cfg.items() if DEFAULTS.get(k) != v})}", flush=True)
            model, res, sp = fit(cfg, d, seed, device, lr=cfg["lr"], holdout_raters=args.holdout_raters, verbose=args.verbose)
            t = res["test"]
            print(f"  val vote nll {res['val']['vote_nll_per_rating']:.4f}  test vote nll {t['vote_nll']:.4f} (per rating {t['vote_nll_per_rating']:.4f}) rating auc {t['rating_auc']:.4f} "
                  f"item nll {t['item_nll_per_rating']:.4f} severity rho {t['severity_rho']:.3f} best epoch {res['best_epoch']} ({res['minutes']} min)"
                  + (f"; held-out raters: demographics {res['held_out_raters']['demographics']['vote_nll']:.4f}, population {res['held_out_raters']['population']['vote_nll']:.4f}"
                     if "held_out_raters" in res else ""), flush=True)
            prev["runs"] = [r for r in prev["runs"] if not all(r.get(k) == v for k, v in key.items())] + [{**key, "tag": args.tag, "cfg": cfg, **res}]
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(prev, indent=1))
            if args.holdout_raters == 0 and args.save:
                save_checkpoint(model, cfg, JOINT / f"{name}_seed{seed}.pt")


# -------------------------------------------------------------------------------------------------------- sample

IDEOLOGY = ("extremely_conservative", "conservative", "slightly_conservative", "neutral", "slightly_liberal", "liberal", "extremely_liberal", "no_opinion")


def ideology_of(d):
    """Each rater's ideology from the one-hots; the release's extremely-liberal column is never set, so a rater with
    no ideology indicator is extremely liberal (1,065 raters; every other rater has exactly one indicator)."""
    cols = d["demog_cols"]
    names = {"extremely_conservative": "annotator_ideology_extremeley_conservative", "conservative": "annotator_ideology_conservative",
             "slightly_conservative": "annotator_ideology_slightly_conservative", "neutral": "annotator_ideology_neutral",
             "slightly_liberal": "annotator_ideology_slightly_liberal", "liberal": "annotator_ideology_liberal",
             "no_opinion": "annotator_ideology_no_opinion"}
    D = d["demog"].cpu().numpy()
    out = np.full(len(D), "extremely_liberal", dtype=object)
    for k, c in names.items():
        out[D[:, cols.index(c)] > 0.5] = k
    return out


def population_p_yes(model, d, comment_idx, ci_device, eps_z_samples=None, eps_b_samples=None, rater_subset=None, chunk=128):
    """P(yes | comment) averaged over the rater population (and over posterior samples of their offsets)."""
    R = len(d["rater_ids"])
    raters = torch.arange(R, device=ci_device) if rater_subset is None else torch.as_tensor(rater_subset, device=ci_device)
    out = torch.zeros(len(comment_idx), device=ci_device)
    S = 1 if eps_z_samples is None else len(eps_z_samples)
    model.eval()
    with torch.no_grad():
        for s in range(S):
            ez = None if eps_z_samples is None else eps_z_samples[s]
            eb = None if eps_b_samples is None else eps_b_samples[s]
            z = model.rater_z(raters, d["demog"], ez)
            b = model.rater_b(raters, d["demog"], eb)
            for a in range(0, len(comment_idx), chunk):
                cc = torch.as_tensor(comment_idx[a: a + chunk], device=ci_device)
                u = model.utility_grid(cc, z, b, d, ri=raters)
                out[a: a + chunk] += model.p_yes(u, model.comment_s(cc, d)[:, None].expand_as(u)).mean(1)
    return (out / S).cpu().numpy()


def cmd_sample(args):
    device = pick_device()
    d = load_data(device)
    path = JOINT / f"{args.config}_seed{args.seed}.pt"
    if not path.exists():
        cfg = {**DEFAULTS, **CONFIGS[args.config]}
        print("fitting the full model first"); model, _, _ = fit(cfg, d, args.seed, device); save_checkpoint(model, cfg, path)
    model, cfg, d = load_checkpoint(path, d, device)   # the data as the model was fitted on it (zero_x applied where configured)
    sp = rating_splits(d, args.seed)
    weights = item_weights(cfg, device)
    tr = torch.tensor(sp["tr"], device=device)
    t0 = time.time()
    ez, eb, acc = sample_raters(model, d, d["rating_c"][tr], d["rating_r"][tr], d["items"][tr], weights, lam_z=cfg["lam_z"], lam_b=cfg["lam_b"],
                                steps=args.steps, burn=args.burn, thin=args.thin, seed=args.seed)
    print(f"{len(ez)} posterior samples per rater in {(time.time() - t0) / 60:.1f} min, mean acceptance {acc:.2f}")
    post_sd = ez.std(0).mean().item(); map_norm = model.eps_z.detach().norm(dim=1).mean().item(); post_norm = ez.mean(0).norm(dim=1).mean().item()
    # test ratings scored at the MAP and under the posterior (log mean predictive)
    te = sp["te"]
    ci, ri, items = d["rating_c"][te], d["rating_r"][te], d["items"][te]
    with torch.no_grad():
        p_map = model.p_yes(model.utility(ci, ri, d))
        p_post = torch.stack([model.p_yes(model.utility(ci, ri, d, eps_z=ez[s], eps_b=eb[s])) for s in range(len(ez))]).mean(0)
    y = vote_y(d, items)
    def vote_nll(p):
        v = -(y * torch.log(p.clamp(min=1e-7)) + (1 - y) * torch.log((1 - p).clamp(min=1e-7)))
        return float(pd.Series(v.cpu().numpy()).groupby(ci.cpu().numpy()).mean().mean())
    res = {"seed": args.seed, "mh": {"steps": args.steps, "burn": args.burn, "thin": args.thin, "samples": int(len(ez)), "acceptance": acc,
                                     "posterior_sd_mean": post_sd, "map_offset_norm": map_norm, "posterior_mean_offset_norm": post_norm},
           "test_vote_nll": {"map": vote_nll(p_map), "posterior": vote_nll(p_post)}}
    # population averages on test comments: against the empirical yes share, MAP raters against posterior
    te_c = sp["te_comments"]
    k, m = d["k"].numpy()[te_c], d["m"].numpy()[te_c]
    share = k / m
    p_pop_map = population_p_yes(model, d, te_c, device)
    p_pop_post = population_p_yes(model, d, te_c, device, ez[:: max(1, len(ez) // 20)], eb[:: max(1, len(ez) // 20)])
    many = m >= 10
    def pop_scores(p):
        return {"mae_share_all": float(np.abs(p - share).mean()), "mae_share_10plus": float(np.abs(p[many] - share[many]).mean()),
                "rho_share_10plus": float(spearmanr(p[many], share[many]).correlation), "auc_majority": float(roc_auc_score(share > 0.5, p)),
                "mean_p": float(p.mean()), "mean_share": float(share.mean())}
    res["population"] = {"n_test_comments": int(len(te_c)), "n_10plus": int(many.sum()), "map": pop_scores(p_pop_map), "posterior": pop_scores(p_pop_post)}
    # reweighting: the pool as conservative raters only, liberal only, by focus group
    ideo = ideology_of(d)
    cons = np.flatnonzero(np.isin(ideo, ["extremely_conservative", "conservative", "slightly_conservative"]))
    lib = np.flatnonzero(np.isin(ideo, ["extremely_liberal", "liberal", "slightly_liberal"]))
    ezs, ebs = ez[:: max(1, len(ez) // 10)], eb[:: max(1, len(ez) // 10)]
    p_cons = population_p_yes(model, d, te_c, device, ezs, ebs, rater_subset=cons)
    p_lib = population_p_yes(model, d, te_c, device, ezs, ebs, rater_subset=lib)
    rew = {"n_conservative": int(len(cons)), "n_liberal": int(len(lib)), "all": {"conservative": float(p_cons.mean()), "liberal": float(p_lib.mean())}}
    for g, flag in d["focus"].items():
        sel = flag.numpy()[te_c]
        if sel.sum() >= 20:
            rew[g] = {"n": int(sel.sum()), "conservative": float(p_cons[sel].mean()), "liberal": float(p_lib[sel].mean()), "share": float(share[sel].mean())}
    res["reweighting"] = rew
    # Latent Hatred transfer: the MHS population's expected vote on each post's graph, against the crowd label
    lh = d["lh"]
    dl = {**d, "x": lh["x"].to(device), "edge_node": lh["edge_node"].to(device), "edge_rel": lh["edge_rel"].to(device), "edge_cat": lh["edge_cat"].to(device),
          "text": None}
    model.text = None
    p_lh = population_p_yes(model, dl, np.arange(len(lh["ids"])), device, ezs, ebs)
    y_lh = lh["y"].numpy()
    from ihl import latent
    _, _, te_lh = latent.split(y_lh, 0)
    res["lh_transfer"] = {"auc_all": float(roc_auc_score(y_lh, p_lh)), "auc_seed0_test": float(roc_auc_score(y_lh[te_lh], p_lh[te_lh])),
                          "mean_p": float(p_lh.mean()), "base_rate": float(y_lh.mean()), "n": int(len(y_lh)),
                          "note": "no Latent Hatred label used; the MHS raters' expected hate vote on the post's graph"}
    prev = json.loads(OUT.read_text()) if OUT.exists() else {"meta": {}, "runs": []}
    prev["sample"] = res
    OUT.write_text(json.dumps(prev, indent=1))
    np.save(JOINT / f"p_lh_population_seed{args.seed}.npy", p_lh)
    print(json.dumps({k: res[k] for k in ("mh", "test_vote_nll", "population", "reweighting", "lh_transfer")}, indent=1))


# ------------------------------------------------------------------------------------------------------- weights

def cmd_weights(args):
    """The learned edge weights on training comments, by valence, carriage and node (hostile edges), and the rater
    axis: per edge the loading M h (with one rater dimension, how much a rater one sd up the axis multiplies that
    edge), the raters' positions on the axis by ideology and gender, and the expected factor for the extreme
    ideology groups."""
    device = pick_device()
    d = load_data(device)
    model, cfg, d = load_checkpoint(JOINT / f"{args.config}_seed{args.seed}.pt", d, device)
    sp = rating_splits(d, args.seed)
    tr_c = np.setdiff1d(np.arange(len(d["ids"])), sp["te_comments"])
    ideo = ideology_of(d)
    with torch.no_grad():
        cc = torch.as_tensor(tr_c, device=device)
        en, er, ec = d["edge_node"][cc], d["rel"][d["edge_rel"][cc]], d["edge_cat"][cc]
        h = model.edge_h(en, er, ec)
        w = model.w(h).squeeze(-1).cpu().numpy()
        Mh = model.M(h).cpu().numpy() if model.d_z else None
        z_all = model.rater_z(torch.arange(len(d["rater_ids"]), device=device), d["demog"]).cpu().numpy() if model.d_z else None
        b_all = model.rater_b(torch.arange(len(d["rater_ids"]), device=device), d["demog"]).cpu().numpy()
    mask = (en > 0).cpu().numpy()
    en_np, ec_np = en.cpu().numpy(), ec.cpu().numpy()
    kk, jj = np.nonzero(mask)
    W = pd.DataFrame({"node": [d["nodes"][i - 1] for i in en_np[kk, jj]], "carriage": ec_np[kk, jj, :4].argmax(1),
                      "valence": ec_np[kk, jj, 4:7].argmax(1), "w": w[kk, jj]})
    W["carriage"] = W.carriage.map({0: "stated", 1: "implied_none", 2: "implied_plausible", 3: "implied_high"})
    W["valence"] = W.valence.map({0: "hostile", 1: "supportive", 2: "neutral"})
    if Mh is not None and Mh.shape[-1] == 1:
        W["loading"] = Mh[kk, jj, 0]
    H = W[W.valence == "hostile"]
    by_node = H.groupby("node").agg(n=("w", "size"), w=("w", "mean"), **({"loading": ("loading", "mean")} if "loading" in W else {}))
    by_node = by_node[by_node.n >= 30]
    out = {"config": args.config, "seed": args.seed, "n_edges": int(len(W)),
           "by_valence": W.groupby("valence").w.agg(["size", "mean", "std"]).round(4).to_dict("index"),
           "hostile_by_carriage": H.groupby("carriage").w.agg(["size", "mean", "std"]).round(4).to_dict("index"),
           "hostile_by_target_type": None,
           "hostile_nodes_top": by_node.sort_values("w", ascending=False).head(20).round(3).reset_index().to_dict("records"),
           "hostile_nodes_bottom": by_node.sort_values("w").head(10).round(3).reset_index().to_dict("records"),
           "within_node_sd": float(H.groupby("node").w.std().dropna().mean()), "between_node_sd": float(by_node.w.std())}
    # target type of each edge, from the categorical block
    tt = ec_np[kk, jj, 7:].argmax(1)
    W["target_type"] = [TARGET_TYPES[t] for t in tt]
    out["hostile_by_target_type"] = W[W.valence == "hostile"].groupby("target_type").w.agg(["size", "mean"]).round(4).to_dict("index")
    print(f"{len(W)} edges on training comments; by valence:\n" + W.groupby("valence").w.agg(["size", "mean", "std"]).round(3).to_string())
    print("hostile edges by carriage:\n" + H.groupby("carriage").w.agg(["size", "mean", "std"]).round(3).to_string())
    print("hostile edges by target type:\n" + W[W.valence == "hostile"].groupby("target_type").w.agg(["size", "mean"]).round(3).to_string())
    print(f"hostile edges: sd of the weight within a node {out['within_node_sd']:.3f}, between node means {out['between_node_sd']:.3f}")
    print("hostile nodes, highest weight:\n" + by_node.sort_values("w", ascending=False).head(15).round(3).to_string())
    print("hostile nodes, lowest weight:\n" + by_node.sort_values("w").head(8).round(3).to_string())
    if "loading" in W and z_all is not None:
        z = z_all[:, 0]
        zsd = float(z.std())
        out["rater_axis"] = {"z_sd": zsd, "z_by_ideology": {k: float(z[ideo == k].mean()) for k in IDEOLOGY if (ideo == k).any()},
                             "b_by_ideology": {k: float(b_all[ideo == k].mean()) for k in IDEOLOGY if (ideo == k).any()},
                             "loading_sd_hostile": float(H.loading.std()),
                             "amplified_by_high_z": by_node.sort_values("loading", ascending=False).head(12).round(3).reset_index().to_dict("records"),
                             "amplified_by_low_z": by_node.sort_values("loading").head(12).round(3).reset_index().to_dict("records"),
                             "corr_w_loading_hostile": float(np.corrcoef(H.w, H.loading)[0, 1])}
        ra = out["rater_axis"]
        print(f"rater axis: z sd {zsd:.3f}; hostile-edge loading sd {ra['loading_sd_hostile']:.3f}; corr(weight, loading) {ra['corr_w_loading_hostile']:+.3f}")
        print("  mean z by ideology: " + ", ".join(f"{k} {v:+.3f}" for k, v in ra["z_by_ideology"].items()))
        print("  mean threshold by ideology: " + ", ".join(f"{k} {v:+.3f}" for k, v in ra["b_by_ideology"].items()))
        print("  hostile nodes a high-z rater amplifies:\n" + by_node.sort_values("loading", ascending=False).head(10).round(3).to_string())
        print("  hostile nodes a low-z rater amplifies:\n" + by_node.sort_values("loading").head(10).round(3).to_string())
    prev = json.loads(OUT.read_text()) if OUT.exists() else {}
    prev.setdefault("weights", {})[f"{args.config}/seed{args.seed}"] = out
    OUT.write_text(json.dumps(prev, indent=1, default=float))


def cmd_transfer(args):
    """The MHS rater population's expected hate vote on every Latent Hatred post's graph (MAP raters, no Latent
    Hatred label), scored by AUC against the crowd's majority label, per config and seed."""
    from ihl import latent
    device = pick_device()
    d = load_data(device)
    y = d["lh"]["y"].numpy()
    _, _, te = latent.split(y, 0)
    out = {}
    for name in args.configs.split(","):
        aucs = []
        for seed in range(args.seeds):
            path = JOINT / f"{name}_seed{seed}.pt"
            if not path.exists():
                continue
            model, cfg_m, dm = load_checkpoint(path, d, device)
            model.text = None
            lh = dm["lh"]   # the data as the model was built (edge_sev configs widen the edge categories of both corpora)
            dl = {**dm, "x": lh["x"].to(device), "edge_node": lh["edge_node"].to(device), "edge_rel": lh["edge_rel"].to(device),
                  "edge_cat": lh["edge_cat"].to(device), "text": None}
            p_ = population_p_yes(model, zero_x(dl, cfg_m["zero_x"]) if cfg_m.get("zero_x") else dl, np.arange(len(y)), device)
            aucs.append({"seed": seed, "auc_all": float(roc_auc_score(y, p_)), "auc_test": float(roc_auc_score(y[te], p_[te])), "mean_p": float(p_.mean())})
        out[name] = aucs
        a = [x["auc_all"] for x in aucs]
        print(f"  {name:28} LH AUC (all 20,391 posts) {np.mean(a):.4f} ({np.std(a, ddof=1) if len(a) > 1 else 0:.4f}) over {len(a)} seeds; "
              f"seed-0 test split {np.mean([x['auc_test'] for x in aucs]):.4f}; mean P(yes) {np.mean([x['mean_p'] for x in aucs]):.3f}")
    prev = json.loads(OUT.read_text()) if OUT.exists() else {}
    prev["lh_transfer"] = {**prev.get("lh_transfer", {}), **out}
    OUT.write_text(json.dumps(prev, indent=1))


def cmd_lh(args):
    """Latent Hatred has no rater ids: characterize its pool collectively. For each post, the MHS model's expected hate
    vote under each ideology group of MHS raters (graph only, no Latent Hatred label); then the crowd's majority label
    as Phi(alpha + beta * Phi^-1(sum_g pi_g p_g)), with pi on the simplex, fitted on the seed-0 train split and scored
    on its test split, against pi fixed at the MHS population's shares and against each group alone."""
    from scipy.optimize import minimize
    from scipy.special import softmax
    from scipy.stats import norm

    from ihl import latent
    device = pick_device()
    d = load_data(device)
    model, cfg, d = load_checkpoint(JOINT / f"{args.config}_seed{args.seed}.pt", d, device)
    model.text = None
    lh = d["lh"]
    dl = {**d, "x": lh["x"].to(device), "edge_node": lh["edge_node"].to(device), "edge_rel": lh["edge_rel"].to(device),
          "edge_cat": lh["edge_cat"].to(device), "text": None}
    if cfg.get("zero_x"):
        dl = zero_x(dl, cfg["zero_x"])
    ideo = ideology_of(d)
    groups = [g for g in IDEOLOGY if (ideo == g).sum() >= 50]
    n_post = len(lh["ids"])
    P = np.column_stack([population_p_yes(model, dl, np.arange(n_post), device, rater_subset=np.flatnonzero(ideo == g)) for g in groups])
    y = lh["y"].numpy().astype(float)
    tr, va, te = latent.split(y.astype(int), 0)
    share = np.array([(ideo == g).mean() for g in groups]); share = share / share.sum()

    def pred(theta, idx, fixed_pi=None):
        pi = fixed_pi if fixed_pi is not None else softmax(np.r_[0.0, theta[2:]])
        q = np.clip(P[idx] @ pi, 1e-6, 1 - 1e-6)
        return np.clip(norm.cdf(theta[0] + theta[1] * norm.ppf(q)), 1e-7, 1 - 1e-7)

    def nll(theta, idx, fixed_pi=None):
        p_ = pred(theta, idx, fixed_pi)
        return -np.mean(y[idx] * np.log(p_) + (1 - y[idx]) * np.log(1 - p_))

    res = {"config": args.config, "seed": args.seed, "groups": groups, "mhs_shares": share.tolist(),
           "group_mean_p": P.mean(0).tolist(), "n_posts": int(n_post), "base_rate": float(y.mean())}
    fits = {}
    fr = minimize(lambda t: nll(t, tr), np.r_[0.0, 1.0, np.zeros(len(groups) - 1)], method="L-BFGS-B")
    fits["mixture"] = (fr.x, None)
    fp = minimize(lambda t: nll(np.r_[t, np.zeros(len(groups) - 1)], tr, share), [0.0, 1.0], method="L-BFGS-B")
    fits["mhs_population"] = (np.r_[fp.x, np.zeros(len(groups) - 1)], share)
    for k, g in enumerate(groups):
        e = np.zeros(len(groups)); e[k] = 1.0
        fg = minimize(lambda t: nll(np.r_[t, np.zeros(len(groups) - 1)], tr, e), [0.0, 1.0], method="L-BFGS-B")
        fits[f"only:{g}"] = (np.r_[fg.x, np.zeros(len(groups) - 1)], e)
    rows = {}
    for name, (theta, fixed) in fits.items():
        pt = pred(theta, te, fixed)
        rows[name] = {"test_nll": float(nll(theta, te, fixed)), "test_auc": float(roc_auc_score(y[te], pt)), "train_nll": float(nll(theta, tr, fixed)),
                      "alpha": float(theta[0]), "beta": float(theta[1]),
                      "pi": (fixed if fixed is not None else softmax(np.r_[0.0, theta[2:]])).tolist()}
    # bootstrap the mixture's pi over training posts, to show how well majority labels identify it
    rng = np.random.default_rng(0)
    boots = []
    for _ in range(args.boot):
        bi = rng.choice(tr, len(tr), replace=True)
        fb = minimize(lambda t: nll(t, bi), np.r_[0.0, 1.0, np.zeros(len(groups) - 1)], method="L-BFGS-B")   # from a uniform mix, not the corner
        boots.append(softmax(np.r_[0.0, fb.x[2:]]))
    boots = np.array(boots)
    rows["mixture"]["pi_ci"] = [[float(np.percentile(boots[:, k], 2.5)), float(np.percentile(boots[:, k], 97.5))] for k in range(len(groups))]
    lib = [k for k, g in enumerate(groups) if g.endswith("liberal")]
    lib_share = boots[:, lib].sum(1)
    rows["mixture"]["liberal_share"] = {"point": float(np.sum([rows["mixture"]["pi"][k] for k in lib])), "lo": float(np.percentile(lib_share, 2.5)),
                                        "hi": float(np.percentile(lib_share, 97.5)), "mhs_population": float(share[lib].sum())}
    res["fits"] = rows
    res["lr_mixture_vs_population_train"] = float(2 * len(tr) * (rows["mhs_population"]["train_nll"] - rows["mixture"]["train_nll"]))
    prev = json.loads(OUT.read_text()) if OUT.exists() else {}
    prev.setdefault("lh_pool", {})[f"{args.config}/seed{args.seed}"] = res
    OUT.write_text(json.dumps(prev, indent=1))
    print(f"{n_post} Latent Hatred posts, base rate {y.mean():.3f}; MHS model's expected vote by ideology group (mean over posts):")
    print("  " + ", ".join(f"{g} {m:.3f}" for g, m in zip(groups, P.mean(0))))
    print(f"spearman between groups' per-post predictions: min {min(spearmanr(P[:, i], P[:, j]).correlation for i in range(len(groups)) for j in range(i)):.4f}")
    for name, r_ in rows.items():
        print(f"  {name:28} test auc {r_['test_auc']:.4f} nll {r_['test_nll']:.4f}  alpha {r_['alpha']:+.3f} beta {r_['beta']:.3f}"
              + ("  pi " + ", ".join(f"{g} {v:.2f} [{lo:.2f},{hi:.2f}]" for g, v, (lo, hi) in zip(groups, r_["pi"], r_["pi_ci"])) if "pi_ci" in r_ else ""))
    print(f"likelihood ratio, mixture against the MHS population's shares, on train: {res['lr_mixture_vs_population_train']:.2f} ({len(groups) - 1} df)")
    ls = rows["mixture"]["liberal_share"]
    print(f"weight on the three liberal groups: {ls['point']:.2f} [{ls['lo']:.2f}, {ls['hi']:.2f}] (MHS population {ls['mhs_population']:.2f})")


def rating_p_yes(model, d, idx):
    model.eval()
    ci, ri = d["rating_c"][idx], d["rating_r"][idx]
    with torch.no_grad():
        p = torch.cat([model.p_yes(model.utility(ci[s: s + 8192], ri[s: s + 8192], d), model.comment_s(ci[s: s + 8192], d))
                       for s in range(0, len(idx), 8192)])
    return p.cpu().numpy(), vote_y(d, d["items"][idx]).cpu().numpy(), ci.cpu().numpy()


def percomment_nll(model, d, sp):
    """Per test comment: the vote NLL with its votes scored together ("joint", the headline; equal to the marginal without
    a comment effect), each vote scored alone ("marginal"), and the marginal after a probit recalibration
    Phi(slope * Phi^-1(p) + shift) fitted on the validation ratings ("recal"; the hate vote is the top level of a
    three-level item that shares its utility with nine others, and comes out under-predicted by about three points)."""
    from scipy.optimize import minimize
    from scipy.stats import norm
    model.eval()
    with torch.no_grad():
        g = grouped_eval(model, d, sp["te"], torch.ones(d["items"].shape[1], device=d["items"].device))
    joint = dict(zip(g["comments"], g["vote"] / g["counts"]))
    pv, yv, _ = rating_p_yes(model, d, sp["va"])
    pt, yt, ct = rating_p_yes(model, d, sp["te"])
    zv, zt = (norm.ppf(np.clip(x, 1e-6, 1 - 1e-6)) for x in (pv, pt))

    def nll(th, z, y):
        q = np.clip(norm.cdf(th[0] * z + th[1]), 1e-7, 1 - 1e-7)
        return -(y * np.log(q) + (1 - y) * np.log(1 - q))
    th = minimize(lambda t: nll(t, zv, yv).mean(), [1.0, 0.0]).x
    raw = pd.Series(nll([1.0, 0.0], zt, yt)).groupby(ct).mean()
    rec = pd.Series(nll(th, zt, yt)).groupby(ct).mean()
    return {"joint": joint, "marginal": dict(zip(raw.index, raw.to_numpy())), "recal": dict(zip(rec.index, rec.to_numpy())),
            "theta": [float(x) for x in th]}


def cmd_compare(args):
    """Paired bootstrap over test comments, per seed and pooled over seeds (resampling within seed), of the joint
    arms against each other and against the booster's saved per-comment NLL (joint_baseline_percomment.py)."""
    device = pick_device()
    d = load_data(device)
    pc, calib = {}, {}
    for name in args.configs.split(","):
        for seed in range(args.seeds):
            path = JOINT / f"{name}_seed{seed}.pt"
            if not path.exists():
                continue
            model, _, dm = load_checkpoint(path, d, device)
            sp = rating_splits(dm, seed)
            r = percomment_nll(model, dm, sp)
            pc[(name, seed)], pc[(name + " marginal", seed)], pc[(name + " recal", seed)] = r["joint"], r["marginal"], r["recal"]
            calib.setdefault(name, []).append(r["theta"])
    for fs in ("graph", "emb_graph"):
        for seed in range(args.seeds):
            f = JOINT / "baseline" / f"{fs}_seed{seed}.npz"
            if f.exists():
                z = np.load(f)
                pc[(f"booster+severity ({fs.replace('_', '+')})", seed)] = dict(zip(z["te"], z["nll"]))
                if "nll_marginal" in z:
                    pc[(f"booster+severity ({fs.replace('_', '+')}) marginal", seed)] = dict(zip(z["te"], z["nll_marginal"]))
    rng = np.random.default_rng(0)
    out = []
    for pair in args.pairs.split(";"):
        a, b = pair.split("|")
        diffs = []
        per_seed = []
        for seed in range(args.seeds):
            if (a, seed) not in pc or (b, seed) not in pc:
                continue
            common = sorted(set(pc[(a, seed)]) & set(pc[(b, seed)]))
            dd = np.array([pc[(a, seed)][c] - pc[(b, seed)][c] for c in common])
            boot = [dd[rng.integers(0, len(dd), len(dd))].mean() for _ in range(args.boot)]
            per_seed.append({"seed": seed, "n": len(dd), "diff": float(dd.mean()), "lo": float(np.percentile(boot, 2.5)), "hi": float(np.percentile(boot, 97.5))})
            diffs.append(dd)
        if not diffs:
            continue
        pooled = [np.mean([x[rng.integers(0, len(x), len(x))].mean() for x in diffs]) for _ in range(args.boot)]
        row = {"a": a, "b": b, "per_seed": per_seed, "pooled": {"diff": float(np.mean([x.mean() for x in diffs])),
               "lo": float(np.percentile(pooled, 2.5)), "hi": float(np.percentile(pooled, 97.5))}}
        out.append(row)
        print(f"{a} minus {b}: pooled {row['pooled']['diff']:+.4f} [{row['pooled']['lo']:+.4f}, {row['pooled']['hi']:+.4f}]; per seed "
              + " ".join(f"{x['diff']:+.4f}[{x['lo']:+.4f},{x['hi']:+.4f}]" for x in per_seed))
    means = {}
    for (name, seed), v in pc.items():
        means.setdefault(name, []).append(float(np.mean(list(v.values()))))
    print("\nper-arm test vote NLL over seeds (mean over comments, then seeds):")
    for name, v in sorted(means.items(), key=lambda kv: np.mean(kv[1])):
        print(f"  {name:44} {np.mean(v):.4f} ({np.std(v, ddof=1) if len(v) > 1 else 0:.4f}) n_seeds {len(v)}")
    prev = json.loads(OUT.read_text()) if OUT.exists() else {}
    prev["paired"] = out
    prev["percomment_means"] = {k: {"mean": float(np.mean(v)), "per_seed": v} for k, v in means.items()}
    prev["recalibration"] = calib
    OUT.write_text(json.dumps(prev, indent=1))


def cmd_collect(args):
    """Merge the workers' run files into results/exp5/joint_rater_edges.json and summarize each arm over seeds,
    with per-seed paired differences against the full model and against the rating-level boosted probit with
    leak-free severity (results/exp1/graph_heads.json, same splits and test comments)."""
    runs = []
    for f in sorted((JOINT / "runs").glob("*.json")):
        runs += [r for r in json.loads(f.read_text())["runs"] if r.get("tag", "") == ""]
    prev = json.loads(OUT.read_text()) if OUT.exists() else {"meta": {}}
    meta = next((json.loads(f.read_text())["meta"] for f in sorted((JOINT / "runs").glob("*.json"))), prev.get("meta", {}))
    base = {}
    for r in json.loads((ROOT / "results" / "exp1" / "graph_heads.json").read_text())["runs"]:
        if r.get("head") == "probit+sev" and r.get("coding") == "unclear_is_no":
            base.setdefault(f"boosted probit + severity ({r['features']})", {})[r["seed"]] = r["all"]["nll"]
    arms = {}
    for r in runs:
        name = r["config"] + (" [10% raters held out]" if r["holdout_raters"] else "")
        arms.setdefault(name, {})[r["seed"]] = r
    full = arms.get("full", {})
    summary = []
    for name, by_seed in list(arms.items()) + [(k, v) for k, v in base.items()]:
        seeds = sorted(by_seed)
        vals = [by_seed[s]["test"]["vote_nll"] if isinstance(by_seed[s], dict) else by_seed[s] for s in seeds]
        row = {"arm": name, "seeds": seeds, "vote_nll_mean": float(np.mean(vals)), "vote_nll_sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else None}
        if isinstance(by_seed[seeds[0]], dict):
            t = [by_seed[s]["test"] for s in seeds]
            row.update({"rating_auc": float(np.mean([x["rating_auc"] for x in t])), "item_nll": float(np.mean([x["item_nll_per_rating"] for x in t])),
                        "severity_rho": float(np.mean([x["severity_rho"] for x in t])), "best_epoch": float(np.mean([by_seed[s]["best_epoch"] for s in seeds]))})
            if "held_out_raters" in by_seed[seeds[0]]:
                h = [by_seed[s]["held_out_raters"] for s in seeds]
                if all("demographics_mixture" in x for x in h):
                    row["held_out_mixture"] = {"demographics_mixture": float(np.mean([x["demographics_mixture"]["vote_nll"] for x in h])),
                                               "diff": [float(x["demographics_mixture"]["vote_nll"] - x["population"]["vote_nll"]) for x in h]}
                row["held_out"] = {"demographics": float(np.mean([x["demographics"].get("vote_nll_marginal", x["demographics"]["vote_nll"]) for x in h])),
                                   "population": float(np.mean([x["population"]["vote_nll"] for x in h])),
                                   "diff": [float(x["demographics"].get("vote_nll_marginal", x["demographics"]["vote_nll"]) - x["population"]["vote_nll"]) for x in h]}
        common = [s for s in seeds if s in full]
        if name != "full" and common and "held" not in name:
            row["minus_full"] = [float(v - full[s]["test"]["vote_nll"]) for s, v in zip(seeds, vals) if s in full]
        summary.append(row)
    for b in base:
        bs = base[b]
        if full:
            next(r for r in summary if r["arm"] == "full")[f"minus_{b}"] = [float(full[s]["test"]["vote_nll"] - bs[s]) for s in sorted(full) if s in bs]
    prev.update({"meta": meta, "runs": runs, "summary": summary})
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(prev, indent=1))
    print(f"{'arm':44} {'vote nll':>16} {'rating auc':>10} {'item nll':>8} {'sev rho':>7}  diff vs full, per seed")
    for r in summary:
        sd = f" ({r['vote_nll_sd']:.4f})" if r["vote_nll_sd"] is not None else ""
        extra = f" {r['rating_auc']:10.4f} {r['item_nll']:8.4f} {r['severity_rho']:7.3f}" if "rating_auc" in r else " " * 28
        diff = " ".join(f"{x:+.4f}" for x in r.get("minus_full", []))
        print(f"{r['arm']:44} {r['vote_nll_mean']:.4f}{sd:>9}{extra}  {diff}")
        if "held_out" in r:
            print(f"{'':44} held-out raters: demographics {r['held_out']['demographics']:.4f}, population {r['held_out']['population']:.4f}, "
                  f"diff per seed " + " ".join(f"{x:+.4f}" for x in r["held_out"]["diff"]))
    fr = next((r for r in summary if r["arm"] == "full"), None)
    if fr:
        for k, v in fr.items():
            if k.startswith("minus_boosted"):
                print(f"full minus {k[6:]}: " + " ".join(f"{x:+.4f}" for x in v) + f"  mean {np.mean(v):+.4f}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("data").set_defaults(fn=cmd_data)
    sub.add_parser("collect").set_defaults(fn=cmd_collect)
    p = sub.add_parser("compare")
    p.add_argument("--configs", default="rater_scalar,rater_scalar+text,full,full+text,no_rater,rater_threshold,rater_2d,rater_4d,demog_only,"
                                        "hard_edges,rater_scalar+hard_edges,no_edges,hate_only,full+xmlp,rater_scalar+comment,rater_scalar+comment_global,"
                                        "rater_scalar+text+comment,rater_threshold+comment,rater_scalar+hard_edges+comment,no_edges+comment,rater_4d+comment")
    p.add_argument("--pairs", default="rater_scalar recal|booster+severity (graph);rater_scalar|booster+severity (graph);"
                                      "rater_scalar+text recal|booster+severity (emb+graph);rater_scalar+text|booster+severity (emb+graph);"
                                      "rater_scalar+hard_edges recal|rater_scalar recal;rater_scalar recal|rater_threshold recal;rater_threshold recal|no_rater recal;"
                                      "rater_scalar recal|full recal;rater_scalar recal|rater_2d recal;no_edges recal|rater_scalar recal;hard_edges recal|rater_scalar recal;"
                                      # like for like: each vote scored alone on both sides, and the comment's votes scored together on both sides
                                      "rater_scalar|booster+severity (graph) marginal;rater_scalar+text|booster+severity (emb+graph) marginal;"
                                      "rater_scalar+comment|booster+severity (graph);rater_scalar+text+comment|booster+severity (emb+graph);"
                                      "rater_scalar+comment|rater_scalar;rater_scalar+comment marginal|rater_scalar;rater_scalar+text+comment|rater_scalar+text;"
                                      "rater_scalar+hard_edges+comment|rater_scalar+comment;no_edges+comment|rater_scalar+comment;"
                                      "rater_threshold+comment|rater_scalar+comment;rater_4d+comment|rater_scalar+comment;rater_scalar+comment_global|rater_scalar+comment")
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--boot", type=int, default=2000)
    p.set_defaults(fn=cmd_compare)
    p = sub.add_parser("fit")
    p.add_argument("--configs", default="full")
    p.add_argument("--seeds", type=int, default=1)
    p.add_argument("--holdout-raters", type=float, default=0.0)
    p.add_argument("--lam-z", type=float, default=None)
    p.add_argument("--lam-b", type=float, default=None)
    p.add_argument("--aux-weight", type=float, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--d-z", type=int, default=None)
    p.add_argument("--tag", default="", help="free label stored with the run")
    p.add_argument("--out", default="", help="results file (default results/exp5/joint_rater_edges.json); tuning grids write elsewhere")
    p.add_argument("--force", action="store_true")
    p.add_argument("--save", action="store_true", help="save the full model's state for sample/weights")
    p.add_argument("--verbose", action="store_true")
    p.set_defaults(fn=cmd_fit)
    p = sub.add_parser("sample")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--config", default="rater_scalar")
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--burn", type=int, default=1000)
    p.add_argument("--thin", type=int, default=10)
    p.set_defaults(fn=cmd_sample)
    p = sub.add_parser("transfer")
    p.add_argument("--configs", default="rater_scalar,full,rater_threshold,no_rater,hard_edges,rater_scalar+hard_edges,no_edges,"
                                        "rater_scalar+comment,rater_scalar+hard_edges+comment,no_edges+comment")
    p.add_argument("--seeds", type=int, default=5)
    p.set_defaults(fn=cmd_transfer)
    p = sub.add_parser("lh")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--config", default="rater_scalar")
    p.add_argument("--boot", type=int, default=200)
    p.set_defaults(fn=cmd_lh)
    p = sub.add_parser("weights")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--config", default="rater_scalar")
    p.set_defaults(fn=cmd_weights)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
