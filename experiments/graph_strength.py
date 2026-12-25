"""A strength per edge from the LLM (item 4 of NEXT.md's edge-weights list): the v9 prompt on a 1,000-post sample.

The v8 graph has no edge weights: an edge is present or not, stated or implied at a deniability level, and the
query supplies one weight per edge type. v9 adds one field to every edge, strength 0-100: how strongly the post
carries that edge for its intended audience (force and clarity, not harm, which stays in harm_pathway). The
sample is a dqp draw from the seed-0 Latent Hatred test split, 500 per class, graphed on the subscription lane
with Opus 5.5 at the default effort, like every v8 graph of record.

    uv run python experiments/graph_strength.py draw                       # data/exp2/graph_v9_strength_draw.json
    uv run python experiments/graph_strength.py run [--dry-run] [--limit N]  # data/exp2/graph_v9_strength/<id>.json
    OMP_NUM_THREADS=1 uv run python experiments/graph_strength.py analyze   # results/exp2/graph_strength.json

The analysis, 5-fold stratified CV repeated over seeds on the drawn posts, same folds for every arm:
  v8_hard          the 45 features of the v8 graph of record (the prompt-change noise floor)
  v9_hard          the 45 features of the v9 graph, strengths ignored
  v9_strength      the 28 edge indicators replaced by the strongest strength of that edge type (0 when absent),
                   the other 17 features as in v9_hard
  v9_both          v9_hard plus the 28 strength columns and three summaries (max, mean, count-weighted sum)
each read by the L2 probit (judge_query.fit_probit) and by HistGradientBoosting, with paired bootstraps against
v9_hard. Descriptives: strength by stated / deniability, v8-v9 agreement on the hard features, and the rank
correlation of Opus's strength with the local predictors' edge probabilities (soft_graph_stack.py's frozen probe,
and the multi-task heads when their predictions exist).
"""

import argparse
import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from ihl import graph_features, latent

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "exp2"
OUT = ROOT / "results" / "exp2"
PREDS = ROOT / "outputs" / "preds"
CAMPAIGN = "graph_v9_strength"
PROMPT_VERSION = "v9-graph-strength"
DQP = os.environ.get("DQP_BIN", str(Path.home() / "Documents/solo/data-quality-pipeline/target/release/dqp"))

STRENGTH_TEXT = """  strength is an integer from 0 to 100: how strongly the post carries this edge for its intended audience,
  the force and clarity of the relation as expressed. 100 is an edge the post states outright and with full
  force; around 50 an edge clearly present but hedged, partial, mild or carried by one word; near 0 a faint
  trace a reader could easily miss. Judge force and clarity, not how harmful the relation is (that is
  harm_pathway) and not whether the speaker could deny it (that is deniability); a stated edge can be weak and
  an implied edge can be strong."""


def v9_prompt_and_schema():
    from exp2_graph import SCHEMA, SYSTEM
    anchor = "  valence is hostile, supportive, or neutral."
    assert anchor in SYSTEM, "the v8 prompt changed; place the strength instruction by hand"
    system = SYSTEM.replace(anchor, anchor + "\n" + STRENGTH_TEXT)
    schema = copy.deepcopy(SCHEMA)
    item = schema["properties"]["items"]["items"]
    for edge in (item["properties"]["edges"]["items"], item["properties"]["alternate_readings"]["items"]["properties"]["edges"]["items"]):
        edge["properties"]["strength"] = {"type": "integer", "minimum": 0, "maximum": 100}
        if "strength" not in edge["required"]:   # both edge lists share one schema object, deepcopy keeps the aliasing
            edge["required"] = list(edge["required"]) + ["strength"]
    return system, schema


def draw_path():
    return DATA / f"{CAMPAIGN}_draw.json"


def load_draw() -> pd.DataFrame:
    d = json.loads(draw_path().read_text())
    return pd.DataFrame(d["rows"]).set_index("key")


def test_split(seed=0) -> pd.DataFrame:
    df = latent.load_binary()
    _, _, te = latent.split(df.y.to_numpy(), seed)
    return df.iloc[te].set_index("id")


def cmd_draw(args):
    te = test_split(args.seed)
    pop = DATA / f"{CAMPAIGN}_population.jsonl"
    with pop.open("w") as f:
        for pid, row in te.iterrows():
            f.write(json.dumps({"key": str(pid), "stratum": "hate" if row.y == 1 else "not"}) + "\n")
    cmd = [DQP, "draw", "--population", str(pop), "--key", "key", "--stratum", "stratum", "--seed", str(args.draw_seed),
           "--id", CAMPAIGN, "--out", str(draw_path())]
    for spec in args.n.split(","):
        cmd += ["--n", spec]
    r = subprocess.run(cmd, capture_output=True, text=True, check=False)
    print(r.stdout, r.stderr)
    if r.returncode:
        raise SystemExit("dqp draw failed")
    d = load_draw()
    print(f"population {len(te)} test posts ({int(te.y.sum())} hate); drawn {len(d)}: "
          + ", ".join(f"{k} {v}" for k, v in d.stratum.value_counts().items()))


def cmd_run(args):
    import graph_local
    from exp2_graph import KEEP, render
    system, schema = v9_prompt_and_schema()
    te = test_split(args.seed)
    d = load_draw()
    items = [{"id": pid, "post": te.post[pid], "split": "test"} for pid in d.index if pid in te.index]
    out = DATA / CAMPAIGN
    meta = {"model_id": args.model, "prompt_version": PROMPT_VERSION, "effort": args.effort or "default", "seed": args.seed,
            "split": "test", "lane": "cli", "draw": CAMPAIGN}
    print(f"{len(items)} drawn posts for {out}")
    stats = graph_local.run(items, out, system=system, schema=schema, render=render, keep=KEEP, meta=meta, pack=args.pack,
                            workers=args.workers, model=args.model, extra_args=("--effort", args.effort) if args.effort else (),
                            limit=args.limit, dry_run=args.dry_run)
    print(json.dumps({**stats, "usage": graph_local.usage(out)}, indent=1))
    sys.exit(stats["exit"])


# ---------------------------------------------------------------- analysis

def strength_features(g: dict) -> dict:
    """Per edge type, the strongest hostile own-edge strength (0 to 1, 0 when absent), with three summaries."""
    hostile = [e for e in graph_features.own_edges(g) if e["valence"] == "hostile"]
    f = {f"str:{k}": 0.0 for k in graph_features.EDGE_TYPES}
    for e in hostile:
        k = graph_features.edge_type(e)
        f[f"str:{k}"] = max(f[f"str:{k}"], e.get("strength", 0) / 100)
    s = [e.get("strength", 0) / 100 for e in hostile]
    f["strength_max"] = max(s) if s else 0.0
    f["strength_mean"] = float(np.mean(s)) if s else 0.0
    f["strength_sum"] = float(np.sum(s))
    return f


def load_v9(campaign_dir: Path):
    rows, strengths, edges = {}, {}, []
    for p in sorted(campaign_dir.glob("*.json")):
        g = json.loads(p.read_text())
        rows[g["id"]] = graph_features.features(g)
        strengths[g["id"]] = strength_features(g)
        own = {id(e) for e in graph_features.own_edges(g)}
        for e in g["edges"]:
            edges.append({"id": g["id"], "own": id(e) in own, "valence": e["valence"], "stated": e["stated"],
                          "deniability": e["deniability"], "target_type": e["target_type"], "strength": e.get("strength")})
    H = pd.DataFrame.from_dict(rows, orient="index").astype(np.float32)
    S = pd.DataFrame.from_dict(strengths, orient="index").astype(np.float32)
    return H, S, pd.DataFrame(edges)


def cv_scores(arms: dict, y, seeds, folds):
    """Out-of-fold probabilities per arm and model over repeated stratified folds; paired bootstraps against v9_hard."""
    from graph_vs_text import paired_bootstrap, score
    from judge_query import fit_probit
    from scipy.stats import norm
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import StratifiedKFold
    out, boots = {}, {}
    oof = {}
    for seed in range(seeds):
        skf = list(StratifiedKFold(folds, shuffle=True, random_state=seed).split(np.zeros(len(y)), y))
        for arm, X in arms.items():
            X = np.nan_to_num(X.to_numpy(float))
            for model in ("probit", "boosted"):
                p = np.empty(len(y))
                for tr, te in skf:
                    if model == "probit":
                        w, b = fit_probit(X[tr], y[tr], 1.0)
                        p[te] = norm.cdf(X[te] @ w + b)
                    else:
                        gb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, early_stopping=True, random_state=seed)
                        p[te] = gb.fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
                oof.setdefault((arm, model), []).append(p)
    for (arm, model), ps in oof.items():
        s = [score(p, y) for p in ps]
        out[f"{arm}/{model}"] = {k: {"mean": float(np.mean([x[k] for x in s])), "sd": float(np.std([x[k] for x in s], ddof=1)) if len(s) > 1 else None}
                                 for k in ("auc", "macro_f1", "nll", "ece")}
    for model in ("probit", "boosted"):
        base = oof[("v9_hard", model)]
        for arm in arms:
            if arm == "v9_hard":
                continue
            bs = [paired_bootstrap(pb, pa, y, n=1000, seed=k) for k, (pb, pa) in enumerate(zip(base, oof[(arm, model)]))]
            boots[f"{arm} - v9_hard/{model}"] = {m: {"mean": float(np.mean([b[m]["mean"] for b in bs])),
                                                     "per_seed": [[b[m]["mean"], b[m]["lo"], b[m]["hi"]] for b in bs]} for m in ("auc", "nll")}
    return out, boots


def cmd_analyze(args):
    from graph_benchmark import graphs_of_record
    from scipy.stats import spearmanr
    H9, S9, E = load_v9(DATA / CAMPAIGN)
    te = test_split(args.seed)
    ids = H9.index.intersection(te.index)
    H9, S9 = H9.loc[ids], S9.loc[ids]
    y = te.y.loc[ids].to_numpy()
    H8 = graphs_of_record().reindex(ids)
    print(f"{len(ids)} drawn posts with a v9 graph ({int(y.sum())} hate); {int(H8.notna().all(axis=1).sum())} with a v8 graph of record")
    edge_cols = [c for c in H9.columns if c.startswith("edge:")]
    other = [c for c in H9.columns if not c.startswith("edge:")]
    str_cols = [f"str:{c[5:]}" for c in edge_cols]
    arms = {"v8_hard": H8, "v9_hard": H9,
            "v9_strength": pd.concat([S9[str_cols].set_axis(edge_cols, axis=1), H9[other]], axis=1),
            "v9_both": pd.concat([H9, S9], axis=1)}
    cv, boots = cv_scores(arms, y, args.seeds, args.folds)
    for k, s in cv.items():
        print(f"  {k:22} auc {s['auc']['mean']:.4f} ({s['auc']['sd'] or 0:.4f})  macro-f1 {s['macro_f1']['mean']:.4f}  nll {s['nll']['mean']:.4f}")
    for k, d in boots.items():
        per = "  ".join(f"[{lo:+.3f}, {hi:+.3f}]" for _, lo, hi in d["auc"]["per_seed"])
        print(f"  {k:32} auc {d['auc']['mean']:+.4f}  nll {d['nll']['mean']:+.4f}   {per}")

    # descriptives
    Eo = E[E.own & (E.valence == "hostile") & E.strength.notna()]
    by = {"stated": Eo[Eo.stated].strength.describe().to_dict(), "implied": Eo[~Eo.stated].strength.describe().to_dict(),
          "by_deniability": {k: float(v) for k, v in Eo.groupby("deniability").strength.mean().items()},
          "by_target_type": {k: float(v) for k, v in Eo.groupby("target_type").strength.mean().items()},
          "histogram_10": {str(k): int(v) for k, v in pd.cut(Eo.strength, range(0, 101, 10), include_lowest=True).value_counts(sort=False).items()}}
    # per post: strongest strength on hate against not-hate posts
    sm = S9.strength_max.to_numpy()
    by["strength_max_by_label"] = {"hate": float(sm[y == 1].mean()), "not": float(sm[y == 0].mean()),
                                   "share_no_hostile_edge": {"hate": float((sm[y == 1] == 0).mean()), "not": float((sm[y == 0] == 0).mean())}}
    both = H8.notna().all(axis=1).to_numpy()
    agree = {"n": int(both.sum()), "wrong_features_per_post_v8_vs_v9": float((H8[both].to_numpy() != H9[both].to_numpy()).sum(1).mean()),
             "edge_indicators_per_post": float((H8[both][edge_cols].to_numpy() != H9[both][edge_cols].to_numpy()).sum(1).mean())}
    print(f"  v8 vs v9 on {agree['n']} posts: {agree['wrong_features_per_post_v8_vs_v9']:.2f} of 45 features differ "
          f"({agree['edge_indicators_per_post']:.2f} edge indicators)")
    # Opus's strength against the local predictors' edge probabilities, over (post, edge type) pairs where v9 has the edge
    corr = {}
    sources = {"frozen": PREDS / "soft_graph_frozen.parquet", "multitask_60_20_20_seed0": PREDS / "multitask_60_20_20_seed0.parquet"}
    for name, path in sources.items():
        if not path.exists():
            continue
        P = pd.read_parquet(path).reindex(ids)
        xs, ys, xs_all, ys_all = [], [], [], []
        for c, sc in zip(edge_cols, str_cols):
            if f"soft:{c}" not in P.columns:
                continue
            p = P[f"soft:{c}"].to_numpy(float)
            s = S9[sc].to_numpy(float)
            present = (H9[c].to_numpy() > 0) & np.isfinite(p)
            xs.append(p[present])
            ys.append(s[present])
            xs_all.append(p[np.isfinite(p)])
            ys_all.append(s[np.isfinite(p)])
        xs, ys = np.concatenate(xs), np.concatenate(ys)
        xa, ya = np.concatenate(xs_all), np.concatenate(ys_all)
        corr[name] = {"n_pairs_present": int(len(xs)), "spearman_present": float(spearmanr(xs, ys).statistic) if len(xs) > 2 else None,
                      "n_pairs_all": int(len(xa)), "spearman_all": float(spearmanr(xa, ya).statistic)}
        print(f"  strength vs {name} P(edge): spearman {corr[name]['spearman_present']:.3f} over {len(xs)} present edges, "
              f"{corr[name]['spearman_all']:.3f} over all {len(xa)} (post, type) pairs")
    res = {"campaign": CAMPAIGN, "prompt_version": PROMPT_VERSION, "n": int(len(ids)), "base_rate": float(y.mean()),
           "seeds": args.seeds, "folds": args.folds, "cv": cv, "paired_vs_v9_hard": boots, "strength": by, "v8_v9_agreement": agree,
           "strength_vs_predictor": corr}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "graph_strength.json").write_text(json.dumps(res, indent=1, default=float))
    print(f"wrote {OUT / 'graph_strength.json'}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("draw")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--draw-seed", type=int, default=0)
    p.add_argument("--n", default="hate=500,not=500")
    p.set_defaults(fn=cmd_draw)
    p = sub.add_parser("run")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--model", default="claude-opus-5-5")
    p.add_argument("--effort", choices=("low", "medium", "high"))
    p.add_argument("--pack", type=int, default=6)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(fn=cmd_run)
    p = sub.add_parser("analyze")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--folds", type=int, default=5)
    p.set_defaults(fn=cmd_analyze)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
