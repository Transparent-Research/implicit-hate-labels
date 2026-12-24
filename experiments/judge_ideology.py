"""Does a rater's ideology change which edges count? A pooled probit with ideology x feature terms.

Every rating of a graphed comment is a row (all 7,912 raters, not only the 300 drawn; four fifths of the
rows are on the 70 linking comments). One probit over all of them (ihl.judge_pooled), built up in steps:

    base rate -> graph query w.x -> + comment effect c_i -> + rater intercept a_j -> + group main effect a_g
      -> + spectrum x feature (ideology from -3 extremely conservative to +3 extremely liberal, times each
           feature: 13 terms)
      -> + group x feature (one deviation from w per group and feature)

Comment and rater effects are shrunk toward 0 by penalties chosen on validation, so they act as random
effects: a comment with no training rows is predicted by the query alone, a rater with none by their group.
Because every comment has its own effect, a group x feature term is identified by raters of different
groups rating the same comments, not by which comments the groups happened to rate. Most of that contrast
comes from the linking comments, so a feature that few linking comments have (criminal_category is on 4)
rests on few comments. Held-out ratings of seen comments (--holdout rating: one validation and one test
rating per rater with 4 or more) test the terms directly; held-out comments (--holdout comment) test
whether they carry over to new posts. Standard errors are from the penalized Hessian. Aggregates only:

    uv run python experiments/judge_ideology.py --campaign mhs_v8_raters --holdout rating
"""

import argparse
import json
import os
from pathlib import Path

# L-BFGS on ten thousand parameters makes many small dense calls; with every BLAS thread spinning on each
# one, a one-second fit takes minutes. Set before numpy is imported.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import pandas as pd
import scipy.sparse as sp
from judge_clusters import DATA, OUT, nll, split_rows
from sklearn.metrics import roc_auc_score

from ihl import graph_features, judge_pooled, mhs

IDEOLOGY = ("extremely_conservative", "conservative", "slightly_conservative", "neutral", "slightly_liberal",
            "liberal", "extremely_liberal", "no_opinion")
SCORE = {lvl: i - 3 for i, lvl in enumerate(IDEOLOGY[:7])} | {"no_opinion": 0}


def group_levels(r, group):
    """Per row: the rater's level as a string, the ordered levels, and the spectrum score (ideology only)."""
    if group == "ideology":
        v = r.annotator_ideology.fillna("no_opinion").astype(str)
        return v, IDEOLOGY, v.map(SCORE).to_numpy(float)
    if group == "gender":
        v = r.annotator_gender.fillna("other").astype(str).where(lambda s: s.isin(("male", "female")), "other")
        return v, ("male", "female", "other"), None
    col = {"white": "annotator_race_white", "black": "annotator_race_black"}[group]
    v = r[col].fillna(False).astype(bool).map({True: group, False: f"not_{group}"})
    return v, (f"not_{group}", group), None


def one_hot(idx, n):
    return sp.csr_matrix((np.ones(len(idx)), (np.arange(len(idx)), idx)), shape=(len(idx), n))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign", action="append", required=True, help="graph campaign(s) under data/mhs")
    ap.add_argument("--tag", default=None, help="name for the results file (default: the campaigns joined by +)")
    ap.add_argument("--group", choices=("ideology", "gender", "white", "black"), default="ideology")
    ap.add_argument("--holdout", choices=("rating", "comment"), default="rating")
    ap.add_argument("--raters", choices=("all", "drawn"), default="all")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lam-w", type=float, default=0.01)
    ap.add_argument("--lam-terms", type=float, default=1.0, help="penalty of the group x feature fit whose terms are reported")
    ap.add_argument("--permutations", type=int, default=20, help="rater-shuffled refits for the spectrum terms' null")
    args = ap.parse_args()
    args.tag = args.tag or '+'.join(args.campaign)

    X = pd.concat([graph_features.load(DATA / c) for c in args.campaign])
    X = graph_features.compact(X[~X.index.duplicated()])
    feats = list(X.columns)
    r = mhs.load_ratings()
    n_all = r.groupby("comment_id").size()
    linking = set(n_all[n_all >= mhs.LINKING_MIN_RATERS].index.astype(str))
    r = r[r.comment_id.astype(str).isin(X.index)]
    if args.raters == "drawn":
        drawn = {a for c in args.campaign for a in json.loads((DATA / f"{c}_draw.json").read_text()).get("raters", [])}
        r = r[r.annotator_id.isin(drawn)]
    r = r.reset_index(drop=True)
    raters, rater = np.unique(r.annotator_id, return_inverse=True)
    comments, comment = np.unique(r.comment_id.astype(str), return_inverse=True)
    y = (r.hatespeech == 2).to_numpy(float)
    A = X.loc[comments].to_numpy(float)[comment]
    is_link = r.comment_id.astype(str).isin(linking).to_numpy()
    lvl, levels, score = group_levels(r, args.group)
    g = pd.Categorical(lvl, categories=levels).codes
    part = split_rows(r, rater, X, linking, args.holdout, np.random.default_rng(args.seed))
    tr, va, te = (part == 0), (part == 1), (part == 2)
    per_level = pd.Series(rater).groupby(g).nunique()
    print(f"{len(comments)} comments, {len(r)} ratings, {len(raters)} raters; train {tr.sum()}, validation "
          f"{va.sum()}, test {te.sum()} ({(te & ~is_link).sum()} on other comments)")
    print("  raters by level: " + ", ".join(f"{levels[k]} {n}" for k, n in per_level.items()), flush=True)

    n = len(y)
    blocks_all = {
        "const": (sp.csr_matrix(np.ones((n, 1))), 0.0),
        "query": (sp.csr_matrix(A), args.lam_w),
        "comment": (one_hot(comment, len(comments)), None),
        "rater": (one_hot(rater, len(raters)), None),
        "group": (one_hot(g, len(levels)), 0.01),
        "spectrum": (None if score is None else sp.csr_matrix(score[:, None] * A), None),
        "group_x": (sp.hstack([sp.csr_matrix(A * (g == k)[:, None]) for k in range(len(levels))], format="csr"),
                    None),
        # a free ideology slope per comment: what the feature terms would explain if they were the whole story
        "comment_x": (None if score is None else one_hot(comment, len(comments)).multiply(score[:, None]).tocsr(), None),
    }

    def design(names, lams):
        return judge_pooled.Design({k: (blocks_all[k][0], lams.get(k, blocks_all[k][1])) for k in names})

    fits = {}

    def run(name, names, lams, warm=None):
        d = design(names, lams)
        theta0 = None if warm is None else judge_pooled.warm_start(fits[warm][0], fits[warm][1], d)
        theta = judge_pooled.fit(d.rows(tr), y[tr], theta0)
        p_va, p_te = judge_pooled.predict(d.rows(va), theta), judge_pooled.predict(d.rows(te), theta)
        fits[name] = (d, theta, p_te)
        return {"model": name, "val_nll": nll(p_va, y[va]), "test_nll": nll(p_te, y[te]),
                "test_auc": roc_auc_score(y[te], p_te),
                "test_nll_linking": nll(p_te[is_link[te]], y[te][is_link[te]]),
                "test_nll_other": nll(p_te[~is_link[te]], y[te][~is_link[te]]),
                "lams": {k: v for k, v in lams.items() if k in names}, "n_params": d.n_params}

    def show(row):
        print(f"  {row['model']:34} val {row['val_nll']:.4f}  test {row['test_nll']:.4f} (linking "
              f"{row['test_nll_linking']:.4f}, other {row['test_nll_other']:.4f})  auc {row['test_auc']:.3f}  "
              f"params {row['n_params']}  " + " ".join(f"{k}={v:g}" for k, v in row["lams"].items()), flush=True)

    rows = [run("base rate", ["const"], {}), run("query", ["const", "query"], {}, warm="base rate")]
    show(rows[0]), show(rows[1])

    # comment and rater penalties chosen together on validation
    grid = (0.3, 1, 3, 10)
    best_row, best_fit = None, None
    for lc in grid:
        for la in grid:
            row = run("+comment +rater", ["const", "query", "comment", "rater"], {"comment": lc, "rater": la},
                      warm="query")
            if best_row is None or row["val_nll"] < best_row["val_nll"]:
                best_row, best_fit = row, fits["+comment +rater"]
    fits["+comment +rater"] = best_fit
    lams = dict(best_row["lams"])
    row_c = run("+comment", ["const", "query", "comment"], lams, warm="query")
    rows += [row_c, best_row]
    show(row_c), show(best_row)
    rows.append(run("+group main effect", ["const", "query", "comment", "rater", "group"], lams, warm="+comment +rater"))
    show(rows[-1])

    chosen = {}
    for term in ("spectrum", "group_x"):
        if blocks_all[term][0] is None:
            continue
        cands = []
        for lg in sorted({0.1, 1, 10, 100, 1000, args.lam_terms}):
            cands.append(run(f"+{term} x feature", ["const", "query", "comment", "rater", "group", term],
                             lams | {term: lg}, warm="+group main effect"))
            fits[(term, lg)] = fits[f"+{term} x feature"]
        chosen[term] = min(cands, key=lambda x: x["val_nll"])
        chosen[term]["chosen"] = True
        rows += cands
        for c in cands:
            show(c)

    # the terms at a light, fixed penalty (the validation curve is flat, so the chosen penalty says little
    # about the terms' size), with standard errors
    def terms_of(term):
        d, theta, _ = fits[(term, args.lam_terms)]
        se = judge_pooled.standard_errors(d.rows(tr), y[tr], theta, [term])[term]
        return d.block(theta, "query"), d.block(theta, term), se

    def row_of(model, term=None):
        return next(c for c in rows if c["model"] == model and (term is None or c["lams"][term] == args.lam_terms))

    tables = {}
    if "spectrum" in chosen:
        w, gam, se = terms_of("spectrum")
        tables["spectrum"] = {
            "lam": args.lam_terms, "test_nll": row_of("+spectrum x feature", "spectrum")["test_nll"],
            "per_step_toward_liberal": {f: {"w": round(float(w[k]), 3), "gamma": round(float(gam[k]), 3),
                                            "se": round(float(se[k]), 3), "z": round(float(gam[k] / se[k]), 2)}
                                        for k, f in enumerate(feats)}}
        # a permutation null for the largest |z| and for the validation gain: the spectrum score shuffled
        # across raters, each rater keeping one score
        if args.permutations:
            rng = np.random.default_rng(args.seed + 1)
            by_rater = pd.Series(score).groupby(rater).first().to_numpy()
            base_val = row_of("+group main effect")["val_nll"]
            obs_z = float(np.abs(gam / se).max())
            obs_gain = base_val - row_of("+spectrum x feature", "spectrum")["val_nll"]
            null = []
            spectrum_block = blocks_all["spectrum"]
            for _ in range(args.permutations):
                sc = rng.permutation(by_rater)[rater]
                blocks_all["spectrum"] = (sp.csr_matrix(sc[:, None] * A), None)
                row = run("permuted spectrum", ["const", "query", "comment", "rater", "group", "spectrum"],
                          lams | {"spectrum": args.lam_terms}, warm="+group main effect")
                d, theta, _ = fits["permuted spectrum"]
                z = d.block(theta, "spectrum") / judge_pooled.standard_errors(d.rows(tr), y[tr], theta, ["spectrum"])["spectrum"]
                null.append({"max_abs_z": round(float(np.abs(z).max()), 2), "val_gain": base_val - row["val_nll"]})
            blocks_all["spectrum"] = spectrum_block  # the combined fit below needs the real scores, not the last shuffle
            tables["spectrum"]["permutation"] = {
                "n": args.permutations, "observed_max_abs_z": round(obs_z, 2), "observed_val_gain": obs_gain,
                "n_null_max_abs_z_at_least_observed": sum(x["max_abs_z"] >= obs_z for x in null),
                "n_null_val_gain_at_least_observed": sum(x["val_gain"] >= obs_gain for x in null),
                "null": null}
        # Is it the edge type or the comment? A free slope per comment is the ceiling for any ideology x
        # feature story; if it beats the feature terms on validation, the features catch only part of how
        # comments split raters by ideology. The slopes of linking comments (hundreds of raters each) are
        # compared with the slopes the features predict for them.
        base = ["const", "query", "comment", "rater", "group"]
        free = []
        for lx in (1, 10, 100, 1000):
            free.append(run("+comment x spectrum", base + ["comment_x"], lams | {"comment_x": lx}, warm="+group main effect"))
            fits[("comment_x", lx)] = fits["+comment x spectrum"]
            show(free[-1])
        best_free = min(free, key=lambda x: x["val_nll"])
        lx = best_free["lams"]["comment_x"]
        both = run("+spectrum x feature +comment x spectrum", base + ["spectrum", "comment_x"],
                   lams | {"spectrum": args.lam_terms, "comment_x": lx}, warm="+group main effect")
        show(both)
        rows += free + [both]
        d_free, theta_free, _ = fits[("comment_x", lx)]
        slopes = d_free.block(theta_free, "comment_x")
        link_c = np.isin(comments, list(linking))
        predicted = X.loc[comments].to_numpy(float) @ gam
        tables["spectrum"]["comment_slopes"] = {
            "lam": best_free["lams"]["comment_x"], "val_nll_free": best_free["val_nll"], "val_nll_both": both["val_nll"],
            "linking_sd": round(float(slopes[link_c].std()), 3),
            "corr_with_feature_slopes_linking": round(float(np.corrcoef(slopes[link_c], predicted[link_c])[0, 1]), 3),
            "n_linking": int(link_c.sum())}
    if "group_x" in chosen:
        w, gam, se = terms_of("group_x")
        G, S = gam.reshape(len(levels), len(feats)), se.reshape(len(levels), len(feats))
        tables["group_x"] = {"lam": args.lam_terms,
                             "shared_w": {f: round(float(w[k]), 3) for k, f in enumerate(feats)},
                             "deviation_by_level": {f: {lv: {"gamma": round(float(G[i, k]), 3), "se": round(float(S[i, k]), 3),
                                                            "n_raters": int(per_level.get(i, 0))}
                                                        for i, lv in enumerate(levels)}
                                                    for k, f in enumerate(feats)}}

    main_effects = fits["+group main effect"][0].block(fits["+group main effect"][1], "group")
    out = {"campaigns": args.campaign, "group": args.group, "levels": list(levels), "holdout": args.holdout,
           "raters": args.raters, "n_comments": len(comments), "n_ratings": len(r), "n_raters": len(raters),
           "n_raters_by_level": {levels[k]: int(v) for k, v in per_level.items()},
           "rows": {"train": int(tr.sum()), "val": int(va.sum()), "test": int(te.sum())},
           "features": feats, "lam_w": args.lam_w, "lams": lams,
           "group_main_effect": {lv: round(float(main_effects[i]), 3) for i, lv in enumerate(levels)},
           "models": rows, "terms": tables}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"judge_{args.group}_{args.tag}_{args.raters}_{args.holdout}.json").write_text(json.dumps(out, indent=1))

    print("group main effects: " + ", ".join(f"{k} {v:+.3f}" for k, v in out["group_main_effect"].items()))
    if "spectrum" in tables:
        t = tables["spectrum"]
        print(f"spectrum x feature (lam {t['lam']}, test {t['test_nll']:.4f}); gamma per step toward liberal:")
        for f, v in sorted(t["per_step_toward_liberal"].items(), key=lambda kv: -abs(kv[1]["z"])):
            print(f"  {f:28} w {v['w']:+.3f}  gamma {v['gamma']:+.3f} (se {v['se']:.3f}, z {v['z']:+.1f})")
        if "permutation" in t:
            pm = t["permutation"]
            print(f"  permutation null ({pm['n']} shuffles): max |z| >= {pm['observed_max_abs_z']} in "
                  f"{pm['n_null_max_abs_z_at_least_observed']}; validation gain >= {pm['observed_val_gain']:.5f} in "
                  f"{pm['n_null_val_gain_at_least_observed']}; null max |z| "
                  + ", ".join(str(x["max_abs_z"]) for x in pm["null"]))
        if "comment_slopes" in t:
            cs = t["comment_slopes"]
            print(f"  free slope per comment (lam {cs['lam']}): val {cs['val_nll_free']:.4f}; with the feature terms too "
                  f"{cs['val_nll_both']:.4f}; linking comments' slopes sd {cs['linking_sd']}, correlation with the "
                  f"feature-predicted slopes {cs['corr_with_feature_slopes_linking']} (n {cs['n_linking']})")
    if "group_x" in tables:
        t = tables["group_x"]
        print(f"group x feature (lam {t['lam']}); deviation from w by level:")
        print(f"  {'':28} {'w':>7} " + " ".join(f"{lv[:10]:>10}" for lv in levels))
        for f in feats:
            dev = t["deviation_by_level"][f]
            print(f"  {f:28} {t['shared_w'][f]:+7.3f} " + " ".join(f"{dev[lv]['gamma']:+10.3f}" for lv in levels))


if __name__ == "__main__":
    main()
