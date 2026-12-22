"""Can perplexity and n-gram uniqueness, which need no labels, say which posts need no LLM graph?

Three label-free scores per post: perplexity under a small causal LM (google/gemma-3-1b-it, mean token
NLL), trigram uniqueness (share of the post's word trigrams that occur in no other post of the corpus), and
nearest-neighbour cosine similarity on character n-gram TF-IDF (near-duplicates). Then, on the graphed
posts, whether each score predicts (a) the local graph predictor's errors (outputs/preds/graph_predict_posts.npz
from graph_predict.py), (b) a simple graph (no hostile edge, overtness none), and (c) the LLM's output size
(the graph file's length, a proxy for output tokens and so for cost). Routing curves: wrong features left
at each LLM budget when posts are ranked by perplexity, by uniqueness, by the local model's predicted error,
and at random.

Finally a duplicate census of the ungraphed Latent Hatred posts: how many are exact or near duplicates of a
graphed post (the graph can be copied) or of each other (one graph serves the cluster).
Writes results/exp2/post_perplexity.json; aggregates only.

    uv run python experiments/post_perplexity.py
"""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from graph_predict import LH, OUT, load_graphs
from scipy.stats import spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors

from ihl import latent
from ihl.device import pick_device

ROOT = Path(__file__).resolve().parents[1]
LM = "google/gemma-3-1b-it"


def perplexity(texts, device, model_name=LM, bs=32, max_len=128):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_name)
    tok.padding_side = "right"  # Gemma pads on the left by default; then the first real token is predicted from a pad
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16).to(device).eval()
    out = np.empty(len(texts))
    order = np.argsort([-len(t) for t in texts])
    with torch.no_grad():
        for i in range(0, len(texts), bs):
            idx = order[i:i + bs]
            enc = tok([texts[j] for j in idx], return_tensors="pt", padding=True, truncation=True, max_length=max_len).to(device)
            logits = model(**enc).logits[:, :-1].float()
            tgt = enc["input_ids"][:, 1:]
            mask = enc["attention_mask"]
            m = (mask[:, 1:] * mask[:, :-1]).float()  # target and its context both real
            nll = torch.nn.functional.cross_entropy(logits.transpose(1, 2), tgt, reduction="none")
            out[idx] = ((nll * m).sum(1) / m.sum(1).clamp(min=1)).cpu().numpy()
    return out


def normalize(t):
    t = t.lower()
    t = re.sub(r"https?://\S+|@\w+", " ", t)
    t = re.sub(r"[^a-z0-9' ]+", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def trigram_uniqueness(norm_texts):
    grams = [set(zip(w, w[1:], w[2:])) for w in (t.split() for t in norm_texts)]
    df = Counter(g for s in grams for g in s)
    return np.array([np.mean([df[g] == 1 for g in s]) if s else 1.0 for s in grams])


def tfidf(norm_texts):
    return TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True).fit_transform(norm_texts)


def nearest(V, k=3):
    """Cosine similarity of each row of V to its nearest other row, and that row's index."""
    nn = NearestNeighbors(n_neighbors=k, metric="cosine").fit(V)
    d, i = nn.kneighbors(V)
    # among exact duplicates the tie order is arbitrary, so the row itself need not be in column 0
    other = np.argmax(i != np.arange(V.shape[0])[:, None], axis=1)
    rows = np.arange(V.shape[0])
    return 1 - d[rows, other], i[rows, other]


def nearest_in(V_query, V_ref):
    """Cosine similarity of each query row to its nearest reference row (disjoint sets, so no self match)."""
    d, _ = NearestNeighbors(n_neighbors=1, metric="cosine").fit(V_ref).kneighbors(V_query)
    return 1 - d[:, 0]


def routing_curves(err, scores, shares=(0.1, 0.2, 0.3, 0.5, 0.7)):
    out = {}
    for name, s in scores.items():
        order = np.argsort(-s)  # largest score first goes to the LLM
        out[name] = {}
        for sh in shares:
            k = int(round(sh * len(err)))
            left = np.ones(len(err), bool)
            left[order[:k]] = False
            out[name][f"{sh:.0%}"] = float(err[left].sum() / len(err))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--near", type=float, default=0.8, help="cosine at or above which two posts are near duplicates")
    args = ap.parse_args()
    device = pick_device()

    G = load_graphs()
    lh = latent.load_binary().set_index("id")
    graphed = set(G.index[G.domain == "lh"])
    lh["graphed"] = lh.index.isin(graphed)

    # label-free scores for every Latent Hatred post and every graphed post
    texts = pd.concat([lh.post, G.text[G.domain == "mhs"]])
    texts = texts[~texts.index.duplicated()]
    print(f"{len(texts)} posts: perplexity under {LM}", flush=True)
    ppl = pd.Series(perplexity(texts.tolist(), device), index=texts.index)
    norm = texts.map(normalize)
    uniq = pd.Series(trigram_uniqueness(norm.tolist()), index=texts.index)
    V = tfidf(norm.tolist())
    sim, _ = nearest(V)
    sim = pd.Series(sim, index=texts.index)
    length = texts.str.split().str.len()

    # (a)-(c) on graphed posts
    P = np.load(ROOT / "outputs" / "preds" / "graph_predict_posts.npz", allow_pickle=True)
    posts = pd.DataFrame({"err": P["err"], "p_err": P["p_err"], "n_hostile": P["n_hostile"], "overtness_none": P["overtness_none"],
                          "domain": P["domain"]}, index=P["ids"].astype(str))
    posts = posts.join(pd.DataFrame({"ppl": ppl, "uniq": uniq, "sim": sim, "length": length}), how="inner")
    size = {}
    for c in LH:
        for p in (ROOT / "data" / "exp2" / c).glob("*.json"):
            size[p.stem] = p.stat().st_size
    for c in ("mhs_v8_raters", "mhs_v8_linking"):
        for p in (ROOT / "data" / "mhs" / c).glob("*.json"):
            size[p.stem] = p.stat().st_size
    posts["graph_bytes"] = posts.index.map(size)
    posts["simple"] = ((posts.n_hostile == 0) & (posts.overtness_none == 1)).astype(float)
    corr = {}
    for s in ("ppl", "uniq", "sim", "length", "p_err"):
        corr[s] = {t: float(spearmanr(posts[s], posts[t]).statistic) for t in ("err", "simple", "graph_bytes")}
    print("spearman of label-free scores with: local-model errors, simple graph, graph size")
    for s, v in corr.items():
        print(f"  {s:8} " + "  ".join(f"{t} {r:+.3f}" for t, r in v.items()))
    # by perplexity quintile
    q = pd.qcut(posts.ppl, 5, labels=False)
    byq = posts.groupby(q).agg(ppl=("ppl", "mean"), err=("err", "mean"), simple=("simple", "mean"), bytes=("graph_bytes", "mean"),
                               length=("length", "mean"))
    print("by perplexity quintile (low to high): " + "; ".join(
        f"ppl {r.ppl:.2f}: err {r.err:.2f}, simple {r.simple:.2f}, bytes {r.bytes:.0f}, words {r.length:.0f}" for _, r in byq.iterrows()))
    curves = routing_curves(posts.err.to_numpy(), {
        "local model predicted error": posts.p_err.to_numpy(), "perplexity (high first)": posts.ppl.to_numpy(),
        "perplexity (low first)": -posts.ppl.to_numpy(), "uniqueness (high first)": posts.uniq.to_numpy(),
        "length (long first)": posts.length.to_numpy().astype(float),
        "random": np.random.default_rng(0).random(len(posts))})
    print("wrong features per post left in local graphs, by LLM share and ranking:")
    for name, c in curves.items():
        print(f"  {name:28} " + "  ".join(f"{k} {v:.2f}" for k, v in c.items()))

    # duplicate census of ungraphed Latent Hatred posts
    un = lh[~lh.graphed]
    exact_groups = norm.loc[lh.index].groupby(norm.loc[lh.index]).size()
    exact_dupe = norm.loc[un.index].map(exact_groups) > 1
    near = sim.loc[un.index] >= args.near
    # against the graphed posts alone: the single nearest neighbour above may be another ungraphed post
    pos = pd.Series(np.arange(len(texts)), index=texts.index)
    near_of_graphed = nearest_in(V[pos.loc[un.index].to_numpy()], V[pos.loc[sorted(graphed)].to_numpy()]) >= args.near
    census = {"ungraphed": int(len(un)), "exact_duplicate_of_another_lh_post": int(exact_dupe.sum()),
              "near_duplicate_any": int(near.sum()), "near_duplicate_of_graphed_post": int(near_of_graphed.sum()),
              "near_threshold": args.near,
              "distinct_after_exact_dedupe": int(norm.loc[un.index].nunique()),
              "sim_quantiles": {q: float(sim.loc[un.index].quantile(float(q))) for q in ("0.5", "0.9", "0.95", "0.99")}}
    print("ungraphed Latent Hatred posts: " + json.dumps(census))

    out = {"lm": LM, "n_scored": int(len(texts)), "n_graphed_with_scores": int(len(posts)),
           "spearman": corr, "by_perplexity_quintile": byq.round(3).to_dict(orient="records"),
           "routing_curves": curves, "ungraphed_lh_census": census,
           "ppl_quantiles_lh": {q: float(ppl.loc[lh.index].quantile(float(q))) for q in ("0.1", "0.5", "0.9")}}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "post_perplexity.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
