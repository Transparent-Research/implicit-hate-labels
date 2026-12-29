"""The word-to-graph parser with a reviewer query, v1 (NEXT.md, "Word-to-graph parser with a reviewer query").

The comment's words (frozen ModernBERT-large token states, the backbone of the joint model's text residual) go
through ihl.wordgraph.WordGraphParser: two trainable layers, then per position a topic gate and node link, a
relation gate, relation embedding, valence and carriage, and an arc to the topic. ihl.joint.JointModel reads the
relation positions as its edges, each rater's embedding a query over them, and fits the ten survey items as in
joint-rater-edges.md (one rater dimension unless d_z says otherwise, a shared draw per comment). lam_graph weighs
the parser's weak alignment to Opus's graph (ihl.wordgraph.graph_loss) against the ratings.

Word-only: no Opus feature at test time (the 45 graph features zeroed, the comment effect global), except in the
reference arm opus_text (the joint model with Opus's graph and the text residual, joint-rater-edges.md).

  text        rater scalar + the mean-pooled text residual, no edges (word-only baseline)
  wg_l0       the parser, lam_graph 0: the architecture without the graph
  wg_l01      lam_graph 0.1 (the graph loss is ~50 nats per comment at the start, the items ~2 per rating)
  wg_l03      lam_graph 0.3
  wg_l1       lam_graph 1
  wg_l1_dz4   wg_l1 with a 4-dimensional reviewer query
  wg_l1_text  wg_l1 + the text residual
  opus_text   reference: Opus's graph at test time, with the text residual

The grammar arms (ihl.wordstruct), at the best lam_graph of v1 (0.1), over words (the frozen token states mean-pooled
per word, punctuation its own word, the special tokens dropped):

  words_l01   wg_l01 over words: the control for the two below
  tree_l01    a labeled dependency tree over the words (matrix-tree marginals); a relation word's topic is a word it
              is attached to
  chart_l01   a CYK chart over the words with a small grammar (topic, relation, predication, compound, stance,
              other); a word's gates are its preterminal marginals, a relation word's topic a word in its predication

Five seeds of the 70/10/20 comment split; vote NLL per rating averaged per test comment (votes together, and each
vote alone), paired over test comments. Per-comment scores in outputs/word_graph/<config>_seed<k>.npz; results in
results/exp6/word_graph.json.

    uv run python experiments/word_graph.py data
    uv run python experiments/word_graph.py words                             # the word tables, after data
    uv run python experiments/word_graph.py fit --configs text,wg_l0,wg_l1 [--seeds 5 | --only 0,1] [--save]
    uv run python experiments/word_graph.py compare
    uv run python experiments/word_graph.py parse --config wg_l1 [--seed 0]   # the parser's graph against Opus's
    uv run python experiments/word_graph.py show --config chart_l01 [--seed 0] [--n 8]   # trees and charts, by comment
"""

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))

import edge_data  # noqa: E402
import joint_rater_edges as J  # noqa: E402
import relation_joint as RJ  # noqa: E402

from ihl.device import describe, pick_device  # noqa: E402
from ihl.joint import JointModel  # noqa: E402
from ihl.wordgraph import WordGraphParser, gather_tokens  # noqa: E402
from ihl.wordstruct import ChartParser, TreeParser  # noqa: E402

WORK = ROOT / "outputs" / "word_graph"
WG = WORK / "mhs_wordgraph.pt"
WORDS = WORK / "mhs_words.pt"
OUT = ROOT / "results" / "exp6" / "word_graph.json"
MODEL = "answerdotai/ModernBERT-large"
MAX_LEN = 192

BASE = {**J.DEFAULTS, **J.CONFIGS["rater_scalar+comment"], "comment_effect": "global", "word_only": True}
PARSER = {"d": 256, "layers": 2, "heads": 4, "d_h": 32, "dropout": 0.1, "kappa": 10.0, "lex_prior": 2.0, "lex_weight": 0.2}
WG_ARM = {"parser": {}, "lr_encoder": 1e-3}
CONFIGS = {
    "text": {"text": True, "use_edges": False},
    "wg_l0": {**WG_ARM, "lam_graph": 0.0},
    "wg_l01": {**WG_ARM, "lam_graph": 0.1},
    "wg_l03": {**WG_ARM, "lam_graph": 0.3},
    "wg_l1": {**WG_ARM, "lam_graph": 1.0},
    "wg_l1_dz4": {**WG_ARM, "lam_graph": 1.0, "d_z": 4},
    "wg_l1_text": {**WG_ARM, "lam_graph": 1.0, "text": True},
    "opus_text": {"word_only": False, "comment_effect": "graph", "text": True},
    "words_l01": {**WG_ARM, "lam_graph": 0.1, "words": True},
    "tree_l01": {**WG_ARM, "lam_graph": 0.1, "words": True, "structure": "tree"},
    "chart_l01": {**WG_ARM, "lam_graph": 0.1, "words": True, "structure": "chart"},
}
STRUCTURES = {None: WordGraphParser, "tree": TreeParser, "chart": ChartParser}
PAIRS = [("text", "wg_l0"), ("wg_l0", "wg_l01"), ("wg_l0", "wg_l03"), ("wg_l0", "wg_l1"), ("text", "wg_l01"), ("text", "wg_l1"),
         ("opus_text", "wg_l0"), ("opus_text", "wg_l01"), ("wg_l01", "wg_l03"), ("wg_l1", "wg_l1_dz4"), ("text", "wg_l1_text"),
         ("wg_l1", "wg_l1_text"), ("opus_text", "text"), ("opus_text", "wg_l1"), ("opus_text", "wg_l1_text"),
         ("wg_l01", "words_l01"), ("words_l01", "tree_l01"), ("words_l01", "chart_l01"), ("tree_l01", "chart_l01"),
         ("wg_l01", "tree_l01"), ("wg_l01", "chart_l01"), ("opus_text", "tree_l01"), ("opus_text", "chart_l01")]

# a word counts as matching an edge when its stem is among the content words of the edge's target / relation phrase
STOP = set("the a an of and or to in on for who that people with by from at is are be as its their them they his her it this these those than".split())
GENERIC = STOP | set("""casts portrays frames treats implies suggests calls describes depicts presents labels accuses being has have
not no about into over against toward towards more less""".split())
WORD = re.compile(r"[A-Za-z0-9']+")


def stem(w):
    return re.sub(r"(ing|ed|es|s|ly)$", "", w.lower())


def content(s, drop):
    return {stem(w) for w in WORD.findall(str(s)) if len(w) > 2 and w.lower() not in drop}


# ----------------------------------------------------------------------------------------------------------- data

def cmd_data(args):
    from transformers import AutoModel, AutoTokenizer

    from ihl import mhs
    from ihl.device import autocast_dtype
    from ihl.embed import embed
    device = pick_device()
    d = torch.load(J.DATA, weights_only=False)
    ids = [str(i) for i in d["ids"]]
    c = mhs.comments(mhs.load_ratings())
    assert ids == [str(i) for i in c.index], "comment order differs from joint_rater_edges.py's data"
    texts = c.text.tolist()
    tok = AutoTokenizer.from_pretrained(MODEL)
    tok.padding_side = "right"
    enc = tok(texts, truncation=True, max_length=MAX_LEN, return_offsets_mapping=True)
    lens = np.array([len(x) for x in enc["input_ids"]])
    start = np.concatenate([[0], np.cumsum(lens)[:-1]])
    model = AutoModel.from_pretrained(MODEL).to(device).eval()
    dtype = autocast_dtype(device)
    H = torch.empty(int(lens.sum()), model.config.hidden_size, dtype=torch.float16)
    order = np.argsort(-lens)
    with torch.no_grad(), torch.autocast(device.type, dtype=dtype or torch.float32, enabled=dtype is not None):
        for i in range(0, len(order), 128):
            idx = order[i: i + 128]
            b = tok.pad({"input_ids": [enc["input_ids"][j] for j in idx], "attention_mask": [enc["attention_mask"][j] for j in idx]},
                        return_tensors="pt").to(device)
            o = model(**b, output_hidden_states=args.layer != -1)
            hs = (o.last_hidden_state if args.layer == -1 else o.hidden_states[args.layer]).float()
            for r, j in enumerate(idx):
                H[start[j]: start[j] + lens[j]] = hs[r, : lens[j]].half().cpu()
    del model
    print(f"token states: {len(H)} tokens, {(lens >= MAX_LEN).mean():.4f} of comments truncated at {MAX_LEN}", flush=True)

    T = edge_data.tables("mhs", ids, own_only=True)
    ph, _ = edge_data.phrases()
    ph_index = {p: k for k, p in enumerate(ph)}
    E = edge_data.edges()
    E = E[(E.domain == "mhs") & E.own].sort_values("id", kind="stable")   # the order edge_data.tables places them in
    pos = {i: k for k, i in enumerate(ids)}
    n, e_max = T["mask"].shape
    lex_t = np.zeros((n, e_max, MAX_LEN), np.uint8)
    lex_r = np.zeros((n, e_max, MAX_LEN), np.uint8)
    for pid, g in E.groupby("id", sort=False):
        k = pos.get(str(pid))
        if k is None:
            continue
        words = [(m.start(), m.end(), stem(m.group())) for m in WORD.finditer(texts[k]) if len(m.group()) > 2]
        offs = enc["offset_mapping"][k]
        for j, row in enumerate(g.head(e_max).itertuples(index=False)):
            assert T["rel"][k, j] == ph_index[row.r], (pid, j)
            for arr, ws in ((lex_t, content(row.target, STOP)), (lex_r, content(row.relation, GENERIC))):
                spans = [(s, e) for s, e, w in words if w in ws]
                for t, (a, b) in enumerate(offs):
                    if b > a and any(a < e and s < b for s, e in spans):
                        arr[k, j, t] = 1
    em = T["mask"] > 0
    print(f"own edges {int(em.sum())}: target shares a word with the comment {lex_t.any(-1)[em].mean():.2f}, "
          f"relation phrase {lex_r.any(-1)[em].mean():.2f}", flush=True)
    names = edge_data.nodes()
    node_init = embed(["query: " + nm.replace("other:", "other ").replace("_", " ") for nm in names],
                      model_name="intfloat/multilingual-e5-large", max_length=32)
    Z = edge_data.phrases_alt("e5")
    Z = Z / np.linalg.norm(Z, axis=1, keepdims=True)
    WORK.mkdir(parents=True, exist_ok=True)
    torch.save({"H": H, "start": torch.as_tensor(start), "len": torch.as_tensor(lens), "node": torch.as_tensor(T["node"]),
                "rel": torch.as_tensor(T["rel"]), "family": torch.as_tensor(T["family"]),
                "val": torch.as_tensor(T["cat"][..., 4:7].argmax(-1)), "car": torch.as_tensor(T["cat"][..., :4].argmax(-1)),
                "emask": torch.as_tensor(T["mask"]), "lex_t": torch.as_tensor(lex_t), "lex_r": torch.as_tensor(lex_r),
                "node_init": torch.as_tensor(node_init), "node_names": names, "Z": torch.as_tensor(Z, dtype=torch.float32),
                "model": MODEL, "layer": args.layer, "max_len": MAX_LEN, "ids": ids}, WG)
    print(f"wrote {WG}", flush=True)


def cmd_words(args):
    """Word tables from the token tables of data: each word's frozen state the mean over its tokens (the tokenizer's
    pre-tokenized words, so punctuation is a word of its own; the special tokens dropped), the lexical masks by
    word, and each word's character span in the comment (for show)."""
    from transformers import AutoTokenizer

    from ihl import mhs
    wg = torch.load(WG, weights_only=False)
    c = mhs.comments(mhs.load_ratings())
    assert [str(i) for i in c.index] == wg["ids"]
    tok = AutoTokenizer.from_pretrained(MODEL)
    enc = tok(c.text.tolist(), truncation=True, max_length=MAX_LEN, return_offsets_mapping=True)
    lens, start = wg["len"].numpy(), wg["start"].numpy()
    n = len(lens)
    wid = np.full(int(lens.sum()), -1, np.int64)
    wlen = np.zeros(n, np.int64)
    spans = []
    for k in range(n):
        assert len(enc["input_ids"][k]) == lens[k], k
        local = np.array([-1 if w is None else w for w in enc.word_ids(k)])
        nw = int(local.max()) + 1
        assert nw >= 1 and set(local[local >= 0]) == set(range(nw)), k
        wlen[k] = nw
        offs = np.array(enc["offset_mapping"][k])
        for j in range(nw):
            t = local == j
            spans.append((int(offs[t, 0].min()), int(offs[t, 1].max())))
        wid[start[k]: start[k] + lens[k]] = np.where(local >= 0, len(spans) - nw + local, -1)
    wstart = np.concatenate([[0], np.cumsum(wlen)[:-1]])
    keep = torch.as_tensor(wid >= 0)
    idx = torch.as_tensor(wid)[keep]
    Hw = torch.zeros(int(wlen.sum()), wg["H"].shape[1])
    for s in range(0, len(idx), 200_000):
        Hw.index_add_(0, idx[s: s + 200_000], wg["H"][keep][s: s + 200_000].float())
    Hw /= torch.bincount(idx, minlength=len(Hw)).clamp_min(1)[:, None].float()
    W = int(wlen.max())
    lex = {}
    for key in ("lex_t", "lex_r"):
        a = wg[key].numpy()
        out = np.zeros((n, a.shape[1], W), np.uint8)
        for k in range(n):
            loc = wid[start[k]: start[k] + lens[k]] - wstart[k]
            t = loc >= 0
            np.maximum.at(out[k], (slice(None), loc[t]), a[k][:, : lens[k]][:, t])
        lex[key] = torch.as_tensor(out)
    em = wg["emask"].numpy() > 0
    print(f"{int(wlen.sum())} words (mean {wlen.mean():.1f}, max {W}); own edges: target shares a word "
          f"{lex['lex_t'].numpy().any(-1)[em].mean():.2f}, relation {lex['lex_r'].numpy().any(-1)[em].mean():.2f}", flush=True)
    torch.save({"H": Hw.half(), "start": torch.as_tensor(wstart), "len": torch.as_tensor(wlen), **lex,
                "span": torch.as_tensor(np.array(spans, np.int64)), "ids": wg["ids"]}, WORDS)
    print(f"wrote {WORDS}", flush=True)


TENSORS = ("H", "start", "len", "node", "rel", "family", "val", "car", "emask", "lex_t", "lex_r", "Z")


def load(device, words=False):
    """The joint model's data with the parser's tables; words: the word tables in place of the token tables."""
    d = J.load_data(device)
    wg = torch.load(WG, weights_only=False)
    if words:
        ww = torch.load(WORDS, weights_only=False)
        wg.update({k: ww[k] for k in ("H", "start", "len", "lex_t", "lex_r")})
    d["wg"] = {k: wg[k].to(device) for k in TENSORS}
    d["wg"]["node_init"] = wg["node_init"]
    d["wg_meta"] = {k: wg[k] for k in ("node_names", "model", "layer", "max_len")} | {"words": words}
    return d


def run_data(d, cfg):
    """Word-only: the 45 graph features of Opus's graph replaced by a constant."""
    if cfg.get("word_only"):
        return {**d, "x": torch.zeros(d["x"].shape[0], 1, device=d["x"].device)}
    return d


def builder(cfg, d, device):
    if cfg.get("parser") is None:
        return J.build(cfg, d, device)
    p = {**PARSER, **cfg["parser"]}
    assert bool(cfg.get("words")) == d["wg_meta"]["words"], "word arms need load(words=True), token arms the token tables"
    enc = STRUCTURES[cfg.get("structure")](d_in=d["wg"]["H"].shape[1], node_init=d["wg"]["node_init"], d=p["d"], layers=p["layers"], heads=p["heads"],
                          d_rel=d["wg"]["Z"].shape[1], d_h=p["d_h"], dropout=p["dropout"], kappa=p["kappa"], lex_prior=p["lex_prior"],
                          lex_weight=p["lex_weight"])
    enc.need_graph = bool(cfg.get("lam_graph"))
    return JointModel(n_nodes=1, d_rel=1, n_cat=1, d_x=d["x"].shape[1], n_raters=len(d["rater_ids"]), d_demog=d["demog"].shape[1],
                      item_levels=d.get("levels", J.LEVELS), hate_item=0, yes_from=d.get("yes_from"), d_h=p["d_h"], d_z=cfg["d_z"],
                      use_edges=True, rater_bias=cfg["rater_bias"], demographics=cfg["demographics"],
                      d_text=d["text"].shape[1] if cfg["text"] else 0, x_hidden=cfg.get("x_hidden", 0),
                      comment_effect=cfg.get("comment_effect", "none"), encoder=enc).to(device)


# ------------------------------------------------------------------------------------------------------------ fit

def cmd_fit(args):
    device = pick_device()
    words = {bool(CONFIGS[c].get("words")) for c in args.configs.split(",")}
    assert len(words) == 1, "fit word arms and token arms in separate runs"
    d0 = load(device, words=words.pop())
    for name in args.configs.split(","):
        cfg = {**BASE, **CONFIGS[name]}
        d = run_data(d0, cfg)
        for seed in ([int(s) for s in args.only.split(",")] if args.only else range(args.seeds)):
            rec_path = WORK / f"{name}_seed{seed}.json"
            if rec_path.exists() and not args.force:
                print(f"{name} seed {seed}: done"); continue
            model, res, sp = J.fit(cfg, d, seed, device, lr=cfg["lr"], verbose=args.verbose, builder=builder)
            np.savez(WORK / f"{name}_seed{seed}.npz", **RJ.per_comment(model, d, sp, cfg, device))
            if args.save:
                torch.save(model.state_dict(), WORK / f"{name}_seed{seed}.pt")
            t = res["test"]
            print(f"{name} seed {seed}: test vote nll {t['vote_nll']:.4f} marginal {t['vote_nll_marginal']:.4f} item nll {t['item_nll_per_rating']:.4f} "
                  f"auc {t['rating_auc']:.4f} rho {t['severity_rho']:.3f} best epoch {res['best_epoch']} ({res['minutes']} min)", flush=True)
            rec = {"config": name, "seed": seed, "cfg": cfg, "params": int(sum(p.numel() for p in model.parameters())), **res,
                   "device": describe(device)}
            rec_path.write_text(json.dumps(rec, indent=1, default=str))
            del model
            torch.cuda.empty_cache() if device.type == "cuda" else None


def runs():
    return [json.loads(p.read_text()) for p in sorted(WORK.glob("*_seed*.json"))]


def cmd_compare(args):
    R = pd.DataFrame([{"config": r["config"], "seed": r["seed"], "vote": r["test"]["vote_nll"], "alone": r["test"]["vote_nll_marginal"],
                       "items": r["test"]["item_nll_per_rating"], "auc": r["test"]["rating_auc"], "epoch": r["best_epoch"],
                       "minutes": r["minutes"]} for r in runs()])
    S = R.groupby("config").agg(n=("seed", "size"), vote=("vote", "mean"), vote_sd=("vote", "std"), alone=("alone", "mean"),
                                items=("items", "mean"), auc=("auc", "mean"), epoch=("epoch", "mean"), minutes=("minutes", "mean"))
    print(S.round(4).to_string())
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    res.update({"meta": {"protocol": "MHS 70/10/20 by comment, test comments with 3+ raters; ihl.joint with ihl.wordgraph's parser of the "
                                     "frozen ModernBERT-large token states; word-only arms see no Opus feature at test time",
                         "base_cfg": BASE, "parser": PARSER, "configs": CONFIGS},
                "summary": S.round(5).reset_index().to_dict("records"), "pairs": {}})
    for a, b in PAIRS:
        seeds = sorted(set(R[R.config == a].seed) & set(R[R.config == b].seed))
        if not seeds:
            continue
        pa = [np.load(WORK / f"{a}_seed{s}.npz") for s in seeds]
        pb = [np.load(WORK / f"{b}_seed{s}.npz") for s in seeds]
        for x, y in zip(pa, pb):
            assert np.array_equal(x["comments"], y["comments"])
        p = RJ.paired(pa, pb)
        res["pairs"][f"{b} - {a}"] = {**p, "seeds": seeds}
        print(f"  {b + ' - ' + a:30s} together {p['together']['mean']:+.4f} [{p['together']['lo']:+.4f}, {p['together']['hi']:+.4f}]  "
              f"alone {p['alone']['mean']:+.4f} [{p['alone']['lo']:+.4f}, {p['alone']['hi']:+.4f}]  per seed "
              + " ".join(f"{v:+.3f}" for v in p["per_seed_together"]))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1, default=str))


# ---------------------------------------------------------------------------------------------------------- parse

def prf(tp, n_pred, n_gold):
    p, r = tp / max(n_pred, 1), tp / max(n_gold, 1)
    return {"precision": p, "recall": r, "f1": 2 * p * r / max(p + r, 1e-9)}


def cmd_parse(args):
    """The parser's graph on test comments against Opus's: the topic nodes it finds (noisy-OR presence > 0.5, and the
    top k for k = the number of Opus nodes), the relation families of its relation positions (gate > 0.5, each
    position's embedding to the nearest family centroid of the training edges), and, aligning each Opus edge as in
    training, how much of the alignment lands on an implied slot and on words that share a word with the phrase."""
    device = pick_device()
    cfg = {**BASE, **CONFIGS[args.config]}
    d = run_data(load(device, words=bool(cfg.get("words"))), cfg)
    model = builder(cfg, d, device)
    model.load_state_dict(torch.load(WORK / f"{args.config}_seed{args.seed}.pt", map_location=device))
    model.eval()
    parser, wg = model.encoder, d["wg"]
    sp = J.rating_splits(d, args.seed)
    rc = d["rating_c"].cpu().numpy()
    tr_c, te_c = np.unique(rc[sp["tr"]]), np.unique(rc[sp["te"]])
    em = (wg["emask"] > 0).cpu().numpy()
    fam, rel = wg["family"].cpu().numpy(), wg["rel"].cpu().numpy()
    Zn = wg["Z"].cpu().numpy()
    tr_rows = np.zeros(em.shape, bool)
    tr_rows[tr_c] = em[tr_c]
    cent = pd.DataFrame(Zn[rel[tr_rows]]).groupby(fam[tr_rows]).mean()
    cent = cent.drop(index=0, errors="ignore")
    C = torch.as_tensor(cent.to_numpy() / np.linalg.norm(cent.to_numpy(), axis=1, keepdims=True), dtype=torch.float32, device=device)
    cfam = cent.index.to_numpy()
    tot = {"node_tp": 0, "node_pred": 0, "node_gold": 0, "node_topk_tp": 0, "fam_tp": 0, "fam_pred": 0, "fam_gold": 0,
           "rel_gates": 0, "topic_gates": 0, "edges": 0}
    stats = []
    with torch.no_grad():
        for s in range(0, len(te_c), 512):
            cu = torch.as_tensor(te_c[s: s + 512], device=device)
            out = parser(*gather_tokens(wg, cu))
            valid = out["valid"]
            q = torch.sigmoid(out["topic"])[..., None] * torch.softmax(out["link"], -1) * valid[..., None]
            Pv = 1 - torch.exp(torch.log1p(-q.clamp(max=1 - 1e-6)).sum(1))                              # (B, N)
            node = wg["node"][cu].cpu().numpy()
            m = em[cu.cpu().numpy()]
            gate = (torch.sigmoid(out["rel"]) * valid).cpu().numpy()
            pf = cfam[(out["rho"] @ C.T).argmax(-1).cpu().numpy()]                                       # (B, P) nearest family
            Pn = Pv.cpu().numpy()
            for b in range(len(cu)):
                gold = set(node[b][m[b]] - 1)
                pred = set(np.flatnonzero(Pn[b] > 0.5))
                k = len(gold)
                topk = set(np.argsort(-Pn[b])[:k]) if k else set()
                tot["node_tp"] += len(gold & pred); tot["node_pred"] += len(pred); tot["node_gold"] += k
                tot["node_topk_tp"] += len(gold & topk)
                gf = set(fam[int(cu[b])][m[b]]) - {0}
                pfam = set(pf[b][gate[b] > 0.5])
                tot["fam_tp"] += len(gf & pfam); tot["fam_pred"] += len(pfam); tot["fam_gold"] += len(gf)
                tot["rel_gates"] += int((gate[b] > 0.5).sum()); tot["topic_gates"] += int(((torch.sigmoid(out["topic"][b]) * valid[b]) > 0.5).sum())
                tot["edges"] += int(m[b].sum())
            _, st = parser.graph_loss(cu, out, wg)
            stats.append(st)
    n = len(te_c)
    S = pd.DataFrame(stats)
    w = S.n_edges.fillna(0)
    res = {"config": args.config, "seed": args.seed, "n_comments": int(n), "opus_edges_per_comment": tot["edges"] / n,
           "relation_gates_per_comment": tot["rel_gates"] / n, "topic_gates_per_comment": tot["topic_gates"] / n,
           "nodes": prf(tot["node_tp"], tot["node_pred"], tot["node_gold"]) | {"recall_at_k": tot["node_topk_tp"] / max(tot["node_gold"], 1)},
           "families": prf(tot["fam_tp"], tot["fam_pred"], tot["fam_gold"]),
           "alignment": {k: float((S[k] * w).sum() / w.sum()) for k in ("slot_share", "lex_share", "edge_loss")} | {"node_loss": float(S.node_loss.mean())}}
    print(json.dumps(res, indent=1))
    out = json.loads(OUT.read_text()) if OUT.exists() else {}
    out.setdefault("parse", {})[f"{args.config}_seed{args.seed}"] = res
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1, default=str))


# ----------------------------------------------------------------------------------------------------------- show

VALENCES = ("hostile", "supportive", "neutral")
CARRIAGES = ("stated", "implied", "implied, plausible", "implied, high")
TREE_LABELS = ("of", "l1", "l2")


def fmt_chart(t, ws):
    """A CYK tree as brackets: a span of one label (and filler) printed flat, filler alone as bare words, a predication
    or compound inlining its own label's children."""
    lab, i, j, ch = t
    labels = set()

    def collect(u):
        labels.add(u[0]); [collect(c) for c in u[3]]
    collect(t)
    text = " ".join(ws[i: j + 1])
    if labels <= {"O"}:
        return text
    if lab in "TRS" and labels <= {lab, "O"}:
        return f"({lab} {text})"
    parts = []
    for c in ch:
        s = fmt_chart(c, ws)
        parts.append(s[len(lab) + 2: -1] if c[0] == lab and lab in "PC" and s.startswith(f"({lab} ") else s)
    return f"({lab} " + " ".join(parts) + ")"


def fmt_tree(triples, ws, gate, topic):
    kids = {}
    for hh, dd, lab in triples:
        kids.setdefault(hh, []).append((dd, lab))
    lines = []

    def walk(x, depth):
        for dd, lab in sorted(kids.get(x, [])):
            tag = ("root" if x < 0 else TREE_LABELS[lab]) + f" {ws[dd]}"
            marks = (f" [rel {gate[dd]:.2f}]" if gate[dd] > 0.1 else "") + (f" [topic {topic[dd]:.2f}]" if topic[dd] > 0.5 else "")
            lines.append("    " + "  " * depth + tag + marks)
            walk(dd, depth + 1)
    walk(-1, 0)
    return lines


def cmd_show(args):
    """A handful of test comments (6 to 30 words, two or more own Opus edges; the same comments for every config at
    a seed): Opus's edges, the parser's soft graph (the five strongest relation positions with gate > 0.1: the word or slot its arc
    points to, the nearest training phrase, valence, carriage; topic words with the node they link to) and, for the
    tree and chart parsers, the best tree. Prints comment text: written under outputs/, never results/."""
    from transformers import AutoTokenizer

    from ihl import mhs
    device = pick_device()
    cfg = {**BASE, **CONFIGS[args.config]}
    words = bool(cfg.get("words"))
    d = run_data(load(device, words=words), cfg)
    model = builder(cfg, d, device)
    model.load_state_dict(torch.load(WORK / f"{args.config}_seed{args.seed}.pt", map_location=device))
    model.eval()
    parser, wg = model.encoder, d["wg"]
    ww = torch.load(WORDS, weights_only=False)
    c = mhs.comments(mhs.load_ratings())
    texts = c.text.tolist()
    sp = J.rating_splits(d, args.seed)
    rc = d["rating_c"].cpu().numpy()
    tr_c, te_c = np.unique(rc[sp["tr"]]), np.unique(rc[sp["te"]])
    em = (wg["emask"] > 0).cpu().numpy()
    nw = ww["len"].numpy()
    cand = [k for k in te_c if 6 <= nw[k] <= 30 and em[k].sum() >= 2]
    pick = sorted(np.random.default_rng(args.seed).choice(cand, args.n, replace=False))
    E = edge_data.edges()
    E = E[(E.domain == "mhs") & E.own]
    by = {str(k): g for k, g in E.groupby("id")}
    ph, _ = edge_data.phrases()
    rel = wg["rel"].cpu().numpy()
    tr_rows = np.unique(rel[tr_c][em[tr_c]])
    Zt = wg["Z"][torch.as_tensor(tr_rows, device=device)]
    names = d["wg_meta"]["node_names"]
    tok = AutoTokenizer.from_pretrained(MODEL)
    cu = torch.as_tensor(pick, device=device)
    with torch.no_grad():
        out = parser(*gather_tokens(wg, cu))
    L = out["n_tok"]
    lines = [f"{args.config} seed {args.seed}: {len(pick)} test comments", ""]
    for b, k in enumerate(pick):
        text = texts[k]
        if words:
            s0 = int(ww["start"][k])
            ws = [text[a: e].strip() for a, e in ww["span"][s0: s0 + nw[k]].tolist()]
        else:
            enc = tok(text, truncation=True, max_length=MAX_LEN, return_offsets_mapping=True)
            ws = [text[a: e].strip() or tok.convert_ids_to_tokens(t) for t, (a, e) in zip(enc["input_ids"], enc["offset_mapping"])]
        n = len(ws)
        pos = ws + [""] * (L - n) + [f"<implied {s + 1}>" for s in range(parser.n_types)]
        lines += [f"[{d['ids'][k]}] {text}", "  Opus:"]
        for r in by[str(d["ids"][k])].itertuples(index=False):
            car = "stated" if r.stated else f"implied, deniability {r.deniability}"
            lines.append(f"    -> {r.target} ({r.target_type}): {r.relation}   [{r.valence}; {car}]")
        gate = (torch.sigmoid(out["rel"][b]) * out["valid"][b]).cpu().numpy()
        topic = (torch.sigmoid(out["topic"][b]) * out["valid"][b]).cpu().numpy()
        link = torch.softmax(out["link"][b], -1) if out.get("link") is not None else None
        arc = torch.softmax(out["arc"][b], -1).cpu().numpy()
        near = (out["rho"][b] @ Zt.T).argmax(-1).cpu().numpy()
        val, car = out["valence"][b].argmax(-1).cpu().numpy(), out["carriage"][b].argmax(-1).cpu().numpy()
        lines.append("  parser, relations:")
        for i in np.argsort(-gate)[:5]:
            if gate[i] <= 0.1:
                break
            j = int(arc[i].argmax())
            node = names[int(link[j].argmax())] if link is not None else "?"
            lines.append(f"    {pos[i]!r} gate {gate[i]:.2f} -> {pos[j]!r} ({arc[i, j]:.2f}, node {node})   "
                         f"~ \"{ph[tr_rows[near[i]]]}\"   [{VALENCES[val[i]]}; {CARRIAGES[car[i]]}]")
        tw = [i for i in np.argsort(-topic) if topic[i] > 0.5][:6]
        if tw and link is not None:
            lines.append("  parser, topics: " + "; ".join(f"{pos[i]!r} {topic[i]:.2f} -> {names[int(link[i].argmax())]}" for i in tw))
        if isinstance(parser, TreeParser):
            lines.append("  tree:")
            lines += fmt_tree(parser.decode(out, b, n), ws, gate, topic)
        if isinstance(parser, ChartParser):
            pre = out["chart_pre"][b, :n].cpu().numpy()
            lines.append("  chart: " + fmt_chart(parser.decode(out, b, n), ws))
            lines.append("  preterminals: " + " ".join(f"{w}/{'TRPCSO'[int(p.argmax())]}" for w, p in zip(ws, pre)))
        lines.append("")
    txt = "\n".join(lines)
    print(txt)
    path = WORK / f"show_{args.config}_seed{args.seed}.txt"
    path.write_text(txt)
    print(f"wrote {path}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("data")
    p.add_argument("--layer", type=int, default=-1)
    sub.add_parser("words")
    p = sub.add_parser("fit")
    p.add_argument("--configs", required=True)
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--only", default="", help="these seeds only, comma-separated (to split a config's seeds over processes)")
    p.add_argument("--save", action="store_true")
    p.add_argument("--force", action="store_true")
    p.add_argument("--verbose", action="store_true")
    sub.add_parser("compare")
    p = sub.add_parser("parse")
    p.add_argument("--config", required=True)
    p.add_argument("--seed", type=int, default=0)
    p = sub.add_parser("show")
    p.add_argument("--config", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n", type=int, default=8)
    args = ap.parse_args()
    {"data": cmd_data, "words": cmd_words, "fit": cmd_fit, "compare": cmd_compare, "parse": cmd_parse, "show": cmd_show}[args.cmd](args)


if __name__ == "__main__":
    main()
