"""Pretraining the edge encoder and label curves on Latent Hatred (experiment 4 of NEXT.md's relation-embeddings plan).

The question: does an edge embedding learned without Latent Hatred's labels (from other judges, from the graphs
themselves, from the humans' implied statements) let a read fitted on few Latent Hatred labels do better than the
45 columns? Encoders (ihl.edgeset.EdgeEncoder, one configuration for all):

  scratch   trained with the read on the labeled posts only (no pretraining)
  mhs       the encoder of the MHS joint model (relation_joint.py, the same configuration, saved per seed)
  ssl       pretrained here on three label-free or human-written signals over the graphs of Latent Hatred and MHS:
              masked relation: 15% of edges lose their relation (phrase and canonical relation) and the encoder
                predicts the canonical relation from the rest of the edge and its neighbours;
              re-graph pairs: the 3,000 Latent Hatred posts graphed twice (regraph_agreement.py) as positives of an
                InfoNCE over pooled post embeddings, invariance to the LLM's own variation;
              implied statements: Latent Hatred stage 3's human-written (target, implied statement) pairs on the
                train split's implicit posts only (a statement exists only for implicit posts, so test posts' would
                leak the label), an InfoNCE between an edge's projection (max over the post's edges) and the frozen
                encoder's embedding of the statement.
  mhs_ssl   the mhs encoder, then the ssl objectives

For each seed of the 80/10/10 protocol and n in --sizes, n train posts are drawn (stratified, seeded), the encoder is
frozen (scratch excepted) and a probit read (linear in the non-edge features, a weight per edge) is fitted with early
stopping on the validation split; scored on the graphed test posts beside the 45-column probit and XGBoost and the
columns of histogram_losses.py at the same n. A human-referenced score: with each encoder frozen, an alignment head
is fitted on train posts' statements and the test implicit posts' own statements are retrieved among all test
statements (recall at 1 and 10, mean reciprocal rank), beside the post text's frozen embedding and the LLM's own
relation phrases matched by cosine with no training.

    uv run python experiments/edge_pretrain.py pretrain --encoders ssl,mhs_ssl [--seeds 3]
    uv run python experiments/edge_pretrain.py curve [--sizes 250,500,1000,2000,4000,all] [--seeds 3]
    uv run python experiments/edge_pretrain.py retrieve [--seeds 3]
    -> results/exp6/edge_pretrain.json
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
import edge_data  # noqa: E402
import edge_set_lh as L  # noqa: E402
import relation_joint as RJ  # noqa: E402
from histogram_losses import arms  # noqa: E402
from scipy.stats import norm  # noqa: E402
from stack_lib import corpus, probit_all, scores, splits, xgb_all  # noqa: E402

from ihl import latent  # noqa: E402
from ihl.device import describe, pick_device, seed_everything  # noqa: E402
from ihl.edgeset import EdgeEncoder, EdgeSetProbit, probit_nll  # noqa: E402

OUT = ROOT / "results" / "exp6" / "edge_pretrain.json"
WORK = ROOT / "outputs" / "edge_pretrain"


def save(res):
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1, default=float))


def load_res():
    return json.loads(OUT.read_text()) if OUT.exists() else {}


# ------------------------------------------------------------------------------------------------------------ data

class Corpora:
    """Latent Hatred (with its x and labels), MHS (x from the joint data) and the re-graphs, as edge-set tensors on
    one device, plus the stage-3 statements."""

    def __init__(self, device, cfg):
        """cfg: a relation_joint.CONFIGS entry; its phrase_model picks the phrase table, as relation_joint.cmd_fit does."""
        enc_cfg = cfg["encoder"]
        if enc_cfg.get("phrase_ft"):
            raise SystemExit("edge_pretrain reads frozen phrase tables; a fine-tuned phrase encoder configuration is not supported here")
        self.device = device
        df, Xh, feats, has_graph = corpus()
        self.df, self.Xh, self.feats, self.has_graph = df, Xh, feats, has_graph
        self.y = df.y.to_numpy()
        self.ids = df.id.astype(str).tolist()
        _, Z = edge_data.phrases()
        if cfg.get("phrase_model"):
            Z = edge_data.phrases_alt(cfg["phrase_model"])
        self.Z = torch.as_tensor(Z, device=device)
        own = enc_cfg.get("own_only", False)
        self.T_lh = edge_data.tables("lh", self.ids, own_only=own)
        mhs = torch.load(RJ.J.DATA, weights_only=False)
        mhs_ids, self.mhs_x = [str(i) for i in mhs["ids"]], mhs["x"].numpy()
        del mhs
        self.T_mhs = edge_data.tables("mhs", mhs_ids, own_only=own)
        rg = sorted(edge_data.edges().query("domain == 'lh_regraph'").id.astype(str).unique())
        pos = {i: k for k, i in enumerate(self.ids)}
        self.rg_rows = np.array([pos[i] for i in rg if i in pos])
        self.T_rg = edge_data.tables("lh_regraph", [self.ids[k] for k in self.rg_rows], own_only=own)
        from ihl import graph_features
        G = graph_features.load(ROOT / "data" / "exp2" / "regraph_v8_train")
        G.index = G.index.astype(str)
        self.X_rg = G.reindex([self.ids[k] for k in self.rg_rows])[feats].to_numpy(np.float32)   # the re-graph's own dimensions
        s3 = pd.read_csv(latent.corpus_dir() / "implicit_hate_v1_stg3.tsv", sep="\t", dtype=str).dropna(subset=["implied_statement"])
        s3["implied_statement"] = s3.implied_statement.str.strip()
        s3 = s3[s3.ID.isin(set(pos))]
        self.s3_rows = s3.ID.map(pos).to_numpy()
        self.s3_text = s3.implied_statement.tolist()
        from ihl.embed import embed
        S = embed(self.s3_text, max_length=64)
        self.s3_emb = torch.as_tensor((S - S.mean(0)) / (S.std(0) + 1e-6), dtype=torch.float32, device=device)
        rels, fams, _, _, gloss = edge_data.canon_tables()
        self.rels, self.fams = rels, fams
        self.n_canon, self.n_family = len(rels), len(fams)
        self.canon_init = None
        if gloss:
            G = embed(gloss, max_length=64)
            self.canon_init = torch.as_tensor((G - G.mean(0)) / (G.std(0) + 1e-6), dtype=torch.float32)
        self.n_nodes = len(edge_data.nodes())

    def lh_x(self, tr):
        x, _ = L.x_features(self.Xh, self.feats, tr)
        return x

    def rg_x(self, tr):
        """The re-graphs' non-edge features, standardized as the Latent Hatred train rows are."""
        x, _ = L.x_features(np.vstack([self.Xh, self.X_rg]), self.feats, tr)
        return x[len(self.Xh):]

    def tensors(self, T, x):
        t = {k: torch.as_tensor(T[k], device=self.device) for k in ("node", "rel", "canon", "family", "cat", "struct", "mask")}
        t["x"] = torch.as_tensor(x, device=self.device)
        t["Z"] = self.Z
        return t


def make_encoder(C, enc_cfg, d_h=32):
    e = {**RJ.ENC, **enc_cfg}
    return EdgeEncoder(n_nodes=C.n_nodes, d_rel=edge_data.D_REL, n_canon=C.n_canon, n_family=C.n_family, d_h=d_h,
                       use_node=e["use_node"], use_phrase=e["use_phrase"], use_canon=e["use_canon"], bilinear=e["bilinear"],
                       context=e["context"], d_x=C.mhs_x.shape[1] if e["context"] else 0, dropout=e["dropout"],
                       canon_init=C.canon_init if e["use_canon"] else None)


def encode(enc, t, idx, mask_edges=None):
    b = L.batch_of(t, idx)
    if mask_edges is not None:   # hide the relation of the masked edges
        keep = (~mask_edges).float()
        b["relv"] = b["relv"] * keep[..., None]
        b["canon"] = b["canon"] * (~mask_edges).long()
        b["family"] = b["family"] * (~mask_edges).long()
    return enc(b["node"], b["relv"], b["canon"], b["family"], b["cat"], b["struct"], b["mask"], b["x"], rel_idx=b["rel"]), b["mask"]


def pooled(h, mask):
    m = mask[..., None]
    return (h * m).sum(1) / m.sum(1).clamp(min=1)


def info_nce(a, b, tau=0.1):
    a, b = torch.nn.functional.normalize(a, dim=-1), torch.nn.functional.normalize(b, dim=-1)
    logits = a @ b.T / tau
    lab = torch.arange(len(a), device=a.device)
    return 0.5 * (torch.nn.functional.cross_entropy(logits, lab) + torch.nn.functional.cross_entropy(logits.T, lab))


class Heads(torch.nn.Module):
    """The pretraining heads: canonical relation from a masked edge, the statement alignment."""

    def __init__(self, d_h, n_canon, d_s, d_a=64):
        super().__init__()
        self.canon = torch.nn.Linear(d_h, n_canon + 1)
        self.pe = torch.nn.Linear(d_h, d_a)
        self.ps = torch.nn.Linear(d_s, d_a)
        self.pp = torch.nn.Sequential(torch.nn.Linear(d_h, d_h), torch.nn.GELU(), torch.nn.Linear(d_h, d_a))

    def align(self, h, mask, s):
        """(B, E, d_h) edges and (B, d_s) statements -> (B, B) scores: max over a post's edges of the cosine."""
        e = torch.nn.functional.normalize(self.pe(h), dim=-1)
        q = torch.nn.functional.normalize(self.ps(s), dim=-1)
        sim = torch.einsum("bed,cd->bec", e, q)
        sim = sim.masked_fill(mask[..., None] == 0, -1.0)
        return sim.max(1).values


def pretrain(C, enc, tr, seed, steps=6000, batch=256, lr=2e-3, tau=0.1, log_every=500):
    """The ssl objectives on one encoder (in place); tr: the seed's Latent Hatred train rows (statements from these)."""
    device = C.device
    seed_everything(seed)
    x_lh = C.lh_x(tr)
    t_lh, t_mhs = C.tensors(C.T_lh, x_lh), C.tensors(C.T_mhs, C.mhs_x)
    t_rg = C.tensors(C.T_rg, C.rg_x(tr))
    heads = Heads(enc.cat.out_features, max(C.n_canon, 1), C.s3_emb.shape[1]).to(device)
    params = list(enc.parameters()) + list(heads.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    tr_set = set(tr.tolist())
    s3_ok = np.array([r in tr_set for r in C.s3_rows])
    s3_idx = np.flatnonzero(s3_ok)
    rg_idx = np.arange(len(C.rg_rows))
    gen = np.random.default_rng(seed)
    log = []
    enc.train(); heads.train()
    for step in range(steps):
        loss_parts = {}
        # masked relation, on Latent Hatred and MHS posts with a canonical relation
        if C.n_canon:
            mlm = 0.0
            for t, n in ((t_lh, len(C.ids)), (t_mhs, len(C.mhs_x))):
                idx = torch.as_tensor(gen.integers(0, n, batch), device=device)
                real = (t["mask"][idx] > 0) & (t["canon"][idx] > 0)
                m = real & (torch.rand(real.shape, device=device) < 0.15)
                if m.sum() == 0:
                    continue
                h, _ = encode(enc, t, idx, mask_edges=m)
                mlm = mlm + torch.nn.functional.cross_entropy(heads.canon(h[m]), t["canon"][idx][m])
            loss_parts["masked_relation"] = mlm
        # re-graph pairs
        k = torch.as_tensor(gen.choice(rg_idx, batch, replace=False), device=device)
        rows = torch.as_tensor(C.rg_rows, device=device)[k]
        ha, ma = encode(enc, t_lh, rows)
        hb, mb = encode(enc, t_rg, k)
        loss_parts["regraph"] = info_nce(heads.pp(pooled(ha, ma)), heads.pp(pooled(hb, mb)), tau)
        # implied statements, one statement per post in the batch
        pick = gen.choice(s3_idx, batch * 2, replace=False)
        _, first = np.unique(C.s3_rows[pick], return_index=True)
        pick = gen.permutation(pick[first])[:batch]   # np.unique sorts by row: shuffle before keeping `batch`
        rows = torch.as_tensor(C.s3_rows[pick], device=device)
        h, m = encode(enc, t_lh, rows)
        sc = heads.align(h, m, C.s3_emb[torch.as_tensor(pick, device=device)]) / tau
        lab = torch.arange(len(pick), device=device)
        loss_parts["statements"] = 0.5 * (torch.nn.functional.cross_entropy(sc, lab) + torch.nn.functional.cross_entropy(sc.T, lab))
        loss = sum(loss_parts.values())
        opt.zero_grad(); loss.backward(); opt.step()
        if (step + 1) % log_every == 0:
            row = {"step": step + 1, **{k: float(v) for k, v in loss_parts.items()}}
            log.append(row)
            print("    " + "  ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}" for k, v in row.items()), flush=True)
    enc.eval()
    return log


def encoder_path(name, seed):
    return WORK / f"{name}_seed{seed}.pt"


def mhs_encoder(C, enc_cfg_name, seed):
    """The encoder of a saved MHS joint fit (relation_joint.py fit --save)."""
    meta = torch.load(RJ.ES, weights_only=False)
    if meta["rels"] != C.rels or meta["fams"] != C.fams or meta["nodes"] != edge_data.nodes():
        raise SystemExit(f"{RJ.ES} was built on another inventory: rerun relation_joint.py data and refit {enc_cfg_name}")
    enc = make_encoder(C, RJ.CONFIGS[enc_cfg_name]["encoder"]).to(C.device)
    sd = torch.load(RJ.WORK / f"{enc_cfg_name}_seed{seed}.pt", map_location=C.device)
    enc.load_state_dict({k[len("encoder."):]: v for k, v in sd.items() if k.startswith("encoder.")})
    return enc


def get_encoder(C, name, enc_cfg_name, seed):
    if name == "scratch":
        return make_encoder(C, RJ.CONFIGS[enc_cfg_name]["encoder"]).to(C.device)
    if name == "mhs":
        return mhs_encoder(C, enc_cfg_name, seed)
    enc = make_encoder(C, RJ.CONFIGS[enc_cfg_name]["encoder"]).to(C.device)
    enc.load_state_dict(torch.load(encoder_path(f"{name}_{enc_cfg_name}", seed), map_location=C.device))
    return enc


def cmd_pretrain(args):
    device = pick_device()
    enc_cfg = RJ.CONFIGS[args.encoder_config]["encoder"]
    C = Corpora(device, RJ.CONFIGS[args.encoder_config])
    res = load_res()
    for seed in range(args.seeds):
        tr, _, _ = splits(C.y, seed)
        for name in args.encoders.split(","):
            path = encoder_path(f"{name}_{args.encoder_config}", seed)
            if path.exists() and not args.force:
                print(f"{name} seed {seed}: done"); continue
            t0 = time.time()
            enc = mhs_encoder(C, args.encoder_config, seed) if name == "mhs_ssl" else make_encoder(C, enc_cfg).to(device)
            print(f"{name} seed {seed}: pretraining", flush=True)
            log = pretrain(C, enc, tr[C.has_graph[tr]], seed, steps=args.steps)
            WORK.mkdir(parents=True, exist_ok=True)
            torch.save(enc.state_dict(), path)
            res.setdefault("pretrain", {})[f"{name}_{args.encoder_config}_seed{seed}"] = {"log": log, "minutes": round((time.time() - t0) / 60, 1)}
            save(res)


# ----------------------------------------------------------------------------------------------------------- curve

def draw(tr, y, n, seed):
    if n >= len(tr):
        return tr
    rng = np.random.default_rng(10_000 + seed + n)
    pos, neg = tr[y[tr] == 1], tr[y[tr] == 0]
    k = int(round(n * len(pos) / len(tr)))
    return np.concatenate([rng.choice(pos, k, replace=False), rng.choice(neg, n - k, replace=False)])


def fit_read(enc, t, y, tr, va, seed, frozen, x_hidden=0, lr=3e-3, epochs=200, patience=15, batch=128):
    seed_everything(seed)
    device = t["x"].device
    model = EdgeSetProbit(enc, t["x"].shape[1], enc.cat.out_features, x_hidden=x_hidden).to(device)
    if frozen:
        for p in model.encoder.parameters():
            p.requires_grad_(False)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    yt = torch.as_tensor(y, dtype=torch.float32, device=device)
    tr_t, va_t = torch.as_tensor(tr, device=device), torch.as_tensor(va, device=device)
    best, best_state, bad = float("inf"), None, 0
    for ep in range(epochs):
        model.train()
        if frozen:
            model.encoder.eval()
        perm = tr_t[torch.randperm(len(tr_t), device=device)]
        for s in range(0, len(perm), batch):
            b = perm[s: s + batch]
            loss = probit_nll(model(L.batch_of(t, b))["u"], yt[b]).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        v = probit_nll(L.predict(model, t, va_t), yt[va_t]).mean().item()
        if v < best - 1e-4:
            best, bad = v, 0
            best_state = {k: p.detach().clone() for k, p in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return model


def cmd_curve(args):
    device = pick_device()
    xdev = "cuda" if device.type == "cuda" else "cpu"
    C = Corpora(device, RJ.CONFIGS[args.encoder_config])
    y = C.y
    sizes = [int(s) if s != "all" else 10 ** 9 for s in args.sizes.split(",")]
    encoders = args.encoders.split(",")
    res = load_res()
    runs = res.setdefault("curve", {}).setdefault(args.encoder_config, [])
    for seed in range(args.seeds):
        tr, va, te = splits(y, seed)
        trg, vag, teg = tr[C.has_graph[tr]], va[C.has_graph[va]], te[C.has_graph[te]]
        x = C.lh_x(trg)
        t = C.tensors(C.T_lh, x)
        A = arms(C.df, set(C.df.id.to_numpy()[trg]))
        X_all = np.hstack([C.Xh] + [F.to_numpy() for F in A.values()])
        for n in sizes:
            sub = draw(trg, y, n, seed)
            nn = int(len(sub))
            rec = next((r for r in runs if r["seed"] == seed and r["n"] == nn), None)
            ft = [f"{e}_ft" for e in encoders if e != "scratch" and args.finetune and nn >= 2000]
            have = set() if rec is None or args.force else set(rec["test"])
            todo = [k for k in ["graph_probit", "all_probit", "graph_xgb", "all_xgb"] + encoders + ft if k not in have]
            if not todo:   # resumed per model: a size run with fewer encoders, or a missing checkpoint, is completed later
                print(f"seed {seed} n {nn}: done"); continue
            t0 = time.time()
            m = {}
            if "graph_probit" in todo:
                m["graph_probit"], _, _ = probit_all(C.Xh[sub], y[sub], C.Xh)
            if "all_probit" in todo:
                m["all_probit"], _, _ = probit_all(X_all[sub], y[sub], X_all)
            if "graph_xgb" in todo:
                m["graph_xgb"], _ = xgb_all(C.Xh[sub], y[sub], C.Xh[vag], y[vag], C.Xh, seed, xdev)
            if "all_xgb" in todo:
                m["all_xgb"], _ = xgb_all(X_all[sub], y[sub], X_all[vag], y[vag], X_all, seed, xdev)
            all_idx = torch.arange(len(y), device=device)
            for name in encoders:
                if name not in todo and f"{name}_ft" not in todo:
                    continue
                try:
                    enc = get_encoder(C, name, args.encoder_config, seed)
                except FileNotFoundError as e:
                    print(f"  {name}: {e}"); continue
                if name in todo:
                    model = fit_read(enc, t, y, sub, vag, seed, frozen=name != "scratch")
                    m[name] = norm.cdf(L.predict(model, t, all_idx).cpu().numpy())
                if f"{name}_ft" in todo:
                    enc = get_encoder(C, name, args.encoder_config, seed)
                    model = fit_read(enc, t, y, sub, vag, seed, frozen=False, lr=1e-3)
                    m[f"{name}_ft"] = norm.cdf(L.predict(model, t, all_idx).cpu().numpy())
            if not m:
                continue
            sc = scores(m, teg, y)
            if rec is None:
                rec = {"seed": seed, "n": nn, "test": {}, "minutes": 0.0}
                runs.append(rec)
            rec["test"].update(sc)
            rec["minutes"] = round(rec["minutes"] + (time.time() - t0) / 60, 1)
            runs[:] = sorted(runs, key=lambda r: (r["seed"], r["n"]))
            save(res)
            print(f"seed {seed} n {nn:6d}: " + "  ".join(f"{k} {v['auc']:.4f}" for k, v in sc.items()), flush=True)
    R = pd.DataFrame([{"seed": r["seed"], "n": r["n"], "model": k, "auc": v["auc"], "nll": v["nll"]} for r in runs for k, v in r["test"].items()])
    S = R.groupby(["n", "model"]).auc.mean().unstack()
    print(S.round(4).to_string())
    res["curve_summary"] = {args.encoder_config: {str(n): {k: float(v) for k, v in row.items() if pd.notna(v)} for n, row in S.iterrows()}}
    save(res)


# -------------------------------------------------------------------------------------------------------- retrieve

def retrieval_scores(sim, own):
    """sim (P, S) post x statement scores; own (P, S) bool: the post's own statements. Recall@1/10 and MRR of the
    best-ranked own statement."""
    ranks = []
    for i in range(sim.shape[0]):
        order = np.argsort(-sim[i])
        hit = np.flatnonzero(own[i][order])
        ranks.append(hit[0] + 1 if len(hit) else len(order))
    ranks = np.array(ranks)
    return {"n_posts": int(len(ranks)), "n_statements": int(sim.shape[1]), "recall_at_1": float((ranks <= 1).mean()),
            "recall_at_10": float((ranks <= 10).mean()), "mrr": float((1 / ranks).mean()), "median_rank": float(np.median(ranks))}


def fit_align(H, M, S, rows_tr, s_tr, device, d_a=64, steps=3000, batch=256, tau=0.1, seed=0):
    """An alignment head (edge projection, statement projection) on frozen edge embeddings H (P, E, d) of the posts."""
    seed_everything(seed)
    heads = Heads(H.shape[-1], 1, S.shape[1], d_a).to(device)
    opt = torch.optim.AdamW(list(heads.pe.parameters()) + list(heads.ps.parameters()), lr=2e-3, weight_decay=0.01)
    gen = np.random.default_rng(seed)
    for _ in range(steps):
        pick = gen.choice(len(s_tr), min(batch * 2, len(s_tr)), replace=False)
        _, first = np.unique(rows_tr[pick], return_index=True)
        pick = gen.permutation(pick[first])[:batch]   # np.unique sorts by row: shuffle before keeping `batch`
        r = torch.as_tensor(rows_tr[pick], device=device)
        sc = heads.align(H[r], M[r], S[torch.as_tensor(s_tr[pick], device=device)]) / tau
        lab = torch.arange(len(pick), device=device)
        loss = 0.5 * (torch.nn.functional.cross_entropy(sc, lab) + torch.nn.functional.cross_entropy(sc.T, lab))
        opt.zero_grad(); loss.backward(); opt.step()
    return heads


def cmd_retrieve(args):
    """Stage 3 as the human reference for the graph's edges: retrieve each test implicit post's own implied
    statements among all test statements."""
    device = pick_device()
    C = Corpora(device, RJ.CONFIGS[args.encoder_config])
    from ihl.embed import embed
    res = load_res()
    out = {}
    for seed in range(args.seeds):
        tr, va, te = splits(C.y, seed)
        tr_set, te_set = set(tr.tolist()), set(te.tolist())
        s_tr = np.flatnonzero([r in tr_set for r in C.s3_rows])
        s_te = np.flatnonzero([r in te_set for r in C.s3_rows])
        te_posts = np.unique(C.s3_rows[s_te])
        own = C.s3_rows[s_te][None, :] == te_posts[:, None]
        x = C.lh_x(tr[C.has_graph[tr]])
        t = C.tensors(C.T_lh, x)
        row = {}
        # the LLM's own relation phrases against the statements, no training: max over a post's edges of the cosine
        # between "<relation> <target>" and the statement, both through the frozen encoder
        E = edge_data.edges().query("domain == 'lh'")
        E = E[E.id.astype(str).isin(set(np.array(C.ids)[te_posts]))]
        phr = (E.relation.str.strip() + " " + E.target.str.strip()).tolist()
        P = embed(phr, max_length=48)
        P = P / np.linalg.norm(P, axis=1, keepdims=True)
        Sraw = embed(C.s3_text, max_length=64)
        St = Sraw[s_te] / np.linalg.norm(Sraw[s_te], axis=1, keepdims=True)
        pos = {i: k for k, i in enumerate(np.array(C.ids)[te_posts])}
        sim = np.full((len(te_posts), len(s_te)), -1.0, np.float32)
        for k, pid in zip(E.id.astype(str).map(pos).to_numpy(), range(len(E))):
            sim[k] = np.maximum(sim[k], P[pid] @ St.T)
        row["llm_edges_cosine"] = retrieval_scores(sim, own)
        # the post's text through the frozen encoder, with a linear alignment trained on the train statements
        Tx = embed(C.df.post.tolist())
        Tx = torch.as_tensor((Tx - Tx.mean(0)) / (Tx.std(0) + 1e-6), dtype=torch.float32, device=device)
        heads = fit_align(Tx[:, None, :], torch.ones(len(Tx), 1, device=device), C.s3_emb, C.s3_rows[s_tr], s_tr, device, seed=seed)
        with torch.no_grad():
            sim = heads.align(Tx[torch.as_tensor(te_posts, device=device)][:, None, :], torch.ones(len(te_posts), 1, device=device),
                              C.s3_emb[torch.as_tensor(s_te, device=device)]).cpu().numpy()
        row["post_text_frozen"] = retrieval_scores(sim, own)
        for name in args.encoders.split(","):
            try:
                enc = get_encoder(C, name, args.encoder_config, seed)
            except FileNotFoundError as e:
                print(f"  {name}: {e}"); continue
            enc.eval()
            with torch.no_grad():
                Hs, Ms = [], []
                for s in range(0, len(C.ids), 4096):
                    h, m = encode(enc, t, torch.arange(s, min(s + 4096, len(C.ids)), device=device))
                    Hs.append(h); Ms.append(m)
                H, M = torch.cat(Hs), torch.cat(Ms)
            heads = fit_align(H, M, C.s3_emb, C.s3_rows[s_tr], s_tr, device, seed=seed)
            with torch.no_grad():
                sim = heads.align(H[torch.as_tensor(te_posts, device=device)], M[torch.as_tensor(te_posts, device=device)],
                                  C.s3_emb[torch.as_tensor(s_te, device=device)]).cpu().numpy()
            row[f"graph_{name}"] = retrieval_scores(sim, own)
        out[seed] = row
        print(f"seed {seed}: " + "  ".join(f"{k} r@1 {v['recall_at_1']:.3f} r@10 {v['recall_at_10']:.3f} mrr {v['mrr']:.3f}" for k, v in row.items()), flush=True)
    res.setdefault("retrieve", {})[args.encoder_config] = out
    save(res)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in (("pretrain", cmd_pretrain), ("curve", cmd_curve), ("retrieve", cmd_retrieve)):
        p = sub.add_parser(name)
        p.add_argument("--encoder-config", default="es_canon_bilinear")
        p.add_argument("--seeds", type=int, default=3)
        p.add_argument("--force", action="store_true")
        if name == "pretrain":
            p.add_argument("--encoders", default="ssl,mhs_ssl")
            p.add_argument("--steps", type=int, default=6000)
        else:
            p.add_argument("--encoders", default="scratch,mhs,ssl,mhs_ssl")
        if name == "curve":
            p.add_argument("--sizes", default="250,500,1000,2000,4000,all")
            p.add_argument("--finetune", action="store_true")
        p.set_defaults(fn=fn)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
