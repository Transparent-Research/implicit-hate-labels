"""Does the learned relation space recover the canonical families without being told them?

The relation head of experiments/graph_heads.py is trained toward the e5 embedding of each predicate's free-text
relation phrase; it never sees the canonical relation inventory. The network labels tie a predicate to the earlier
edges its stance accounts for (stance.from and stance.edges), and every earlier edge has a canonical family
(relation_inventory, edge_data.edges). So each test predicate whose edges fall in one family carries a family it was
never trained on, and the question is how well the head's vector separates the families against the alternatives:

  rel        the relation head's unit vector for the predicate span (the arm's model)
  state      the span's mean token state at the same layer, the arm's model (no relation head)
  control    the same span state from the lambda-0 model (the backbone fine-tuned on the task alone)
  gold e5    the e5 embedding of the gold phrase (the supervision's own ceiling)

Scores on the test posts of the seed: a logistic-regression probe (grouped 5-fold by post) accuracy and macro-F1
against the majority class, and k-means (k = families) adjusted mutual information with the families.

    uv run python experiments/relation_space.py --corpus mhs --arm aux1 --control control --seeds 0
    uv run python experiments/relation_space.py --corpus lh --arm aux1 --control control --seeds 0,1,2
    -> results/exp6/relation_space.json
"""

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("TORCH_DISABLE_NATIVE_JIT", "1")

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from sklearn.cluster import KMeans  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import adjusted_mutual_info_score, f1_score  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))

import edge_data  # noqa: E402
import graph_heads as GH  # noqa: E402
import graph_heads_lh as GL  # noqa: E402
from encoder_ceiling import BASE  # noqa: E402
from encoder_probes import MIN_NODE_TRAIN, batch_tensors, batches  # noqa: E402

from ihl import latent, mhs  # noqa: E402
from ihl.device import autocast_dtype, pick_device  # noqa: E402

OUT = ROOT / "results" / "exp6" / "relation_space.json"
MIN_FAMILY = 50


def own_families(domain):
    """Post id -> the canonical families of its own edges in the order the labeler saw them (edge_data.edges, the first E_MAX)."""
    E = edge_data.edges()
    E = E[E.own & (E.domain == domain)]
    return {str(pid): v.head(edge_data.E_MAX).rel_family.tolist() for pid, v in E.groupby(E.id.astype(str))}


def predicate_families(P, ids, labels_dir, prefix, fams, posts):
    """Per row of P among the given posts: the family its stance edges point at (None if none or several)."""
    want = set(int(k) for k in posts)
    meta = P["meta"].numpy()
    out = np.full(len(meta), -1, dtype=object)
    cache = {}
    for r, row in enumerate(meta):
        k = int(row[0])
        if k not in want:
            continue
        if k not in cache:
            lab = json.loads((labels_dir / f"{prefix}_{ids[k]}.json").read_text())
            fam_list = fams.get(str(ids[k]), [])
            by_pred = {}
            for s in lab["stance"]:
                fs = {fam_list[e - 1] for e in s.get("edges", []) if 1 <= e <= len(fam_list)}
                for pid in s.get("from", []):
                    by_pred.setdefault(pid, set()).update(fs)
            cache[k] = (lab["predicates"], by_pred)
        preds, by_pred = cache[k]
        j = int(row[6])
        fs = by_pred.get(preds[j]["p"], set()) if j < len(preds) else set()
        out[r] = next(iter(fs)) if len(fs) == 1 else None
    return out


def load_model(corpus, arm, seed, device):
    path = GH.WORK / (f"{arm}_seed{seed}.pt" if corpus == "mhs" else f"lh_{arm}_seed{seed}.pt")
    state = torch.load(path, map_location="cpu", weights_only=False)
    layers = sorted(int(k.split(".")[1]) for k in state if k.startswith("heads.") and k.endswith(".tag.weight"))
    top = max(layers)
    n_nodes, d_rel = state[f"heads.{top}.node.weight"].shape[0], state[f"heads.{top}.rel.weight"].shape[0]
    cfg = {**BASE, **GH.CONFIGS[arm]}
    if corpus == "mhs":
        d = GH.load_data(device)[0]
        model = GH.GraphHeadsModel(cfg, d, device, 14, layers, n_nodes, d_rel)
    else:
        model = GL.LHModel(cfg, device, 0, layers, n_nodes, d_rel)
    model.load_state_dict(state)
    model.eval()
    return model, top


def span_vectors(model, top, T, P, rows, device, dtype, bs=64):
    """For the P rows given: the relation head's unit vector and the span's mean normalized state at the top layer."""
    meta, mask = P["meta"][rows], P["mask"][rows]
    posts = np.unique(meta[:, 0].numpy())
    lens = T["len"].numpy()
    Z = torch.zeros(len(rows), model.heads[str(top)].rel.out_features)
    Hs = torch.zeros(len(rows), model.heads[str(top)].rel.in_features)
    pos_of = {int(k): i for i, k in enumerate(meta[:, 0].numpy())}  # not unique per post; use a per-post list
    by_post = {}
    for i, k in enumerate(meta[:, 0].numpy()):
        by_post.setdefault(int(k), []).append(i)
    with torch.no_grad():
        for idx in batches(posts, lens, bs, None):
            Tb, ib, input_ids, attn, valid = batch_tensors(T, idx, device)
            _, states = model.encode(input_ids, attn, valid, dtype)
            h = F.layer_norm(states[top], (states[top].shape[-1],))
            for b, k in enumerate(idx):
                rr = by_post[int(k)]
                m = mask[rr, :Tb].to(device).float()
                hp = (m[:, :, None] * h[b][None]).sum(1) / m.sum(1, keepdim=True).clamp_min(1)
                Hs[rr] = hp.cpu()
                Z[rr] = F.normalize(model.heads[str(top)].rel(hp), dim=-1).cpu()
    return Z.numpy(), Hs.numpy()


def probe(X, y, groups, seed):
    acc, mf = [], []
    for tr, te in GroupKFold(n_splits=5).split(X, y, groups):
        clf = LogisticRegression(max_iter=3000, C=1.0)
        clf.fit(X[tr], y[tr])
        p = clf.predict(X[te])
        acc.append(float((p == y[te]).mean())); mf.append(float(f1_score(y[te], p, average="macro")))
    km = KMeans(n_clusters=len(np.unique(y)), n_init=4, random_state=seed).fit(X)
    return {"acc": float(np.mean(acc)), "macro_f1": float(np.mean(mf)), "kmeans_ami": float(adjusted_mutual_info_score(y, km.labels_))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="mhs", choices=["mhs", "lh"])
    ap.add_argument("--arm", default="aux1")
    ap.add_argument("--control", default="control")
    ap.add_argument("--seeds", default="0")
    args = ap.parse_args()
    device = pick_device()
    dtype = autocast_dtype(device)
    if args.corpus == "mhs":
        T = torch.load(GH.TARGETS, weights_only=False); P = torch.load(GH.PREDS, weights_only=False)
        labels_dir, prefix = GH.LABELS, "mhs"
        n = len(T["ids"])
    else:
        T = torch.load(GL.TARGETS, weights_only=False); P = torch.load(GL.PREDS, weights_only=False)
        labels_dir, prefix = GL.LABELS, "lh"
        y_all = latent.load_binary().y.to_numpy()
    fams = own_families(args.corpus)
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    for seed in [int(s) for s in args.seeds.split(",")]:
        te = mhs.split(n, seed)[2] if args.corpus == "mhs" else latent.split(y_all, seed, GL.FRAC)[2]
        te = np.asarray(te)[T["have_given"].numpy()[np.asarray(te)]]
        fam = predicate_families(P, T["ids"], labels_dir, prefix, fams, te)
        rows = np.flatnonzero([f is not None and f != -1 for f in fam])
        labels = np.array([fam[r] for r in rows])
        keep_f = {f for f, c in zip(*np.unique(labels, return_counts=True)) if c >= MIN_FAMILY}
        sel = np.array([f in keep_f for f in labels])
        rows, labels = rows[sel], labels[sel]
        fam_names = sorted(keep_f)
        y = np.array([fam_names.index(f) for f in labels])
        groups = P["meta"][rows, 0].numpy()
        n_pred_test = int(np.isin(P["meta"][:, 0].numpy(), te).sum())
        print(f"{args.corpus} seed {seed}: {n_pred_test} test predicates, {len(rows)} with one family of {len(fam_names)} (50+ each); "
              f"majority {np.bincount(y).max() / len(y):.3f}", flush=True)
        model, top = load_model(args.corpus, args.arm, seed, device)
        Z, H = span_vectors(model, top, T, P, rows, device, dtype)
        del model; torch.cuda.empty_cache()
        ctrl, _ = load_model(args.corpus, args.control, seed, device)
        _, Hc = span_vectors(ctrl, top, T, P, rows, device, dtype)
        del ctrl; torch.cuda.empty_cache()
        E = P["E"][P["meta"][rows, 1]].float().numpy()
        out = {"n_test_predicates": n_pred_test, "n_with_family": int(len(rows)), "families": fam_names, "majority": float(np.bincount(y).max() / len(y)),
               "arm": args.arm, "control": args.control, "layer": top, "spaces": {}}
        for name, X in (("rel", Z), ("state", H), ("control", Hc), ("gold_e5", E)):
            out["spaces"][name] = probe(X, y, groups, seed)
            s = out["spaces"][name]
            print(f"  {name:8s} probe acc {s['acc']:.3f} macro-f1 {s['macro_f1']:.3f}  k-means AMI {s['kmeans_ami']:.3f}", flush=True)
        res[f"{args.corpus}_{args.arm}_seed{seed}"] = out
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
