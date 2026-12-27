"""Padded edge-set tables for ihl.edgeset, for any of the three corpora (Latent Hatred, MHS, D3CODE).

Edges come from the graphs of record (outputs/graphs/edges_relations.parquet once relation_inventory.py has exported,
else edges_all.parquet), own edges first, at most E_MAX per post. Per edge: the target's inventory node (the MHS /
Latent Hatred inventory plus D3CODE's map pass, as joint_d3code.node_map), the normalized relation phrase's row in
the shared phrase table (frozen ModernBERT-large embedding, 32 tokens, PCA to D_REL over every phrase of the three
corpora: unsupervised and label-free), the canonical relation and family (0 = none or "other"), the categorical
one-hot in ihl.edgeset's layout, and the structural relation to every other edge of the post.

    import edge_data
    T = edge_data.tables("lh", ids)           # dict of numpy arrays, keys as ihl.edgeset.EdgeEncoder.forward
    P = edge_data.phrases()                   # (phrases, Z): the phrase table
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
from relation_inventory import EDGES_ALL, EDGES_REL, REL, VALENCES, all_edges, inventory, listing, norm  # noqa: E402

from ihl.edgeset import N_CAT, STRUCT, struct_matrix  # noqa: E402
from ihl.graph_features import TARGET_TYPES  # noqa: E402

E_MAX = 10
D_REL = 128
PHRASES = REL / f"phrase_pca{D_REL}.npz"
CARRIAGE = {"none": 1, "plausible": 2, "high": 3}
VALENCE = {"hostile": 0, "supportive": 1, "neutral": 2}


def edges() -> pd.DataFrame:
    """Every edge with its canonical relation (relation_inventory.py export); all_edges() rebuilds its cache when a
    graph campaign changed, and a relations table older than it is refused."""
    E = all_edges()
    if EDGES_REL.exists():
        if EDGES_REL.stat().st_mtime < EDGES_ALL.stat().st_mtime:
            raise SystemExit(f"{EDGES_REL} predates {EDGES_ALL}: rerun relation_inventory.py export "
                             "(and remap, for the new graphs' phrases)")
        return pd.read_parquet(EDGES_REL)
    return E.assign(rel_canon="other:" + E.valence, rel_family="other:" + E.valence)


def phrases():
    """Every normalized relation phrase and its PCA-reduced frozen embedding, cached. The PCA is fitted once, on the
    phrases of the three corpora; phrases added later (the re-graphs) are appended through the same projection, so
    existing rows never move."""
    from ihl.embed import embed
    want = set(edges().r.unique())
    if PHRASES.exists():
        z = np.load(PHRASES, allow_pickle=False)
        ph, Zr = z["phrases"].tolist(), z["Z"]
        new = sorted(want - set(ph))
        if not new:
            return ph, Zr
        if "components" in z:
            mean, comp, scale = z["mean"], z["components"], float(z["scale"])
        else:   # the first table kept no projection: refit it on the same phrases and check it reproduces the rows
            from sklearn.decomposition import PCA
            pca = PCA(D_REL, random_state=0).fit(embed(ph, max_length=32))
            mean, comp = pca.mean_, pca.components_
            raw = (embed(ph, max_length=32) - mean) @ comp.T
            scale = float(raw[:, 0].std())
            err = float(np.abs(raw / scale - Zr).max())
            assert err < 1e-3, f"refitted PCA does not reproduce the phrase table (max difference {err:.2e})"
        Zn = (((embed(new, max_length=32) - mean) @ comp.T) / scale).astype(np.float32)
        ph, Zr = ph + new, np.vstack([Zr, Zn])
        print(f"phrase table: {len(new)} phrases appended through the stored projection ({len(ph)} in all)", flush=True)
    else:
        from sklearn.decomposition import PCA
        ph = sorted(want)
        Z = embed(ph, max_length=32)
        pca = PCA(D_REL, random_state=0).fit(Z)
        mean, comp = pca.mean_, pca.components_
        Zr = pca.transform(Z).astype(np.float32)
        scale = float(Zr[:, 0].std())
        Zr /= scale
        print(f"phrase table: {len(ph)} phrases, PCA {D_REL} explains {pca.explained_variance_ratio_.sum():.2f}", flush=True)
    PHRASES.parent.mkdir(parents=True, exist_ok=True)
    np.savez(PHRASES, phrases=np.array(ph), Z=Zr, mean=mean, components=comp, scale=scale)
    return ph, Zr


ALT = {"e5": ("intfloat/multilingual-e5-large", "query: ")}


def phrases_alt(name: str) -> np.ndarray:
    """The phrase table through another frozen encoder (ALT: a sentence-embedding model, the phrase prefixed as it
    expects), rows aligned to phrases(), PCA to D_REL; cached. As in phrases(), the PCA is fitted once and phrases
    appended later go through the stored projection, so existing rows never move."""
    from sklearn.decomposition import PCA

    from ihl.embed import embed
    ph, _ = phrases()
    model, prefix = ALT[name]
    path = REL / f"phrase_pca{D_REL}_{name}.npz"

    def emb(rows):
        return embed([prefix + p for p in rows], model_name=model, max_length=32)
    if path.exists():
        z = np.load(path, allow_pickle=False)
        Zr = z["Z"]
        if len(Zr) == len(ph):
            return Zr
        assert len(Zr) < len(ph), f"{path} has more rows than the phrase table"
        if "components" in z:
            mean, comp, scale = z["mean"], z["components"], float(z["scale"])
        else:   # the first table kept no projection: refit it on the same rows and check it reproduces them
            Z = emb(ph[: len(Zr)])
            pca = PCA(D_REL, random_state=0).fit(Z)
            mean, comp = pca.mean_, pca.components_
            raw = (Z - mean) @ comp.T
            scale = float(raw[:, 0].std())
            err = float(np.abs(raw / scale - Zr).max())
            assert err < 1e-3, f"refitted PCA does not reproduce the {name} phrase table (max difference {err:.2e})"
        n_old = len(Zr)
        Zr = np.vstack([Zr, (((emb(ph[n_old:]) - mean) @ comp.T) / scale).astype(np.float32)])
        print(f"phrase table ({name}): {len(ph) - n_old} phrases appended through the stored projection", flush=True)
    else:
        Z = emb(ph)
        pca = PCA(D_REL, random_state=0).fit(Z)
        mean, comp = pca.mean_, pca.components_
        Zr = pca.transform(Z).astype(np.float32)
        scale = float(Zr[:, 0].std())
        Zr /= scale
        print(f"phrase table ({name}): PCA {D_REL} explains {pca.explained_variance_ratio_.sum():.2f}", flush=True)
    tmp = path.with_suffix(".tmp.npz")   # a fit reading the table meanwhile never sees half a file
    np.savez(tmp, Z=Zr, mean=mean, components=comp, scale=scale)
    tmp.replace(path)
    return Zr


def node_of_all() -> dict:
    """(target type, cleaned target) -> inventory node: the MHS / Latent Hatred inventory and D3CODE's map pass."""
    import joint_d3code as D
    return D.node_map()


def nodes():
    """The proposed inventory's nodes and other:<type>, sorted, then the extension's new nodes, sorted: extending the
    inventory never moves an existing node's index."""
    import joint_rater_edges as J
    base = sorted({n["name"] for v in json.loads((J.INV / "proposed.json").read_text()).values() for n in v} | {f"other:{t}" for t in TARGET_TYPES})
    return base + [n for n in J.extended_nodes() if n not in base]


def canon_tables():
    """The canonical relations (valence/name) and families (valence/family) of the exported inventory, indices from 1,
    each relation's family index, and its name + gloss as text (for an encoder initialization). The order is fixed:
    the proposed inventory by valence, then the extension's additions after it, so extending the inventory never
    moves an existing relation's index."""
    if not (REL / "relations.json").exists():
        return [], [], {}, {}, []
    base = inventory(extended=False)
    full = inventory(extended=True)
    rels, fams, gloss = [], [], []

    def add(inv):
        for v in VALENCES:
            for f in inv.get(v, []):
                if f"{v}/{f['family']}" not in fams:
                    fams.append(f"{v}/{f['family']}")
                for r in f["relations"]:
                    key = f"{v}/{r['name']}"
                    if key not in rels:
                        rels.append(key)
                        gloss.append(f"{r['name']}: {r['gloss']}")
    add(base)
    add(full)
    rel_index = {k: i + 1 for i, k in enumerate(rels)}
    fam_index = {k: i + 1 for i, k in enumerate(fams)}
    return rels, fams, rel_index, fam_index, gloss


def tables(domain: str, ids: list[str], own_only: bool = False, e_max: int = E_MAX) -> dict:
    """Padded (n, e_max) edge tables for the posts `ids` of a corpus, in that order."""
    import joint_rater_edges as J
    E = edges()
    E = E[E.domain == domain]
    if own_only:
        E = E[E.own]
    E = E.assign(_o=~E.own).sort_values(["id", "_o"], kind="stable")
    ph, _ = phrases()
    ph_index = {p: k for k, p in enumerate(ph)}
    node_of = node_of_all()
    node_index = {n: k + 1 for k, n in enumerate(nodes())}
    _, _, rel_index, fam_index, _ = canon_tables()
    inv = inventory(extended=True) if rel_index else None
    placed = {}   # (name, edge valence) -> (relation index, family index), through relation_inventory.listing

    def canon_of(name, valence):
        if (name, valence) not in placed:
            v, fam = listing(inv, name, valence)
            placed[(name, valence)] = (rel_index.get(f"{v}/{name}", 0), fam_index.get(f"{v}/{fam}", 0))
        return placed[(name, valence)]
    pos = {str(i): k for k, i in enumerate(ids)}
    n = len(ids)
    out = {"node": np.zeros((n, e_max), np.int64), "rel": np.zeros((n, e_max), np.int64), "canon": np.zeros((n, e_max), np.int64),
           "family": np.zeros((n, e_max), np.int64), "cat": np.zeros((n, e_max, N_CAT), np.float32),
           "struct": np.zeros((n, e_max, e_max), np.int64), "mask": np.zeros((n, e_max), np.float32)}
    nt = len(TARGET_TYPES)
    for pid, g in E.groupby("id", sort=False):
        k = pos.get(str(pid))
        if k is None:
            continue
        g = g.head(e_max)
        src = [norm(s) if s is not None else "author" for s in g.source]
        tgt = [norm(t) for t in g.target]
        speakers = set(src)
        for j, row in enumerate(g.itertuples(index=False)):
            typ = row.target_type if row.target_type in TARGET_TYPES else "none"
            out["node"][k, j] = node_index.get(node_of.get((typ, J.clean(row.target)), ""), node_index[f"other:{typ}"])
            out["rel"][k, j] = ph_index[row.r]
            if rel_index and not row.rel_canon.startswith("other:"):
                out["canon"][k, j], out["family"][k, j] = canon_of(row.rel_canon, row.valence)
            c = out["cat"][k, j]
            c[0 if row.stated else CARRIAGE.get(row.deniability, 2)] = 1
            c[4 + VALENCE.get(row.valence, 2)] = 1
            c[7 + TARGET_TYPES.index(typ)] = 1
            c[7 + nt] = float(bool(row.own))
            c[7 + nt + 1] = float(tgt[j] in speakers)
            out["mask"][k, j] = 1.0
        m = len(g)
        out["struct"][k, :m, :m] = struct_matrix(src, tgt)
    out["n_edges"] = out["mask"].sum(1)
    return out


def describe_tables(T: dict) -> dict:
    m = T["mask"] > 0
    return {"posts": int(len(m)), "posts_with_edges": int(m.any(1).sum()), "edges": int(m.sum()),
            "edges_with_canon": int((T["canon"][m] > 0).sum()), "edges_on_node": int((T["node"][m] > 0).sum()),
            "struct_counts": {s: int((T["struct"][m[:, :, None] & m[:, None, :]] == i).sum()) for i, s in enumerate(STRUCT)}}


if __name__ == "__main__":
    ph, Z = phrases()
    print(len(ph), Z.shape)
    print(json.dumps(describe_tables(tables("lh", pd.read_parquet(EDGES_ALL).query("domain == 'lh'").id.unique().tolist())), indent=1))
