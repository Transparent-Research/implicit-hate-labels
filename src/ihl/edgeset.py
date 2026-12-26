"""A post's graph as a set of typed edge tokens, encoded for a judge's read (NEXT.md, relation embeddings).

Each edge token sums learned parts:

    h0_e = C c_e  +  T(node_e) + T' type_e  +  R(phrase_e) + K(canon_e) + F(family_e)  [+ B (P_r r_e * P_t t_e)]

c_e is the one-hot of the edge's carriage (stated, or implied at deniability none / plausible / high), valence,
target type and source (own edge or a quoted speaker's, and whether the target is itself a speaker); node_e its
target's inventory node (experiments/node_inventory.py); phrase_e the relation phrase as a frozen encoder's embedding
through PCA (R a linear map); canon_e and family_e the phrase's canonical relation and family
(experiments/relation_inventory.py), each a learned embedding. The bracketed term is a factorized bilinear
interaction of the relation part r_e = R + K + F and the target part t_e = T + T', so a relation's contribution can
depend on whom it targets. h_e = tanh(h0_e).

With context > 0, attention layers over the post's edges (pre-norm, residual, output projections zero-initialized,
so at initialization each edge's embedding is the independent one up to a final layer norm) let each edge's
embedding depend on its neighbours. Every pair of
edges carries a structural relation (none, same target, same source, one's target is the other's source, or the
reverse) with a learned bias per head; with d_x > 0 a post token built from the non-edge features joins the
attention and is never read as an edge. A judge's read stays a sum over edges, so every edge keeps a weight.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import Tensor

# pairwise structure between two edges of a post (edge_struct in experiments/edge_data.py)
STRUCT = ("none", "same_target", "same_source", "target_is_source", "source_is_target", "self", "post")
# the one-hot layout of an edge's categorical part (experiments/edge_data.py)
N_CARRIAGE, N_VALENCE, N_TYPE, N_SOURCE = 4, 3, 7, 2
TYPE_SLICE = slice(N_CARRIAGE + N_VALENCE, N_CARRIAGE + N_VALENCE + N_TYPE)
N_CAT = N_CARRIAGE + N_VALENCE + N_TYPE + N_SOURCE


def struct_matrix(src: list[str], tgt: list[str]) -> np.ndarray:
    """(n, n) indices into STRUCT for a post's n edges, from their normalized source and target names."""
    n = len(src)
    s = np.zeros((n, n), np.int64)
    for i in range(n):
        for j in range(n):
            if i == j:
                s[i, j] = STRUCT.index("self")
            elif tgt[i] and tgt[i] == src[j]:
                s[i, j] = STRUCT.index("target_is_source")
            elif src[i] and src[i] == tgt[j]:
                s[i, j] = STRUCT.index("source_is_target")
            elif tgt[i] == tgt[j]:
                s[i, j] = STRUCT.index("same_target")
            elif src[i] == src[j]:
                s[i, j] = STRUCT.index("same_source")
    return s


class StructAttention(torch.nn.Module):
    def __init__(self, d: int, heads: int, dropout: float):
        super().__init__()
        self.h, self.dk = heads, d // heads
        self.qkv = torch.nn.Linear(d, 3 * d)
        self.out = torch.nn.Linear(d, d)
        self.bias = torch.nn.Embedding(len(STRUCT), heads)
        torch.nn.init.zeros_(self.bias.weight)
        torch.nn.init.zeros_(self.out.weight)
        torch.nn.init.zeros_(self.out.bias)
        self.drop = torch.nn.Dropout(dropout)

    def forward(self, h: Tensor, struct: Tensor, keep: Tensor) -> Tensor:
        """h (B, L, d); struct (B, L, L) indices into STRUCT; keep (B, L, L) bool, True where i may attend to j."""
        B, L, d = h.shape
        q, k, v = self.qkv(h).view(B, L, 3, self.h, self.dk).permute(2, 0, 3, 1, 4)
        s = q @ k.transpose(-1, -2) / math.sqrt(self.dk) + self.bias(struct).permute(0, 3, 1, 2)
        s = s.masked_fill(~keep[:, None], float("-inf"))
        a = self.drop(torch.softmax(s, -1))
        return self.out((a @ v).transpose(1, 2).reshape(B, L, d))


class ContextLayer(torch.nn.Module):
    def __init__(self, d: int, heads: int, dropout: float):
        super().__init__()
        self.n1, self.n2 = torch.nn.LayerNorm(d), torch.nn.LayerNorm(d)
        self.att = StructAttention(d, heads, dropout)
        self.ff = torch.nn.Sequential(torch.nn.Linear(d, 2 * d), torch.nn.GELU(), torch.nn.Dropout(dropout), torch.nn.Linear(2 * d, d))
        torch.nn.init.zeros_(self.ff[-1].weight)
        torch.nn.init.zeros_(self.ff[-1].bias)

    def forward(self, h, struct, keep):
        h = h + self.att(self.n1(h), struct, keep)
        return h + self.ff(self.n2(h))


class PhraseEncoder(torch.nn.Module):
    """A fine-tuned phrase encoder for the relation part: a pretrained transformer over every relation phrase of the
    table (tokenized once), masked-mean pooled and projected to d_out. A forward pass encodes only the distinct
    phrases of the batch."""

    def __init__(self, phrases: list[str], d_out: int, model_name: str = "answerdotai/ModernBERT-base", max_length: int = 24):
        super().__init__()
        from transformers import AutoModel, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(model_name)
        t = tok(phrases, padding="max_length", truncation=True, max_length=max_length, return_tensors="pt")
        self.register_buffer("ids", t["input_ids"], persistent=False)
        self.register_buffer("att", t["attention_mask"], persistent=False)
        self.model = AutoModel.from_pretrained(model_name)
        self.proj = torch.nn.Linear(self.model.config.hidden_size, d_out, bias=False)

    def forward(self, idx: Tensor, chunk: int = 4096) -> Tensor:
        uniq, inv = torch.unique(idx, return_inverse=True)
        out = []
        for s in range(0, len(uniq), chunk):
            u = uniq[s: s + chunk]
            ids, att = self.ids[u], self.att[u]
            L = int(att.sum(1).max())
            with torch.autocast(ids.device.type, dtype=torch.bfloat16, enabled=ids.device.type == "cuda"):
                h = self.model(input_ids=ids[:, :L], attention_mask=att[:, :L]).last_hidden_state.float()
            m = att[:, :L, None].float()
            out.append((h * m).sum(1) / m.sum(1))
        return self.proj(torch.cat(out))[inv]


class EdgeEncoder(torch.nn.Module):
    def __init__(self, *, n_nodes: int, d_rel: int, n_canon: int = 0, n_family: int = 0, d_h: int = 32, use_node: bool = True,
                 use_phrase: bool = True, use_canon: bool = False, bilinear: int = 0, context: int = 0, heads: int = 4,
                 d_x: int = 0, dropout: float = 0.1, canon_init: Tensor | None = None, phrase_encoder: PhraseEncoder | None = None):
        super().__init__()
        self.phrase_encoder = phrase_encoder   # in place of the frozen phrase embedding relv (forward's rel_idx)
        self.use_node, self.use_phrase, self.use_canon, self.bilinear, self.context = use_node, use_phrase, use_canon, bilinear, context
        self.cat = torch.nn.Linear(N_CAT, d_h)
        self.drop = torch.nn.Dropout(dropout)
        self.target_type = torch.nn.Linear(N_TYPE, d_h, bias=False)
        if use_node:
            self.node = torch.nn.Embedding(n_nodes + 1, d_h, padding_idx=0)
        if use_phrase:
            self.rel = torch.nn.Linear(d_rel, d_h, bias=False)
        if use_canon:
            self.canon = torch.nn.Embedding(n_canon + 1, d_h, padding_idx=0)
            self.family = torch.nn.Embedding(n_family + 1, d_h, padding_idx=0)
            torch.nn.init.normal_(self.canon.weight, std=0.1)
            torch.nn.init.normal_(self.family.weight, std=0.1)
            if canon_init is not None:   # (n_canon, d) encoder embeddings of the relations' names and glosses
                self.canon_proj = torch.nn.Linear(canon_init.shape[1], d_h, bias=False)
                self.register_buffer("canon_init", canon_init.float())
            else:
                self.canon_init = None
        if bilinear:
            self.p_r = torch.nn.Linear(d_h, bilinear, bias=False)
            self.p_t = torch.nn.Linear(d_h, bilinear, bias=False)
            self.b = torch.nn.Linear(bilinear, d_h, bias=False)
            torch.nn.init.zeros_(self.b.weight)
        if context:
            self.layers = torch.nn.ModuleList([ContextLayer(d_h, heads, dropout) for _ in range(context)])
            self.post = torch.nn.Linear(d_x, d_h) if d_x else None
            self.norm = torch.nn.LayerNorm(d_h)

    def relation_part(self, relv: Tensor, canon: Tensor, family: Tensor) -> Tensor:
        r = 0.0
        if self.use_phrase:
            r = r + self.rel(relv)
        if self.use_canon:
            k = self.canon(canon)
            if self.canon_init is not None:
                init = torch.cat([torch.zeros_like(self.canon_init[:1]), self.canon_init])
                k = k + self.canon_proj(init[canon])
            r = r + k + self.family(family)
        return r

    def forward(self, node: Tensor, relv: Tensor, canon: Tensor, family: Tensor, cat: Tensor, struct: Tensor, mask: Tensor,
                x: Tensor | None = None, rel_idx: Tensor | None = None) -> Tensor:
        """(B, E) node / canon / family indices (0 = none), relv (B, E, d_rel), cat (B, E, N_CAT), struct (B, E, E),
        mask (B, E) 1 for a real edge; x (B, d_x) the post's non-edge features; rel_idx (B, E) the phrase rows, read
        by a fine-tuned phrase encoder in place of relv. Returns h (B, E, d_h)."""
        if self.phrase_encoder is not None:
            if rel_idx is None:
                raise ValueError("an encoder with a fine-tuned phrase encoder reads the phrase rows: pass rel_idx")
            relv = self.phrase_encoder(rel_idx)
        t = self.target_type(cat[..., TYPE_SLICE])
        if self.use_node:
            t = t + self.node(node)
        r = self.relation_part(relv, canon, family)
        h0 = self.cat(cat) + t + r
        if self.bilinear:
            h0 = h0 + self.b(self.p_r(r if torch.is_tensor(r) else torch.zeros_like(t)) * self.p_t(t))
        h = torch.tanh(self.drop(h0))
        if not self.context:
            return h
        B, E, _ = h.shape
        m = mask > 0
        st = struct
        if self.post is not None:
            p = self.post(x)[:, None, :]
            h = torch.cat([p, h], 1)
            m = torch.cat([torch.ones(B, 1, dtype=torch.bool, device=m.device), m], 1)
            st = torch.full((B, E + 1, E + 1), STRUCT.index("post"), dtype=struct.dtype, device=struct.device)
            st[:, 1:, 1:] = struct
            st[:, 0, 0] = STRUCT.index("self")
        L = h.shape[1]
        eye = torch.eye(L, dtype=torch.bool, device=h.device)[None]
        keep = (m[:, None, :] & m[:, :, None]) | eye
        for layer in self.layers:
            h = layer(h, st, keep)
        h = self.norm(h)
        return h[:, 1:] if self.post is not None else h


class EdgeSetProbit(torch.nn.Module):
    """One judge's verdict as a probit of u = a . x + sum_e w(h_e) + b: the crowd query over an edge set."""

    def __init__(self, encoder: EdgeEncoder, d_x: int, d_h: int = 32, n_aux: int = 0, x_hidden: int = 0):
        super().__init__()
        self.encoder = encoder
        self.a = (torch.nn.Sequential(torch.nn.Linear(d_x, x_hidden), torch.nn.Tanh(), torch.nn.Linear(x_hidden, 1)) if x_hidden
                  else torch.nn.Linear(d_x, 1))
        self.w = torch.nn.Linear(d_h, 1, bias=False)
        self.aux = torch.nn.Linear(d_h + d_x, n_aux) if n_aux else None

    def edge_weights(self, batch: dict) -> tuple[Tensor, Tensor]:
        h = self.encoder(batch["node"], batch["relv"], batch["canon"], batch["family"], batch["cat"], batch["struct"],
                         batch["mask"], batch["x"], rel_idx=batch.get("rel"))
        return self.w(h).squeeze(-1) * batch["mask"], h

    def forward(self, batch: dict) -> dict:
        w, h = self.edge_weights(batch)
        u = self.a(batch["x"]).squeeze(-1) + w.sum(1)
        out = {"u": u, "w": w}
        if self.aux is not None:
            m = batch["mask"][..., None]
            pooled = (h * m).sum(1) / m.sum(1).clamp(min=1)
            out["aux"] = self.aux(torch.cat([pooled, batch["x"]], -1))
        return out


def probit_nll(u: Tensor, y: Tensor) -> Tensor:
    return -(y * torch.special.log_ndtr(u) + (1 - y) * torch.special.log_ndtr(-u))
