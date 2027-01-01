"""A graph decoder over the frozen encoder: the words' final states -> a small Transformer -> the entity-relation graph.

The staged plan of report/graph-decoder.md. Stage A trains this module on the graph alone (no votes), with word-level
targets from the network labels and, through their stance links, the v8 own edges; stage B freezes it and lets the
joint model read its soft graph with the rater; stages C and D unfreeze it and then the backbone's top layers.

Every head is trained and applied per token, so what the joint model reads at test time is what was supervised:

    tags        topic, predicate, modifier word (three sigmoids)
    node        at a topic word, which node of the joint model's inventory (610 names and other:<type>); the node
                memory starts from the backbone's own input embeddings of the node's name (mean over its tokens),
                plus a free offset, so an entity's static embedding begins where its words do
    arcs        biaffine (Dozat and Manning): from a predicate word to its argument topics' words (arg), from a
                modifier word to its predicate's words (mod); a softmax over the comment's words, -log gold mass
    relation    at a predicate word, a unit vector scored against the joint model's relation phrase space
                (ModernBERT-large mean-pooled, PCA 128) by InfoNCE over the batch's phrases
    attributes  at a predicate word, the v8 edge it accounts for: valence (3), target type (7), carriage (4: stated,
                implied at deniability none / plausible / high); and the network label's device (7)

As the joint model's edges (stage B): every word is a candidate edge gated by its predicate tag; its features are
its state, the arc-weighted state of its arguments, the arc-weighted expected node embedding of what they name, the
relation vector and the attribute distributions, through a small MLP to d_h. JointModel reads them as
u_ij = sum_p gate_p w(h_p) exp(z_j . M h_p) + ...
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor

from ihl.wordgraph import gather_tokens

NEG = -1e4
N_VAL, N_TYPE, N_CAR, N_DEV = 3, 7, 4, 7


class Biaffine(torch.nn.Module):
    def __init__(self, d: int, d_arc: int, n_types: int):
        super().__init__()
        self.q = torch.nn.Linear(d, d_arc * n_types)
        self.k = torch.nn.Linear(d, d_arc * n_types)
        self.U = torch.nn.Parameter(torch.randn(n_types, d_arc, d_arc) * d_arc ** -0.5)
        self.b = torch.nn.Parameter(torch.zeros(n_types, d_arc))
        self.n_types, self.d_arc = n_types, d_arc

    def all_rows(self, h: Tensor, ty: int) -> Tensor:
        """(B, T, T) scores of every position as a row of arc type ty."""
        B, T, _ = h.shape
        q = self.q(h).view(B, T, self.n_types, self.d_arc)[:, :, ty]
        k = self.k(h).view(B, T, self.n_types, self.d_arc)[:, :, ty]
        return torch.einsum("bid,de,bje->bij", q, self.U[ty], k) + torch.einsum("d,bjd->bj", self.b[ty], k)[:, None, :]

    def rows(self, h: Tensor, bidx: Tensor, ridx: Tensor, ty: Tensor) -> Tensor:
        """(R, T) scores of the rows (comment in batch, position, arc type)."""
        K = self.k(h).view(*h.shape[:2], self.n_types, self.d_arc)
        q = self.q(h[bidx, ridx]).view(-1, self.n_types, self.d_arc)[torch.arange(len(ty), device=h.device), ty]
        Kr = K[bidx, :, ty]
        return torch.einsum("rd,rde,rte->rt", q, self.U[ty], Kr) + torch.einsum("rd,rtd->rt", self.b[ty], Kr)


class GraphDecoder(torch.nn.Module):
    reads_tokens = True   # ihl.joint.JointModel.edges calls encode(cu, data)
    eval_chunk = 512

    def __init__(self, d_in: int, node_init: Tensor, d: int = 384, layers: int = 2, heads: int = 6, d_rel: int = 128,
                 d_arc: int = 128, d_h: int = 32, dropout: float = 0.1):
        super().__init__()
        self.d = d
        self.inp = torch.nn.Sequential(torch.nn.LayerNorm(d_in), torch.nn.Linear(d_in, d))
        layer = torch.nn.TransformerEncoderLayer(d, heads, 4 * d, dropout, batch_first=True, norm_first=True)
        self.layers = torch.nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = torch.nn.LayerNorm(d)
        self.register_buffer("node_init", node_init.float())
        self.node_proj = torch.nn.Linear(node_init.shape[1], d)
        self.node_free = torch.nn.Parameter(torch.zeros(len(node_init), d))
        self.node_q = torch.nn.Linear(d, d)
        self.tag = torch.nn.Linear(d, 3)
        self.arc = Biaffine(d, d_arc, 2)
        self.rho = torch.nn.Linear(d, d_rel)
        self.attr = torch.nn.Linear(d, N_VAL + N_TYPE + N_CAR + N_DEV)
        self.out = torch.nn.Sequential(torch.nn.Linear(3 * d + d_rel + N_VAL + N_TYPE + N_CAR, 2 * d_h), torch.nn.Tanh(),
                                       torch.nn.Linear(2 * d_h, d_h))
        self.last = None

    def body(self):
        """The parameters stage A trains (everything but the edge MLP stage B adds)."""
        return [p for n, p in self.named_parameters() if not n.startswith("out.")]

    def nodes(self) -> Tensor:
        return self.node_proj(self.node_init) + self.node_free

    def forward(self, H: Tensor, lens: Tensor) -> dict:
        """H (B, L, d_in) token states with [CLS] first and [SEP] last, lens (B,)."""
        B, L, _ = H.shape
        ar = torch.arange(L, device=H.device)[None, :]
        pad = ar < lens[:, None]
        word = pad & (ar > 0) & (ar < (lens[:, None] - 1))
        h = self.norm(self.layers(self.inp(H), src_key_padding_mask=~pad))
        a = self.attr(h)
        return {"h": h, "word": word, "tag": self.tag(h), "link": self.node_q(h) @ self.nodes().T / math.sqrt(self.d),
                "rho": F.normalize(self.rho(h), dim=-1), "val": a[..., :N_VAL], "type": a[..., N_VAL: N_VAL + N_TYPE],
                "car": a[..., N_VAL + N_TYPE: N_VAL + N_TYPE + N_CAR], "dev": a[..., N_VAL + N_TYPE + N_CAR:]}

    def edge_features(self, out: dict) -> tuple[Tensor, Tensor]:
        h, word = out["h"], out["word"]
        s = self.arc.all_rows(h, 0)
        eye = torch.eye(s.shape[1], dtype=torch.bool, device=h.device)[None]
        A = torch.softmax(s.masked_fill(~word[:, None, :] | eye, NEG), -1)
        ent = torch.softmax(out["link"], -1) @ self.nodes()
        f = torch.cat([h, A @ h, A @ ent, out["rho"], torch.softmax(out["val"], -1), torch.softmax(out["type"], -1),
                       torch.softmax(out["car"], -1)], -1)
        return torch.tanh(self.out(f)), torch.sigmoid(out["tag"][..., 1]) * word.float()

    def encode(self, cu: Tensor, data: dict, chunk: int | None = None) -> tuple[Tensor, Tensor]:
        if self.training:
            return self.edge_features(self(*gather_tokens(data["wg"], cu)))
        chunk = chunk or self.eval_chunk
        parts = [self.edge_features(self(*gather_tokens(data["wg"], cu[s: s + chunk]))) for s in range(0, len(cu), chunk)]
        P = max(h.shape[1] for h, _ in parts)
        return (torch.cat([F.pad(h, (0, 0, 0, P - h.shape[1])) for h, _ in parts]),
                torch.cat([F.pad(g, (0, P - g.shape[1])) for _, g in parts]))


def row_loss(scores: Tensor, valid: Tensor, gold: Tensor) -> tuple[Tensor, Tensor]:
    """Row softmax over the valid columns; -log of the gold mass, and whether the argmax is gold."""
    s = scores.masked_fill(~valid, NEG)
    logp = F.log_softmax(s, -1)
    nll = -torch.logsumexp(logp.masked_fill(~gold, NEG), -1)
    hit = gold.gather(1, s.argmax(-1, keepdim=True)).squeeze(1)
    return nll, hit


# ------------------------------------------------------------------------------------------------- the ER decoder (A2)
#
# Stage A2 (report/architecture-review.md section 9): the decoder above plus an embedding per entity span and per
# relation between a predicate span and an entity span, each anchored to a static table that starts from the
# backbone's own input embeddings of its name (the 610 nodes; the canonical relations and their families).
#
#     entity    e_s = pool over the span's decoder states (SpanPool, swappable), read against the node table
#     relation  r_ps = LN(A p + B e + (C p) * (D e) + F x_p), d_pair; p the predicate span's pooled state, x_p its pooled
#               input token embeddings (the relation starts from its words as well as their context)
#     heads     on r_ps: exists (the arc), valence, target type, carriage, harm (6), mobilization (3), violence (5);
#               softmax over the canonical relation table and over the family table
#
# At read time (stages B2 and C2) the spans are the runs of the topic and predicate tags, every predicate span is paired
# with every entity span, and the pairs go to the reader gated by P(exists).

S_TOPIC, S_PRED = 12, 16
N_HARM, N_MOB, N_VIOL = 6, 3, 5


class SpanPool(torch.nn.Module):
    """Attention pool over the tokens of each span: (B, L, d) states and a (B, S, L) membership mask -> (B, S, d) and the
    weights (B, S, L). The swappable piece: a learned compression of a phrase into one embedding would replace it."""

    def __init__(self, d: int):
        super().__init__()
        self.score = torch.nn.Linear(d, 1)

    def forward(self, h: Tensor, M: Tensor) -> tuple[Tensor, Tensor]:
        s = self.score(h).squeeze(-1)[:, None, :].masked_fill(~M, NEG)
        w = torch.softmax(s, -1) * M.any(-1, keepdim=True).float()
        return w @ h, w


def tag_runs(on: Tensor, cap: int) -> Tensor:
    """(B, L) bool -> (B, cap, L) membership of the first cap runs of consecutive True positions."""
    start = on & ~F.pad(on[:, :-1], (1, 0))
    rid = torch.cumsum(start.long(), 1) - 1
    keep = on & (rid < cap)
    M = torch.zeros(on.shape[0], cap, on.shape[1], dtype=torch.bool, device=on.device)
    b, t = keep.nonzero(as_tuple=True)
    M[b, rid[b, t], t] = True
    return M


class ERDecoder(GraphDecoder):
    def __init__(self, d_in: int, node_init: Tensor, rel_init: Tensor, fam_init: Tensor, tok_emb: Tensor, d_pair: int = 128,
                 sev: bool = True, **kw):
        super().__init__(d_in, node_init, **kw)
        d = self.d
        self.d_pair, self.sev = d_pair, sev
        self.pool_ent, self.pool_pred = SpanPool(d), SpanPool(d)
        self.register_buffer("tok_emb", tok_emb, persistent=False)        # backbone input embeddings, pooled over predicate spans
        self.register_buffer("tok_ids", torch.zeros(0, dtype=torch.long), persistent=False)   # flat token ids, as wg["H"]
        self.A, self.B = torch.nn.Linear(d, d_pair), torch.nn.Linear(d, d_pair, bias=False)
        self.C, self.D = torch.nn.Linear(d, d_pair, bias=False), torch.nn.Linear(d, d_pair, bias=False)
        self.X = torch.nn.Linear(tok_emb.shape[1], d_pair, bias=False)
        self.pln = torch.nn.LayerNorm(d_pair)
        self.exists = torch.nn.Linear(d_pair, 1)
        self.pattr = torch.nn.Linear(d_pair, N_VAL + N_TYPE + N_CAR)
        self.psev = torch.nn.Linear(d_pair, N_HARM + N_MOB + N_VIOL) if sev else None
        self.register_buffer("rel_init", rel_init.float())
        self.register_buffer("fam_init", fam_init.float())
        self.rel_proj, self.fam_proj = torch.nn.Linear(rel_init.shape[1], d_pair), torch.nn.Linear(fam_init.shape[1], d_pair)
        self.rel_free = torch.nn.Parameter(torch.zeros(len(rel_init), d_pair))
        self.fam_free = torch.nn.Parameter(torch.zeros(len(fam_init), d_pair))
        self.aux_fn = None   # set by the driver: (cu, out) -> the A2 graph loss of those comments (stage C2)

    def body(self):
        return list(self.parameters())

    def rel_table(self) -> Tensor:
        return self.rel_proj(self.rel_init) + self.rel_free

    def fam_table(self) -> Tensor:
        return self.fam_proj(self.fam_init) + self.fam_free

    def token_embeddings(self, wg: dict, cu: Tensor, L: int) -> Tensor:
        lens = wg["len"][cu]
        ar = torch.arange(L, device=cu.device)
        m = ar[None, :] < lens[:, None]
        idx = torch.where(m, wg["start"][cu][:, None] + ar[None, :], torch.zeros_like(ar)[None, :])
        return self.tok_emb[self.tok_ids[idx]].float() * m[..., None]

    def pairs(self, out: dict, Mt: Tensor, Mp: Tensor, xtok: Tensor) -> dict:
        """Entity spans Mt (B, S_TOPIC, L), predicate spans Mp (B, S_PRED, L) -> entity embeddings, pair embeddings
        (B, S_PRED, S_TOPIC, d_pair) and their heads."""
        h = out["h"]
        e, _ = self.pool_ent(h, Mt)
        p, wp = self.pool_pred(h, Mp)
        xp = wp @ xtok
        r = self.pln(self.A(p)[:, :, None] + self.B(e)[:, None] + self.C(p)[:, :, None] * self.D(e)[:, None] + self.X(xp)[:, :, None])
        valid = Mp.any(-1)[:, :, None] & Mt.any(-1)[:, None, :]
        a = self.pattr(r)
        res = {"e": e, "r": r, "valid": valid, "exists": self.exists(r).squeeze(-1),
               "e_link": self.node_q(e) @ self.nodes().T / math.sqrt(self.d),
               "val": a[..., :N_VAL], "type": a[..., N_VAL: N_VAL + N_TYPE], "car": a[..., N_VAL + N_TYPE:],
               "canon": r @ self.rel_table().T / math.sqrt(self.d_pair), "fam": r @ self.fam_table().T / math.sqrt(self.d_pair)}
        if self.psev is not None:
            s = self.psev(r)
            res.update({"harm": s[..., :N_HARM], "mob": s[..., N_HARM: N_HARM + N_MOB], "viol": s[..., N_HARM + N_MOB:]})
        return res

    def predicted_spans(self, out: dict) -> tuple[Tensor, Tensor]:
        on = (out["tag"] > 0) & out["word"][..., None]
        return tag_runs(on[..., 0], S_TOPIC), tag_runs(on[..., 1], S_PRED)

    def read(self, H: Tensor, lens: Tensor, xtok: Tensor) -> tuple[dict, dict]:
        out = self(H, lens)
        Mt, Mp = self.predicted_spans(out)
        return out, self.pairs(out, Mt, Mp, xtok)

    def encode(self, cu: Tensor, data: dict, chunk: int | None = None) -> tuple[Tensor, Tensor]:
        """(B, S_PRED * S_TOPIC, d_pair) pair embeddings of the predicted spans and (B, S_PRED * S_TOPIC) gates P(exists)."""
        def one(c):
            H, lens = gather_tokens(data["wg"], c)
            out, pr = self.read(H, lens, self.token_embeddings(data["wg"], c, H.shape[1]))
            g = torch.sigmoid(pr["exists"]) * pr["valid"].float()
            return out, pr["r"].flatten(1, 2), g.flatten(1, 2)
        if self.training:
            out, r, g = one(cu)
            self.last = (cu, out) if self.aux_fn is not None else None
            return r, g
        chunk = chunk or self.eval_chunk
        parts = [one(cu[s: s + chunk])[1:] for s in range(0, len(cu), chunk)]
        return torch.cat([r for r, _ in parts]), torch.cat([g for _, g in parts])

    def aux_loss(self, data: dict) -> Tensor:
        cu, out = self.last
        self.last = None
        return self.aux_fn(cu, out)
