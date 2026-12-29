"""A word-to-graph parser: Opus's graph read off a post's words, as the edges a reviewer query reads.

Every position of the post (its tokens, plus one implied-topic slot per target type, for a topic no word names) can
be a topic or a relation:

    topic     a gate, and a link into the node memory (the inventory's nodes and other:<type>)
    relation  a gate, an embedding in the relation phrases' embedding space (so open-ended, not a fixed list), a
              valence, a carriage (stated, or implied at deniability none / plausible / high), and an arc to the
              position of the topic it is said of

The positions can be words instead of tokens (the frozen states mean-pooled per word), and ihl.wordstruct's parsers put
a grammar between the words through the structure hook (a dependency tree, a CYK chart).

Relation positions, each with the topic its arc points to, are the soft graph. ihl.joint.JointModel reads them as its
edges, u_ij = sum_i gate_i * w(h_i) * exp(z_j . M h_i) + ..., so a rater's embedding z_j is a query over them.

Weak alignment to Opus's graph, without word-level labels (graph_loss):

    node presence  P(v) = 1 - prod_i (1 - topic_i * link_i(v)), against the post's Opus target nodes (BCE): some word,
                   or an implied slot, must refer to each of them
    edge           each Opus edge's likelihood marginalized over the position that carries it,
                   sum_i pi_i p(phrase | i) p(valence | i) p(carriage | i) p(arc to a position linked to its node | i),
                   pi_i from the relation gate plus a prior on the words that share a content word with the phrase,
                   p(phrase | i) a softmax over the batch's phrases of kappa x the cosine with the position's embedding
    lexical        the words that share a word with the edge's target link, on average, to its node
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor

NEG = -1e4


def gather_tokens(wg: dict, cu: Tensor) -> tuple[Tensor, Tensor]:
    """(B, L, d_in) frozen token states of the comments cu, zero-padded, and their lengths (B,), from the flat table
    wg["H"] (N_tokens, d_in) with each comment's wg["start"] and wg["len"]."""
    lens = wg["len"][cu]
    L = int(lens.max())
    ar = torch.arange(L, device=cu.device)
    m = ar[None, :] < lens[:, None]
    idx = torch.where(m, wg["start"][cu][:, None] + ar[None, :], torch.zeros_like(ar)[None, :])
    return wg["H"][idx].float() * m[..., None], lens


class WordGraphParser(torch.nn.Module):
    reads_tokens = True   # ihl.joint.JointModel.edges calls encode(cu, data) for a model that reads the words
    eval_chunk = 1024     # comments per forward at evaluation

    def __init__(self, d_in: int, node_init: Tensor, n_types: int = 7, d: int = 256, layers: int = 2, heads: int = 4,
                 d_rel: int = 128, d_h: int = 32, dropout: float = 0.1, kappa: float = 10.0, lex_prior: float = 2.0,
                 lex_weight: float = 0.2):
        super().__init__()
        self.d, self.n_types, self.kappa, self.lex_prior, self.lex_weight = d, n_types, kappa, lex_prior, lex_weight
        self.inp = torch.nn.Sequential(torch.nn.LayerNorm(d_in), torch.nn.Linear(d_in, d))
        self.slots = torch.nn.Parameter(0.02 * torch.randn(n_types, d))
        layer = torch.nn.TransformerEncoderLayer(d, heads, 4 * d, dropout, batch_first=True, norm_first=True)
        self.layers = torch.nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = torch.nn.LayerNorm(d)
        self.register_buffer("node_init", node_init.float())
        self.node_proj = torch.nn.Linear(node_init.shape[1], d)
        self.node_free = torch.nn.Parameter(torch.zeros(len(node_init), d))
        self.node_q = torch.nn.Linear(d, d)
        self.topic = torch.nn.Linear(d, 1)
        self.rel = torch.nn.Linear(d, 1)
        self.rho = torch.nn.Linear(d, d_rel)
        self.valence = torch.nn.Linear(d, 3)
        self.carriage = torch.nn.Linear(d, 4)
        self.arc_s = torch.nn.Linear(d, d)
        self.arc_t = torch.nn.Linear(d, d)
        self.out = torch.nn.Sequential(torch.nn.Linear(2 * d + d_rel + 7, 2 * d_h), torch.nn.Tanh(), torch.nn.Linear(2 * d_h, d_h))
        self.last = None         # (cu, outputs) of the last training forward, for aux_loss
        self.need_graph = True   # False when the graph loss is off: no node links, nothing kept for aux_loss

    def nodes(self) -> Tensor:
        return self.node_proj(self.node_init) + self.node_free

    def forward(self, H: Tensor, lens: Tensor, need_link: bool = True) -> dict:
        """H (B, L, d_in) token states, lens (B,). Positions are the L tokens, then the n_types implied slots. The node
        links (B, P, n_nodes) only with need_link (the graph loss and the parse diagnostics read them)."""
        B, L, _ = H.shape
        valid_tok = torch.arange(L, device=H.device)[None, :] < lens[:, None]
        valid = torch.cat([valid_tok, torch.ones(B, self.n_types, dtype=torch.bool, device=H.device)], 1)
        x = torch.cat([self.inp(H), self.slots.expand(B, -1, -1)], 1)
        h = self.norm(self.layers(x, src_key_padding_mask=~valid))
        h, topic_w, rel_w, arc_w, extra = self.structure(h, valid, L, lens)
        topic, rel = self.topic(h).squeeze(-1), self.rel(h).squeeze(-1)
        if topic_w is not None:
            topic = torch.cat([topic_w, topic[:, L:]], 1)
        if rel_w is not None:
            rel = torch.cat([rel_w, rel[:, L:]], 1)
        link = self.node_q(h) @ self.nodes().T / math.sqrt(self.d) if need_link else None           # (B, P, N)
        arc = self.arc_s(h) @ self.arc_t(h).transpose(1, 2) / math.sqrt(self.d)
        if arc_w is not None:   # word to word from the structure; to and from the slots stay free
            arc = torch.cat([torch.cat([arc_w, arc[:, :L, L:]], 2), arc[:, L:]], 1)
        arc = (arc + F.logsigmoid(topic)[:, None, :]).masked_fill(~valid[:, None, :], NEG)            # (B, P, P)
        return {"h": h, "valid": valid, "n_tok": L, "topic": topic, "link": link, "rel": rel,
                "rho": F.normalize(self.rho(h), dim=-1), "valence": self.valence(h), "carriage": self.carriage(h), "arc": arc, **extra}

    def structure(self, h: Tensor, valid: Tensor, L: int, lens: Tensor):
        """The hook for a grammar between the L word positions: (h, word topic logits, word relation logits, word-to-word
        arc log-weights, extra outputs); None keeps the free heads. The v1 parser has none."""
        return h, None, None, None, {}

    def edge_features(self, out: dict) -> tuple[Tensor, Tensor]:
        """(B, P, d_h) edge embeddings (the position, the topic its arc points to, its relation embedding, valence and
        carriage) and (B, P) gates (the relation gate; 0 at padding)."""
        ctx = torch.softmax(out["arc"], -1) @ out["h"]
        f = torch.cat([out["h"], ctx, out["rho"], torch.softmax(out["valence"], -1), torch.softmax(out["carriage"], -1)], -1)
        return torch.tanh(self.out(f)), torch.sigmoid(out["rel"]) * out["valid"].float()

    def encode(self, cu: Tensor, data: dict, chunk: int | None = None) -> tuple[Tensor, Tensor]:
        chunk = chunk or self.eval_chunk
        if self.training:
            out = self(*gather_tokens(data["wg"], cu), need_link=self.need_graph)
            self.last = (cu, out) if self.need_graph else None
            return self.edge_features(out)
        # evaluation: comments in chunks, the positions padded to the longest chunk (padding carries no gate)
        parts = [self.edge_features(self(*gather_tokens(data["wg"], cu[s: s + chunk]), need_link=False)) for s in range(0, len(cu), chunk)]
        P = max(h.shape[1] for h, _ in parts)
        return (torch.cat([F.pad(h, (0, 0, 0, P - h.shape[1])) for h, _ in parts]),
                torch.cat([F.pad(g, (0, P - g.shape[1])) for _, g in parts]))

    def aux_loss(self, data: dict) -> Tensor:
        cu, out = self.last
        self.last = None
        return self.graph_loss(cu, out, data["wg"])[0]

    def graph_loss(self, cu: Tensor, out: dict, wg: dict) -> tuple[Tensor, dict]:
        """The weak-alignment loss of the comments cu against their Opus edges (wg: node (n, E) node index + 1, 0 for
        none; rel (n, E) phrase row of wg["Z"], unit rows; val, car (n, E); emask (n, E); lex_r, lex_t (n, E, L_max)
        token positions sharing a content word with the edge's relation phrase / target). Also per-edge statistics."""
        valid, L = out["valid"], out["n_tok"]
        B, P = valid.shape
        N = out["link"].shape[-1]
        em = wg["emask"][cu] > 0
        node = wg["node"][cu]
        link_p = torch.softmax(out["link"], -1)
        # node presence, noisy-OR over positions
        q = torch.sigmoid(out["topic"])[..., None] * link_p * valid[..., None]
        log_none = torch.log1p(-q.clamp(max=1 - 1e-6)).sum(1).clamp(max=-1e-6)                     # (B, N)
        G = torch.zeros(B, N, device=q.device)
        bb, ee = em.nonzero(as_tuple=True)
        G[bb, node[bb, ee] - 1] = 1.0
        node_loss = -(G * torch.log(-torch.expm1(log_none)) + (1 - G) * log_none).sum(1).mean()
        stats = {"node_loss": float(node_loss.detach())}
        if len(bb) == 0:
            return node_loss, stats
        # edges, marginalized over the position that carries each
        K = len(bb)
        rows = wg["rel"][cu][bb, ee]
        uniq, inv = torch.unique(rows, return_inverse=True)
        lp_phrase = torch.log_softmax(self.kappa * out["rho"] @ wg["Z"][uniq].T, -1)                 # (B, P, U)
        lp_rel = lp_phrase[bb, :, inv]                                                               # (K, P)
        lp_val = torch.log_softmax(out["valence"], -1)[bb].gather(-1, wg["val"][cu][bb, ee][:, None, None].expand(K, P, 1)).squeeze(-1)
        lp_car = torch.log_softmax(out["carriage"], -1)[bb].gather(-1, wg["car"][cu][bb, ee][:, None, None].expand(K, P, 1)).squeeze(-1)
        Qk = link_p[bb[:, None], torch.arange(P, device=q.device)[None, :], (node[bb, ee] - 1)[:, None]]   # (K, P) link to the edge's node
        arc_term = torch.logsumexp(torch.log_softmax(out["arc"], -1)[bb] + torch.log(Qk.clamp_min(1e-9))[:, None, :], -1)
        lex_r = torch.zeros(K, P, device=q.device)
        lex_r[:, :L] = wg["lex_r"][cu][bb, ee, :L].float()
        log_pi = torch.log_softmax((out["rel"][bb] + self.lex_prior * lex_r).masked_fill(~valid[bb], NEG), -1)
        joint = (log_pi + lp_rel + lp_val + lp_car + arc_term).masked_fill(~valid[bb], NEG)
        edge_loss = -torch.logsumexp(joint, -1).mean()
        # the words sharing a word with the edge's target link to its node
        lex_t = wg["lex_t"][cu][bb, ee, :L].float()
        has = lex_t.sum(1) > 0
        lex_loss = (-torch.log(((Qk[:, :L] * lex_t).sum(1) / lex_t.sum(1).clamp_min(1)).clamp_min(1e-9))[has].mean()
                    if has.any() else torch.zeros((), device=q.device))
        post = torch.softmax(joint, -1).detach()
        stats.update({"edge_loss": float(edge_loss.detach()), "lex_loss": float(lex_loss.detach()), "n_edges": K,
                      "slot_share": float(post[:, L:].sum(-1).mean()),
                      "lex_share": float((post[:, :L] * lex_r[:, :L]).sum(-1)[lex_r.sum(1) > 0].mean()) if (lex_r.sum(1) > 0).any() else float("nan")})
        return node_loss + edge_loss + self.lex_weight * lex_loss, stats
