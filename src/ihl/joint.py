"""A joint model of raters and edges: every rating of a Measuring Hate Speech comment as an ordered-probit read
of one latent utility that sums the comment's edges, each edge with a continuous weight learned from the ratings
and multiplied by a rater-specific factor.

    u_ij = sum_e  w(h_e) * exp(z_j . M h_e)  +  a . x_i  +  z_j . N x_i  +  b_0 + b_j      (+ a text residual, if asked)

h_e encodes the edge: its target's inventory node, the relation phrase (frozen encoder, PCA), carriage (stated,
or implied at deniability none / plausible / high), valence and target type. w(h_e) is the edge's weight for the
population; exp(z_j . M h_e) is how rater j masks or amplifies it (1 for the average rater). x_i are the comment's
non-edge graph features. z_j = A d_j + eps_j: a rater's embedding is their demographics' mean plus their own
offset, with a Gaussian prior on the offset, so a rater seen only through demographics gets A d_j. Each of the ten
survey items reads u through its own slope and cutpoints (the hate item's slope is fixed at 1); the hate vote is
the hate item's top level (or every level from yes_from up, for a corpus whose vote is a cut of a scale).

Optionally (comment_effect) each comment's utility carries an unexplained shared draw s_i * e_i, e_i ~ N(0, 1), common to
its raters and items (s_i a constant, or a function of the comment's features), integrated out by Gauss-Hermite over
the comment's ratings together, as the booster's probit does (ihl.boost.fit_ratings). The model then scores the
comment's votes jointly; the per-vote marginal is the average over the draw.

MAP fit by Adam; then a Metropolis-within-Gibbs sampler over the rater offsets with the global parameters fixed,
all raters in parallel, for a posterior over each rater and for population averages that integrate over it.
"""

from __future__ import annotations

import math

import numpy as np

import torch
from torch import Tensor

LOG_SQRT_2PI = 0.5 * math.log(2 * math.pi)


def log_ndtr(x: Tensor) -> Tensor:
    return torch.special.log_ndtr(x)


def log_interval(a: Tensor, b: Tensor) -> Tensor:
    """log(Phi(a) - Phi(b)) for a > b, stably."""
    la, lb = log_ndtr(a), log_ndtr(b)
    return la + torch.log1p(-torch.exp((lb - la).clamp(max=-1e-6)))


def cuts_from(theta: Tensor) -> Tensor:
    """K-1 increasing cutpoints from free parameters: the first as is, then positive steps."""
    return torch.cat([theta[:1], theta[:1] + torch.cumsum(torch.nn.functional.softplus(theta[1:]), 0)])


def ordered_logp(u: Tensor, cuts: Tensor) -> Tensor:
    """(N, K) log probabilities of the K levels for latent u (N,) and K-1 cutpoints."""
    inf = torch.full_like(u, float("inf"))
    hi = torch.stack([cuts[k] - u if k < len(cuts) else inf for k in range(len(cuts) + 1)], 1)
    lo = torch.stack([cuts[k - 1] - u if k > 0 else -inf for k in range(len(cuts) + 1)], 1)
    out = torch.empty_like(hi)
    first, last, mid = lo == -float("inf"), hi == float("inf"), (lo > -float("inf")) & (hi < float("inf"))
    out[first] = log_ndtr(hi[first])
    out[last] = log_ndtr(-lo[last])
    out[mid] = log_interval(hi[mid], lo[mid])
    return out


class JointModel(torch.nn.Module):
    def __init__(self, *, n_nodes: int, d_rel: int, n_cat: int, d_x: int, n_raters: int, d_demog: int, item_levels: list[int],
                 hate_item: int, d_h: int = 32, d_z: int = 16, edge_mode: str = "full", use_edges: bool = True,
                 rater_bias: bool = True, demographics: bool = True, d_text: int = 0, x_hidden: int = 0, yes_from: int | None = None,
                 comment_effect: str = "none", gh_nodes: int = 20, encoder: torch.nn.Module | None = None, n_groups: int = 0, lam_g: float = 100.0,
                 group_demog: bool = False, group_mode: str = "factor", rater_edges: str = "factor", item_latent: bool = False,
                 n_comments: int = 0, lam_item: float = 10.0, edge_sign: str = "free", w_node: bool = True, edge_ctx: int = 0,
                 attn_heads: int = 4, attn_dk: int = 32):
        super().__init__()
        # the pool weight's sign (report/architecture-review.md section 7): "free", w(h_e) any sign; "valence", hostile edges
        # count for the yes reading and supportive edges against it at magnitude softplus(w(h_e)), neutral edges free;
        # "hostile", hostile edges non-negative and the rest free.
        # w_node False: the weight reads the edge's relation and categories only, the node entering through the rater's factor
        if edge_sign not in ("free", "valence", "hostile"):
            raise ValueError(edge_sign)
        self.edge_sign, self.w_node = edge_sign, w_node
        # edge_ctx heads > 0: one step of attention among a comment's edges before the weight and the rater read them, so
        # an edge's weight can depend on the others (a supportive edge that serves a hostile act; report/residuals.md s10)
        self.ctx = torch.nn.MultiheadAttention(d_h, edge_ctx, batch_first=True) if edge_ctx else None
        # a free intercept and vector per comment, read by the rater's axis (item_latent): the rating-only reader of
        # collaborative filtering (Welinder et al. 2010; OrdRec), or, beside the graph, its latent residual (RLFM, CTR);
        # only comments with training ratings get one, so it is scored on a split that holds out ratings, not comments
        self.item_latent, self.lam_item = item_latent, lam_item
        if item_latent:
            self.c_item = torch.nn.Parameter(torch.zeros(n_comments))
            if d_z:
                self.V_item = torch.nn.Parameter(0.01 * torch.randn(n_comments, d_z))
        # how the rater's axis reads the edges (report/prior-art.md, the precedent forms): "factor", exp(z . M h_e) on each
        # edge's weight; "linear", Matchbox's item trait, z . P sum_e h_e added to the utility with each edge at weight one;
        # "none", the axis reads the non-edge features only (z . N x_i); "attn", the rater's embedding as the query of
        # attn_heads attention heads over the comment's edges (a parser's pair embeddings, gated; a null slot lets a head
        # attend to nothing): per head the attended value plus the attended bilinear score q . W h_e, the heads' features
        # mapped linearly to the utility (report/architecture-review.md section 9, the traversal)
        if rater_edges not in ("factor", "linear", "none", "attn"):
            raise ValueError(rater_edges)
        self.rater_edges = rater_edges
        # a rater term per target group (NEXT.md "One graph, many readers", item 3): edges at nodes of group g (data["node_group"],
        # 0 = no group) carry exp(z . M h + g_j[g]), g_j = eps_g[j] (+ A_g d_j with group_demog: the group term read from the
        # rater's demographics, shared by everyone with the same survey); eps_g is shrunk toward zero with precision lam_g
        # group_mode "factor": the term scales the edge's weight, exp(z . M h + g_j[g]) w(h); "additive": it is added to the utility
        # for every edge at the group, mask * g_j[g], so a group can count for a rater whose pool weighs its edges at nothing
        self.n_groups, self.lam_g, self.group_demog, self.group_mode = n_groups, lam_g, group_demog, group_mode
        if n_groups:
            self.eps_g = torch.nn.Parameter(torch.zeros(n_raters, n_groups + 1))
            if group_demog:
                self.A_g = torch.nn.Linear(d_demog, n_groups + 1, bias=False)
                torch.nn.init.zeros_(self.A_g.weight)
        self.encoder = encoder   # in place of the edge parts below: ihl.edgeset.EdgeEncoder (reads data["es"]) or
        #                          ihl.wordgraph.WordGraphParser (reads the comment's words, data["wg"])
        self.comment_effect, self.gh_nodes = comment_effect, gh_nodes
        if comment_effect == "global":
            self.s_raw = torch.nn.Parameter(torch.tensor(-1.0))
        elif comment_effect == "graph":
            self.s_lin = torch.nn.Linear(d_x, 1)
            torch.nn.init.zeros_(self.s_lin.weight); torch.nn.init.constant_(self.s_lin.bias, -1.0)
        elif comment_effect != "none":
            raise ValueError(comment_effect)
        self.yes_from = item_levels[hate_item] - 1 if yes_from is None else yes_from
        self.use_edges, self.edge_mode, self.d_z, self.rater_bias, self.demographics = use_edges, edge_mode, d_z, rater_bias, demographics
        self.hate_item = hate_item
        if use_edges and encoder is None:
            if edge_mode == "full":
                self.node = torch.nn.Embedding(n_nodes + 1, d_h, padding_idx=0)
                self.rel = torch.nn.Linear(d_rel, d_h, bias=False)
            self.cat = torch.nn.Linear(n_cat, d_h)
        if use_edges:
            self.w = torch.nn.Linear(d_h, 1)
            if d_z and rater_edges == "factor":
                self.M = torch.nn.Linear(d_h, d_z, bias=False)
            elif d_z and rater_edges == "linear":
                self.P = torch.nn.Linear(d_h, d_z, bias=False)
            if rater_edges == "attn":
                H, dk = attn_heads, attn_dk
                self.attn_heads, self.attn_dk = H, dk
                self.q0 = torch.nn.Parameter(0.1 * torch.randn(H, dk))
                self.Qz = torch.nn.Parameter(torch.zeros(H, dk, max(d_z, 1)))
                self.k_null = torch.nn.Parameter(torch.zeros(H, dk))
                self.Kr, self.Wr = torch.nn.Linear(d_h, H * dk), torch.nn.Linear(d_h, H * dk, bias=False)
                self.Vr = torch.nn.Linear(d_h, H)
                self.read_out = torch.nn.Linear(H, 1)
        self.a = (torch.nn.Sequential(torch.nn.Linear(d_x, x_hidden), torch.nn.Tanh(), torch.nn.Linear(x_hidden, 1)) if x_hidden
                  else torch.nn.Linear(d_x, 1))
        if d_z:
            self.N = torch.nn.Linear(d_x, d_z, bias=False)
            self.eps_z = torch.nn.Parameter(torch.zeros(n_raters, d_z))
            if demographics:
                self.A = torch.nn.Linear(d_demog, d_z, bias=False)
        if rater_bias:
            self.eps_b = torch.nn.Parameter(torch.zeros(n_raters))
            if demographics:
                self.c = torch.nn.Linear(d_demog, 1, bias=False)
        self.text = torch.nn.Sequential(torch.nn.Linear(d_text, 64), torch.nn.Tanh(), torch.nn.Linear(64, 1)) if d_text else None
        self.alpha = torch.nn.Parameter(torch.zeros(len(item_levels)))        # log slopes; the hate item's is fixed at 0
        self.theta = torch.nn.ParameterList([torch.nn.Parameter(torch.linspace(-1.0, 1.0, k - 1)) for k in item_levels])
        self.item_levels = item_levels

    def edge_h(self, en: Tensor, er: Tensor, ec: Tensor) -> Tensor:
        h = self.cat(ec)
        if self.edge_mode == "full":
            h = h + self.node(en) + self.rel(er)
        return torch.tanh(h)

    def edge_context(self, h: Tensor, mask: Tensor) -> Tensor:
        """h plus one attention step over the comment's other edges (comments with no edge are left as they are)."""
        if self.ctx is None:
            return h
        pad = mask <= 0
        pad[:, 0] = pad[:, 0] & pad.any(1) & ~pad.all(1)   # a comment with no edge attends to its first (empty) slot
        a, _ = self.ctx(h, h, h, key_padding_mask=pad, need_weights=False)
        return h + a * mask[..., None]

    def edge_w(self, h: Tensor, ci: Tensor, data: dict) -> Tensor:
        """(B, E) each edge's pool weight w(h_e), under the sign and node options."""
        if not self.w_node:
            h = torch.tanh(self.cat(data["edge_cat"][ci]) + self.rel(data["rel"][data["edge_rel"][ci]]))
        w = self.w(h).squeeze(-1)
        if self.edge_sign == "valence":
            v = data["edge_cat"][ci][..., 4:7]
            w = torch.where(v[..., 2] > 0, w, (v[..., 0] - v[..., 1]) * torch.nn.functional.softplus(w))
        elif self.edge_sign == "hostile":
            w = torch.where(data["edge_cat"][ci][..., 4] > 0, torch.nn.functional.softplus(w), w)
        return w

    def edges(self, ci: Tensor, data: dict) -> tuple[Tensor, Tensor]:
        """(B, E, d_h) edge embeddings and (B, E) mask of the comments ci (a soft gate for a parser of the words)."""
        if getattr(self.encoder, "reads_tokens", False):
            cu, inv = torch.unique(ci, return_inverse=True)
            h, gate = self.encoder.encode(cu, data)
            return h[inv], gate[inv]
        if self.encoder is not None:   # each distinct comment encoded once, then gathered for its ratings
            es = data["es"]
            cu, inv = torch.unique(ci, return_inverse=True)
            mask = es["mask"][cu]
            rel = es["rel"][cu]
            relv = es["Z"][rel] if getattr(self.encoder, "phrase_encoder", None) is None else None
            h = self.encoder(es["node"][cu], relv, es["canon"][cu], es["family"][cu], es["cat"][cu],
                             es["struct"][cu], mask, data["x"][cu], rel_idx=rel)
            return h[inv], mask[inv]
        en, er, ec = data["edge_node"][ci], data["rel"][data["edge_rel"][ci]], data["edge_cat"][ci]
        return self.edge_h(en, er, ec), (en > 0).float()

    def attn_read(self, h: Tensor, gate: Tensor, inv: Tensor, z: Tensor | None) -> Tensor:
        """(R,) the attention reader's term: h (C, E, d_h) and gate (C, E) per distinct comment, inv (R,) each rating's
        comment, z (R, d_z). The query is q0 + Qz z, linear in z, so each comment's keys are projected once and only the
        (R, H, E) scores are formed per rating."""
        C, E, _ = h.shape
        H, dk = self.attn_heads, self.attn_dk
        k = self.Kr(h).view(C, E, H, dk)
        w = self.Wr(h).view(C, E, H, dk)
        v = self.Vr(h).transpose(1, 2)                                             # (C, H, E)
        sc = dk ** -0.5
        s0, s1 = torch.einsum("hd,cehd->che", self.q0, k) * sc, torch.einsum("hdz,cehd->chez", self.Qz, k) * sc
        b0, b1 = torch.einsum("hd,cehd->che", self.q0, w) * sc, torch.einsum("hdz,cehd->chez", self.Qz, w) * sc
        n0, n1 = (self.q0 * self.k_null).sum(-1) * sc, torch.einsum("hdz,hd->hz", self.Qz, self.k_null) * sc
        logg = torch.log(gate.clamp_min(1e-6)).masked_fill(gate <= 0, -1e4)[:, None, :]   # (C, 1, E)
        logit, bil, null = s0[inv], b0[inv], n0.expand(len(inv), H)
        if z is not None:
            logit = logit + torch.einsum("rz,rhez->rhe", z, s1[inv])
            bil = bil + torch.einsum("rz,rhez->rhe", z, b1[inv])
            null = null + z @ n1.T
        a = torch.softmax(torch.cat([null[..., None], logit + logg[inv]], -1), -1)[..., 1:]
        return self.read_out((a * (v[inv] + bil)).sum(-1)).squeeze(-1)

    def rater_z(self, ri: Tensor, demog: Tensor, eps_z: Tensor | None = None) -> Tensor | None:
        if not self.d_z:
            return None
        z = (eps_z if eps_z is not None else self.eps_z)[ri]
        if self.demographics:
            z = z + self.A(demog[ri])
        return z

    def rater_b(self, ri: Tensor, demog: Tensor, eps_b: Tensor | None = None) -> Tensor:
        if not self.rater_bias:
            return torch.zeros(len(ri), device=ri.device)
        b = (eps_b if eps_b is not None else self.eps_b)[ri]
        if self.demographics:
            b = b + self.c(demog[ri]).squeeze(-1)
        return b

    def rater_g(self, ri: Tensor, demog: Tensor, eps_g: Tensor | None = None) -> Tensor:
        """(B, G + 1) the raters' log factors per target group: their offsets plus, with group_demog, their demographics' read."""
        g = (eps_g if eps_g is not None else self.eps_g)[ri]
        if self.group_demog:
            g = g + self.A_g(demog[ri])
        return g

    def group_term(self, ri: Tensor, ci: Tensor, data: dict, eps_g: Tensor | None = None) -> Tensor:
        """(B, E) the rater's log factor on each edge's target group (0 where the node has no group)."""
        g = data["node_group"][data["edge_node"][ci]]
        gam = self.rater_g(ri, data["demog"], eps_g).gather(1, g)
        return gam * (g > 0).float()

    def utility(self, ci, ri, data, eps_z=None, eps_b=None, z_override=None, return_parts=False, eps_g=None):
        """Latent utility for ratings (comment ci, rater ri). data: dict of tensors (see experiments/joint_rater_edges.py)."""
        x = data["x"][ci]
        u = self.a(x).squeeze(-1)
        z = z_override if z_override is not None else self.rater_z(ri, data["demog"], eps_z)
        parts = {}
        if self.use_edges and self.rater_edges == "attn":
            cu, inv = torch.unique(ci, return_inverse=True)
            h, gate = self.encoder.encode(cu, data)
            u = u + self.attn_read(h, gate, inv, z)
        elif self.use_edges:
            h, mask = self.edges(ci, data)
            h = self.edge_context(h, mask)
            w = self.edge_w(h, ci, data)
            gated = z is not None and self.rater_edges == "factor"
            m = (self.M(h) * z[:, None, :]).sum(-1) if gated else torch.zeros_like(w)
            scaled = self.n_groups and self.group_mode == "factor"
            if scaled:
                m = m + self.group_term(ri, ci, data, eps_g)
            factor = torch.exp(m.clamp(-3.0, 3.0)) if (gated or scaled) else torch.ones_like(w)
            u = u + (mask * w * factor).sum(1)
            if z is not None and self.rater_edges == "linear":
                u = u + (self.P((mask[:, :, None] * h).sum(1)) * z).sum(1)
            if self.n_groups and self.group_mode == "additive":
                u = u + (mask * self.group_term(ri, ci, data, eps_g)).sum(1)
            parts["w"], parts["factor"], parts["mask"] = w, factor, mask
        if z is not None:
            u = u + (self.N(x) * z).sum(1)
        if self.item_latent:
            u = u + self.c_item[ci]
            if z is not None:
                u = u + (self.V_item[ci] * z).sum(1)
        u = u + self.rater_b(ri, data["demog"], eps_b)
        if self.text is not None:
            u = u + self.text(data["text"][ci]).squeeze(-1)
        return (u, parts) if return_parts else u

    def utility_grid(self, cc: Tensor, z: Tensor | None, b: Tensor, data: dict, ri: Tensor | None = None) -> Tensor:
        """(C, R) utilities of C comments for R raters given their embeddings z (R, d_z) and thresholds b (R,):
        each comment's edges are encoded once and broadcast over the raters. ri names the raters (for their group
        terms) when z and b are a subset's; all raters in order otherwise."""
        if self.rater_edges == "attn":
            raise NotImplementedError("utility_grid with the attention reader")
        x = data["x"][cc]
        u = self.a(x).squeeze(-1)[:, None] + b[None, :]
        if self.use_edges:
            h, mask = self.edges(cc, data)
            h = self.edge_context(h, mask)
            w = self.edge_w(h, cc, data) * mask                               # (C, E)
            m = (self.M(h) @ z.T) if z is not None and self.rater_edges == "factor" else None   # (C, E, R)
            if z is not None and self.rater_edges == "linear":
                u = u + self.P((mask[:, :, None] * h).sum(1)) @ z.T
            if self.n_groups:
                g = data["node_group"][data["edge_node"][cc]]                 # (C, E)
                rr = torch.arange(self.eps_g.shape[0], device=cc.device) if ri is None else ri
                eg = self.rater_g(rr, data["demog"])                            # (R, G + 1)
                gam = eg.T[g] * (g > 0).float()[:, :, None]                    # (C, E, R)
                if self.group_mode == "factor":
                    m = gam if m is None else m + gam
                else:
                    u = u + (mask[:, :, None] * gam).sum(1)
            if m is not None:
                u = u + (w[:, :, None] * torch.exp(m.clamp(-3.0, 3.0))).sum(1)
            else:
                u = u + w.sum(1)[:, None]
        if z is not None:
            u = u + self.N(x) @ z.T
        if self.item_latent:
            u = u + self.c_item[cc][:, None]
            if z is not None:
                u = u + self.V_item[cc] @ z.T
        if self.text is not None and data.get("text") is not None:
            u = u + self.text(data["text"][cc]).squeeze(-1)[:, None]
        return u

    def init_cuts(self, counts: list) -> None:
        """Start each item's cutpoints at the normal quantiles of its level frequencies (counts[k]: the training
        ratings at each of the item's levels). The default spread fits a five-level scale whose mass sits in the
        middle; a seven-level scale with two thirds of its ratings on one level starts far from it and the fit
        spends its first epochs moving the cutpoints alone."""
        with torch.no_grad():
            for k, n in enumerate(counts):
                f = torch.as_tensor(np.asarray(n, dtype=np.float64)) + 0.5
                cum = (f.cumsum(0) / f.sum())[:-1].clamp(1e-4, 1 - 1e-4)
                cuts = math.sqrt(2.0) * torch.erfinv(2 * cum - 1)
                steps = (cuts[1:] - cuts[:-1]).clamp_min(1e-3)
                theta = torch.cat([cuts[:1], torch.log(torch.expm1(steps))])
                self.theta[k].copy_(theta.to(self.theta[k]))

    def item_logp(self, u: Tensor, k: int) -> Tensor:
        slope = 1.0 if k == self.hate_item else torch.exp(self.alpha[k])
        return ordered_logp(slope * u, cuts_from(self.theta[k]))

    def comment_s(self, ci: Tensor, data: dict) -> Tensor:
        """The sd of each comment's shared draw (0 without a comment effect)."""
        if self.comment_effect == "global":
            return torch.nn.functional.softplus(self.s_raw).expand(len(ci))
        if self.comment_effect == "graph":
            return torch.nn.functional.softplus(self.s_lin(data["x"][ci]).squeeze(-1))
        return torch.zeros(len(ci), device=ci.device)

    def _nodes(self, device):
        if self.comment_effect == "none":
            return torch.zeros(1, device=device), torch.ones(1, device=device)
        x, w = np.polynomial.hermite.hermgauss(self.gh_nodes)
        return (torch.as_tensor(x * math.sqrt(2.0), dtype=torch.float32, device=device),
                torch.as_tensor(w / math.sqrt(math.pi), dtype=torch.float32, device=device))

    def grouped(self, u: Tensor, s: Tensor, items: Tensor, weights: Tensor, rc: Tensor, n_c: int) -> dict:
        """Ratings grouped by comment (rc: 0..n_c-1). Per comment: the weighted item NLL and the vote NLL of all its
        ratings together, integrated over the comment's shared draw; per rating: the marginal P(yes)."""
        nodes, w = self._nodes(u.device)
        uk = u[:, None] + s[:, None] * nodes[None, :]                                  # (N, K)
        N, K = uk.shape
        ll_items = torch.zeros(N, K, device=u.device)
        ll_vote = None
        for k in range(len(self.item_levels)):
            if weights[k] == 0 and k != self.hate_item:
                continue
            lp = self.item_logp(uk.reshape(-1), k).view(N, K, -1)
            ll_items = ll_items + weights[k] * lp.gather(2, items[:, k, None, None].expand(N, K, 1)).squeeze(-1)
            if k == self.hate_item:
                p_k = lp[..., self.yes_from:].exp().sum(-1).clamp(1e-7, 1 - 1e-7)
                y = (items[:, k] >= self.yes_from).float()[:, None]
                ll_vote = y * torch.log(p_k) + (1 - y) * torch.log(1 - p_k)
        logw = torch.log(w)[None, :]
        csum = lambda v: torch.zeros(n_c, K, device=u.device).index_add_(0, rc, v)  # noqa: E731
        return {"items": -torch.logsumexp(csum(ll_items) + logw, -1), "vote": -torch.logsumexp(csum(ll_vote) + logw, -1),
                "p_yes": (p_k * w[None, :]).sum(-1)}

    def nll(self, u: Tensor, items: Tensor, weights: Tensor) -> tuple[Tensor, Tensor]:
        """Per-rating weighted item NLL (N,), and the hate vote NLL (N,) where the vote is the hate item at yes_from or above."""
        total = torch.zeros_like(u)
        vote = None
        for k in range(len(self.item_levels)):
            if weights[k] == 0 and k != self.hate_item:
                continue
            lp = self.item_logp(u, k)
            nll_k = -lp.gather(1, items[:, k: k + 1]).squeeze(1)
            total = total + weights[k] * nll_k
            if k == self.hate_item:
                p_yes = lp[:, self.yes_from:].exp().sum(1)
                y = (items[:, k] >= self.yes_from).float()
                vote = -(y * torch.log(p_yes.clamp(min=1e-7)) + (1 - y) * torch.log((1 - p_yes).clamp(min=1e-7)))
        return total, vote

    def p_yes(self, u: Tensor, s: Tensor | None = None) -> Tensor:
        """P(yes) for utilities u (any shape); with s (same shape) the average over the comment's shared draw."""
        if s is None or self.comment_effect == "none":
            return self.item_logp(u.reshape(-1), self.hate_item)[:, self.yes_from:].exp().sum(1).view(u.shape)
        nodes, w = self._nodes(u.device)
        uk = (u.reshape(-1, 1) + s.reshape(-1, 1) * nodes[None, :]).reshape(-1)
        p = self.item_logp(uk, self.hate_item)[:, self.yes_from:].exp().sum(1).view(-1, len(nodes))
        return (p * w[None, :]).sum(1).view(u.shape)

    def prior_penalty(self, lam_z: float, lam_b: float) -> Tensor:
        pen = torch.zeros((), device=self.alpha.device)
        if self.d_z:
            pen = pen + 0.5 * lam_z * (self.eps_z ** 2).sum()
        if self.rater_bias:
            pen = pen + 0.5 * lam_b * (self.eps_b ** 2).sum()
        if self.n_groups:
            pen = pen + 0.5 * self.lam_g * (self.eps_g ** 2).sum()
        if self.item_latent:
            pen = pen + 0.5 * self.lam_item * (self.c_item ** 2).sum()
            if self.d_z:
                pen = pen + 0.5 * self.lam_item * (self.V_item ** 2).sum()
        return pen


@torch.no_grad()
def sample_raters(model: JointModel, data: dict, ci: Tensor, ri: Tensor, items: Tensor, weights: Tensor, *, lam_z: float, lam_b: float,
                  steps: int = 3000, burn: int = 1000, thin: int = 10, step_z: float = 0.3, step_b: float = 0.3, seed: int = 0,
                  log_every: int = 500):
    """Metropolis-within-Gibbs over every rater's (eps_z, eps_b) with the global parameters fixed, all raters in parallel.
    Returns stacked samples (S, R, d_z) and (S, R) and the acceptance rate."""
    assert model.comment_effect == "none", "raters are conditionally independent only without a comment effect"
    gen = torch.Generator(device=ci.device).manual_seed(seed)
    R = model.eps_b.shape[0] if model.rater_bias else model.eps_z.shape[0]
    d_z = model.d_z
    cur_z = model.eps_z.detach().clone() if d_z else torch.zeros(R, 0, device=ci.device)
    cur_b = model.eps_b.detach().clone() if model.rater_bias else torch.zeros(R, device=ci.device)

    def rater_loglik(eps_z, eps_b):
        u = model.utility(ci, ri, data, eps_z=eps_z if d_z else None, eps_b=eps_b if model.rater_bias else None)
        total, _ = model.nll(u, items, weights)
        ll = torch.zeros(R, device=ci.device).index_add_(0, ri, -total)
        prior = -0.5 * lam_z * (eps_z ** 2).sum(1) - 0.5 * lam_b * eps_b ** 2
        return ll + prior

    cur_lp = rater_loglik(cur_z, cur_b)
    samples_z, samples_b, accepted = [], [], 0.0
    sz, sb = step_z, step_b
    for t in range(steps):
        prop_z = cur_z + sz * torch.randn(cur_z.shape, generator=gen, device=ci.device)
        prop_b = cur_b + sb * torch.randn(cur_b.shape, generator=gen, device=ci.device)
        prop_lp = rater_loglik(prop_z, prop_b)
        acc = torch.log(torch.rand(R, generator=gen, device=ci.device)) < (prop_lp - cur_lp)
        cur_z = torch.where(acc[:, None], prop_z, cur_z) if d_z else cur_z
        cur_b = torch.where(acc, prop_b, cur_b)
        cur_lp = torch.where(acc, prop_lp, cur_lp)
        rate = acc.float().mean().item()
        accepted += rate
        if t < burn:   # adapt the step toward a 0.3 acceptance rate during burn-in
            adj = math.exp(0.05 * (rate - 0.3))
            sz, sb = sz * adj, sb * adj
        elif (t - burn) % thin == 0:
            samples_z.append(cur_z.clone()); samples_b.append(cur_b.clone())
        if log_every and (t + 1) % log_every == 0:
            print(f"    mh step {t + 1}/{steps} acceptance {rate:.2f} step {sz:.3f}", flush=True)
    return torch.stack(samples_z), torch.stack(samples_b), accepted / steps
