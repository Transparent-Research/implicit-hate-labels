"""Structured word-to-graph parsers: ihl.wordgraph's parser with a grammar between the words.

    TreeParser   a labeled non-projective dependency tree over the words, multi-root (Koo et al. 2007): arc marginals
                 in closed form from the matrix-tree theorem. A relation word's arc to a topic word is the marginal of
                 a direct arc between them, either direction, under label 0 ("of"); the other labels are latent. One
                 structured-attention step reads each word's expected parent and children.
    ChartParser  a weighted context-free grammar over labeled spans, parsed by CYK: the inside algorithm for the
                 partition function, span marginals by autograd (the outside pass). Labels T topic, R relation,
                 P predication (a relation with its arguments), C compound (several predications), S stance (hedge,
                 irony, intensity), O other. A word's topic and relation gates are its preterminal marginals; a
                 relation word's arc to a topic word is the expected number of predications that contain both. One
                 structured-attention step reads the words that share a predication.

Both parse the words only; the implied-topic slots keep the free arcs of ihl.wordgraph. matrix_tree, cky_inside and
cky_viterbi work on their own.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from ihl.wordgraph import NEG, WordGraphParser

# ----------------------------------------------------------------------------------------------------- dependency


FLOOR = 20.0


def matrix_tree(s: Tensor, r: Tensor, lens: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Multi-root non-projective dependency trees over the first lens[b] words. s (B, n, n) arc scores [head,
    dependent], r (B, n) root scores. Returns the arc marginals (B, n, n), the root marginals (B, n) and log Z (B,);
    padding words get no arc. In float64: the Laplacian of exponentiated scores is badly conditioned in float32.

    Every word has exactly one parent (a head or the root), so each word's incoming scores shift by their own maximum
    without changing the distribution; each Laplacian column then has a largest entry of 1. Scores more than FLOOR
    below that maximum are raised to it (a weight of e^-20), which bounds the condition number: a cycle of strong
    arcs among words with weak root scores otherwise leaves the Laplacian singular in float64."""
    B, n, _ = s.shape
    valid = torch.arange(n, device=s.device)[None, :] < lens[:, None]
    pair = valid[:, :, None] & valid[:, None, :] & ~torch.eye(n, dtype=torch.bool, device=s.device)[None]
    s, r = s.double(), r.double()
    c = torch.maximum(s.masked_fill(~pair, -math.inf).amax(1), r.masked_fill(~valid, -math.inf))
    c = torch.where(valid, c, torch.zeros_like(c)).detach()                 # (B, n) a shift per dependent word
    # clamped at 0 above: c bounds every real score, and an unbounded padding score would give inf * 0 in the backward
    A = torch.exp((s - c[:, None, :]).clamp(-FLOOR, 0.0)) * pair
    rr = torch.where(valid, torch.exp((r - c).clamp(-FLOOR, 0.0)), torch.ones_like(r))   # padding: identity rows
    lap = torch.diag_embed(A.sum(1) + rr) - A
    inv = torch.linalg.inv(lap)
    dg = inv.diagonal(0, 1, 2)
    mu = A * (dg[:, None, :] - inv.transpose(1, 2))          # mu[h, d] = A[h, d] (inv[d, d] - inv[d, h])
    mu_root = rr * dg * valid
    logz = torch.linalg.slogdet(lap)[1] + c.sum(1)
    return mu.float(), mu_root.float(), logz.float()


class TreeParser(WordGraphParser):
    def __init__(self, *args, n_labels: int = 3, d_arc: int = 64, **kw):
        super().__init__(*args, **kw)
        d = self.d
        self.n_labels, self.d_arc = n_labels, d_arc
        self.t_head = torch.nn.Linear(d, n_labels * d_arc)
        self.t_dep = torch.nn.Linear(d, n_labels * d_arc)
        self.t_root = torch.nn.Linear(d, 1)
        self.root_vec = torch.nn.Parameter(torch.zeros(d))
        self.feed = torch.nn.Sequential(torch.nn.Linear(4 * d, d), torch.nn.GELU(), torch.nn.Linear(d, d))
        torch.nn.init.zeros_(self.feed[-1].weight)
        torch.nn.init.zeros_(self.feed[-1].bias)

    def arc_scores(self, w: Tensor) -> Tensor:
        B, L, _ = w.shape
        a = self.t_head(w).view(B, L, self.n_labels, self.d_arc)
        b = self.t_dep(w).view(B, L, self.n_labels, self.d_arc)
        return torch.einsum("bhkd,bjkd->bkhj", a, b) / math.sqrt(self.d_arc)       # (B, K, L, L) head h, dependent j

    def structure(self, h, valid, L, lens):
        w = h[:, :L]
        sk, r = self.arc_scores(w), self.t_root(w).squeeze(-1)
        mu, mu_root, _ = matrix_tree(torch.logsumexp(sk, 1), r, lens)
        lab = mu[:, None] * torch.softmax(sk, 1)                                       # (B, K, L, L)
        of = lab[:, 0]
        parent = mu.transpose(1, 2) @ w + mu_root[..., None] * self.root_vec
        w = w + self.feed(torch.cat([w, parent, of @ w, (mu - of) @ w], -1))
        return (torch.cat([w, h[:, L:]], 1), None, None, torch.log(of + of.transpose(1, 2) + 1e-4),
                {"tree": mu, "tree_root": mu_root, "tree_labels": lab, "tree_scores": sk, "tree_root_scores": r})

    def decode(self, out: dict, b: int, n: int) -> list[tuple[int, int, int]]:
        """The highest-scoring tree of comment b (n words): (head, dependent, label) triples, head -1 for the root
        (Chu-Liu-Edmonds, networkx)."""
        import networkx as nx
        sk = out["tree_scores"][b, :, :n, :n].detach()
        s = sk.max(0).values.cpu().numpy()        # the best labeled tree: each arc at its best label (the marginals sum over labels)
        r = out["tree_root_scores"][b, :n].detach().cpu().numpy()
        lab = sk.argmax(0).cpu().numpy()
        G = nx.DiGraph()
        for d in range(n):
            G.add_edge(-1, d, weight=float(r[d]))
            for hh in range(n):
                if hh != d:
                    G.add_edge(hh, d, weight=float(s[hh, d]))
        T = nx.maximum_spanning_arborescence(G)
        return sorted((hh, d, -1 if hh < 0 else int(lab[hh, d])) for hh, d in T.edges())


# ---------------------------------------------------------------------------------------------------------- chart

LABELS = "TRPCSO"
T_, R_, P_, C_, S_, O_ = range(6)
RULES = [(T_, T_, T_), (T_, T_, O_), (T_, O_, T_),
         (R_, R_, R_), (R_, R_, O_), (R_, O_, R_), (R_, S_, R_), (R_, R_, S_),
         (S_, S_, S_), (S_, S_, O_), (S_, O_, S_),
         (O_, O_, O_),
         (P_, R_, T_), (P_, T_, R_), (P_, P_, T_), (P_, T_, P_), (P_, P_, R_), (P_, R_, P_), (P_, R_, O_), (P_, O_, R_),
         (P_, P_, O_), (P_, O_, P_), (P_, P_, S_), (P_, S_, P_),
         (C_, P_, P_), (C_, C_, P_), (C_, P_, C_), (C_, C_, C_), (C_, C_, O_), (C_, O_, C_), (C_, C_, S_), (C_, S_, C_)]
PRETERMINALS = (T_, R_, S_, O_)
BUCKETS = (8, 16, 24, 32, 48, 64, 96, 128, 160, 256)


def cky_inside(S: Tensor, lens: Tensor, rules: Tensor, root: Tensor) -> Tensor:
    """log Z (B,) of binary labeled trees over the first lens[b] words. S (B, n, n, L) span scores [first word, last
    word, label]; rules (L, L, L) log-weights of A -> B C (NEG for none); root (L,) log-weights of the top label.
    Spans of width 1 are the preterminals (their disallowed labels carry NEG in S)."""
    B, n, _, L = S.shape
    R = rules.reshape(1, 1, L, L * L)
    beta = [None, S.diagonal(0, 1, 2).transpose(1, 2)]                                # width 1: (B, n, L)
    tops = [beta[1][:, 0]]
    for w in range(2, n + 1):
        m = n - w + 1
        left = torch.stack([beta[k][:, :m] for k in range(1, w)], 2)                  # (B, m, w - 1, L)
        right = torch.stack([beta[w - k][:, k: k + m] for k in range(1, w)], 2)
        X = torch.logsumexp(left[..., :, None] + right[..., None, :], 2).reshape(B, m, 1, L * L)
        beta.append(S.diagonal(w - 1, 1, 2).transpose(1, 2) + torch.logsumexp(X + R, -1))
        tops.append(beta[w][:, 0])
    top = torch.stack(tops, 1)                                                         # (B, n, L): spans [0, w)
    return torch.logsumexp(top[torch.arange(B, device=S.device), lens - 1] + root, -1)


def cky_marginals(S: Tensor, lens: Tensor, rules: Tensor, root: Tensor, create_graph: bool) -> Tensor:
    """Span-label marginals (B, n, n, L), the comments bucketed by length so a short comment is not parsed at the
    longest one's width."""
    order = torch.argsort(lens)
    mu = torch.zeros_like(S) if not create_graph else None
    parts, idxs = [], []
    lo = 0
    for hi in BUCKETS:
        sel = order[(lens[order] > lo) & (lens[order] <= hi)]
        lo = hi
        if len(sel) == 0:
            continue
        nb = int(lens[sel].max())
        Sb = S[sel][:, :nb, :nb]
        if not create_graph:
            Sb = Sb.detach().requires_grad_(True)
        with torch.enable_grad():
            logz = cky_inside(Sb, lens[sel], rules if create_graph else rules.detach(), root if create_graph else root.detach())
            g = torch.autograd.grad(logz.sum(), Sb, create_graph=create_graph)[0]
        if create_graph:
            parts.append(F.pad(g, (0, 0, 0, S.shape[2] - nb, 0, S.shape[1] - nb)))
            idxs.append(sel)
        else:
            mu[sel, :nb, :nb] = g
    if create_graph:
        out = torch.cat(parts)
        return out[torch.argsort(torch.cat(idxs))]
    return mu


def cky_viterbi(S: np.ndarray, rules: np.ndarray, root: np.ndarray):
    """The best tree of one comment: S (n, n, L) span scores, rules (L, L, L), root (L,). Returns nested tuples
    (label, first, last, children)."""
    n, _, L = S.shape
    best = np.full((n, n, L), -np.inf)
    back = {}
    for i in range(n):
        best[i, i] = S[i, i]
    for w in range(2, n + 1):
        for i in range(n - w + 1):
            j = i + w - 1
            cand = np.full(L, -np.inf)
            arg = [None] * L
            for k in range(i, j):
                tot = rules + best[i, k][None, :, None] + best[k + 1, j][None, None, :]       # (A, B, C)
                flat = tot.reshape(L, -1)
                bi = flat.argmax(1)
                v = flat[np.arange(L), bi]
                upd = v > cand
                for a in np.flatnonzero(upd):
                    cand[a] = v[a]
                    arg[a] = (k, bi[a] // L, bi[a] % L)
            best[i, j] = S[i, j] + cand
            for a in range(L):
                back[i, j, a] = arg[a]

    def build(i, j, a):
        if i == j:
            return (LABELS[a], i, j, [])
        k, b, c = back[i, j, a]
        return (LABELS[a], i, j, [build(i, k, b), build(k + 1, j, c)])

    return build(0, n - 1, int(np.argmax(best[0, n - 1] + root)))


class ChartParser(WordGraphParser):
    eval_chunk = 256

    def __init__(self, *args, d_span: int = 64, **kw):
        super().__init__(*args, **kw)
        d, L = self.d, len(LABELS)
        self.d_span = d_span
        self.c_start = torch.nn.Linear(d, L * d_span)
        self.c_end = torch.nn.Linear(d, L * d_span)
        self.c_bias = torch.nn.Parameter(torch.zeros(L))
        mask = torch.full((L, L, L), NEG)
        for a, b, c in RULES:
            mask[a, b, c] = 0.0
        self.register_buffer("rule_mask", mask)
        w1 = torch.full((L,), NEG)
        w1[list(PRETERMINALS)] = 0.0
        self.register_buffer("w1_mask", w1)
        self.rule_w = torch.nn.Parameter(torch.zeros(L, L, L))
        self.root_w = torch.nn.Parameter(torch.zeros(L))
        self.feed = torch.nn.Sequential(torch.nn.Linear(2 * d + L, d), torch.nn.GELU(), torch.nn.Linear(d, d))
        torch.nn.init.zeros_(self.feed[-1].weight)
        torch.nn.init.zeros_(self.feed[-1].bias)

    def rules(self) -> Tensor:
        return self.rule_w + self.rule_mask

    def span_scores(self, w: Tensor) -> Tensor:
        B, n, _ = w.shape
        L = len(LABELS)
        u = self.c_start(w).view(B, n, L, self.d_span)
        v = self.c_end(w).view(B, n, L, self.d_span)
        S = torch.einsum("bild,bjld->bijl", u, v) / math.sqrt(self.d_span) + self.c_bias
        return S + torch.eye(n, device=w.device)[None, :, :, None] * self.w1_mask        # (B, n, n, L)

    def structure(self, h, valid, L, lens):
        w = h[:, :L]
        S = self.span_scores(w)
        mu = cky_marginals(S, lens, self.rules(), self.root_w, create_graph=torch.is_grad_enabled() and self.training)
        pre = mu.diagonal(0, 1, 2).transpose(1, 2).clamp(1e-4, 1 - 1e-4)               # (B, L, labels) preterminal marginals
        # expected number of predications containing words i <= j: sum over first <= i, last >= j of mu[first, last, P]
        cp = mu[..., P_].cumsum(1).flip(2).cumsum(2).flip(2)
        co = torch.triu(cp) + torch.triu(cp, 1).transpose(1, 2)
        ctx = co @ w / (co.sum(-1, keepdim=True) + 1.0)
        w = w + self.feed(torch.cat([w, ctx, pre], -1))
        logit = lambda p: torch.log(p) - torch.log1p(-p)   # noqa: E731
        return (torch.cat([w, h[:, L:]], 1), logit(pre[..., T_]), logit(pre[..., R_]), torch.log(co + 1e-4),
                {"chart_pre": pre, "chart_co": co, "chart_S": S})

    def decode(self, out: dict, b: int, n: int):
        """The best labeled tree of comment b (n words)."""
        return cky_viterbi(out["chart_S"][b, :n, :n].detach().cpu().numpy(), self.rules().detach().cpu().numpy(),
                           self.root_w.detach().cpu().numpy())
