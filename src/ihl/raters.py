"""Per-rater models: each vote depends on the comment and on how readily its rater says "hate".

Rater j has a severity score s_j; the comment's score is shifted by beta * s_j (beta learned):

    soft    vote_ij ~ Bernoulli(sigmoid(f_i + beta s_j))
    probit  u_i ~ N(mu_i, sigma_i^2),  vote_ij ~ Bernoulli(Phi(u_i + beta s_j)), votes independent given u_i

With beta = 0 these are the soft and probit heads of ihl.heads. The beta-binomial has no closed form with
per-rater shifts and is left out. A comment's votes are a variable-length run of rows in a ratings table;
per-comment sums use index_add over those rows.
"""

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import Tensor

from ihl.heads import GH_NODES, _gh, _probit_params, make_net

KINDS = ("soft", "probit")


def ratings_table(ratings: pd.DataFrame, comment_ids: pd.Index, coding: str) -> pd.DataFrame:
    """Rows (comment index, annotator_id, y, dataset severity), in the order of `comment_ids`."""
    r = ratings[["comment_id", "annotator_id", "hatespeech", "annotator_severity"]]
    if coding == "unclear_dropped":
        r = r[r.hatespeech != 1]
    pos = pd.Series(np.arange(len(comment_ids)), index=comment_ids)
    return pd.DataFrame({"c": pos[r.comment_id].to_numpy(), "annotator": r.annotator_id.to_numpy(),
                         "y": (r.hatespeech == 2).to_numpy(float),
                         "s_dataset": r.annotator_severity.to_numpy(float)})


def residual_severity(rt: pd.DataFrame, train_comments: np.ndarray, shrink: float = 5.0) -> np.ndarray:
    """Leak-free severity: a rater's mean of (their vote - the other raters' mean) over training comments
    with two or more raters, shrunk toward 0 by `shrink` pseudo-ratings. Raters with no such ratings get 0."""
    tr = rt[rt.c.isin(train_comments)]
    g = tr.groupby("c").y
    n, s = g.transform("size"), g.transform("sum")
    tr = tr[n > 1]
    resid = tr.y - (s[n > 1] - tr.y) / (n[n > 1] - 1)
    by = resid.groupby(tr.annotator).agg(["sum", "size"])
    sev = by["sum"] / (by["size"] + shrink)
    return rt.annotator.map(sev).fillna(0.0).to_numpy()


class RaterNet(torch.nn.Module):
    def __init__(self, d_in: int, kind: str, use_text: bool = True, width: int = 256):
        super().__init__()
        self.kind, self.use_text = kind, use_text
        self.net = make_net(d_in, "probit" if kind == "probit" else "soft", width)
        self.bias = torch.nn.Parameter(torch.zeros(2))  # the raters-only model's comment score
        self.beta = torch.nn.Parameter(torch.zeros(()))

    def forward(self, x: Tensor) -> Tensor:
        raw = self.net(x) if self.use_text else self.bias[: 1 if self.kind == "soft" else 2].expand(len(x), -1)
        return raw


def _per_node_logp(kind, raw, shift):
    """log P(yes), log P(no) for each rating: (R,) for soft, (R, nodes) for probit; raw is per rating."""
    if kind == "soft":
        f = raw[:, 0] + shift
        return F.logsigmoid(f), F.logsigmoid(-f), None
    mu, sigma = _probit_params(raw)
    nodes, w = _gh(GH_NODES, raw.dtype, raw.device)
    u = (mu + shift).unsqueeze(-1) + sigma.unsqueeze(-1) * nodes
    return torch.special.log_ndtr(u), torch.special.log_ndtr(-u), w.log()


def comment_terms(model: RaterNet, X: Tensor, rc: Tensor, y: Tensor, s: Tensor, comments: Tensor):
    """For the ratings (rc = position of each rating's comment within `comments`), return per comment:
    vote NLL, P(split) and expected pairwise disagreement, given the comment's actual raters."""
    return terms_from_raw(model.kind, model(X[comments]), model.beta, rc, y, s)


def terms_from_raw(kind: str, raw_c: Tensor, beta: Tensor, rc: Tensor, y: Tensor, s: Tensor):
    """comment_terms from per-comment head outputs `raw_c` (n, out), for heads on any encoder."""
    return rating_terms(kind, raw_c[rc], beta * s, rc, y, len(raw_c))


def rating_terms(kind: str, raw: Tensor, shift, rc: Tensor, y: Tensor, n: int):
    """comment_terms from per-rating head outputs `raw` (R, out) plus a per-rating shift, for models
    whose output already varies by rater (e.g. ihl.boost.fit_ratings)."""
    lp, lq, logw = _per_node_logp(kind, raw, shift)
    yy = y if logw is None else y.unsqueeze(-1)

    def csum(v):
        out = torch.zeros((n,) + v.shape[1:], dtype=v.dtype, device=v.device)
        return out.index_add_(0, rc, v)

    ll = csum(yy * lp + (1 - yy) * lq)
    all_yes, all_no = csum(lp), csum(lq)
    p = lp.exp()
    S, Q = csum(p), csum(p * p)
    m = csum(torch.ones_like(y)).view(-1, *([1] * (p.dim() - 1)))
    pairs = 2 * ((m - 1) * S - (S * S - Q)) / (m * (m - 1)).clamp(min=1)
    if logw is None:
        nll, p_un, D = -ll, all_yes.exp() + all_no.exp(), pairs
    else:
        nll = -torch.logsumexp(ll + logw, -1)
        p_un = torch.exp(all_yes + logw).sum(-1) + torch.exp(all_no + logw).sum(-1)
        D = (pairs * logw.exp()).sum(-1)
    return nll / m.view(-1), 1 - p_un.clamp(max=1.0), D


def gather(r_c: Tensor, comments: Tensor):
    """Ratings belonging to `comments`, and each one's position within `comments`."""
    lookup = torch.full((int(r_c.max()) + 1,), -1, dtype=torch.long, device=r_c.device)
    lookup[comments] = torch.arange(len(comments), device=r_c.device)
    pos = lookup[r_c]
    keep = pos >= 0
    return keep.nonzero().squeeze(1), pos[keep]


def fit(kind, X, r_c, r_y, r_s, tr, va, *, use_text=True, epochs=200, patience=10, batch_size=256,
        lr=1e-3, weight_decay=1e-4, width=256):
    model = RaterNet(X.shape[1], kind, use_text, width).to(X.device)
    # beta and the shared bias are single scalars: a faster rate and no decay, or early stopping (set by
    # the text network) halts them near their zero init
    opt = torch.optim.AdamW([
        {"params": model.net.parameters()},
        {"params": [model.beta, model.bias], "lr": 30 * lr, "weight_decay": 0.0},
    ], lr=lr, weight_decay=weight_decay)
    ri_va, rc_va = gather(r_c, va)
    best, best_state, bad = float("inf"), None, 0
    for _ in range(epochs):
        model.train()
        for comments in tr[torch.randperm(len(tr), device=tr.device)].split(batch_size):
            ri, rc = gather(r_c, comments)
            nll, _, _ = comment_terms(model, X, rc, r_y[ri], r_s[ri], comments)
            opt.zero_grad()
            nll.mean().backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            v = comment_terms(model, X, rc_va, r_y[ri_va], r_s[ri_va], va)[0].mean().item()
        if v < best - 1e-5:
            best, bad = v, 0
            best_state = {n: t.detach().clone() for n, t in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return model.eval()
