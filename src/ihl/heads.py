"""Four ways to model k "hate" votes out of m raters, as heads on a shared embedding.

    majority  cross-entropy on the majority label (ties broken at random): a point mass
    soft      cross-entropy on the vote fraction k/m: binomial votes, a point mass on p
    betabin   (alpha, beta): p ~ Beta(alpha, beta), k ~ Binomial(m, p)
    probit    (mu, sigma): p = Phi(u), u ~ N(mu, sigma^2), k ~ Binomial(m, p) -- the grouped likelihood

The beta-binomial and grouped probit likelihoods follow Glass, "Aleatoric Probit Classification"
(binary_framing.grouped_probit_nll and the Galaxy Zoo experiment there). Every NLL here omits the
binomial coefficient, which is the same for every model.

Each comment weighs the same in training and evaluation: per-comment NLL is divided by m and averaged
over comments, so the few comments with hundreds of raters do not dominate.
"""

import math
from functools import lru_cache

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

KINDS = ("majority", "soft", "betabin", "probit")
OUT_DIM = {"majority": 1, "soft": 1, "betabin": 2, "probit": 2}
GH_NODES = 60


@lru_cache(maxsize=None)
def _gh(num_nodes: int, dtype, device):
    x, w = np.polynomial.hermite.hermgauss(num_nodes)
    return (torch.as_tensor(x * math.sqrt(2.0), dtype=dtype, device=device),
            torch.as_tensor(w / math.sqrt(math.pi), dtype=dtype, device=device))


def _probit_params(raw: Tensor) -> tuple[Tensor, Tensor]:
    return raw[:, 0], F.softplus(raw[:, 1]) + 1e-2


def _betabin_params(raw: Tensor) -> tuple[Tensor, Tensor]:
    a, b = F.softplus(raw).unbind(dim=1)
    return a + 1e-3, b + 1e-3


def _probit_nodes(raw: Tensor) -> tuple[Tensor, Tensor]:
    """u at the quadrature nodes, (n, nodes), and the log weights."""
    mu, sigma = _probit_params(raw)
    nodes, w = _gh(GH_NODES, raw.dtype, raw.device)
    return mu.unsqueeze(-1) + sigma.unsqueeze(-1) * nodes, w.log()


def vote_nll(kind: str, raw: Tensor, k: Tensor, m: Tensor) -> Tensor:
    """-log P(k | m) per comment, up to the binomial coefficient."""
    if kind in ("majority", "soft"):
        f = raw[:, 0]
        return -(k * F.logsigmoid(f) + (m - k) * F.logsigmoid(-f))
    if kind == "betabin":
        a, b = _betabin_params(raw)
        return -(torch.lgamma(a + b) - torch.lgamma(a) - torch.lgamma(b)
                 + torch.lgamma(k + a) + torch.lgamma(m - k + b) - torch.lgamma(m + a + b))
    if kind == "probit":
        u, logw = _probit_nodes(raw)
        lt = (k.unsqueeze(-1) * torch.special.log_ndtr(u)
              + (m - k).unsqueeze(-1) * torch.special.log_ndtr(-u) + logw)
        return -torch.logsumexp(lt, dim=-1)
    raise ValueError(kind)


def train_loss(kind: str, raw: Tensor, k: Tensor, m: Tensor, y_major: Tensor) -> Tensor:
    if kind == "majority":
        return F.binary_cross_entropy_with_logits(raw[:, 0], y_major)
    return (vote_nll(kind, raw, k, m) / m).mean()


def predict(kind: str, raw: Tensor, m: Tensor) -> dict[str, Tensor]:
    """Per comment: Ep, the expected vote fraction; D, the chance two random raters disagree
    (2 E[p(1-p)]); and P(split | m), the chance that m raters are not unanimous."""
    if kind in ("majority", "soft"):
        f = raw[:, 0]
        p = torch.sigmoid(f)
        log_all_yes, log_all_no = m * F.logsigmoid(f), m * F.logsigmoid(-f)
        Ep, D = p, 2 * p * (1 - p)
    elif kind == "betabin":
        a, b = _betabin_params(raw)
        lab = torch.lgamma(a + b) - torch.lgamma(a + b + m)
        log_all_yes = lab + torch.lgamma(a + m) - torch.lgamma(a)
        log_all_no = lab + torch.lgamma(b + m) - torch.lgamma(b)
        Ep, D = a / (a + b), 2 * a * b / ((a + b) * (a + b + 1))
    elif kind == "probit":
        u, logw = _probit_nodes(raw)
        lp, lq = torch.special.log_ndtr(u), torch.special.log_ndtr(-u)
        log_all_yes = torch.logsumexp(m.unsqueeze(-1) * lp + logw, -1)
        log_all_no = torch.logsumexp(m.unsqueeze(-1) * lq + logw, -1)
        Ep = (torch.exp(lp + logw)).sum(-1)
        D = 2 * torch.exp(lp + lq + logw).sum(-1)
    else:
        raise ValueError(kind)
    p_unanimous = (torch.exp(log_all_yes) + torch.exp(log_all_no)).clamp(max=1.0)
    return {"Ep": Ep, "D": D, "P_split": 1 - p_unanimous}


def make_net(d_in: int, kind: str, width: int = 256, dropout: float = 0.1) -> torch.nn.Module:
    """One hidden layer of `width`; width=0 is a linear head on the embedding."""
    if width == 0:
        return torch.nn.Linear(d_in, OUT_DIM[kind])
    return torch.nn.Sequential(
        torch.nn.Linear(d_in, width), torch.nn.GELU(), torch.nn.Dropout(dropout),
        torch.nn.Linear(width, OUT_DIM[kind]),
    )


def fit(kind: str, X: Tensor, k: Tensor, m: Tensor, y_major: Tensor, tr: Tensor, va: Tensor, *,
        epochs: int = 200, patience: int = 10, batch_size: int = 256, lr: float = 1e-3,
        weight_decay: float = 1e-4, width: int = 256) -> torch.nn.Module:
    """Adam on the training comments, early-stopped on validation vote NLL (per comment, per vote).
    The majority head stops on vote NLL too: every head is selected by the measure it is judged on."""
    net = make_net(X.shape[1], kind, width).to(X.device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
    best, best_state, bad = float("inf"), None, 0
    for _ in range(epochs):
        net.train()
        for idx in tr[torch.randperm(len(tr), device=tr.device)].split(batch_size):
            loss = train_loss(kind, net(X[idx]), k[idx], m[idx], y_major[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            v = (vote_nll(kind, net(X[va]), k[va], m[va]) / m[va]).mean().item()
        if v < best - 1e-5:
            best, bad = v, 0
            best_state = {n: t.detach().clone() for n, t in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(best_state)
    return net.eval()
