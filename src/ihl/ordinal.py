"""Two more heads in the aleatoric probit family, for Measuring Hate Speech's richer targets.

    oprobit  the survey item has three answers (no / unclear / yes). Comment i has a latent u ~ N(mu_i, sigma_i^2);
             a rater who draws u answers level l with P(l | u) = Phi(c_{l+1} - u) - Phi(c_l - u), cutpoints
             c_0 = -inf < c_1 < c_2 < c_3 = +inf shared by every comment. The comment's answer counts n_il are
             multinomial given u and integrated over u (Gauss-Hermite), the grouped likelihood of ihl.heads
             with three levels instead of two. sigma is the spread between raters the graph does not explain.
    gauss    the dataset's continuous hate_speech_score (its authors' IRT fit): y ~ N(mu_i, sigma_i^2), so the
             model says how hateful and how sure.

Both have a torch fit (linear or one hidden layer, early-stopped on validation) and an XGBoost fit through
ihl.boost's custom-objective machinery; the booster takes the cutpoints from a torch fit, since a booster has
no shared parameters.
"""

import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from ihl.heads import GH_NODES, _gh, _probit_params, make_net

LEVELS = 3


def cuts_from(theta: Tensor) -> Tensor:
    """Two increasing cutpoints from free parameters (c1, log gap)."""
    return torch.stack([theta[0], theta[0] + F.softplus(theta[1]) + 1e-3])


def _log_ndtr(x: Tensor) -> Tensor:
    # float32 log_ndtr returns -inf about 40 sd out and its gradient there is inf; 30 sd is as far as any
    # likelihood here needs to see (log Phi(-30) is about -454)
    return torch.special.log_ndtr(x.clamp(min=-30.0))


def _log_level_probs(u: Tensor, cuts: Tensor) -> Tensor:
    """log P(level | u) for u (..., nodes): (..., nodes, LEVELS)."""
    lo = _log_ndtr(cuts[0] - u)                                   # level 0
    hi = _log_ndtr(u - cuts[1])                                   # level 2
    b, a = _log_ndtr(cuts[1] - u), _log_ndtr(cuts[0] - u)
    mid = b + torch.log1p(-torch.exp((a - b).clamp(max=-1e-7)))   # Phi(c2 - u) - Phi(c1 - u), level 1
    return torch.stack([lo, mid, hi], dim=-1)


def _nodes(raw: Tensor):
    mu, sigma = _probit_params(raw)
    nodes, w = _gh(GH_NODES, raw.dtype, raw.device)
    return mu.unsqueeze(-1) + sigma.unsqueeze(-1) * nodes, w.log()


def oprobit_nll(raw: Tensor, counts: Tensor, cuts: Tensor) -> Tensor:
    """-log P(counts | mu, sigma, cuts) per comment, up to the multinomial coefficient. counts: (n, LEVELS)."""
    u, logw = _nodes(raw)
    lp = _log_level_probs(u, cuts)                                # (n, nodes, L)
    lt = (counts.unsqueeze(1) * lp).sum(-1) + logw                # (n, nodes)
    return -torch.logsumexp(lt, dim=-1)


def oprobit_predict(raw: Tensor, cuts: Tensor, m: Tensor) -> dict[str, Tensor]:
    """Per comment: P, the marginal answer distribution (n, L); Ep, the expected share answering yes; D, the chance
    two raters answer differently; P_split, the chance m raters are not unanimous; mu, the latent location."""
    u, logw = _nodes(raw)
    lp = _log_level_probs(u, cuts)                                # (n, nodes, L)
    P = torch.exp(torch.logsumexp(lp + logw.unsqueeze(-1), dim=1))
    same_pair = torch.exp(torch.logsumexp(2 * lp + logw.unsqueeze(-1), dim=1)).sum(-1)
    unanimous = torch.exp(torch.logsumexp(m.view(-1, 1, 1) * lp + logw.unsqueeze(-1), dim=1)).sum(-1)
    return {"P": P, "Ep": P[:, -1], "D": 1 - same_pair, "P_split": 1 - unanimous.clamp(max=1.0), "mu": raw[:, 0]}


class OProbitNet(torch.nn.Module):
    def __init__(self, d_in: int, width: int):
        super().__init__()
        self.net = make_net(d_in, "probit", width)
        self.theta = torch.nn.Parameter(torch.tensor([-0.5, 0.0]))

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)

    def cuts(self) -> Tensor:
        return cuts_from(self.theta)


def _early_stopped(model, params, val_fn, train_step, tr: Tensor, *, epochs, patience, batch_size, lr, weight_decay):
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    best, best_state, bad = float("inf"), None, 0
    for _ in range(epochs):
        model.train()
        for idx in tr[torch.randperm(len(tr), device=tr.device)].split(batch_size):
            loss = train_step(idx)
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            v = val_fn()
        if v < best - 1e-5:
            best, bad = v, 0
            best_state = {n: t.detach().clone() for n, t in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return model.eval()


def fit_oprobit(X: Tensor, counts: Tensor, tr: Tensor, va: Tensor, *, width=256, epochs=200, patience=10,
                batch_size=256, lr=1e-3, weight_decay=1e-4) -> OProbitNet:
    """Early-stopped on validation NLL per rating. Cutpoints learn at a faster rate and no decay."""
    model = OProbitNet(X.shape[1], width).to(X.device)
    m = counts.sum(1)

    def step(idx):
        return (oprobit_nll(model(X[idx]), counts[idx], model.cuts()) / m[idx]).mean()

    def val():
        return (oprobit_nll(model(X[va]), counts[va], model.cuts()) / m[va]).mean().item()

    params = [{"params": model.net.parameters()}, {"params": [model.theta], "lr": 10 * lr, "weight_decay": 0.0}]
    return _early_stopped(model, params, val, step, tr, epochs=epochs, patience=patience, batch_size=batch_size,
                          lr=lr, weight_decay=weight_decay)


def gauss_params(raw: Tensor) -> tuple[Tensor, Tensor]:
    return raw[:, 0], F.softplus(raw[:, 1]) + 1e-2


def gauss_nll(raw: Tensor, y: Tensor) -> Tensor:
    mu, sigma = gauss_params(raw)
    return 0.5 * math.log(2 * math.pi) + torch.log(sigma) + (y - mu) ** 2 / (2 * sigma ** 2)


def fit_gauss(X: Tensor, y: Tensor, tr: Tensor, va: Tensor, *, width=256, epochs=200, patience=10, batch_size=256,
              lr=1e-3, weight_decay=1e-4) -> torch.nn.Module:
    model = make_net(X.shape[1], "probit", width).to(X.device)   # two outputs: mu, pre-softplus sigma
    return _early_stopped(model, model.parameters(), lambda: gauss_nll(model(X[va]), y[va]).mean().item(),
                          lambda idx: gauss_nll(model(X[idx]), y[idx]).mean(), tr, epochs=epochs,
                          patience=patience, batch_size=batch_size, lr=lr, weight_decay=weight_decay)


# ---------------------------------------------------------------- XGBoost

def boost_oprobit(X: np.ndarray, counts: np.ndarray, tr: np.ndarray, va: np.ndarray, cuts: np.ndarray, *,
                  device="cuda", rounds=2000, early_stop=50, params=None):
    """Two-output booster (mu, sigma) with oprobit_nll / m per comment as the objective, cutpoints fixed."""
    from ihl.boost import _boost_two_output
    td = torch.device(device)
    c = torch.tensor(cuts, dtype=torch.float64, device=td)
    ctr, cva = (torch.tensor(counts[s], dtype=torch.float64, device=td) for s in (tr, va))
    mtr, mva = ctr.sum(1), cva.sum(1)
    return _boost_two_output(X, tr, va, lambda raw: oprobit_nll(raw, ctr, c) / mtr,
                             lambda raw: oprobit_nll(raw, cva, c) / mva, device=device, rounds=rounds,
                             early_stop=early_stop, params=params)


def boost_gauss(X: np.ndarray, y: np.ndarray, tr: np.ndarray, va: np.ndarray, *, device="cuda", rounds=2000,
                early_stop=50, params=None):
    from ihl.boost import _boost_two_output
    td = torch.device(device)
    ytr, yva = (torch.tensor(y[s], dtype=torch.float64, device=td) for s in (tr, va))
    return _boost_two_output(X, tr, va, lambda raw: gauss_nll(raw, ytr), lambda raw: gauss_nll(raw, yva),
                             device=device, rounds=rounds, early_stop=early_stop, params=params)
