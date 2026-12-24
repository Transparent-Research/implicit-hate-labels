import math

import numpy as np
import torch
from scipy.stats import norm

from ihl import ordinal


def test_level_probs_sum_to_one_and_match_closed_form():
    cuts = torch.tensor([-0.5, 0.8], dtype=torch.float64)
    u = torch.tensor([[-2.0, 0.0, 3.0]], dtype=torch.float64)
    lp = ordinal._log_level_probs(u, cuts)
    P = lp.exp()
    assert torch.allclose(P.sum(-1), torch.ones_like(P.sum(-1)), atol=1e-9)
    want = np.array([norm.cdf(-0.5 - 0.0), norm.cdf(0.8) - norm.cdf(-0.5), 1 - norm.cdf(0.8)])
    assert np.allclose(P[0, 1].numpy(), want, atol=1e-9)


def test_oprobit_nll_with_tiny_sigma_is_multinomial_probit():
    cuts = torch.tensor([-0.5, 0.8], dtype=torch.float64)
    raw = torch.tensor([[0.3, -20.0]], dtype=torch.float64)       # sigma -> 0.01
    counts = torch.tensor([[1.0, 2.0, 1.0]], dtype=torch.float64)
    p = np.array([norm.cdf(-0.5 - 0.3), norm.cdf(0.8 - 0.3) - norm.cdf(-0.5 - 0.3), 1 - norm.cdf(0.8 - 0.3)])
    want = -(counts[0].numpy() * np.log(p)).sum()
    assert abs(ordinal.oprobit_nll(raw, counts, cuts).item() - want) < 1e-3


def test_oprobit_predict_shapes_and_spread():
    cuts = torch.tensor([-0.5, 0.8], dtype=torch.float64)
    raw = torch.tensor([[0.0, -20.0], [0.0, 2.0]], dtype=torch.float64)   # same mu, sigma small vs large
    out = ordinal.oprobit_predict(raw, cuts, torch.tensor([3.0, 3.0], dtype=torch.float64))
    assert out["P"].shape == (2, 3) and torch.allclose(out["P"].sum(-1), torch.ones(2, dtype=torch.float64), atol=1e-6)
    assert 0 <= out["P_split"][0] <= 1 and 0 <= out["D"][0] <= 1
    # a wider latent moves answers toward the extremes, so its marginal puts less mass on the middle level
    assert out["P"][1, 1] < out["P"][0, 1]


def test_gauss_nll_matches_scipy():
    raw = torch.tensor([[1.0, 0.5]], dtype=torch.float64)
    mu, sigma = ordinal.gauss_params(raw)
    y = torch.tensor([0.2], dtype=torch.float64)
    want = -norm.logpdf(0.2, loc=mu.item(), scale=sigma.item())
    assert abs(ordinal.gauss_nll(raw, y).item() - want) < 1e-9


def test_fits_run_on_cpu():
    torch.manual_seed(0)
    n = 300
    X = torch.randn(n, 4)
    u = X[:, 0] + 0.3 * torch.randn(n)
    cuts = torch.tensor([-0.3, 0.6])
    counts = torch.zeros(n, 3)
    for _ in range(3):
        z = u + torch.randn(n)
        lvl = (z > cuts[0]).long() + (z > cuts[1]).long()
        counts[torch.arange(n), lvl] += 1
    tr, va = torch.arange(0, 240), torch.arange(240, 300)
    m = ordinal.fit_oprobit(X, counts, tr, va, width=0, epochs=30)
    c = m.cuts()
    assert c[0] < c[1]
    with torch.no_grad():
        nll = (ordinal.oprobit_nll(m(X[va]), counts[va], c) / counts[va].sum(1)).mean().item()
    assert nll < math.log(3)       # better than guessing the three answers at random
    g = ordinal.fit_gauss(X, u, tr, va, width=0, lr=1e-2)
    with torch.no_grad():
        mu, _ = ordinal.gauss_params(g(X[va]))
    assert torch.corrcoef(torch.stack([mu, u[va]]))[0, 1] > 0.8
