import numpy as np
import torch

from ihl import heads
from ihl.boost import _grad_hess, rating_probit_nll


def test_grad_hess_matches_finite_differences():
    rng = np.random.default_rng(0)
    k = torch.tensor([2.0, 0, 3], dtype=torch.float64)
    m = torch.tensor([3.0, 2, 5], dtype=torch.float64)
    for kind in ("betabin", "probit"):
        margin = rng.normal(size=(3, 2))
        f = lambda raw: heads.vote_nll(kind, raw, k, m) / m  # noqa: E731
        g, h = _grad_hess(f, margin, "cpu")
        eps = 1e-5
        for d in range(2):
            e = np.zeros_like(margin)
            e[:, d] = eps
            lp = f(torch.tensor(margin + e)).numpy()
            l0 = f(torch.tensor(margin)).numpy()
            lm = f(torch.tensor(margin - e)).numpy()
            assert np.allclose(g[:, d], (lp - lm) / (2 * eps), atol=1e-6), kind
            assert np.allclose(h[:, d], np.maximum((lp - 2 * l0 + lm) / eps**2, 1e-6), atol=1e-3), kind


def test_rating_level_reduces_to_grouped_probit_for_shared_margins():
    raw_c = torch.tensor([[0.3, 0.2], [-1.0, 0.5]], dtype=torch.float64)
    rc = torch.tensor([0, 0, 0, 1, 1])
    y = torch.tensor([1.0, 0, 1, 0, 0], dtype=torch.float64)
    got = rating_probit_nll(raw_c[rc], y, rc, 2)
    k, m = torch.tensor([2.0, 0.0], dtype=torch.float64), torch.tensor([3.0, 2.0], dtype=torch.float64)
    assert torch.allclose(got, heads.vote_nll("probit", raw_c, k, m) / m)
