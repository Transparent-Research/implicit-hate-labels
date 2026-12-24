import numpy as np
from scipy.stats import binom, norm

from ihl import pool_mixture


def _types(rng, n, d=4):
    X = (rng.random((n, d)) < 0.4).astype(float)
    W = np.array([[1.2, 0.8, 0.0, 0.3], [0.2, 0.4, 1.5, 0.3], [0.9, 0.9, 0.9, 0.9]])
    b = np.array([-1.5, -1.0, -0.6])
    return X @ W.T + b


def test_vote_dist_margins():
    """Each worker's vote is Bernoulli(pbar) whatever sigma; sigma = 0 is the binomial, sigma > 0 spreads the count."""
    eta = _types(np.random.default_rng(0), 50)
    pi = np.array([0.5, 0.3, 0.2])
    pbar = norm.cdf(eta + 0.2) @ pi
    flat = pool_mixture.vote_dist(eta, pi, 0.2, 0.0)
    assert np.allclose(flat, binom.pmf(np.arange(4), 3, pbar[:, None]), atol=1e-9)
    wide = pool_mixture.vote_dist(eta, pi, 0.2, 0.8)
    assert np.allclose(wide.sum(1), 1) and np.allclose(wide @ np.arange(4) / 3, pbar, atol=1e-6)
    assert np.all(wide[:, [0, 3]].sum(1) > flat[:, [0, 3]].sum(1))
    prof = pool_mixture.profile(eta, pi, 0.2, 0.8)
    assert np.allclose(prof["majority"], pool_mixture.majority(eta, pi, 0.2, 0.8))
    # the shared part is two workers' covariance; with no comment term there is none
    both = pool_mixture.vote_dist(eta, pi, 0.2, 0.8, n=2)[:, 2]
    assert np.allclose(prof["shared_var"], both - pbar ** 2, atol=1e-6)
    assert np.allclose(pool_mixture.profile(eta, pi, 0.2, 0.0)["shared_var"], 0)


def test_fit_sigma_recovers_comment_term():
    """Five raters per comment with known types and a shared comment term: sigma comes back."""
    rng = np.random.default_rng(1)
    n_c, per, sigma = 3000, 5, 0.7
    eta_c = _types(rng, n_c)
    comment = np.repeat(np.arange(n_c), per)
    t = rng.integers(0, 3, len(comment))
    u = rng.normal(0, sigma, n_c)[comment]
    y = (rng.random(len(comment)) < norm.cdf(eta_c[comment, t] * np.sqrt(1 + sigma ** 2) + u)).astype(float)
    Q = np.eye(3)[t]
    s, _ = pool_mixture.fit_sigma(eta_c[comment], y, comment, Q)
    assert abs(s - sigma) < 0.1, s


def test_fit_recovers_pool_and_shift_from_majorities():
    """Majority-of-three labels from a known pool, shift and comment term: pi and delta come back given sigma; with
    the comment term left out the fit misses."""
    rng = np.random.default_rng(2)
    eta = _types(rng, 20000)
    pi, delta, sigma = np.array([0.6, 0.1, 0.3]), 0.3, 0.8
    z = pool_mixture.simulate(eta, pi, delta, sigma, rng)
    m = pool_mixture.fit(eta, z, sigma)
    assert np.abs(m["pi"] - pi).max() < 0.08 and abs(m["delta"] - delta) < 0.1, m
    blind = pool_mixture.fit(eta, z, 0.0)
    assert blind["nll"] > m["nll"]
    fixed = pool_mixture.fit(eta, z, sigma, pi=pi)
    assert abs(fixed["delta"] - delta) < 0.05 and np.array_equal(fixed["pi"], pi)
