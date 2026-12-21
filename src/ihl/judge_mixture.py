"""Rater types as a mixture of probit queries over graph features.

Each rater j belongs to one of K latent types; a type k answers "is comment i hate?" with
P(yes) = Phi(w_k . x_i + b_k). Fitted by EM: the E-step gives each rater's posterior over types from all their
ratings, the M-step refits every type's query on the ratings weighted by those posteriors.

shared_slopes=True ties w across types so that types differ only in threshold b_k (strict and lenient
raters). If types with their own w predict held-out ratings better than that, raters differ in which edges
count, not only in how much it takes.
"""

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from scipy.stats import norm


def _unpack(theta, K, d, shared):
    if shared:
        return np.tile(theta[:d], (K, 1)), theta[d:]
    return theta[: K * d].reshape(K, d), theta[K * d:]


def _m_step(X, s, R, K, lam, shared, theta0):
    """Minimize sum_k sum_rows R[row, k] * -log Phi(s (x w_k + b_k)) + lam/2 |w|^2."""
    d = X.shape[1]

    def loss(theta):
        W, b = _unpack(theta, K, d, shared)
        Z = s[:, None] * (X @ W.T + b)
        lc = norm.logcdf(Z)
        ratio = np.exp(norm.logpdf(Z) - lc)
        G = -R * ratio * s[:, None]  # d loss / d (x w_k + b_k)
        gW, gb = G.T @ X, G.sum(0)
        if shared:
            grad = np.concatenate([gW.sum(0) + lam * W[0], gb])
            return -(R * lc).sum() + lam / 2 * W[0] @ W[0], grad
        return -(R * lc).sum() + lam / 2 * (W * W).sum(), np.concatenate([(gW + lam * W).ravel(), gb])

    return minimize(loss, theta0, jac=True, method="L-BFGS-B").x


def fit(X, y, rater, K, *, lam=1.0, shared_slopes=False, iters=100, tol=1e-5, seed=0, n_raters=None,
        weight=None):
    """X: rows' comment features; y: 0/1 answers; rater: 0..J-1 per row (J = n_raters, so raters with no
    rows here keep the prior over types). weight: per-row weights for the types' queries (for example so
    that each comment counts equally however many raters it has); raters' posteriors use every rating
    unweighted. Returns a dict of the fit."""
    rng = np.random.default_rng(seed)
    J, d = n_raters or rater.max() + 1, X.shape[1]
    s = 2 * y - 1.0
    # start from one query fitted to everyone, then spread the types' thresholds (and jitter their weights);
    # equal starting types sit on a saddle that EM does not leave
    w_row = np.ones(len(y)) if weight is None else weight
    one = _m_step(X, s, w_row[:, None], 1, lam, False, np.zeros(d + 1))
    b = one[d] + np.linspace(-1, 1, K) * (K > 1) + rng.normal(0, 0.1, K)
    w = one[:d] if shared_slopes else (one[:d] + rng.normal(0, 0.1, (K, d))).ravel()
    theta = np.concatenate([w, b])
    pi = np.full(K, 1 / K)
    prev = -np.inf
    for it in range(iters):
        W, b = _unpack(theta, K, d, shared_slopes)
        lc = norm.logcdf(s[:, None] * (X @ W.T + b))
        L = np.zeros((J, K))
        np.add.at(L, rater, lc)
        L += np.log(pi)
        total = logsumexp(L, axis=1)
        Q = np.exp(L - total[:, None])
        pi = Q.mean(0).clip(1e-6)
        ll = total.sum()
        if ll - prev < tol * abs(ll):
            break
        prev = ll
        theta = _m_step(X, s, Q[rater] * w_row[:, None], K, lam, shared_slopes, theta)
    return {"W": W, "b": b, "pi": pi, "Q": Q, "loglik": float(ll), "iters": it + 1, "K": K,
            "shared_slopes": shared_slopes}


def predict(m, X, rater):
    """P(yes) for rows, mixing types by each rater's posterior from the training ratings."""
    P = norm.cdf(X @ m["W"].T + m["b"])
    return (m["Q"][rater] * P).sum(1)


def best_of(X, y, rater, K, restarts=3, **kw):
    fits = [fit(X, y, rater, K, seed=r, **kw) for r in range(restarts)]
    return max(fits, key=lambda m: m["loglik"])
