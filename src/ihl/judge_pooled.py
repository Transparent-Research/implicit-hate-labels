"""One pooled probit over every rating, built from named blocks with their own L2 penalties.

P(yes for row r) = Phi(z_r), z = Z theta, where Z is a sparse design made of blocks (a constant, the graph
query, one column per comment, one per rater, rater-group terms, and group x feature interactions).
Each block has its own penalty lam_b on |theta_b|^2 / 2, so a one-hot block with a penalty is a random
effect fitted at its mode: a comment or rater with no training rows keeps 0, which is "no deviation from
the pooled query" for a comment and "no deviation from the group" for a rater.

Standard errors come from the penalized Hessian at the fit (a Laplace approximation), inverted densely:
fine for ten or twenty thousand parameters, not beyond.
"""

import warnings

import numpy as np
import scipy.sparse as sp
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.stats import norm


class Design:
    """Blocks stacked side by side: name -> (sparse n x d_b matrix, penalty)."""

    def __init__(self, blocks: dict[str, tuple[sp.spmatrix, float]]):
        self.names = list(blocks)
        self.slices, lam, mats, start = {}, [], [], 0
        for name, (M, pen) in blocks.items():
            M = sp.csr_matrix(M)
            self.slices[name] = slice(start, start + M.shape[1])
            lam.append(np.full(M.shape[1], float(pen)))
            mats.append(M)
            start += M.shape[1]
        self.Z = sp.hstack(mats, format="csr")
        self.lam = np.concatenate(lam)
        self.widths = {name: M.shape[1] for name, M in zip(blocks, mats)}

    @property
    def n_params(self):
        return self.Z.shape[1]

    def rows(self, mask):
        """The same blocks restricted to some rows."""
        d = Design.__new__(Design)
        d.names, d.slices, d.lam, d.widths = self.names, self.slices, self.lam, self.widths
        d.Z = self.Z[mask]
        return d

    def block(self, theta, name):
        return theta[self.slices[name]]


def _probit_terms(t):
    lc = norm.logcdf(t)
    ratio = np.exp(norm.logpdf(t) - lc)
    return lc, ratio


def fit(design: Design, y, theta0=None, maxiter=5000):
    """Penalized maximum likelihood by L-BFGS. y is 0/1 per row."""
    Z, lam = design.Z, design.lam
    s = 2.0 * np.asarray(y, float) - 1.0
    ZT = Z.T.tocsr()

    def loss(theta):
        lc, ratio = _probit_terms(s * (Z @ theta))
        return -lc.sum() + 0.5 * lam @ (theta * theta), -(ZT @ (s * ratio)) + lam * theta

    theta0 = np.zeros(design.n_params) if theta0 is None else theta0
    res = minimize(loss, theta0, jac=True, method="L-BFGS-B", options={"maxiter": maxiter, "maxfun": 2 * maxiter})
    if not res.success:
        # the Laplace standard errors assume a mode; a fit that stopped early is still returned, but say so
        warnings.warn(f"judge_pooled.fit did not converge after {res.nit} iterations: {res.message}", stacklevel=2)
    return res.x


def predict(design: Design, theta):
    return norm.cdf(design.Z @ theta)


def warm_start(old: Design, theta_old, new: Design):
    """theta for `new` with the blocks it shares with `old` copied over and the rest at 0."""
    theta = np.zeros(new.n_params)
    for name in old.names:
        if name in new.slices and old.widths[name] == new.widths[name]:
            theta[new.slices[name]] = theta_old[old.slices[name]]
    return theta


def standard_errors(design: Design, y, theta, names):
    """Approximate standard errors of the parameters in `names` from the inverse penalized Hessian."""
    Z, lam = design.Z, design.lam
    s = 2.0 * np.asarray(y, float) - 1.0
    t = s * (Z @ theta)
    _, ratio = _probit_terms(t)
    D = ratio * (t + ratio)  # d^2 (-log Phi(s z)) / dz^2
    H = (Z.T @ sp.diags(D) @ Z).toarray() + np.diag(lam)
    cols = np.concatenate([np.arange(design.n_params)[design.slices[n]] for n in names])
    rhs = np.zeros((design.n_params, len(cols)))
    rhs[cols, np.arange(len(cols))] = 1.0
    inv_cols = cho_solve(cho_factor(H, overwrite_a=True, check_finite=False), rhs, check_finite=False)
    se = np.sqrt(inv_cols[cols, np.arange(len(cols))])
    out, at = {}, 0
    for n in names:
        out[n] = se[at: at + design.widths[n]]
        at += design.widths[n]
    return out
