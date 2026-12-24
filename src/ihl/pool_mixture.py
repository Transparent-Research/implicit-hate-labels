"""A corpus's annotator pool as a mixture of rater types: type shares, a threshold shift, a shared comment term.

The rater types (ihl.judge_mixture) are fitted on MHS, where each rater is linked across comments: type t says yes
to comment i with probability Phi(eta_it), eta_it = w_t . x_i + b_t. A corpus that releases one label per post, the
majority of n workers drawn anonymously from its own pool, sees the types only through
pbar_i = sum_t pi_t Phi(eta_it + delta): a mixture of Bernoullis is a Bernoulli, so how far the types part on one
post leaves no trace in its label. What the labels carry is the pool's shares pi, through how pbar moves with the
graph from post to post, and a threshold shift delta for the corpus's own question.

Raters of one comment also agree more than independent draws would: the graph misses part of what makes a comment
read as hate. That is a shared comment term u_i ~ N(0, sigma^2) on the probit scale, under which a rater of type t
says yes with probability Phi((eta_it + delta) sqrt(1 + sigma^2) + u_i). Over u that is Phi(eta_it + delta), the
type's fitted query, so types fitted with ratings taken as independent stay as they are; the term only shapes how
votes on one comment go together. sigma is identified only where a comment has several linked raters (MHS, by
fit_sigma); left out, a majority of three looks more decisive than it is and pi absorbs the difference
(experiments/type_recovery.py).
"""

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import comb, logsumexp, ndtr
from scipy.stats import norm

# probabilists' Gauss-Hermite: E f(Z) = sum_g WEIGHTS[g] f(NODES[g]) for Z ~ N(0, 1)
NODES, WEIGHTS = np.polynomial.hermite_e.hermegauss(20)
WEIGHTS = WEIGHTS / WEIGHTS.sum()


def yes_given_u(eta, delta, sigma):
    """P(yes | u) for each row, type and quadrature node of u ~ N(0, sigma^2): (rows, K, nodes)."""
    return ndtr(((eta + delta) * np.sqrt(1 + sigma ** 2))[..., None] + sigma * NODES)


def vote_dist(eta, pi, delta=0.0, sigma=0.0, n=3):
    """P(k of n workers drawn from the pool say yes), k = 0..n, per post: (posts, n + 1)."""
    pb = np.einsum("ikg,k->ig", yes_given_u(eta, delta, sigma), pi)
    k = np.arange(n + 1)
    pmf = comb(n, k) * pb[..., None] ** k * (1 - pb[..., None]) ** (n - k)
    return np.einsum("igk,g->ik", pmf, WEIGHTS)


def majority(eta, pi, delta=0.0, sigma=0.0, n=3):
    """P(the majority of n workers says yes), n odd."""
    return vote_dist(eta, pi, delta, sigma, n)[:, n // 2 + 1:].sum(1)


def profile(eta, pi, delta=0.0, sigma=0.0, n=3):
    """The per-post reading: each type's P(yes), the pool's pbar, the distribution of yes votes among n workers and
    the majority's P(yes), and two parts of a worker's vote variance pbar (1 - pbar): the spread between types
    sum_t pi_t (P_t - pbar)^2, and the part two workers on the post share through u, Var_u(pbar(u)), which is
    their votes' covariance (divided by pbar (1 - pbar), their correlation)."""
    P = norm.cdf(eta + delta)
    pbar = P @ pi
    pb_u = np.einsum("ikg,k->ig", yes_given_u(eta, delta, sigma), pi)
    votes = vote_dist(eta, pi, delta, sigma, n)
    return {"P_type": P, "pbar": pbar, "between_type_var": ((P - pbar[:, None]) ** 2) @ pi,
            "shared_var": ((pb_u - pbar[:, None]) ** 2) @ WEIGHTS, "votes": votes,
            "majority": votes[:, n // 2 + 1:].sum(1)}


def fit(eta, z, sigma=0.0, *, shift=True, link="majority", n=3, pi=None, starts=3, seed=0):
    """Pool shares pi and shift delta maximizing the likelihood of labels z (1 = the majority of n said yes), the
    types' predictors eta (posts x K) and sigma held fixed. link "plain" takes the label as one worker's vote,
    P(z = 1) = pbar. pi given: held fixed, and delta alone is fitted. Returns {"pi", "delta", "nll"}, nll per post."""
    K = eta.shape[1]
    free_pi = pi is None
    s, m = np.sqrt(1 + sigma ** 2), n // 2 + 1

    def unpack(th):
        if free_pi:
            a = np.concatenate([[0.0], th[:K - 1]])
            p = np.exp(a - logsumexp(a))
        else:
            p = np.asarray(pi)
        return p, (th[-1] if shift else 0.0)

    def loss(th):
        p, d = unpack(th)
        if link == "majority":
            A = ((eta + d) * s)[..., None] + sigma * NODES
            C = ndtr(A)
            pb = np.einsum("ikg,k->ig", C, p)
            q = sum(comb(n, k) * pb ** k * (1 - pb) ** (n - k) for k in range(m, n + 1)) @ WEIGHTS
            dq_dpb = WEIGHTS * n * comb(n - 1, m - 1) * pb ** (m - 1) * (1 - pb) ** (n - m)  # d P(k >= m) / d p
            dq_dpi = np.einsum("ig,ikg->ik", dq_dpb, C)
            dq_dd = s * np.einsum("ig,ikg,k->i", dq_dpb, np.exp(-A * A / 2) / np.sqrt(2 * np.pi), p)
        else:
            dq_dpi = ndtr(eta + d)
            q = dq_dpi @ p
            dq_dd = norm.pdf(eta + d) @ p
        q = np.clip(q, 1e-9, 1 - 1e-9)
        dl_dq = -(z / q - (1 - z) / (1 - q)) / len(z)
        g = []
        if free_pi:
            g_pi = dl_dq @ dq_dpi
            g.append((p * (g_pi - p @ g_pi))[1:])  # through the softmax, first logit fixed at 0
        if shift:
            g.append([dl_dq @ dq_dd])
        return -(z * np.log(q) + (1 - z) * np.log(1 - q)).mean(), np.concatenate(g) if g else np.zeros(0)

    dim = (K - 1) * free_pi + shift
    if dim == 0:
        return {"pi": np.asarray(pi), "delta": 0.0, "nll": float(loss(np.zeros(0))[0])}
    rng = np.random.default_rng(seed)
    x0s = [np.zeros(dim)] + [rng.normal(0, 1, dim) for _ in range(starts - 1)]
    best = min((minimize(loss, x0, jac=True, method="L-BFGS-B") for x0 in x0s), key=lambda r: r.fun)
    p, d = unpack(best.x)
    return {"pi": p, "delta": float(d), "nll": float(best.fun)}


def sigma_nll(eta, y, comment, Q, sigma, delta=0.0):
    """Negative log-likelihood per comment of the votes y on each comment (comment: 0..C-1 per row), each row's type
    marginalized over its rater's posterior Q (rows x K): P(a comment's votes) = E_u prod_j sum_t Q_jt P_t(v_j | u)."""
    P = yes_given_u(eta, delta, sigma)
    lik = np.einsum("rk,rkg->rg", Q, np.where(y[:, None, None] == 1, P, 1 - P))
    S = np.zeros((comment.max() + 1, len(NODES)))
    np.add.at(S, comment, np.log(np.clip(lik, 1e-300, None)))
    return float(-logsumexp(S + np.log(WEIGHTS), axis=1).mean())


def fit_sigma(eta, y, comment, Q, delta=0.0, bounds=(0.0, 3.0)):
    """sigma maximizing sigma_nll; comments with one vote carry nothing about it. Returns (sigma, nll per comment)."""
    _, comment = np.unique(comment, return_inverse=True)
    r = minimize_scalar(lambda sg: sigma_nll(eta, y, comment, Q, sg, delta), bounds=bounds, method="bounded")
    return float(r.x), float(r.fun)


def simulate(eta, pi, delta, sigma, rng, n=3):
    """Majority labels of n workers per post, each of a type drawn from pi, all sharing the post's u."""
    t = rng.choice(len(pi), (len(eta), n), p=pi)
    u = rng.normal(0, sigma, (len(eta), 1))
    p = norm.cdf(np.take_along_axis(eta + delta, t, 1) * np.sqrt(1 + sigma ** 2) + u)
    return ((rng.random(p.shape) < p).sum(1) > n // 2).astype(float)
