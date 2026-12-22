import numpy as np
import scipy.sparse as sp
from scipy.stats import norm

from ihl import judge_pooled


def _one_hot(idx, n):
    return sp.csr_matrix((np.ones(len(idx)), (np.arange(len(idx)), idx)), shape=(len(idx), n))


def test_recovers_group_by_feature_interaction():
    """Comment effects, rater intercepts and a spectrum x feature interaction are all in the simulation; the
    fit recovers the interaction within its standard errors and leaves a zero interaction near zero."""
    rng = np.random.default_rng(0)
    n_c, n_r, d, per = 150, 300, 4, 40
    A = (rng.random((n_c, d)) < 0.4).astype(float)
    w, gamma = np.array([0.8, -0.6, 0.3, 0.0]), np.array([0.5, 0.0, -0.4, 0.0])
    c = rng.normal(0, 0.5, n_c)
    a = rng.normal(0, 0.4, n_r)
    score = rng.integers(-3, 4, n_r)
    comment = np.repeat(np.arange(n_c), per)
    rater = rng.integers(0, n_r, len(comment))
    z = A[comment] @ w - 0.3 + c[comment] + a[rater] + (score[rater, None] * A[comment]) @ gamma
    y = (rng.random(len(z)) < norm.cdf(z)).astype(float)

    design = judge_pooled.Design({
        "const": (sp.csr_matrix(np.ones((len(y), 1))), 0.0),
        "query": (sp.csr_matrix(A[comment]), 0.01),
        "comment": (_one_hot(comment, n_c), 1.0),
        "rater": (_one_hot(rater, n_r), 1.0),
        "spectrum": (sp.csr_matrix(score[rater, None] * A[comment]), 0.01),
    })
    theta = judge_pooled.fit(design, y)
    se = judge_pooled.standard_errors(design, y, theta, ["spectrum"])["spectrum"]
    g = design.block(theta, "spectrum")
    assert np.all(np.abs(g - gamma) < 3 * se), (g, gamma, se)
    assert abs(g[0] - 0.5) < 0.15 and abs(g[2] + 0.4) < 0.15 and abs(g[1]) < 0.1 and abs(g[3]) < 0.1
    assert np.corrcoef(design.block(theta, "comment"), c)[0, 1] > 0.7
    p = judge_pooled.predict(design, theta)
    assert np.allclose(p, norm.cdf(design.Z @ theta))

    # a warm start carries shared blocks across and zeroes the new one
    smaller = judge_pooled.Design({k: (design.Z[:, design.slices[k]], 1.0) for k in ("const", "query", "comment")})
    t0 = judge_pooled.warm_start(design, theta, smaller)
    assert np.allclose(t0[smaller.slices["query"]], design.block(theta, "query"))
    back = judge_pooled.warm_start(smaller, t0, design)
    assert np.all(back[design.slices["rater"]] == 0) and np.allclose(back[design.slices["comment"]], design.block(theta, "comment"))
