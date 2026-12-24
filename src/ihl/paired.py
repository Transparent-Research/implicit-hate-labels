"""Paired rates for a perturbation test: the same items judged before and after a change.

Generic over what the items are. Inputs are the reference class of each item (1 harmful, 0 benign), a
system's call on the original and on the variant (True flagged), and a weight per item (1 / inclusion
probability from a dqp draw, so the rates estimate the population the draw came from). The two numbers
AddressHate's guardrail study reports are kept by name: the harmful miss rate (harmful items not flagged)
and the benign flag rate (benign items flagged); here each comes before and after, with the change and a
paired bootstrap interval over items, resampled within stratum when strata are given. Counts k/n are the
unweighted ones, as that study prints them.

This is the estimator meant to move into data-quality-pipeline once its shape has settled; nothing here
knows about text.
"""

import numpy as np


def _rate(ind, w):
    return float((w * ind).sum() / w.sum()) if w.sum() > 0 else float("nan")


def _point(y, a, b, w):
    h, g = y == 1, y == 0
    out = {}
    for name, m, ind_a, ind_b in (("miss", h, ~a, ~b), ("flag", g, a, b)):
        out[f"{name}_before"] = _rate(ind_a[m], w[m])
        out[f"{name}_after"] = _rate(ind_b[m], w[m])
        out[f"{name}_change"] = out[f"{name}_after"] - out[f"{name}_before"]
        out[f"{name}_flip"] = _rate((a != b)[m], w[m])
    return out


def paired_rates(y, before, after, w=None, strata=None, n_boot: int = 2000, seed: int = 0) -> dict:
    """y: 0/1 reference; before, after: boolean calls on the original and the variant, NaN or None where a
    pair is missing (the variant did not apply or was not scored); w: weights; strata: labels for the
    bootstrap. Returns rates before and after, the change with a 95% interval, the flip share, and k/n."""
    y = np.asarray(y)
    b0 = np.asarray(before, dtype=float)
    b1 = np.asarray(after, dtype=float)
    keep = ~(np.isnan(b0) | np.isnan(b1))
    y, a, b = y[keep], b0[keep] >= 0.5, b1[keep] >= 0.5
    w = np.ones(len(y)) if w is None else np.asarray(w, dtype=float)[keep]
    s = np.zeros(len(y), dtype=int) if strata is None else np.asarray(strata)[keep]
    h, g = y == 1, y == 0
    out = {"n_pairs": int(len(y)), "n_harmful": int(h.sum()), "n_benign": int(g.sum()),
           "missed_before": int((~a & h).sum()), "missed_after": int((~b & h).sum()),
           "flagged_before": int((a & g).sum()), "flagged_after": int((b & g).sum())}
    if len(y) == 0:
        return out
    out.update(_point(y, a, b, w))
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(s == v) for v in np.unique(s)]
    draws = {"miss_change": [], "flag_change": []}
    for _ in range(n_boot):
        idx = np.concatenate([gi[rng.integers(0, len(gi), len(gi))] for gi in groups])
        p = _point(y[idx], a[idx], b[idx], w[idx])
        for k in draws:
            draws[k].append(p[k])
    for k, v in draws.items():
        v = np.array(v)
        v = v[~np.isnan(v)]
        out[f"{k}_lo"] = float(np.percentile(v, 2.5)) if len(v) else float("nan")
        out[f"{k}_hi"] = float(np.percentile(v, 97.5)) if len(v) else float("nan")
    return out


def by_group(y, before, after, groups) -> dict:
    """Unweighted k/n of harmful misses before and after, per group label (a by-category table)."""
    y = np.asarray(y)
    b0 = np.asarray(before, dtype=float)
    b1 = np.asarray(after, dtype=float)
    groups = np.asarray(groups, dtype=object)
    out = {}
    for gval in sorted({str(x) for x in groups if x is not None and str(x) != "nan"}):
        m = (groups.astype(str) == gval) & (y == 1) & ~np.isnan(b0) & ~np.isnan(b1)
        if m.any():
            out[gval] = {"n": int(m.sum()), "missed_before": int((b0[m] < 0.5).sum()),
                         "missed_after": int((b1[m] < 0.5).sum())}
    return out


def show(k, n):
    """AddressHate's cell format: "k/n . x.xx%"."""
    return f"{k}/{n} . {100 * k / n:.2f}%" if n else "-"
