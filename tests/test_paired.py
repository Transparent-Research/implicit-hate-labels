import numpy as np

from ihl.paired import by_group, paired_rates, show


def test_counts_and_unweighted_rates():
    y = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    before = np.array([1, 1, 1, 0, 0, 0, 0, 1], dtype=float)   # 1 miss, 1 flag
    after = np.array([1, 0, 0, 0, 1, 0, 0, 1], dtype=float)    # 3 misses, 2 flags
    r = paired_rates(y, before, after, n_boot=200)
    assert (r["missed_before"], r["missed_after"], r["flagged_before"], r["flagged_after"]) == (1, 3, 1, 2)
    assert abs(r["miss_before"] - 0.25) < 1e-9 and abs(r["miss_after"] - 0.75) < 1e-9
    assert abs(r["miss_change"] - 0.5) < 1e-9 and abs(r["flag_change"] - 0.25) < 1e-9
    assert abs(r["miss_flip"] - 0.5) < 1e-9
    assert r["miss_change_lo"] <= r["miss_change"] <= r["miss_change_hi"]


def test_weights_move_the_rate_and_missing_pairs_drop():
    y = np.array([1, 1, 1])
    before = np.array([1, 1, 1], dtype=float)
    after = np.array([0, 1, np.nan])
    r = paired_rates(y, before, after, w=[3, 1, 1], n_boot=10)
    assert r["n_pairs"] == 2 and r["missed_after"] == 1
    assert abs(r["miss_after"] - 0.75) < 1e-9       # weight 3 of 4 on the missed item


def test_stratified_bootstrap_keeps_stratum_sizes():
    rng = np.random.default_rng(0)
    y = np.r_[np.ones(50, int), np.zeros(50, int)]
    before = np.r_[rng.random(50) < 0.9, rng.random(50) < 0.1].astype(float)
    after = np.r_[rng.random(50) < 0.6, rng.random(50) < 0.2].astype(float)
    r = paired_rates(y, before, after, strata=y, n_boot=500)
    assert r["miss_change"] > 0 and r["miss_change_lo"] < r["miss_change"] < r["miss_change_hi"]
    assert r["miss_change_hi"] - r["miss_change_lo"] < 0.6


def test_by_group_and_show():
    y = [1, 1, 0, 1]
    g = by_group(y, [1, 0, 1, 1], [0, 0, 0, np.nan], ["irony", "irony", "irony", "other"])
    assert g == {"irony": {"n": 2, "missed_before": 1, "missed_after": 2}}
    assert show(14, 746) == "14/746 . 1.88%" and show(0, 0) == "-"
