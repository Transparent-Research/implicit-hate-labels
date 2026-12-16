import itertools

import torch

from ihl import heads
from ihl.raters import RaterNet, comment_terms


def test_beta_zero_matches_grouped_heads_and_brute_force():
    """With beta = 0 the per-rater NLL equals ihl.heads' vote NLL; with beta != 0, P(split) and pairwise
    disagreement match enumeration over every vote pattern."""
    torch.manual_seed(0)
    X = torch.randn(2, 8, dtype=torch.float64)
    rc = torch.tensor([0, 0, 0, 1, 1, 1, 1])
    y = torch.tensor([1.0, 0, 1, 0, 0, 1, 0], dtype=torch.float64)
    s = torch.randn(7, dtype=torch.float64)
    for kind in ("soft", "probit"):
        model = RaterNet(8, kind).double().eval()
        with torch.no_grad():
            nll, _, _ = comment_terms(model, X, rc, y, s, torch.arange(2))
            raw = model(X)
            k, m = torch.tensor([2.0, 1.0], dtype=torch.float64), torch.tensor([3.0, 4.0], dtype=torch.float64)
            ref = heads.vote_nll(kind, raw, k, m) / m
            assert torch.allclose(nll, ref, atol=1e-8), kind

            model.beta.fill_(0.7)
            nll, p_split, D = comment_terms(model, X, rc, y, s, torch.arange(2))
            for c, idx in ((0, [0, 1, 2]), (1, [3, 4, 5, 6])):
                tot = split = pair = 0.0
                mm = len(idx)
                for pattern in itertools.product([0.0, 1.0], repeat=mm):
                    yy = torch.tensor(pattern, dtype=torch.float64)
                    pr = torch.exp(-comment_terms(model, X, torch.zeros(mm, dtype=torch.long), yy, s[idx],
                                                  torch.tensor([c]))[0] * mm).item()
                    kk = sum(pattern)
                    tot += pr
                    split += pr * (0 < kk < mm)
                    pair += pr * 2 * kk * (mm - kk) / (mm * (mm - 1))
                assert abs(tot - 1) < 1e-6 and abs(split - p_split[c].item()) < 1e-6, kind
                assert abs(pair - D[c].item()) < 1e-6, kind
