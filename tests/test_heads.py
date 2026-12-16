import torch

from ihl.heads import KINDS, OUT_DIM, predict, vote_nll


def _brute(kind, raw, m):
    """P(k | m) for k = 0..m by normalizing exp(-vote_nll) times the binomial coefficient."""
    ks = torch.arange(m + 1, dtype=torch.float64)
    comb = torch.lgamma(torch.tensor(m + 1.0)) - torch.lgamma(ks + 1) - torch.lgamma(m - ks + 1)
    r = raw.expand(m + 1, -1)
    return torch.exp(comb - vote_nll(kind, r, ks, torch.full_like(ks, m)))


def test_vote_distribution_sums_to_one_and_matches_predict():
    torch.manual_seed(0)
    for kind in KINDS:
        raw = torch.randn(1, OUT_DIM[kind], dtype=torch.float64)
        for m in (1, 3, 7):
            pk = _brute(kind, raw, m)
            assert abs(pk.sum().item() - 1) < 1e-6, kind
            ks = torch.arange(m + 1, dtype=torch.float64)
            pred = predict(kind, raw, torch.tensor([float(m)], dtype=torch.float64))
            assert abs((pk * ks / m).sum() - pred["Ep"]).item() < 1e-6, kind
            assert abs((1 - pk[0] - pk[-1]) - pred["P_split"]).item() < 1e-6, kind
            if m >= 2:  # observed pairwise disagreement 2k(m-k)/(m(m-1)) is unbiased for D
                d = (pk * 2 * ks * (m - ks) / (m * (m - 1))).sum()
                assert abs(d - pred["D"]).item() < 1e-6, kind
