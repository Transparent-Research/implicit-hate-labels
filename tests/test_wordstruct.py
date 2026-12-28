"""ihl.wordstruct: the matrix-tree and inside algorithms against brute-force enumeration, Viterbi against the best
enumerated tree, and both parsers inside the weak-alignment loss and ihl.joint's utility."""

import itertools

import numpy as np
import torch

from ihl.joint import JointModel
from ihl.wordgraph import gather_tokens
from ihl.wordstruct import LABELS, ChartParser, TreeParser, cky_inside, cky_marginals, cky_viterbi, matrix_tree


def trees(n):
    """Every multi-root dependency tree over n words, as head lists (-1 the root)."""
    for heads in itertools.product(range(-1, n), repeat=n):
        if any(h == d for d, h in enumerate(heads)):
            continue
        ok = True
        for d in range(n):
            seen, x = set(), d
            while x != -1 and ok:
                if x in seen:
                    ok = False
                seen.add(x)
                x = heads[x]
        if ok:
            yield heads


def test_matrix_tree_matches_enumeration_and_pads():
    g = torch.Generator().manual_seed(0)
    n = 4
    s, r = torch.randn(1, n, n, generator=g), torch.randn(1, n, generator=g)
    Z, mu, mr = 0.0, np.zeros((n, n)), np.zeros(n)
    for heads in trees(n):
        w = np.exp(sum(r[0, d].item() if h < 0 else s[0, h, d].item() for d, h in enumerate(heads)))
        Z += w
        for d, h in enumerate(heads):
            if h < 0:
                mr[d] += w
            else:
                mu[h, d] += w
    m, m_root, logz = matrix_tree(s, r, torch.tensor([n]))
    assert abs(logz.item() - np.log(Z)) < 1e-4
    assert np.allclose(m[0].numpy(), mu / Z, atol=1e-5) and np.allclose(m_root[0].numpy(), mr / Z, atol=1e-5)
    # padding: the first 3 words of a 4-word table score as a 3-word comment
    m3, r3, z3 = matrix_tree(s[:, :3, :3], r[:, :3], torch.tensor([3]))
    mp, rp, zp = matrix_tree(s, r, torch.tensor([3]))
    assert torch.allclose(zp, z3, atol=1e-5) and torch.allclose(mp[0, :3, :3], m3[0], atol=1e-5) and mp[0, 3].abs().sum() == 0
    assert torch.allclose(mp[0].sum(0)[:3] + rp[0, :3], torch.ones(3), atol=1e-5)



def test_matrix_tree_survives_a_sharp_cycle():
    # two words that each want the other as head and a root score far below: singular in float64 without the floor
    s = torch.tensor([[[0.0, 80.0, 0.0], [80.0, 0.0, 0.0], [0.0, 0.0, 0.0]]])
    r = torch.tensor([[0.0, 0.0, 75.0]])
    m, m_root, logz = matrix_tree(s, r, torch.tensor([3]))
    assert torch.isfinite(m).all() and torch.isfinite(logz).all()
    assert torch.allclose(m[0].sum(0) + m_root[0], torch.ones(3), atol=1e-4)
    assert m[0, 1, 0] + m[0, 0, 1] > 0.99 and m_root[0, 2] > 0.99

def labeled_trees(i, j, L, rules):
    """(score function, spans) of every binary labeled tree over words i..j."""
    for a in range(L):
        if i == j:
            yield a, [(i, j, a)], 0.0
            continue
        for k in range(i, j):
            for lb, ls, lr in labeled_trees(i, k, L, rules):
                for rb, rs, rr in labeled_trees(k + 1, j, L, rules):
                    yield a, [(i, j, a)] + ls + rs, lr + rr + rules[a, lb, rb]


def test_inside_and_viterbi_match_enumeration():
    g = torch.Generator().manual_seed(1)
    n, L = 4, 3
    S = torch.randn(1, n, n, L, generator=g)
    rules = torch.randn(L, L, L, generator=g)
    rules[0, 1, 2] = -1e4
    root = torch.randn(L, generator=g)
    Z, mu, best, best_spans = 0.0, np.zeros((n, n, L)), -np.inf, None
    for a, spans, rs in labeled_trees(0, n - 1, L, rules.numpy()):
        sc = rs + root[a].item() + sum(S[0, i, j, b].item() for i, j, b in spans)
        Z += np.exp(sc)
        for i, j, b in spans:
            mu[i, j, b] += np.exp(sc)
        if sc > best:
            best, best_spans = sc, sorted(spans)
    assert abs(cky_inside(S, torch.tensor([n]), rules, root).item() - np.log(Z)) < 1e-4
    m = cky_marginals(S, torch.tensor([n]), rules, root, create_graph=False)
    assert np.allclose(m[0].numpy(), mu / Z, atol=1e-5)

    def spans_of(t):
        lab, i, j, ch = t
        return [(i, j, LABELS.index(lab))] + [s for c in ch for s in spans_of(c)]
    assert sorted(spans_of(cky_viterbi(S[0].numpy(), rules.numpy(), root.numpy()))) == best_spans


def test_bucketed_marginals_match_one_by_one_and_keep_the_graph():
    g = torch.Generator().manual_seed(2)
    n, L = 12, 3
    S = torch.randn(3, n, n, L, generator=g, requires_grad=True)
    rules, root = torch.randn(L, L, L, generator=g), torch.zeros(L)
    lens = torch.tensor([12, 5, 9])
    m = cky_marginals(S, lens, rules, root, create_graph=True)
    for b in range(3):
        one = cky_marginals(S[b: b + 1, : lens[b], : lens[b]], lens[b: b + 1], rules, root, create_graph=False)
        assert torch.allclose(m[b, : lens[b], : lens[b]], one[0], atol=1e-5)
    m[..., 0].sum().backward()
    assert S.grad is not None and torch.isfinite(S.grad).all()


def toy(cls, seed=0, d_in=16, n_nodes=6, n_phr=10, d_rel=8, E=3, L_max=8):
    g = torch.Generator().manual_seed(seed)
    lens = torch.tensor([5, 3, 1, 4])
    start = torch.cat([torch.zeros(1, dtype=torch.long), torch.cumsum(lens, 0)[:-1]])
    n = len(lens)
    emask = torch.tensor([[1, 1, 0], [1, 0, 0], [0, 0, 0], [1, 1, 1]], dtype=torch.float32)
    wg = {"H": torch.randn(int(lens.sum()), d_in, generator=g).half(), "start": start, "len": lens,
          "node": torch.randint(1, n_nodes + 1, (n, E), generator=g) * emask.long(), "rel": torch.randint(0, n_phr, (n, E), generator=g),
          "val": torch.randint(0, 3, (n, E), generator=g), "car": torch.randint(0, 4, (n, E), generator=g), "emask": emask,
          "lex_t": (torch.rand(n, E, L_max, generator=g) > 0.7).to(torch.uint8), "lex_r": (torch.rand(n, E, L_max, generator=g) > 0.7).to(torch.uint8),
          "Z": torch.nn.functional.normalize(torch.randn(n_phr, d_rel, generator=g), dim=-1)}
    torch.manual_seed(seed)
    parser = cls(d_in=d_in, node_init=torch.randn(n_nodes, 12, generator=g), d=16, layers=1, heads=2, d_rel=d_rel, d_h=8, dropout=0.0)
    return parser, wg


def test_structured_parsers_train_decode_and_feed_the_joint_model():
    for cls in (TreeParser, ChartParser):
        parser, wg = toy(cls)
        cu = torch.arange(4)
        opt = torch.optim.Adam(parser.parameters(), lr=1e-2)
        losses = []
        for _ in range(30):
            loss, st = parser.graph_loss(cu, parser(*gather_tokens(wg, cu)), wg)
            assert torch.isfinite(loss), cls
            opt.zero_grad(); loss.backward(); opt.step()
            losses.append(loss.item())
        assert losses[-1] < losses[0] - 1.0, cls
        parser.eval()
        with torch.no_grad():
            out = parser(*gather_tokens(wg, cu))
            h1, g1 = parser.encode(cu, {"wg": wg})
            h2, g2 = parser.encode(cu, {"wg": wg}, chunk=1)
        w = torch.randn(8)
        assert torch.allclose((g1 * (h1 @ w)).sum(1), (g2 * (h2 @ w)).sum(1), atol=1e-4), cls
        t = parser.decode(out, 0, 5)
        assert t is not None
        model = JointModel(n_nodes=1, d_rel=1, n_cat=1, d_x=1, n_raters=3, d_demog=2, item_levels=[3, 5], hate_item=0, d_h=8, d_z=1, encoder=parser)
        model.train()
        u = model.utility(torch.tensor([3, 0, 1]), torch.tensor([0, 1, 2]), {"x": torch.zeros(4, 1), "demog": torch.zeros(3, 2), "text": None, "wg": wg})
        (u.sum() + parser.aux_loss({"wg": wg})).backward()
        assert all(torch.isfinite(p.grad).all() for p in parser.parameters() if p.grad is not None), cls
