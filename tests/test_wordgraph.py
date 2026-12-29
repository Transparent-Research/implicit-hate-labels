"""ihl.wordgraph: token gathering, the parser's outputs and padding, the weak-alignment loss (finite, trainable, a
comment without edges), and the parser inside ihl.joint's utility."""

import torch

from ihl.joint import JointModel
from ihl.wordgraph import WordGraphParser, gather_tokens


def toy(seed=0, d_in=16, n_nodes=6, n_phr=10, d_rel=8, E=3, L_max=8):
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
    parser = WordGraphParser(d_in=d_in, node_init=torch.randn(n_nodes, 12, generator=g), d=16, layers=1, heads=2, d_rel=d_rel, d_h=8, dropout=0.0)
    return parser, wg


def test_gather_tokens_pads_and_matches_the_flat_table():
    _, wg = toy()
    cu = torch.tensor([2, 0])
    H, lens = gather_tokens(wg, cu)
    assert H.shape == (2, 5, 16) and lens.tolist() == [1, 5]
    assert torch.equal(H[0, 0], wg["H"][wg["start"][2]].float()) and torch.all(H[0, 1:] == 0)
    assert torch.equal(H[1], wg["H"][:5].float())


def test_outputs_have_slots_and_padding_carries_no_gate():
    parser, wg = toy()
    parser.eval()
    cu = torch.arange(4)
    out = parser(*gather_tokens(wg, cu))
    P = 5 + parser.n_types
    assert out["link"].shape == (4, P, 6) and out["arc"].shape == (4, P, P)
    h, gate = parser.edge_features(out)
    assert h.shape == (4, P, 8) and torch.isfinite(h).all()
    assert torch.all(gate[2, 1:5] == 0) and torch.all(gate[2, 5:] > 0)   # comment 2 has one token, then the slots


def test_graph_loss_is_finite_and_trains():
    parser, wg = toy()
    cu = torch.arange(4)
    opt = torch.optim.Adam(parser.parameters(), lr=1e-2)
    losses = []
    for _ in range(40):
        loss, st = parser.graph_loss(cu, parser(*gather_tokens(wg, cu)), wg)
        assert torch.isfinite(loss) and st["n_edges"] == 6
        opt.zero_grad(); loss.backward(); opt.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0] - 1.0
    assert 0.0 <= st["slot_share"] <= 1.0


def test_a_batch_without_edges_scores_node_absence_only():
    parser, wg = toy()
    cu = torch.tensor([2])
    loss, st = parser.graph_loss(cu, parser(*gather_tokens(wg, cu)), wg)
    assert torch.isfinite(loss) and "edge_loss" not in st


def test_joint_utility_with_the_parser_and_its_loss():
    parser, wg = toy()
    model = JointModel(n_nodes=1, d_rel=1, n_cat=1, d_x=1, n_raters=3, d_demog=2, item_levels=[3, 5], hate_item=0, d_h=8, d_z=1, encoder=parser)
    data = {"x": torch.zeros(4, 1), "demog": torch.zeros(3, 2), "text": None, "wg": wg}
    ci, ri = torch.tensor([3, 0, 3, 1, 2]), torch.tensor([0, 1, 2, 0, 1])
    model.eval()
    with torch.no_grad():
        u = model.utility(ci, ri, data)
        one = torch.stack([model.utility(ci[k: k + 1], ri[k: k + 1], data)[0] for k in range(len(ci))])
    assert torch.allclose(u, one, atol=1e-5)
    model.train()
    u = model.utility(ci, ri, data)
    loss = u.sum() + parser.aux_loss(data)
    loss.backward()
    assert parser.topic.weight.grad is not None and parser.last is None


def test_chunked_evaluation_matches_one_batch():
    parser, wg = toy()
    parser.eval()
    cu = torch.arange(4)
    with torch.no_grad():
        h1, g1 = parser.encode(cu, {"wg": wg})
        h2, g2 = parser.encode(cu, {"wg": wg}, chunk=2)
    # per comment, the gated sum over positions is what the joint model reads: equal however the batch is chunked
    w = torch.randn(8)
    assert torch.allclose((g1 * (h1 @ w)).sum(1), (g2 * (h2 @ w)).sum(1), atol=1e-4)
