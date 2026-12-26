"""ihl.edgeset: edge structure, the encoder's shapes and padding, context at initialization, and the encoder inside
ihl.joint's utility."""

import numpy as np
import torch

from ihl.edgeset import N_CAT, STRUCT, EdgeEncoder, EdgeSetProbit, struct_matrix
from ihl.joint import JointModel


def toy_batch(B=5, E=4, d_rel=8, d_x=3, n_nodes=6, n_canon=5, n_family=3, seed=0):
    g = torch.Generator().manual_seed(seed)
    mask = torch.zeros(B, E)
    for b, n in enumerate([4, 2, 1, 0, 3][:B]):
        mask[b, :n] = 1
    struct = torch.zeros(B, E, E, dtype=torch.long)
    struct[:, torch.arange(E), torch.arange(E)] = STRUCT.index("self")
    return {"node": torch.randint(1, n_nodes + 1, (B, E), generator=g) * mask.long(), "relv": torch.randn(B, E, d_rel, generator=g),
            "rel": torch.randint(0, 7, (B, E), generator=g), "canon": torch.randint(0, n_canon + 1, (B, E), generator=g),
            "family": torch.randint(0, n_family + 1, (B, E), generator=g), "cat": torch.rand(B, E, N_CAT, generator=g),
            "struct": struct, "mask": mask, "x": torch.randn(B, d_x, generator=g)}


def encoder(**kw):
    torch.manual_seed(0)
    return EdgeEncoder(n_nodes=6, d_rel=8, n_canon=5, n_family=3, d_h=8, heads=2, d_x=3, dropout=0.0, **kw)


def run(enc, b):
    return enc(b["node"], b["relv"], b["canon"], b["family"], b["cat"], b["struct"], b["mask"], b["x"], rel_idx=b["rel"])


def test_struct_matrix():
    s = struct_matrix(["author", "author", "quoted"], ["jews", "quoted", "jews"])
    name = {i: n for i, n in enumerate(STRUCT)}
    assert [name[v] for v in np.diag(s)] == ["self"] * 3
    assert name[s[0, 1]] == "same_source"
    assert name[s[1, 2]] == "target_is_source" and name[s[2, 1]] == "source_is_target"
    assert name[s[0, 2]] == "same_target"


def test_shapes_and_no_nan_for_every_configuration():
    b = toy_batch()
    for kw in ({}, {"use_canon": True}, {"use_canon": True, "bilinear": 4}, {"context": 2}, {"use_canon": True, "bilinear": 4, "context": 2},
               {"use_node": False, "use_phrase": False}):
        h = run(encoder(**kw), b)
        assert h.shape == (5, 4, 8) and torch.isfinite(h).all(), kw   # post 3 has no edge


def test_context_starts_as_the_independent_encoder_up_to_the_final_norm():
    b = toy_batch()
    ctx, plain = encoder(context=2), encoder()
    ctx.load_state_dict(plain.state_dict(), strict=False)   # the shared parts; the attention's output projections start at 0
    with torch.no_grad():
        h_ctx, h0 = run(ctx, b), run(plain, b)
        assert torch.allclose(h_ctx, ctx.norm(h0), atol=1e-5)


def test_padding_edges_carry_no_weight_and_the_read_trains():
    b = toy_batch()
    model = EdgeSetProbit(encoder(use_canon=True, context=1), d_x=3, d_h=8, x_hidden=4)
    out = model(b)
    assert torch.all(out["w"][b["mask"] == 0] == 0)
    out["u"].sum().backward()
    assert model.encoder.cat.weight.grad is not None


def test_a_phrase_encoder_reads_the_rows():
    class Rows(torch.nn.Module):   # stands in for ihl.edgeset.PhraseEncoder
        def __init__(self):
            super().__init__()
            self.table = torch.nn.Embedding(7, 8)

        def forward(self, idx):
            return self.table(idx)

    b = toy_batch()
    enc = encoder(phrase_encoder=Rows())
    h = run(enc, {**b, "relv": None})
    assert h.shape == (5, 4, 8)
    try:
        enc(b["node"], None, b["canon"], b["family"], b["cat"], b["struct"], b["mask"], b["x"])
        raise AssertionError("expected a ValueError without rel_idx")
    except ValueError:
        pass


def test_joint_utility_with_an_encoder_matches_per_comment_encoding():
    b = toy_batch()
    enc = encoder(use_canon=True, context=1)
    model = JointModel(n_nodes=1, d_rel=1, n_cat=1, d_x=3, n_raters=4, d_demog=2, item_levels=[3, 5], hate_item=0, d_h=8, d_z=1, encoder=enc)
    model.eval()
    data = {"x": b["x"], "demog": torch.zeros(4, 2), "text": None,
            "es": {"node": b["node"], "rel": b["rel"], "Z": torch.randn(7, 8), "canon": b["canon"], "family": b["family"], "cat": b["cat"],
                   "struct": b["struct"], "mask": b["mask"]}}
    ci = torch.tensor([2, 0, 2, 4, 0, 1])
    ri = torch.tensor([0, 1, 2, 3, 0, 1])
    with torch.no_grad():
        u = model.utility(ci, ri, data)
        one = torch.stack([model.utility(ci[k: k + 1], ri[k: k + 1], data)[0] for k in range(len(ci))])
    assert torch.allclose(u, one, atol=1e-5)
