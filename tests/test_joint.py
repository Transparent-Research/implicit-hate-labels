"""ihl.joint: the ordered probit, the utility and its broadcast grid, and the rater sampler on a toy problem."""

import torch

from ihl.joint import JointModel, cuts_from, ordered_logp, sample_raters


def toy(n_c=6, n_r=5, e_max=3, seed=0):
    g = torch.Generator().manual_seed(seed)
    data = {"x": torch.randn(n_c, 4, generator=g), "edge_node": torch.randint(0, 4, (n_c, e_max), generator=g),
            "edge_rel": torch.randint(0, 7, (n_c, e_max), generator=g), "edge_cat": torch.rand(n_c, e_max, 6, generator=g),
            "rel": torch.randn(7, 8, generator=g), "demog": (torch.rand(n_r, 3, generator=g) > 0.5).float(), "text": None}
    model = JointModel(n_nodes=3, d_rel=8, n_cat=6, d_x=4, n_raters=n_r, d_demog=3, item_levels=[3, 5], hate_item=0, d_h=5, d_z=2)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.3 * torch.randn(p.shape, generator=g))
    return model, data


def test_ordered_probit_is_a_distribution():
    cuts = cuts_from(torch.tensor([-0.4, 0.1, -1.0, 0.5]))
    assert torch.all(cuts[1:] > cuts[:-1])
    lp = ordered_logp(torch.linspace(-5, 5, 11), cuts)
    assert torch.allclose(lp.exp().sum(1), torch.ones(11), atol=1e-5)


def test_grid_matches_per_rating_utility():
    model, data = toy()
    model.eval()
    cc, rr = torch.arange(6), torch.arange(5)
    with torch.no_grad():
        grid = model.utility_grid(cc, model.rater_z(rr, data["demog"]), model.rater_b(rr, data["demog"]), data)
        direct = model.utility(cc.repeat_interleave(5), rr.repeat(6), data).view(6, 5)
    assert torch.allclose(grid, direct, atol=1e-5)


def test_padding_edges_do_not_count():
    model, data = toy()
    model.eval()
    ci, ri = torch.tensor([0]), torch.tensor([0])
    data2 = {**data, "edge_node": data["edge_node"].clone(), "edge_rel": data["edge_rel"].clone(), "edge_cat": data["edge_cat"].clone()}
    data2["edge_node"][0] = 0                       # every edge of comment 0 padded
    data2["edge_cat"][0] = torch.rand(3, 6)         # whatever the padded slots hold
    data2["edge_rel"][0] = torch.tensor([1, 2, 3])
    data3 = {**data2, "edge_cat": data2["edge_cat"].clone()}
    data3["edge_cat"][0] = torch.rand(3, 6)
    with torch.no_grad():
        assert torch.allclose(model.utility(ci, ri, data2), model.utility(ci, ri, data3))


def test_sampler_returns_samples_and_moves():
    model, data = toy()
    ci = torch.arange(6).repeat_interleave(5)
    ri = torch.arange(5).repeat(6)
    items = torch.stack([torch.randint(0, 3, (30,)), torch.randint(0, 5, (30,))], 1)
    ez, eb, acc = sample_raters(model, data, ci, ri, items, torch.tensor([1.0, 0.5]), lam_z=1.0, lam_b=1.0, steps=60, burn=20, thin=4,
                                seed=0, log_every=0)
    assert ez.shape == (10, 5, 2) and eb.shape == (10, 5)
    assert 0.0 < acc < 1.0
    assert ez.std(0).mean() > 0


def test_comment_effect_scores_votes_together():
    from ihl.joint import JointModel
    _, data = toy()
    torch.manual_seed(0)
    model = JointModel(n_nodes=3, d_rel=8, n_cat=6, d_x=4, n_raters=5, d_demog=3, item_levels=[5], hate_item=0, d_h=5, d_z=1,
                       yes_from=2, comment_effect="global")
    model.eval()
    with torch.no_grad():
        model.s_raw.fill_(0.5)
        ci, ri = torch.arange(6).repeat_interleave(5), torch.arange(5).repeat(6)
        items = torch.randint(0, 5, (30, 1))
        u = model.utility(ci, ri, data)
        s = model.comment_s(ci, data)
        g = model.grouped(u, s, items, torch.ones(1), ci, 6)
        # the marginal P(yes) is the average over the draw, and agrees with p_yes(u, s)
        assert torch.allclose(g["p_yes"], model.p_yes(u, s), atol=1e-5)
        # P(yes) for a cut at 2 of 5 levels, with no draw, is the sum of the top three level probabilities
        assert torch.allclose(model.p_yes(u), model.item_logp(u, 0)[:, 2:].exp().sum(1), atol=1e-6)
        # unanimous votes are likelier together than apart when the comment carries a shared draw
        same = torch.full((30, 1), 4)
        joint = model.grouped(u, s, same, torch.ones(1), ci, 6)["vote"]
        alone = -torch.zeros(6).index_add_(0, ci, torch.log(model.p_yes(u, s)))
        assert torch.all(joint < alone)
        # without a comment effect the joint score is the sum of the per-rating scores
        model.comment_effect = "none"
        g0 = model.grouped(u, model.comment_s(ci, data), items, torch.ones(1), ci, 6)
        _, vote = model.nll(u, items, torch.ones(1))
        assert torch.allclose(g0["vote"], torch.zeros(6).index_add_(0, ci, vote), atol=1e-5)


def test_checkpoint_restores_its_fitted_configuration(tmp_path, monkeypatch):
    """A loader rebuilds a saved model with the configuration it was fitted with, not the defaults: a D3CODE fit
    with lam_b 1 must not come back with the MHS default of 10 (the rater sampler reads the prior)."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
    import joint_rater_edges as J

    model, data = toy()
    cfg = {**J.DEFAULTS, "lam_b": 1.0, "d_z": 2}
    path = tmp_path / "rater_scalar_seed0.pt"
    J.save_checkpoint(model, cfg, path)
    built = []
    monkeypatch.setattr(J, "build", lambda c, d, device: built.append(c) or toy(seed=1)[0])
    loaded, got, _ = J.load_checkpoint(path, data, "cpu")
    assert got["lam_b"] == 1.0 and built[0]["lam_b"] == 1.0
    for a, b in zip(model.state_dict().values(), loaded.state_dict().values()):
        assert torch.equal(a, b)
    path.with_suffix(".cfg.json").unlink()
    try:
        J.load_checkpoint(path, data, "cpu")
        raise AssertionError("a checkpoint without its configuration must not load from the defaults")
    except FileNotFoundError:
        pass


def test_group_term_matches_between_utility_and_grid():
    """A rater term per target group enters the per-rating utility and the broadcast grid identically, and is zero
    for nodes outside any group."""
    model, data = toy()
    g = torch.Generator().manual_seed(1)
    model2 = JointModel(n_nodes=3, d_rel=8, n_cat=6, d_x=4, n_raters=5, d_demog=3, item_levels=[3, 5], hate_item=0, d_h=5, d_z=2, n_groups=2)
    model2.load_state_dict({**model2.state_dict(), **{k: v for k, v in model.state_dict().items() if k in model2.state_dict()}})
    with torch.no_grad():
        model2.eps_g.copy_(0.5 * torch.randn(5, 3, generator=g))
    data = {**data, "node_group": torch.tensor([0, 1, 0, 2])}      # node 0 is the pad; nodes 1 and 3 belong to groups
    model2.eval()
    cc, rr = torch.arange(6), torch.arange(5)
    with torch.no_grad():
        z = model2.rater_z(rr, data["demog"])
        b = model2.rater_b(rr, data["demog"])
        grid = model2.utility_grid(cc, z, b, data)
        ci, ri = cc.repeat_interleave(5), rr.repeat(6)
        u = model2.utility(ci, ri, data).view(6, 5)
    assert torch.allclose(grid, u, atol=1e-5)
    with torch.no_grad():
        model2.eps_g.zero_()
        u0 = model2.utility(ci, ri, data).view(6, 5)
        u_plain = model.utility(ci, ri, data).view(6, 5)
    assert torch.allclose(u0, u_plain, atol=1e-5)


def test_additive_group_term_matches_between_utility_and_grid():
    model3 = JointModel(n_nodes=3, d_rel=8, n_cat=6, d_x=4, n_raters=5, d_demog=3, item_levels=[3, 5], hate_item=0, d_h=5, d_z=2,
                        n_groups=2, group_demog=True, group_mode="additive")
    g = torch.Generator().manual_seed(2)
    with torch.no_grad():
        for p in model3.parameters():
            p.add_(0.3 * torch.randn(p.shape, generator=g))
    _, data = toy()
    data = {**data, "node_group": torch.tensor([0, 1, 0, 2])}
    model3.eval()
    cc, rr = torch.arange(6), torch.arange(5)
    with torch.no_grad():
        z, b = model3.rater_z(rr, data["demog"]), model3.rater_b(rr, data["demog"])
        grid = model3.utility_grid(cc, z, b, data)
        u = model3.utility(cc.repeat_interleave(5), rr.repeat(6), data).view(6, 5)
        sub = torch.tensor([1, 3])
        grid_sub = model3.utility_grid(cc, z[sub], b[sub], data, ri=sub)
    assert torch.allclose(grid, u, atol=1e-5)
    assert torch.allclose(grid_sub, grid[:, sub], atol=1e-5)


def test_init_cuts_matches_level_frequencies():
    model, _ = toy()
    counts = [[10, 70, 20], [5, 10, 60, 20, 5]]
    model.init_cuts(counts)
    for k, n in enumerate(counts):
        p = ordered_logp(torch.zeros(1), cuts_from(model.theta[k])).exp()[0]
        f = (torch.tensor(n, dtype=torch.float32) + 0.5)
        assert torch.allclose(p, f / f.sum(), atol=2e-3)
