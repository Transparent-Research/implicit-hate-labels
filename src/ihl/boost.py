"""The heads' losses as XGBoost custom objectives: gradient boosting with the same likelihoods.

Comment level (`fit_comments`): one row per comment, the booster's margin is the head's raw output
(1 column for majority/soft, 2 for betabin/probit), and the per-row loss is ihl.heads.train_loss before
averaging. Gradients and the diagonal of the Hessian come from torch autograd on that loss. Each row's loss
depends only on its own margin, so the diagonal is exact; it can be negative for the two-parameter
likelihoods away from the optimum, so it is floored at HESS_MIN (XGBoost's leaf weight is -G / (H + lambda),
and lambda keeps small H finite).

Rating level (`fit_ratings`, probit only): one row per rating, so the margin (mu_ij, sigma_ij) can be any
tree function of comment and rater features. The comment's latent draw is shared by its raters,
u_ij = mu_ij + sigma_ij z_i with z_i ~ N(0, 1), and the comment's votes are integrated over z_i together.
Rows of a comment are coupled, so the autograd "diagonal" is the column sum of the comment's Hessian block
(cross terms included) and is a curvature proxy, not the exact diagonal; floored the same way.
"""

import numpy as np
import torch
import xgboost as xgb

from ihl import heads
from ihl.heads import GH_NODES, _gh, _probit_params

HESS_MIN = 1e-6


def _grad_hess(loss_fn, margin: np.ndarray, device) -> tuple[np.ndarray, np.ndarray]:
    raw = torch.tensor(margin, dtype=torch.float64, device=device).reshape(len(margin), -1).requires_grad_()
    loss = loss_fn(raw).sum()
    (g,) = torch.autograd.grad(loss, raw, create_graph=True)
    h = torch.stack([torch.autograd.grad(g[:, d].sum(), raw, retain_graph=True)[0][:, d]
                     for d in range(raw.shape[1])], dim=1)
    g, h = g.detach().cpu().numpy(), h.detach().clamp(min=HESS_MIN).cpu().numpy()
    return (g[:, 0], h[:, 0]) if g.shape[1] == 1 else (g, h)


def fit_comments(kind, X, k, m, y_major, tr, va, *, device="cuda", rounds=2000, early_stop=50, params=None):
    """Booster for one head on comment rows. k, m, y_major are numpy arrays over all comments."""
    td = torch.device(device)
    kt, mt, yt = (torch.tensor(a[tr], dtype=torch.float64, device=td) for a in (k, m, y_major))
    kv, mv = (torch.tensor(a[va], dtype=torch.float64, device=td) for a in (k, m))
    out = heads.OUT_DIM[kind]

    def per_row(raw):
        if kind == "majority":
            return torch.nn.functional.binary_cross_entropy_with_logits(raw[:, 0], yt, reduction="none")
        return heads.vote_nll(kind, raw, kt, mt) / mt

    def obj(margin, _dtrain):
        return _grad_hess(per_row, margin, td)

    def val_nll(margin, _dval):
        raw = torch.tensor(margin, dtype=torch.float64, device=td).reshape(len(va), -1)
        return "vote_nll", float((heads.vote_nll(kind, raw, kv, mv) / mv).mean())

    p = {"device": device, "tree_method": "hist", "max_depth": 6, "eta": 0.05, "subsample": 0.8,
         "colsample_bytree": 0.5, "lambda": 1.0, "min_child_weight": 1e-3,
         "disable_default_eval_metric": 1, **(params or {})}
    if out > 1:
        p["multi_strategy"] = "multi_output_tree"
    # a placeholder label with one column per output tells XGBoost how many margins to keep
    dtr = xgb.DMatrix(X[tr], label=np.zeros((len(tr), out)))
    dva = xgb.DMatrix(X[va], label=np.zeros((len(va), out)))
    return xgb.train(p, dtr, rounds, evals=[(dva, "val")], obj=obj, custom_metric=val_nll,
                     early_stopping_rounds=early_stop, verbose_eval=False)


def _boost_two_output(X, tr, va, per_row_tr, per_row_va, *, device="cuda", rounds=2000, early_stop=50, params=None):
    """A two-output booster whose objective is any per-row loss of its raw (n, 2) margin (ihl.ordinal's heads).
    per_row_tr(raw) -> (n_tr,) losses on the training rows, per_row_va likewise on validation."""
    td = torch.device(device)

    def obj(margin, _dtrain):
        return _grad_hess(per_row_tr, margin, td)

    def val_loss(margin, _dval):
        raw = torch.tensor(margin, dtype=torch.float64, device=td).reshape(len(va), -1)
        return "nll", float(per_row_va(raw).mean())

    p = {"device": device, "tree_method": "hist", "max_depth": 6, "eta": 0.05, "subsample": 0.8,
         "colsample_bytree": 0.5, "lambda": 1.0, "min_child_weight": 1e-3, "multi_strategy": "multi_output_tree",
         "disable_default_eval_metric": 1, **(params or {})}
    dtr = xgb.DMatrix(X[tr], label=np.zeros((len(tr), 2)))
    dva = xgb.DMatrix(X[va], label=np.zeros((len(va), 2)))
    return xgb.train(p, dtr, rounds, evals=[(dva, "val")], obj=obj, custom_metric=val_loss,
                     early_stopping_rounds=early_stop, verbose_eval=False)


def margins(booster, X) -> torch.Tensor:
    """The booster's raw head output at its best iteration, (n, out), for ihl.heads.predict/vote_nll."""
    mg = booster.predict(xgb.DMatrix(X), output_margin=True, iteration_range=(0, booster.best_iteration + 1))
    return torch.tensor(mg, dtype=torch.float64).reshape(len(X), -1)


def rating_probit_nll(raw: torch.Tensor, y: torch.Tensor, rc: torch.Tensor, n: int) -> torch.Tensor:
    """Per-comment -log P(votes) / m for per-rating (mu_ij, sigma_ij) sharing z_i within comment rc."""
    mu, sigma = _probit_params(raw)
    nodes, w = _gh(GH_NODES, raw.dtype, raw.device)
    u = mu.unsqueeze(-1) + sigma.unsqueeze(-1) * nodes
    yy = y.unsqueeze(-1)
    lt = yy * torch.special.log_ndtr(u) + (1 - yy) * torch.special.log_ndtr(-u)
    ll = torch.zeros(n, GH_NODES, dtype=raw.dtype, device=raw.device).index_add_(0, rc, lt)
    m = torch.zeros(n, dtype=raw.dtype, device=raw.device).index_add_(0, rc, torch.ones_like(y))
    return -torch.logsumexp(ll + w.log(), -1) / m


def fit_ratings(F, y, rc, tr_rows, va_rows, *, device="cuda", rounds=2000, early_stop=50, params=None):
    """Probit booster on rating rows. F: features per rating (comment embedding + rater features);
    y: vote; rc: comment index per rating. tr_rows / va_rows select whole comments' ratings."""
    td = torch.device(device)

    def setup(rows):
        _, local = np.unique(rc[rows], return_inverse=True)
        return (torch.tensor(y[rows], dtype=torch.float64, device=td),
                torch.tensor(local, device=td), int(local.max()) + 1)

    ytr, rctr, ntr = setup(tr_rows)
    yva, rcva, nva = setup(va_rows)

    def obj(margin, _dtrain):
        # sum over comments of per-comment NLL / m; each row gets its comment's gradient share
        return _grad_hess(lambda raw: rating_probit_nll(raw, ytr, rctr, ntr).sum().expand(1), margin, td)

    def val_nll(margin, _dval):
        raw = torch.tensor(margin, dtype=torch.float64, device=td).reshape(len(va_rows), -1)
        return "vote_nll", float(rating_probit_nll(raw, yva, rcva, nva).mean())

    p = {"device": device, "tree_method": "hist", "max_depth": 6, "eta": 0.05, "subsample": 0.8,
         "colsample_bytree": 0.5, "lambda": 1.0, "min_child_weight": 1e-3, "multi_strategy": "multi_output_tree",
         "disable_default_eval_metric": 1, **(params or {})}
    dtr = xgb.DMatrix(F[tr_rows], label=np.zeros((len(tr_rows), 2)))
    dva = xgb.DMatrix(F[va_rows], label=np.zeros((len(va_rows), 2)))
    return xgb.train(p, dtr, rounds, evals=[(dva, "val")], obj=obj, custom_metric=val_nll,
                     early_stopping_rounds=early_stop, verbose_eval=False)
