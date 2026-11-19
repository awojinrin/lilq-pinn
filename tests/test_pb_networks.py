"""Poisson-Boltzmann's networks (Package 5, Addendum 3, Section 3.3): points, residuals, and checks S3, S4."""

import dataclasses

import numpy as np
import pytest
import torch

from experiments import a3_networks as a3
from experiments import p2_8_lm_networks as p28
from problems import poisson_boltzmann as pb
from problems import poisson_boltzmann_nn as pbn


@pytest.fixture(autouse=True)
def _float64():
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(old)


def test_the_shipped_draw_is_the_generators_and_every_set_is_a_prefix():
    with np.load(f'{a3.POINTS_DIR}/halton_seed42.npz') as z:
        x, y, n = z['x'], z['y'], int(z['n'])
    assert n == a3.HALTON_N == 10 * 4900 and pb.inside(x, y).all()
    fx, fy = pb.halton(2000, 42)
    assert np.array_equal(x[:2000], fx) and np.array_equal(y[:2000], fy)
    _, config, _ = a3._setup('pb', 225, 0, False)
    xi, yi, xb, yb = pbn.points(config)
    assert np.array_equal(xi, x[:2250]) and np.array_equal(yi, y[:2250])


@pytest.mark.parametrize('P', [100, 4900])
def test_the_counts_ten_per_unit_of_P_inside_and_15_percent_on_the_boundary(P):
    _, config, _ = a3._setup('pb', P, 0, False)
    xi, yi, xb, yb = pbn.points(config)
    assert len(xi) == 10 * P
    assert len(xb) / (len(xi) + len(xb)) == pytest.approx(0.15, abs=0.005)    # boundary() rounds per curve
    assert pb.inside(xi, yi).all()


def test_the_deep_network_has_the_points_of_P_3025():
    _, config, opt = a3._setup('pb', 4900, 0, True)
    assert (config.N_x, config.N_y, opt.nn_hidden_layers, opt.nn_hidden_dim) == (55, 55, 8, 20)
    assert len(pbn.points(config)[0]) == 30250


def test_pretraining_and_caps_follow_bratu():
    from experiments.run_bratu import DEFAULT_PRETRAIN_EPOCHS, MAX_LBFGS_PER_QUASI_ITER, MAX_QUASI_ITERS
    for n in (10, 15, 20, 70):
        config, opt = pbn.paper_setup(n)
        assert opt.max_inner_iters_nn == MAX_LBFGS_PER_QUASI_ITER.get(n, 300)
        assert (opt.max_quasi_iters_nn, opt.pretrain_epochs, opt.pretrain_tol, opt.pretrain_grid) == (
            MAX_QUASI_ITERS, DEFAULT_PRETRAIN_EPOCHS, 1e-4, 50)
        assert (opt.lambda_pde, opt.lambda_bc, config.seed, config.k_ratio) == (1.0, 10.0, 42, 10)
    assert pbn.initial_guess(np.ones(3), np.ones(3)).tolist() == [0, 0, 0]


def _network(P=100, seed=1):
    _, config, opt = a3._setup('pb', P, seed, False)
    torch.manual_seed(seed)
    from lilq.nn import MLP, network_shape
    n_hidden, width = network_shape(opt, config.N_x, config.N_y)
    return config, MLP(hidden_dim=width, num_layers=n_hidden)


def test_the_linearized_residual_equals_the_residual_at_the_frozen_network():
    config, model = _network()
    x_pde, y_pde, bc_data, source = pbn.collocation(config, torch.device('cpu'))
    lin = pbn._make_linearized_residual_fn(source)
    frozen = lin(model, x_pde, y_pde, None)
    r = pbn._compute_pde_residual_nn(model, x_pde, y_pde, source).detach()
    r_lin = lin(model, x_pde, y_pde, frozen).detach()
    scale = float(source.abs().max())                       # the residual's scale: the source term
    assert float((r - r_lin).abs().max()) <= 1e-12 * scale
    with torch.no_grad():                                   # and stays close nearby (second order)
        for p in model.parameters():
            p.add_(1e-3 * torch.randn_like(p))
    d1 = (pbn._compute_pde_residual_nn(model, x_pde, y_pde, source) - lin(model, x_pde, y_pde, frozen)).abs().max()
    assert float(d1.detach()) < 1e-4 * scale


def test_the_autograd_loss_equals_the_lm_residual_and_the_boundary_is_one_mean():
    config, model = _network(225, 2)
    x_pde, y_pde, bc_data, source = pbn.collocation(config, torch.device('cpu'))
    r = pbn._compute_pde_residual_nn(model, x_pde, y_pde, source)
    bc, ic = pbn._compute_bc_residual_nn(model, bc_data)
    xy = torch.cat([bc_data['x_boundary'], bc_data['y_boundary']], 1)
    assert ic is None and float(bc.detach()) == pytest.approx(float(((model(xy) - bc_data["g_boundary"]) ** 2).mean().detach()), rel=1e-14)
    loss = float(((r ** 2).mean() + 10 * bc).detach())
    res = a3._residual('pb', config, model, x_pde, y_pde, bc_data, (1.0, 10.0, 10.0))
    theta = torch.cat([p.detach().reshape(-1) for p in model.parameters()])
    v = res.vector(theta)
    assert float(v @ v) == pytest.approx(loss, rel=a3.S3_LOSS_TOL)


@pytest.mark.parametrize('P, deep', [(100, False), (4900, False), (100, True)])
def test_s4(P, deep):
    out = a3.s4_check(P, deep)
    assert out['passed'] and out['boundary_max_abs'] == 0.0


def test_s3_on_poisson_boltzmann():
    out = a3.s3_check('pb', 100)
    assert out['passed']
