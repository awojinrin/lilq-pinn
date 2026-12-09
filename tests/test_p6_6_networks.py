"""Package 6, item 6, batch 1: the Bratu-type and gravity-30 networks, their settings, K1 (networks), K5."""

import csv
import dataclasses
import json

import numpy as np
import pytest
import torch

from experiments import p2_8_lm_networks as p28
from experiments import p6_6_networks as p66
from experiments import p6_checks as checks
from problems import bratu
from problems.bratu_type import PAPER


@pytest.fixture(autouse=True)
def _float64():
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(old)


def _points(n=50, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.rand(n, 1, generator=g).requires_grad_(True)
    y = torch.rand(n, 1, generator=g).requires_grad_(True)
    return x, y


def _net(seed=0):
    torch.manual_seed(seed)
    from lilq.nn import MLP
    return MLP(hidden_dim=6, num_layers=2)


def test_classical_bratu_has_no_source():
    config = bratu.BratuConfig(lambda_=1.0)
    x, y = _points()
    assert bratu.interior_source(config, x, y) is None
    m = _net()
    a = bratu._compute_pde_residual_nn(m, x, y, 1.0)
    b = bratu._compute_pde_residual_nn(m, x, y, 1.0, None)
    assert torch.equal(a, b)


def test_bratu_type_residual_subtracts_the_source():
    config = bratu.BratuConfig(lambda_=PAPER.lam, manufactured=PAPER)
    x, y = _points()
    s = bratu.interior_source(config, x, y)
    assert s.shape == (50, 1)
    expected = PAPER.source(x.detach().numpy().ravel(), y.detach().numpy().ravel())
    np.testing.assert_array_equal(s.numpy().ravel(), expected)
    m = _net()
    with_s = bratu._compute_pde_residual_nn(m, x, y, PAPER.lam, s)
    without = bratu._compute_pde_residual_nn(m, x, y, PAPER.lam)
    assert torch.equal(with_s, without - s)


def test_linearized_residual_equals_the_nonlinear_one_at_the_frozen_network():
    """NiL-Q's linearized residual is exact at the network it was frozen at, with the source in both."""
    config = bratu.BratuConfig(lambda_=PAPER.lam, manufactured=PAPER)
    x, y = _points()
    s = bratu.interior_source(config, x, y)
    m = _net(1)
    lin = bratu._make_linearized_residual_fn(PAPER.lam, s)
    frozen = lin(m, x, y, None)
    r_lin = lin(m, x, y, frozen)
    r_full = bratu._compute_pde_residual_nn(m, x, y, PAPER.lam, s)
    torch.testing.assert_close(r_lin, r_full, rtol=1e-12, atol=1e-12 * float(r_full.detach().abs().max()))


def test_p28_hooks_for_the_new_benches():
    mod, config, opt = p28.setup('bratu_type', 25)
    assert mod is bratu and config.lambda_ == PAPER.lam and config.manufactured is PAPER
    X = torch.rand(7, 2)
    np.testing.assert_array_equal(p28.interior_source('bratu_type', X, config).numpy(),
                                  PAPER.source(X[:, 0].numpy(), X[:, 1].numpy()))
    assert p28.interior_source('bratu', X) is None
    _, gconfig, _ = p28.setup('bl_gravity', 64)
    _, vconfig, _ = p28.setup('bl', 64)
    assert gconfig.N_g == -5.0 and vconfig.N_g != -5.0 and gconfig.ic_steepness == 100.0


@pytest.mark.parametrize('bench,P,cap', [('bl', 64, 100), ('bl', 1024, 400), ('bl', 2500, 400),
                                         ('bl_gravity30', 256, 200), ('bl_gravity30', 2500, 400),
                                         ('pb', 100, 400), ('pb', 2500, 400),
                                         ('bratu_type', 25, 300), ('bratu_type', 100, 400),
                                         ('bratu_type', 225, 400), ('bratu_type', 2500, 400)])
def test_inner_caps(bench, P, cap):
    assert p66.inner_cap(bench, P) == cap


def test_setup_changes_only_what_item6_says():
    _, c, o = p66.setup('bl_gravity30', 64, 3, weight='lil')
    from experiments import a3_networks as a3n
    _, c1, o1 = a3n._setup('bl_gravity', 64, 3, False)
    assert c.ic_steepness == 30.0 and c.init_seed == 3
    assert {f.name for f in dataclasses.fields(c) if getattr(c, f.name) != getattr(c1, f.name)} == {'ic_steepness'}
    changed = {f.name for f in dataclasses.fields(o) if getattr(o, f.name) != getattr(o1, f.name)}
    assert changed <= {'max_inner_iters_nn', 'lambda_bc', 'lambda_ic'}
    assert o.lambda_bc == o.lambda_ic == 1e4 and o.max_inner_iters_nn == 100
    _, _, on = p66.setup('bl', 64, 0, weight='nominal')
    assert on.lambda_bc == on.lambda_ic == 10.0
    _, _, op = p66.setup('pb', 100, 0, weight='lil')
    assert op.lambda_bc == 1e3 and not hasattr(op, 'lambda_ic')
    _, cb, ob = p66.setup('bratu_type', 100, 0, weight='lil')
    assert cb.manufactured is PAPER and ob.lambda_bc == 1e4
    _, _, od = p66.setup('bratu_type', 25, 0, deep=True)
    assert od.nn_hidden_layers == 8 and od.nn_hidden_dim == 20 and od.max_inner_iters_nn == 400
    with pytest.raises(ValueError):
        p66.setup('burgers', 25, 0)


def test_k1_networks_at_the_smallest_size():
    r = checks.k1_network_size(25)
    assert r['passed'] and r['autograd_interior_relative'] < 1e-13 and r['taylor_interior_relative'] < 1e-13


def test_package1_start_loss(tmp_path):
    f = tmp_path / 'four_method_tables.csv'
    with open(f, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=['benchmark', 'P', 'method', 'seed', 'device', 'loss_history_every_10'])
        w.writeheader()
        w.writerow({'benchmark': 'bl_gravity', 'P': 1024, 'method': 'NiL-N', 'seed': 0, 'device': 'cpu',
                    'loss_history_every_10': json.dumps([[0, 14.25, 0.1], [10, 2.7, 0.4]])})
        w.writerow({'benchmark': 'bl_gravity', 'P': 1024, 'method': 'NiL-N', 'seed': 0, 'device': 'cuda',
                    'loss_history_every_10': json.dumps([[0, 99.0, 0.1]])})
    assert checks.package1_start_loss(f, 1024, 0, 'cpu') == 14.25
    with pytest.raises(KeyError):
        checks.package1_start_loss(f, 64, 0, 'cpu')


def _item6(weight):
    import functools
    return functools.partial(p66.setup, weight=weight)


def test_solve_with_the_damped_lm_records_its_tests_and_s3():
    from experiments import a3_networks as a3n
    from lilq import damped_lm as dl
    _, rec = a3n.solve('bratu_type', 25, 'lm', 0, safeguard_s=3.0, **p66.solver_args('bratu_type', 'lm', 'lil'))
    assert rec['exit'] in ('test', 'budget', 'optimizer_stall') and rec['lm_tests'] == dl.TESTS and rec['lm_tol'] == 1e-8
    assert rec['solver'] == a3n.DAMPED_LM_SOLVER and rec['lm_restarts'] is not None and rec['s3_rel_diff'] < 1e-12
    assert rec['exit_loss'] <= rec['start_loss']


def test_solve_trf_cross_check_options_and_cpu_only():
    from experiments import a3_networks as a3n
    _, rec = a3n.solve('bratu_type', 25, 'trf', 0, setup=_item6('nominal'), safeguard_s=3.0)
    assert rec['trf_options'] == {'method': 'trf', 'max_nfev': 10 ** 9, 'x_scale': 'jac'}
    assert rec['lbfgs_settings'] is None and rec['s3_rel_diff'] < 1e-12
    with pytest.raises(ValueError):
        a3n.solve('bratu_type', 25, 'trf', 0, device='cuda', setup=_item6('nominal'))


def test_minpack_lm_still_cpu_only_but_the_damped_lm_is_not():
    from experiments import a3_networks as a3n
    with pytest.raises(ValueError):
        a3n.solve('bratu_type', 25, 'lm', 0, device='cuda', setup=_item6('nominal'))


@pytest.mark.parametrize('bench,P,weight', [('bratu_type', 25, 'lil'), ('bl_gravity30', 64, 'lil'), ('pb', 100, 'nominal')])
def test_s3_with_item6_setups(bench, P, weight):
    from experiments import a3_networks as a3n
    out = a3n.s3_check(bench, P, setup=_item6(weight))
    assert out['passed'], out


def test_unknown_bench_is_refused_by_the_residual():
    with pytest.raises(ValueError):
        p28.pde_function('bratu-type', None)
