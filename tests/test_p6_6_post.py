"""Package 6, item 6: the measures after each run (8.6) and item 6's run folders."""

import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from experiments import p2_8_lm_networks as p28
from experiments import p6_6_networks as p66
from experiments import p6_6_post as post

RESULTS = Path(__file__).resolve().parents[2] / 'results'
BL_REFS = dict(out_root=RESULTS / 'package6_results', package5_root=RESULTS / 'package5_results',
               reference_dir=RESULTS / 'package2_results' / 'reference')
needs_bl_refs = pytest.mark.skipif(not (RESULTS / 'package6_results' / 'P6_2_bl_gravity30' / 'reference').exists()
                                   or not (RESULTS / 'package5_results').exists(),
                                   reason='needs the laptop results tree (Buckley-Leverett references)')


@pytest.fixture(autouse=True)
def _float64():
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(old)


def _model(seed=0, width=8, layers=2):
    from lilq.nn import MLP
    torch.manual_seed(seed)
    return MLP(hidden_dim=width, num_layers=layers)


@pytest.fixture(scope='module')
def bratu():
    return post.Measures('bratu_type')


@pytest.fixture(scope='module')
def pbm():
    return post.Measures('pb')


def test_u_star_has_no_error_and_no_residual_bratu_type(bratu):
    from problems.bratu_type import PAPER
    c = PAPER.components(bratu.x, bratu.y)
    xb, yb, g = bratu.boundary
    out = bratu.of_fields({k: c[k] for k in bratu.components}, PAPER.components(xb, yb)['u'])
    assert out['xnorm_error'] == 0.0 and out['xnorm_error_relative'] == 0.0
    assert out['validation_interior_rms'] <= 1e-10 * post.rms(bratu.source)
    assert out['validation_boundary_rms'] <= 1e-14 and np.all(g == 0)
    assert out['n_boundary'] == 4 * len(np.unique(xb[yb == 0.0])) and out['largest_lil_p'] == 33


def test_u_star_has_no_error_and_no_residual_pb(pbm):
    from problems import poisson_boltzmann as pb
    d = pb.exact(pbm.x, pbm.y)
    xb, yb, _ = pbm.boundary
    out = pbm.of_fields(d, pb.u_exact(xb, yb))
    assert out['xnorm_error'] == 0.0 and out['validation_boundary_rms'] == 0.0
    assert out['validation_interior_rms'] <= 1e-12 * post.rms(pbm.rho)
    assert out['xnorm_reference'] == pytest.approx(pb.Norms().den2, rel=1e-15)


def test_autograd_components_equal_the_taylor_mode_ones():
    m = _model(1)
    rng = np.random.default_rng(0)
    x, y = rng.random(40), rng.random(40)
    d = post.network_components(m, x, y, chunk=15)
    from torch.nn.utils import parameters_to_vector
    u, du, ddu = p28.Net(m).fields(parameters_to_vector(m.parameters()).detach(),
                                   torch.tensor(np.column_stack([x, y])))
    np.testing.assert_allclose(d['u'], u.numpy(), rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(np.column_stack([d['d0'], d['d1']]), du.numpy(), rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(np.column_stack([d['d00'], d['d11']]), ddu.numpy(), rtol=1e-11, atol=1e-12)
    # the mixed derivative against central differences of the first ones
    h = 1e-5
    dp = post.network_components(m, x, y + h)
    dm = post.network_components(m, x, y - h)
    np.testing.assert_allclose(d['d01'], (dp['d0'] - dm['d0']) / (2 * h), rtol=1e-6, atol=1e-8)


def test_network_residual_is_package2s_on_bratu_type(bratu):
    """The validation residual of a network is the residual the networks were trained on (p2_8's formula
    minus the source), at the quadrature points."""
    _, config, _ = p66.setup('bratu_type', 25, 0)
    m = _model(2)
    f = bratu.network_fields(m)
    from torch.nn.utils import parameters_to_vector
    X = torch.tensor(np.column_stack([bratu.x, bratu.y]))
    u, du, ddu = p28.Net(m).fields(parameters_to_vector(m.parameters()).detach(), X)
    ref = (p28.pde_function('bratu_type', config)(u, du, ddu) - p28.interior_source('bratu_type', X, config)).numpy()
    np.testing.assert_allclose(bratu.interior_residual(f), ref, rtol=1e-10, atol=1e-10 * np.abs(ref).max())


@needs_bl_refs
@pytest.mark.parametrize('bench', ['bl', 'bl_gravity30'])
def test_bl_network_physics_is_the_lil_physics(bench):
    """Package 1's network physics (item 6's setup) and the LiL runs' (p3_2.physics_for) agree: flux and its
    derivative, D, the initial and boundary data; so the validation residual is the one both trained on."""
    from problems.buckley_leverett import BLPhysics
    meas = post.Measures(bench, **BL_REFS)
    _, config, _ = p66.setup(bench, 64, 0)
    net = BLPhysics(config)
    lil = meas.physics
    s = torch.linspace(0, 1, 101, dtype=torch.float64)
    torch.testing.assert_close(net.flux(s), lil.flux(s), rtol=1e-14, atol=1e-15)
    torch.testing.assert_close(net.flux_derivative(s), lil.flux_derivative(s), rtol=1e-14, atol=1e-15)
    assert net.D == lil.D
    x = np.linspace(0, 1, 101)
    np.testing.assert_allclose(net.initial_condition(x), lil.initial_condition(x), rtol=0, atol=1e-15)
    np.testing.assert_allclose(net.bc_left(x), lil.bc_left(x), rtol=0, atol=0)
    np.testing.assert_allclose(net.bc_right(x), lil.bc_right(x), rtol=0, atol=0)
    m = _model(3)
    f = meas.network_fields(m)
    X = torch.tensor(np.column_stack([meas.x, meas.y]))
    from torch.nn.utils import parameters_to_vector
    u, du, ddu = p28.Net(m).fields(parameters_to_vector(m.parameters()).detach(), X)
    ref = p28.pde_function(bench, config)(u, du, ddu).detach().numpy()
    np.testing.assert_allclose(meas.interior_residual(f), ref, rtol=1e-10, atol=1e-10 * np.abs(ref).max())
    assert meas.reference_norm == pytest.approx(
        json.loads((RESULTS / 'package6_results' / 'reference_norms.json').read_text())
        ['item2_buckley_leverett'][post.BL_CASE[bench]]['H21'], rel=1e-15)
    assert len(meas.boundary[0]) == 1152 + 2 * 576       # certified.bl_grid at p = 48: initial, left, right


def test_l2_measures_are_consistent():
    from experiments import a3_grid
    g = a3_grid.Grid('bratu_type')
    u = g.u_ref * 1.01
    out = post.l2_measures(g, u)
    assert out['l2_error'] == pytest.approx(0.01, rel=1e-12)
    assert out['l2_error_absolute'] / out['l2_reference'] == pytest.approx(out['l2_error'], rel=1e-14)


def test_item6_run_folder_record_and_post(tmp_path, bratu):
    rec = p66.run('bratu_type', 25, 'nil_n', 0, 'lil', tmp_path, safeguard_s=1.0)
    d = p66.run_dir_of(tmp_path, 'bratu_type', 25, 'nil_n', 0, 'cpu', 'lil')
    assert d.as_posix().endswith('P6_6/networks/bratu_type_P25_wlil/nil_n_s0_cpu')
    assert rec['weight'] == 'lil' and rec['lambda_bc'] == 1e4 and rec['item'] == 'P6_6'
    out = post.measure_network_run(d, bratu, p66.grid('bratu_type', tmp_path, None))
    assert json.loads((d / post.POST_FILE).read_text()) == out
    assert 0 < out['xnorm_error_relative'] and out['xnorm'] == 'H2'
    assert p66.run('bratu_type', 25, 'nil_n', 0, 'lil', tmp_path, safeguard_s=1.0) == json.loads((d / 'run.json').read_text())


@pytest.mark.parametrize('kw', [dict(method='lm', device='cpu'), dict(method='trf', device='cuda'),
                                dict(method='trf', seed=1), dict(method='nil_q', P=2500)])
def test_item6_run_refuses_what_8_4_does_not_run(tmp_path, kw):
    args = dict(bench='bl', P=64, method='nil_n', seed=0, weight='nominal', out_root=tmp_path, device='cpu')
    args.update(kw)
    with pytest.raises(ValueError):
        p66.run(**args)


def test_exits_rows_hold_section_11s_columns(tmp_path, bratu):
    p66.run('bratu_type', 25, 'nil_n', 0, 'nominal', tmp_path, safeguard_s=1.0)
    p66.run('bratu_type', 25, 'trf', 0, 'lil', tmp_path, safeguard_s=1.0)
    calls = []

    def measures_of(bench):
        calls.append(bench)
        return bratu
    rows = post.network_rows(tmp_path, measures_of, lambda b: p66.grid(b, tmp_path, None))
    assert len(rows) == 2 and len(calls) == 2 and {r['weight'] for r in rows} == {'nominal', 'lil'}
    for r in rows:
        assert all(r.get(k) is not None for k in ('l2_error', 'xnorm_error_relative', 'validation_interior_rms',
                                                  'validation_boundary_rms', 'exit', 'time_s', 'solver_s'))
    post.network_rows(tmp_path, measures_of, lambda b: p66.grid(b, tmp_path, None))
    assert len(calls) == 2                         # post.json is read, not recomputed
    path = post.write_exits(tmp_path / 'exits.csv', rows)
    import csv
    with open(path, newline='') as fh:
        back = list(csv.DictReader(fh))
    assert tuple(back[0]) == post.EXITS_COLUMNS and len(back) == 2
    with pytest.raises(ValueError):
        post.network_rows([tmp_path, tmp_path], measures_of, lambda b: None)


def test_rms_does_not_overflow_on_large_finite_values():
    r = np.array([1e250, -1e250, 0.0, 3e249])
    assert post.rms(r) == pytest.approx(np.sqrt((1 + 1 + 0 + 0.09) / 4) * 1e250, rel=1e-14)
    assert post.rms(np.array([3.0, 4.0])) == pytest.approx(np.sqrt(12.5), rel=1e-15)
    assert post.rms(np.zeros(3)) == 0.0
    assert post.rms(np.array([1.0, np.inf])) == np.inf
