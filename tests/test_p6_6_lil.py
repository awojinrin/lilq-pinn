"""Package 6, item 6: the LiL runs (8.3) and the LiL side of the measures (8.6)."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from experiments import p6_6_lil as L
from experiments import p6_6_post as post

RESULTS = Path(__file__).resolve().parents[2] / 'results'
REF = RESULTS / 'package2_results' / 'reference'
P6 = RESULTS / 'package6_results'
KW = dict(out_root=P6, package5_root=RESULTS / 'package5_results', reference_dir=REF)
needs_results = pytest.mark.skipif(not (P6 / 'P6_2_bl_gravity30').exists() or not REF.exists(),
                                   reason='needs the laptop results tree')


@pytest.fixture(autouse=True)
def _float64():
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(old)


def test_sizes_are_8_3s():
    assert L.SIZES['bratu_type'] == tuple(p * p for p in (5, 9, 13, 17, 21, 25, 29, 33))
    assert L.SIZES['bl'] == (64, 256, 576, 1024, 1600, 2304)
    assert L.SIZES['bl_gravity30'] == tuple(p * p for p in (8, 16, 24, 32, 40, 48))
    assert L.SIZES['pb'] == tuple(p * p for p in (10, 14, 18, 22, 26, 30))


def test_the_shipped_viscous_starts():
    with np.load(L.STARTS_FILE) as z:
        meta = json.loads(str(z['meta']))
        assert sorted(meta) == sorted(f'P{P}' for P in L.SIZES['bl'])
        assert all(m['same_system']['passed'] for m in meta.values())
        assert all(z[f'P{P}'].shape == (P,) and np.all(np.isfinite(z[f'P{P}'])) for P in L.SIZES['bl'])


@pytest.mark.skipif(not REF.exists(), reason="needs the viscous reference (the laptop's results tree)")
def test_viscous_runs_start_at_the_shipped_iterate_0():
    with np.load(L.STARTS_FILE) as z:
        prob = L.problem('bl', 64, None, REF)
        assert np.array_equal(prob.beta0, z['P64'])
    assert 'iterate 0' in prob.guess


@pytest.mark.parametrize('bench,P', [('bratu_type', 25), ('bl_gravity30', 64), ('pb', 100)])
def test_the_other_problems_start_from_zero(tmp_path, bench, P):
    if bench == 'bl_gravity30' and not (P6 / 'P6_2_bl_gravity30' / 'reference').exists():
        pytest.skip("needs item 2's reference (the laptop results tree)")
    prob = L.problem(bench, P, P6 if bench == 'bl_gravity30' else tmp_path, None)
    assert not np.any(prob.beta0)


@needs_results
def test_same_system_against_delivered_runs():
    for bench, P, d in (('bratu_type', 169, P6 / 'P6_1_bratu_type' / 'runs' / 'p13_NP10_lam10000'),
                        ('bl_gravity30', 576, P6 / 'P6_2_bl_gravity30' / 'P5_1_weights' / 'bl_sine_gravity30' / 'P576_lam10000')):
        out = L.same_system(L.problem(bench, P, P6, REF), np.load(d / 'betas.npy'))
        assert out['passed'] and out['start_rel_diff'] == 0.0


@needs_results
def test_lil_measures_reproduce_items_1_and_2():
    """The error in the norm of X of a LiL trial function equals the published one (items 1 and 2)."""
    import csv
    d = P6 / 'P6_1_bratu_type' / 'runs' / 'p13_NP10_lam10000'
    last = list(csv.DictReader(open(d / 'errors_by_iterate.csv')))[-1]
    b = np.load(d / 'beta_last.npy')
    assert post.Measures('bratu_type').of_lil(169, b)['xnorm_error_relative'] == pytest.approx(float(last['eH2']), rel=1e-10)
    from experiments import a3_grid
    assert a3_grid.Grid('bratu_type').error(L.problem('bratu_type', 169, P6, REF).values(b)) == pytest.approx(
        float(last['eL2']), rel=1e-10)
    d = P6 / 'P6_2_bl_gravity30' / 'P5_1_weights' / 'bl_sine_gravity30' / 'P576_lam10000'
    last = list(csv.DictReader(open(d / 'errors_by_iterate.csv')))[-1]
    got = post.Measures('bl_gravity30', **KW).of_lil(576, np.load(d / 'beta_last.npy'))['xnorm_error_relative']
    assert got == pytest.approx(float(last['eX']), rel=1e-10)


def test_pb_lil_interior_residual_is_the_systems():
    """Measures' residual of a Chebyshev trial function equals Poisson-Boltzmann's System residual (unit
    weights) at the same points."""
    from problems import poisson_boltzmann as pb
    m = post.Measures('pb')
    rng = np.random.default_rng(0)
    beta = 0.1 * rng.standard_normal(100)
    f, bvals = m.lil_fields(100, beta)
    idx = rng.choice(len(m.x), 200, replace=False)
    xb, yb, g = m.boundary
    S = pb.System(10, m.x[idx], m.y[idx], np.ones(200), xb, yb, np.ones(len(xb)))
    r = S.residual(beta)
    np.testing.assert_allclose(m.interior_residual(f)[idx], r[:200], rtol=1e-12, atol=1e-12 * np.abs(r).max())
    np.testing.assert_allclose(bvals - g, r[200:], rtol=1e-12, atol=1e-13)


@needs_results
def test_bl_lil_interior_residual_is_the_rows():
    """Buckley-Leverett: Measures' residual of a lifted sine x Chebyshev function equals Package 3's Rows
    residual with unit weights at the quadrature points."""
    from experiments import p3_2_bl_certified as p32
    m = post.Measures('bl', **KW)
    rng = np.random.default_rng(1)
    beta = 0.05 * rng.standard_normal(64)
    f, _ = m.lil_fields(64, beta)
    idx = rng.choice(len(m.x), 300, replace=False)
    space = p32.TrialSpace('sine', 8, p32.case_info('viscous')['T'])
    rows = p32.Rows(space, m.physics, {'interior': (m.x[idx], m.y[idx], np.ones(300))})
    np.testing.assert_allclose(m.interior_residual(f)[idx], rows.residual(beta), rtol=1e-11,
                               atol=1e-11 * np.abs(rows.residual(beta)).max())


def test_run_folder_and_record(tmp_path):
    rec = L.run('bratu_type', 25, 'trf', tmp_path, safeguard_s=60)
    d = L.run_dir_of(tmp_path, 'bratu_type', 25, 'trf')
    assert d.as_posix().endswith('P6_6/lil/bratu_type_P25/trf_cpu')
    assert {p.name for p in d.iterdir()} == {'run.json', 'beta.npy', 'solution.npz'}
    assert rec['benchmark'] == 'bratu_type' and rec['item'] == 'P6_6' and rec['exit'] == 'test'
    assert rec['solver_record']['options'] == {'method': 'trf', 'max_nfev': 10 ** 9}
    from experiments import a3_grid
    assert a3_grid.load_solution(d)[1] == 'bratu_type'
    assert L.run('bratu_type', 25, 'trf', tmp_path, safeguard_s=60) == json.loads((d / 'run.json').read_text())


@pytest.mark.parametrize('kw', [dict(method='lm'), dict(P=36)])
def test_run_refuses_what_8_3_does_not_list(tmp_path, kw):
    args = dict(bench='bratu_type', P=25, method='trf', out_root=tmp_path)
    args.update(kw)
    with pytest.raises(ValueError):
        L.run(**args)
