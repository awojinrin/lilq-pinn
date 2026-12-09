"""Package 6, item 6: the one-hidden-layer networks on the random-feature spaces (8.4) and the re-timed 4b runs."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from experiments import p6_6_rf as rf

RESULTS = Path(__file__).resolve().parents[2] / 'results'
P5 = RESULTS / 'package5_results'
needs_4b = pytest.mark.skipif(not (P5 / 'P5_4_pb' / 'terminal_4b.csv').exists(),
                              reason='needs the laptop results tree (Package 5 item 4b)')


@pytest.fixture(autouse=True)
def _float64():
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(old)


def test_the_set_is_8_4s():
    assert rf.WIDTHS == (100, 200, 400, 800) and rf.SIGMA == 4.0 and rf.DRAWS == (0, 1, 2)
    assert rf.DEVICES == {'nil_n': ('cpu', 'cuda'), 'nil_n_adam': ('cpu', 'cuda'), 'lm': ('cuda',)}


def test_network_residual_is_the_lil_systems_at_the_drawn_features():
    """With (a, b, c) at the draw, the network's residual is the LiL system's residual of beta."""
    S = rf.system(100, 1)
    beta = 0.3 * np.random.default_rng(0).standard_normal(100)
    th = rf.theta0(100, 1, torch.device('cpu'))
    th[300:] = torch.as_tensor(beta)
    got = rf.Residual(S, torch.device('cpu')).vector(th).numpy()
    want = S.residual(beta)
    np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-12 * np.abs(want).max())


def test_jacobian_matches_finite_differences():
    S = rf.system(100, 0)
    res = rf.Residual(S, torch.device('cpu'))
    th = rf.theta0(100, 0, torch.device('cpu'))
    th[300:] = 0.1
    J = res.jacobian(th)
    assert J.shape == (S.N, 400)
    rng = np.random.default_rng(2)
    v = torch.as_tensor(rng.standard_normal(400))
    h = 1e-6
    fd = (res.vector(th + h * v) - res.vector(th - h * v)) / (2 * h)
    torch.testing.assert_close(J @ v, fd, rtol=1e-6, atol=1e-6 * float(fd.abs().max()))
    from torch.func import jacrev
    torch.testing.assert_close(J, jacrev(res.vector)(th), rtol=1e-12, atol=1e-12 * float(J.abs().max()))


@pytest.mark.parametrize('m', [100, 800])
def test_start_check(m):
    out = rf.start_check(m, 2)
    assert out['passed'] and out['rel_diff'] <= rf.START_TOL


@pytest.mark.parametrize('kw', [dict(method='lm', device='cpu'), dict(method='nil_q', device='cpu')])
def test_solve_refuses_what_8_4_does_not_list(kw):
    with pytest.raises(ValueError):
        rf.solve(100, 0, **kw)


def test_run_folder_record_and_measures(tmp_path):
    rec = rf.run(100, 0, 'nil_n', tmp_path, safeguard_s=3.0)
    d = rf.run_dir_of(tmp_path, 100, 0, 'nil_n', 'cpu')
    assert d.as_posix().endswith('P6_6/rf_networks/m100_draw0/nil_n_cpu')
    assert {p.name for p in d.iterdir()} == {'run.json', 'theta.npz', 'solution.npz'}
    assert rec['n_params'] == 400 and rec['lambda_bc'] == 1000.0 and rec['exit'] in ('test', 'budget')
    assert rec['start_loss'] == pytest.approx(rf.start_check(100, 0)['lil_residual_norm_sq'], rel=1e-12)
    assert rec['time_s'] == pytest.approx(rec['setup_s'] + rec['solver_s'])
    post = rf.measure(d)
    assert post['eL2'] == pytest.approx(post['l2_error'], rel=1e-6)       # quadrature L2 vs test-grid L2
    assert post['eH2'] == pytest.approx(post['xnorm_error_relative'], rel=1e-10)
    assert rf.run(100, 0, 'nil_n', tmp_path, safeguard_s=3.0) == json.loads((d / 'run.json').read_text())


@needs_4b
def test_measures_reproduce_4bs_errors():
    """The X-norm error of a 4b run's returned iterate, by the measures, is its delivered eH2."""
    import csv
    from experiments import p6_6_post as post
    from problems import poisson_boltzmann as pb
    row = [r for r in csv.DictReader(open(P5 / 'P5_4_pb' / 'terminal_4b.csv'))
           if (r['P'], r['sigma'], r['draw']) == ('200', '4.0', '1')][0]
    beta = np.load(P5 / 'P5_4_pb' / 'random_features' / 'P200_sigma4_draw1' / 'beta_returned.npy')
    got = post.Measures('pb').of_lil(pb.RandomFeatures(200, 4.0, 1), beta)['xnorm_error_relative']
    assert got == pytest.approx(float(row['eH2']), rel=1e-10)


@needs_4b
def test_time_lilq_reaches_the_delivered_iterate(tmp_path):
    rec = rf.time_lilq(100, 2, tmp_path, P5)
    assert rec['rule_fired_within_k_max'] and rec['same_returned_iterate']
    assert rec['rule_step'] == rec['delivered_rule_step']
    assert (tmp_path / 'P6_6' / 'rf_lilq' / 'm100_draw2' / 'timing.json').exists()
