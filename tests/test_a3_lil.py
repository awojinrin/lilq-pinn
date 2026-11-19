"""experiments.a3_lil: the LiL runs of Addendum 3 (Section 3.1), each solver ended by its library's test."""

import json

import numpy as np
import pytest
import torch
from scipy.optimize import least_squares

from experiments import a3_lil as a3l
from experiments import p5_3_lil as p53


@pytest.fixture(autouse=True)
def _float64():
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(old)


@pytest.fixture
def ref(tmp_path):
    """Stand-in references (the values only enter the error, which no run computes)."""
    xb, t = np.linspace(-1, 1, 11), np.linspace(0, 1, 11)
    np.savez(tmp_path / 'burgers_cole_hopf.npz', x=xb, t=t, u=-np.outer(np.sin(np.pi * xb), np.exp(-t)))
    xl, tl = np.linspace(0, 1, 11), np.linspace(0, 0.4, 9)
    np.savez(tmp_path / 'bl_fd_ref_viscous_nu0.1.npz', x=xl, t=tl, u=np.outer(1 - xl, 1 + 0 * tl))
    return tmp_path


def test_the_sizes_are_the_addendums():
    assert a3l.SIZES['burgers'] == (36, 100, 196, 324, 484, 676, 900)
    assert a3l.SIZES['bl'] == (64, 256, 576, 1024, 40 ** 2, 48 ** 2)
    assert a3l.SIZES['pb'] == tuple(p * p for p in (10, 14, 18, 22, 26, 30))
    assert a3l.NEW_LILQ == {'burgers': (), 'bl': (1600, 2304), 'pb': ()}


def test_poisson_boltzmann_is_item_2s_system_and_package_4s_seed_0_set():
    from experiments import p4_2_pb_inclusions as p42
    from experiments import p5_2_nlls as p52
    for p in (14, 30):                                   # the seed-0 set of Package 4 item 2a, p = 14 and 30
        S = p42.lilq_set(p42.Halton(p53.PB_POINTS), p, 0)
        b = np.random.default_rng(p).standard_normal(p * p) * 0.1
        assert np.array_equal(p53.Problem('pb', p * p, None).residual(b), S.residual(b))
    prob = p53.Problem('pb', 324, None)
    item2 = p52.poisson_boltzmann(18, p53.PB_POINTS)
    b = np.random.default_rng(0).standard_normal(324) * 0.1
    assert np.array_equal(prob.residual(b), item2.residual(b)) and np.array_equal(prob.jacobian(b), item2.jacobian(b))
    r = torch.cat([v for _, v in prob.torch_residual(torch.device('cpu'))(torch.tensor(b))]).numpy()
    assert np.abs(r - prob.residual(b)).max() <= 1e-13 * np.abs(prob.residual(b)).max()


@pytest.mark.parametrize('bench, P', [('burgers', 36), ('bl', 64), ('pb', 100)])
def test_trf_is_scipy_at_its_defaults_from_lilqs_start(ref, tmp_path, bench, P):
    rec = a3l.run(bench, P, 'trf', tmp_path / 'out', ref)
    prob = p53.Problem(bench, P, ref)
    direct = least_squares(prob.residual, prob.beta0, jac=prob.jacobian, method='trf')
    beta = np.load(a3l.run_dir_of(tmp_path / 'out', bench, P, 'trf') / 'beta.npy')
    assert np.array_equal(beta, direct.x) and rec['exit'] == 'test' and rec['test'] == direct.message
    assert rec['start_loss'] == pytest.approx(prob.loss(prob.beta0), rel=1e-15)
    assert rec['solver_record']['options'] == {'method': 'trf'}
    assert rec['time_s'] == pytest.approx(rec['setup_s'] + rec['solver_s'], rel=1e-12)


@pytest.mark.parametrize('bench, P', [('burgers', 36), ('pb', 100)])
def test_lil_n_is_one_lbfgs_call_on_item_3s_loss(ref, tmp_path, bench, P):
    rec = a3l.run(bench, P, 'lbfgs', tmp_path / 'out', ref, safeguard_s=120)
    prob = p53.Problem(bench, P, ref)
    assert rec['exit'] == 'test' and rec['test'] in ('gradient', 'change')
    assert rec['start_loss'] == pytest.approx(prob.loss(prob.beta0), rel=1e-12)    # the torch loss is item 3's
    beta = np.load(a3l.run_dir_of(tmp_path / 'out', bench, P, 'lbfgs') / 'beta.npy')
    assert rec['exit_loss'] == pytest.approx(prob.loss(beta), rel=1e-12)
    assert rec['solver_record']['adam_steps'] == 0 and rec['iterations'] > 0


@pytest.mark.parametrize('method', ['trf', 'lbfgs'])
def test_a_spent_safeguard_ends_at_the_start(ref, tmp_path, method):
    rec = a3l.run('burgers', 36, method, tmp_path / 'out', ref, safeguard_s=0.0)
    beta = np.load(a3l.run_dir_of(tmp_path / 'out', 'burgers', 36, method) / 'beta.npy')
    assert rec['exit'] == 'budget' and rec['evaluations'] == 0 and np.array_equal(beta, np.zeros(36))


def test_lilq_at_a_new_size_keeps_item_3s_record_and_gains_the_exit_fields(ref, tmp_path, monkeypatch):
    monkeypatch.setattr(p53, 'REPEATS', 1)
    monkeypatch.setattr(p53, 'SHORT_REPEATS', 1)
    rec = a3l.run('pb', 100, 'lilq', tmp_path / 'out', ref)
    on_disk = json.loads((a3l.run_dir_of(tmp_path / 'out', 'pb', 100, 'lilq') / 'run.json').read_text())
    assert on_disk['exit'] == rec['exit'] == 'test' and rec['test'] == 'rule fired' and rec['timing_matches']
    assert rec['time_s'] == pytest.approx(rec['setup_s'] + rec['protocol_time_s'], rel=1e-12)
    assert rec['iterations'] == rec['returned_iterate']


def test_the_command_line_skips_reused_lilq_sizes(ref, tmp_path, capsys):
    a3l.main(['run', '--bench', 'burgers', '--P', '36', '--methods', 'lilq', 'trf', '--out', str(tmp_path / 'o'),
              '--reference-dir', str(ref)])
    assert not a3l.run_dir_of(tmp_path / 'o', 'burgers', 36, 'lilq').exists()
    assert (a3l.run_dir_of(tmp_path / 'o', 'burgers', 36, 'trf') / 'run.json').exists()


def test_a_finished_run_is_not_run_again_and_keeps_its_tag(ref, tmp_path, monkeypatch):
    first = a3l.run('burgers', 36, 'trf', tmp_path / 'out', ref, tag='job-a')
    assert first['tag'] == 'job-a'
    monkeypatch.setattr(a3l, 'solve_trf', lambda *a: (_ for _ in ()).throw(AssertionError('ran again')))
    assert a3l.run('burgers', 36, 'trf', tmp_path / 'out', ref, tag='job-b')['tag'] == 'job-a'


def test_a_run_that_raises_is_recorded_and_the_next_one_runs(ref, tmp_path, monkeypatch):
    real = a3l.solve_trf

    def flaky(prob, deadline):
        if prob.P == 100:                                     # not the warm-up's size (36): a warm-up stops the job
            raise MemoryError('simulated')
        return real(prob, deadline)
    monkeypatch.setattr(a3l, 'solve_trf', flaky)
    with pytest.raises(SystemExit):
        a3l.main(['run', '--bench', 'burgers', '--P', '100', '36', '--methods', 'trf', '--out', str(tmp_path / 'o'),
                  '--reference-dir', str(ref)])
    err = json.loads((a3l.run_dir_of(tmp_path / 'o', 'burgers', 100, 'trf') / 'error.json').read_text())
    assert 'MemoryError' in err['error'] and 'Traceback' in err['traceback']
    assert (a3l.run_dir_of(tmp_path / 'o', 'burgers', 36, 'trf') / 'run.json').exists()
