"""Addendum 3, Sections 4 and 8: each run saves its exit state (parameters, and the solution on the
problem's test grid) and the error is computed afterwards from the saved solution. The error so computed
must be item 3's (and item 2's, Poisson-Boltzmann), for both the networks and the LiL runs."""

import json
from unittest import mock

import numpy as np
import pytest
import torch

from experiments import a3_grid
from experiments import a3_lil as a3l
from experiments import a3_networks as a3n
from experiments import p2_8_lm_networks as p28
from experiments import p5_3_lil as p53
from lilq.nn import MLP
from lilq.saved_models import load_network

REL = 1e-12          # the same error by two routes: summation order only


@pytest.fixture(autouse=True)
def _float64():
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(old)


@pytest.fixture
def ref(tmp_path):
    """Stand-in references on small grids (the values only enter the error)."""
    d = tmp_path / 'ref'
    d.mkdir()
    xb, t = np.linspace(-1, 1, 11), np.linspace(0, 1, 9)
    np.savez(d / 'burgers_cole_hopf.npz', x=xb, t=t, u=-np.outer(np.sin(np.pi * xb), np.exp(-t)))
    xl, tl = np.linspace(0, 1, 13), np.linspace(0, 0.4, 7)
    np.savez(d / 'bl_fd_ref_viscous_nu0.1.npz', x=xl, t=tl, u=np.outer(1 - xl, 1 + tl))
    return d


@pytest.mark.parametrize('bench, P', [('burgers', 36), ('bl', 64), ('pb', 100)])
def test_the_grid_error_of_a_lil_solution_is_item_3s_error(ref, bench, P):
    prob = p53.Problem(bench, P, ref)
    grid = a3_grid.Grid(bench, ref)
    beta = prob.beta0 + np.random.default_rng(P).standard_normal(P) * 0.05
    u = prob.values(beta)
    assert u.shape == (grid.points.shape[0],)
    assert grid.error(u) == pytest.approx(prob.error(beta), rel=REL)


@pytest.mark.parametrize('bench', ['burgers', 'bl'])
def test_the_grid_is_item_3s_network_test_grid(ref, bench):
    """The points and the error of item 3's network error (``eps_ref_function``) on the same reference."""
    torch.manual_seed(0)
    model = MLP(hidden_dim=5, num_layers=2)                # Package 1's network class
    grid = a3_grid.Grid(bench, ref)
    item3 = (a3l.p53.p41.load_reference(ref)[:2], a3l.p53.p41.load_reference(ref)[2]) if bench == 'burgers' \
        else a3l.p53.p32.load_reference(ref, 'viscous')
    eps = p28.eps_ref_function(p28.Net(model), item3, torch.device('cpu'))
    theta = torch.nn.utils.parameters_to_vector(model.parameters()).detach()
    u = a3n.network_values(model, grid.points, 'cpu')
    assert grid.error(u) == pytest.approx(eps(theta), rel=REL)


def test_a_wrong_length_is_refused(ref):
    with pytest.raises(ValueError):
        a3_grid.Grid('burgers', ref).error(np.zeros(5))


@pytest.mark.parametrize('bench, P', [('burgers', 25), ('pb', 100)])
def test_a_network_run_saves_its_exit_state_and_is_not_run_twice(ref, tmp_path, bench, P):
    out = tmp_path / 'out'
    rec = a3n.run(bench, P, 'nil_n', 1, out, ref, safeguard_s=0.0)     # ends at its start: the budget exit
    d = a3n.run_dir_of(out, bench, P, 'nil_n', 1, 'cpu')
    assert rec['exit'] == 'budget' and json.loads((d / 'run.json').read_text())['exit'] == 'budget'
    model = load_network(d)['model']
    u, name = a3_grid.load_solution(d)
    assert name == bench and np.array_equal(u, a3n.network_values(model, a3_grid.Grid(bench, ref).points, 'cpu'))
    assert rec['commit'] and set(rec['versions']) >= {'numpy', 'scipy', 'torch'}
    with mock.patch.object(a3n, 'solve', side_effect=AssertionError('ran again')):
        assert a3n.run(bench, P, 'nil_n', 1, out, ref, safeguard_s=0.0)['exit'] == 'budget'


def test_the_folders_name_the_deep_network_and_the_fresh_optimizer(tmp_path):
    assert a3n.run_dir_of(tmp_path, 'bl', a3n.DEEP_P, 'nil_q', 3, 'cuda', deep=True, fresh=True) == \
        tmp_path / 'A3' / 'networks' / 'bl_P8x20' / 'nil_q_fresh_s3_cuda'


def test_the_command_line_runs_every_seed_after_a_warm_up(ref, tmp_path, capsys):
    a3n.main(['run', '--bench', 'burgers', '--sizes', '25', '--methods', 'nil_n', '--seeds', '0', '1',
              '--out', str(tmp_path / 'o'), '--reference-dir', str(ref), '--safeguard', '0'])
    lines = capsys.readouterr().out.strip().splitlines()
    assert 'warm_up_s' in json.loads(lines[0])
    assert [json.loads(x)['seed'] for x in lines[1:]] == [0, 1]
    for seed in (0, 1):
        assert (a3n.run_dir_of(tmp_path / 'o', 'burgers', 25, 'nil_n', seed, 'cpu') / 'solution.npz').exists()


@pytest.mark.parametrize('argv', [['--bench', 'burgers'], ['--bench', 'pb', '--device', 'cuda'],
                                  ['--bench', 'pb', '--methods', 'lm', '--device', 'cuda']])
def test_the_command_line_refuses_what_the_addendum_does_not_run(tmp_path, argv):
    with pytest.raises(SystemExit):
        a3n.main(['run', *argv, '--out', str(tmp_path)])


@pytest.mark.parametrize('method', ['trf', 'lbfgs'])
def test_a_lil_run_saves_the_solution_of_its_exit_coefficients(ref, tmp_path, method):
    a3l.run('pb', 100, method, tmp_path / 'out', ref, safeguard_s=0.0 if method == 'lbfgs' else 3600.0)
    d = a3l.run_dir_of(tmp_path / 'out', 'pb', 100, method)
    prob = p53.Problem('pb', 100, ref)
    u, name = a3_grid.load_solution(d)
    assert name == 'pb' and np.array_equal(u, prob.values(np.load(d / 'beta.npy')))
