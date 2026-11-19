"""experiments.a3_networks: Package 1's problems, each solver ended by its library's test (Addendum 3).

The runner replaces only the solver: the network, the pretraining, the collocation set and the loss
weights must be Package 1's. These tests stop each run before or at its first evaluation, so they
are fast; the solver drivers themselves are tested in test_library_stopping."""

import dataclasses
from unittest import mock

import pytest
import torch
from torch.nn.utils import parameters_to_vector

from experiments import a3_networks as a3
from experiments import p2_8_lm_networks as p28
from lilq import library_stopping as ls
from lilq.solvers import weighted_loss


class _Caught(Exception):
    pass


@pytest.fixture(autouse=True)
def _float64():
    old = torch.get_default_dtype()
    yield
    torch.set_default_dtype(old)


def _package_1_start(bench, P, seed, solver='solve_nil_n'):
    """What Package 1's own runner hands its solver: the parameters after pretraining, the loss
    there, the point count and the keyword arguments (NiL-Q's inner cap among them)."""
    torch.set_default_dtype(torch.float64)
    mod, config, opt = p28.setup(bench, P)
    config = dataclasses.replace(config, init_seed=seed)
    got = {}

    def catch(*args, **kwargs):
        if solver == 'solve_nil_n':
            pde_fn, bc_fn, model, x_pde, y_pde, bc_data = args[:6]
            loss = weighted_loss(pde_fn(model, x_pde, y_pde), bc_fn, model, bc_data,
                                 kwargs.get('lambda_pde', 1.0), kwargs.get('lambda_bc', 10.0),
                                 kwargs.get('lambda_ic', 10.0))[0]
            got['loss'] = loss.item()
        else:
            model, x_pde, bc_data = args[3], args[4], args[6]
        got.update(x=parameters_to_vector(model.parameters()).detach().clone(),
                   points=a3._count_points(x_pde, bc_data), kwargs=kwargs)
        raise _Caught
    runner = mod.run_nil_n if solver == 'solve_nil_n' else mod.run_nil_q
    with mock.patch.object(mod, solver, catch), pytest.raises(_Caught):
        runner(config, opt, device=torch.device('cpu'), verbose=False)
    return got, opt


def _spy(target):
    """Wraps ``ls.run_lbfgs`` or ``ls.run_nil_q``: records what the runner passes, then runs it
    with the deadline already past (no evaluation on the clock)."""
    real = getattr(ls, target)
    seen = {}

    def spy(params, loss_fn, *args, **kwargs):
        params = list(params)
        seen.update(x=parameters_to_vector(params).detach().clone(), args=args, kwargs=dict(kwargs))
        if target == 'run_lbfgs':
            seen['loss'] = loss_fn().item()
        kwargs['deadline'] = -1.0
        return real(params, loss_fn, *args, **kwargs)
    return seen, mock.patch.object(ls, target, spy)


@pytest.mark.parametrize('bench, P', [('burgers', 100), ('bl', 64), ('pb', 100)])
def test_nil_n_starts_where_package_1_starts(bench, P):
    ref, _ = _package_1_start(bench, P, seed=3)
    seen, patch = _spy('run_lbfgs')
    with patch:
        _, rec = a3.solve(bench, P, 'nil_n', 3)
    assert torch.equal(seen['x'], ref['x'])                       # the same network, pretrained the same
    assert seen['loss'] == pytest.approx(ref['loss'], rel=1e-9)   # the same points and weights
    assert rec['n_points'] == ref['points']
    assert rec['exit'] == 'budget' and rec['evaluations'] == 0 and rec['seed'] == 3


@pytest.mark.parametrize('bench, P', [('burgers', 100), ('bl', 64), ('pb', 100)])
def test_nil_q_has_package_1s_start_and_inner_cap(bench, P):
    ref, opt = _package_1_start(bench, P, seed=1, solver='solve_nil_q')
    seen, patch = _spy('run_nil_q')
    with patch:
        _, rec = a3.solve(bench, P, 'nil_q', 1, fresh=True)
    assert torch.equal(seen['x'], ref['x'])
    inner_cap = seen['args'][1]                                    # (linearized loss, inner cap, N, (r, N))
    assert inner_cap == ref['kwargs']['max_inner_iters'] == opt.max_inner_iters_nn == rec['nil_q_inner_cap']
    assert seen['kwargs']['fresh_per_linearization'] is True and rec['nil_q_fresh_per_linearization'] is True
    assert rec['exit'] == 'budget' and rec['nil_q_outer_iterations'] == 0


def test_adam_steps_reach_the_driver_only_for_the_adam_method():
    for method, expected in (('nil_n', 0), ('nil_n_adam', 7)):
        seen, patch = _spy('run_lbfgs')
        with patch:
            _, rec = a3.solve('burgers', 100, method, 0, adam_steps=7)
        assert seen['kwargs']['adam_steps'] == expected
        assert rec['adam_steps'] == 0                              # the deadline had passed: none taken


def test_the_deep_network_at_the_points_of_P_3025():
    seen, patch = _spy('run_lbfgs')
    with patch:
        _, rec = a3.solve('burgers', 625, 'nil_n', 0, deep=True)
    assert (rec['P'], rec['size'], rec['n_params']) == (a3.DEEP_P, '8x20', 3021)
    ref, _ = _package_1_start('burgers', a3.DEEP_P, seed=0)
    assert rec['n_points'] == ref['points']


def test_the_record_and_its_clock():
    _, rec = a3.solve('burgers', 100, 'nil_n', 2, safeguard_s=0.0)
    assert rec['exit'] == 'budget' and rec['test'] is None and rec['evaluations'] == 0
    assert rec['start_loss'] is None and rec['exit_loss'] > 0       # the exit read off the clock
    assert rec['time_s'] == pytest.approx(rec['setup_s'] + rec['pretrain_s'] + rec['solver_s'], rel=1e-12)
    assert min(rec['setup_s'], rec['pretrain_s'], rec['solver_s']) >= 0
    assert rec['lbfgs_settings'] == ls.LBFGS_SETTINGS and rec['collocation_seed'] == 42
    with pytest.raises(ValueError):
        a3.solve('burgers', 100, 'adam', 0)


# ---------------------------------------------------------------- Levenberg-Marquardt (2.4) and S3

def test_lm_starts_where_package_1_starts_and_its_fun_is_the_lbfgs_loss():
    ref, _ = _package_1_start('burgers', 100, seed=4)
    seen = {}
    real = ls.run_minpack_lm

    def spy(fun, jac, theta0, deadline=None):
        seen.update(x=torch.from_numpy(theta0.copy()), r=fun(theta0))
        return real(fun, jac, theta0, deadline=-1.0)
    with mock.patch.object(ls, 'run_minpack_lm', spy):
        _, rec = a3.solve('burgers', 100, 'lm', 4)
    assert torch.equal(seen['x'], ref['x'])
    assert float(seen['r'] @ seen['r']) == pytest.approx(ref['loss'], rel=a3.S3_LOSS_TOL)
    assert rec['exit'] == 'budget' and rec['evaluations'] == 0 and rec['n_points'] == ref['points']
    assert rec['lbfgs_start_loss'] == pytest.approx(ref['loss'], rel=1e-9) and rec['lbfgs_settings'] is None
    assert rec['s3_rel_diff'] <= a3.S3_LOSS_TOL and rec['start_loss'] is None   # no evaluation on the clock
    assert rec['solver'] == "scipy.optimize.least_squares(method='lm')"
    with pytest.raises(ValueError):
        a3.solve('burgers', 100, 'lm', 0, device='cuda')


@pytest.mark.parametrize('bench, P', [('burgers', 100), ('bl', 64)])
def test_s3_passes(bench, P):
    out = a3.s3_check(bench, P)
    assert out['passed'] and out['loss_rel_diff'] <= a3.S3_LOSS_TOL and out['jac_rel_diff'] <= a3.S3_JAC_TOL


# ---------------------------------------------------------------- NiL-Q's rule (2.3): r and N

@pytest.mark.parametrize('bench, P', [('burgers', 100), ('bl', 64), ('pb', 100)])
def test_the_rules_vectors_are_the_losses_and_agree_at_the_frozen_network(bench, P):
    """||N||^2 is the nonlinear loss and ||r||^2 the linearized loss (the addendum: "each squared norm is
    the corresponding loss"); at the network the linearization is frozen at, r = N (chi = 0 up to
    rounding), and after a step chi measures the linearization's error."""
    seen = {}
    real = ls.run_nil_q

    def spy(params, relinearize, lin, inner_cap, full_residual, outer_residuals, **kw):
        params = list(params)
        relinearize()
        r, N = outer_residuals()
        seen.update(r=r, N=N, lin=lin().item(), N_alone=full_residual())
        with torch.no_grad():
            for q in params:
                q.add_(1e-2 * torch.randn_like(q))
        r2, N2 = outer_residuals()
        seen.update(r2=r2, N2=N2, lin2=lin().item())
        return real(params, relinearize, lin, inner_cap, full_residual, outer_residuals, **{**kw, 'deadline': -1.0})
    with mock.patch.object(ls, 'run_nil_q', spy):
        _, rec = a3.solve(bench, P, 'nil_q', 0)
    ref, _ = _package_1_start(bench, P, seed=0)
    N, r = seen['N'], seen['r']
    assert torch.equal(N, seen['N_alone'])
    assert float(N @ N) == pytest.approx(ref['loss'], rel=1e-12)            # the nonlinear loss (check S3)
    assert float(r @ r) == pytest.approx(seen['lin'], rel=1e-12)            # the linearized loss
    assert float(torch.linalg.vector_norm(N - r)) <= 1e-12 * float(torch.linalg.vector_norm(N))
    assert float(seen['r2'] @ seen['r2']) == pytest.approx(seen['lin2'], rel=1e-12)
    assert float(torch.linalg.vector_norm(seen['N2'] - seen['r2'])) > 0       # nonlinear: they now differ
    assert rec['exit'] == 'budget' and rec['nil_q_rule']['n_s'] == 2
