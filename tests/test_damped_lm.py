"""lilq.damped_lm: Package 2's damped step, shared, and item 6's run ended by SciPy's three tests (the
advisor's reply to the first report of Package 6, 1.1)."""

import math
import time

import numpy as np
import pytest
import torch

from lilq import damped_lm as dl


@pytest.fixture(autouse=True)
def _float64():
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(old)


class Res:
    """A residual with r . r as its loss: ``fn`` gives r, its Jacobian by autograd (``jac`` overrides it)."""

    log_columns = ('iteration', 'n_func_evals', 'loss', 'wall_time', 'mu', 'n_jacobian_evals', 'accepted',
                   'restarts', 'eps_ref')

    def __init__(self, fn, jac=None):
        self.fn, self.jac = fn, jac

    def vector(self, th):
        return self.fn(th)

    def jacobian(self, th):
        return self.jac(th) if self.jac is not None else torch.autograd.functional.jacobian(self.fn, th)

    def log_values(self, th):
        return {}


def rosen(th):
    x = th.reshape(-1, 2)
    return torch.cat([10 * (x[:, 1] - x[:, 0] ** 2), 1 - x[:, 0]])


def rosen_sin(th):
    x = th.reshape(-1, 2)
    return torch.cat([10 * (x[:, 1] - x[:, 0] ** 2), 1 - x[:, 0], 0.1 * torch.sin(3 * x[:, 1])])


TH0 = torch.tensor([-1.2, 1.0, 0.5, -0.7])


def test_converges_by_a_test_to_scipy_s_minimizer():
    from scipy.optimize import least_squares
    out = dl.run_damped_lm(Res(rosen), TH0)
    assert out['exit'] == 'test' and out['test'] in ('gtol', 'ftol', 'xtol', 'ftol and xtol')
    ref = least_squares(lambda x: rosen(torch.as_tensor(x)).numpy(), TH0.numpy(), method='trf')
    np.testing.assert_allclose(out['x'].numpy(), ref.x, atol=1e-6)
    assert out['exit_loss'] <= out['start_loss'] and out['jacobians'] == out['iterations']


def test_with_the_tests_off_it_is_package2s_lm(tmp_path):
    """tol = 0 switches the three tests off; Package 2's lm with no target and no caps then takes the same
    steps, restarts once and ends at the same parameters, both by optimizer_stall."""
    from experiments import p2_8_lm_networks as p28
    th0 = torch.tensor([-1.2, 1.0, 0.5, -0.7, 2.0, 2.0])
    out = dl.run_damped_lm(Res(rosen_sin), th0, tol=0.0)
    theta, s = p28.lm(Res(rosen_sin), th0.clone(), -1.0, lambda t: 0.0, tmp_path / 'log.csv',
                      max_iterations=10 ** 9, wall_cap_s=math.inf)
    assert out['exit'] == s['stopping_reason'] == 'optimizer_stall'
    assert torch.equal(out['x'], theta) and out['restarts'] == s['lm_restarts'] == 1
    assert out['jacobians'] == s['n_jacobian_evals'] and out['evaluations'] == s['total_line_searches']


def test_a_consistent_linear_system_ends_by_gtol_at_its_solution():
    A = torch.tensor([[2.0, 1.0], [1.0, 3.0], [0.0, 1.0]])
    x = torch.tensor([0.5, -1.0])
    b = A @ x
    out = dl.run_damped_lm(Res(lambda th: A @ th - b), torch.zeros(2))
    assert out['exit'] == 'test'
    np.testing.assert_allclose(out['x'].numpy(), x.numpy(), atol=1e-9)


def test_gtol_is_the_largest_gradient_component_before_a_step():
    out = dl.run_damped_lm(Res(lambda th: 1e-9 * th, jac=lambda th: 1e-9 * torch.eye(2)), torch.tensor([3.0, -4.0]))
    assert out['exit'] == 'test' and out['test'] == 'gtol' and out['jacobians'] == 1
    assert out['test_detail']['g_max'] == pytest.approx(4e-18)


def test_damping_overflow_after_one_restart_is_optimizer_stall():
    """An ascent Jacobian: every trial step raises the loss. The first overflow resets mu (a restart); the
    second, with no accepted step between, ends the run at the start parameters."""
    th0 = torch.tensor([0.3, -0.2])
    res = Res(lambda th: th - 1.0, jac=lambda th: -torch.eye(2))
    out = dl.run_damped_lm(res, th0)
    assert out['exit'] == 'optimizer_stall' and out['mu_final'] > dl.MU_MAX
    assert torch.equal(out['x'], th0) and out['restarts'] == 1 and out['jacobians'] == 2


def test_non_finite_trial_loss_is_a_failure_at_the_last_parameters():
    th0 = torch.tensor([2.0])

    def fn(th):
        return th if bool(th[0] == 2.0) else torch.tensor([float('nan')])
    out = dl.run_damped_lm(Res(fn, jac=lambda th: torch.eye(1)), th0)
    assert out['exit'] == 'failure' and torch.equal(out['x'], th0)


def test_budget_before_the_first_jacobian():
    out = dl.run_damped_lm(Res(rosen), TH0, deadline=time.perf_counter() - 1.0)
    assert out['exit'] == 'budget' and torch.equal(out['x'], TH0) and out['jacobians'] == 0


def test_accepted_step_tests_are_scipys():
    J = torch.eye(2) * 3.0
    r = torch.tensor([1.0, 1.0])
    g = J.T @ r
    theta = torch.tensor([1.0, 0.0])
    # xtol: ||s|| < 1e-8 (1e-8 + ||theta||)
    names, _ = dl.accepted_step_tests(J, g, 1.0, 0.5, theta, torch.tensor([1e-9, 0.0]))
    assert 'xtol' in names
    names, _ = dl.accepted_step_tests(J, g, 1.0, 0.5, theta, torch.tensor([2e-8, 0.0]))
    assert 'xtol' not in names
    # ftol: dF < 1e-8 F_old and ratio > 0.25, ratio = dF / -(g . s + s . H s / 2)
    zero = torch.zeros(2)             # theta = 0: xtol needs ||s|| < 1e-16, so it stays out of these
    s = torch.tensor([-1e-9, 0.0])    # predicted reduction about 3e-9
    pred = -(float(g @ s) + 0.5 * float((J @ s) @ (J @ s)))
    names, info = dl.accepted_step_tests(J, g, 1.0, 1.0 - 0.5 * pred, zero, s)
    assert info['predicted'] == pred and info['ratio'] == pytest.approx(0.5, rel=1e-6) and names == ('ftol',)
    names, _ = dl.accepted_step_tests(J, g, 1.0, 1.0 - 0.2 * pred, zero, s)
    assert names == ()                # ratio 0.2
    s6 = torch.tensor([-1e-6, 0.0])
    pred6 = -(float(g @ s6) + 0.5 * float((J @ s6) @ (J @ s6)))
    names, _ = dl.accepted_step_tests(J, g, 1.0, 1.0 - 0.5 * pred6, zero, s6)
    assert names == ()                # dF = 1.5e-6: not below 1e-8 F_old
    both, _ = dl.accepted_step_tests(J, g, 1.0, 1.0 - 0.5 * pred, theta, s)
    assert both == ('ftol', 'xtol')   # recorded as 'ftol and xtol'
