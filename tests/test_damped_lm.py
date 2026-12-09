"""lilq.damped_lm: Package 2's damped step, shared, and item 6's run ended by SciPy's three tests."""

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

    def __init__(self, fn, jac=None):
        self.fn, self.jac = fn, jac

    def vector(self, th):
        return self.fn(th)

    def jacobian(self, th):
        return self.jac(th) if self.jac is not None else torch.autograd.functional.jacobian(self.fn, th)


def rosen(th):
    x = th.reshape(-1, 2)
    return torch.cat([10 * (x[:, 1] - x[:, 0] ** 2), 1 - x[:, 0]])


TH0 = torch.tensor([-1.2, 1.0, 0.5, -0.7])


@pytest.mark.parametrize('tests', dl.TESTS)
def test_converges_by_a_test_to_scipy_s_minimizer(tests):
    from scipy.optimize import least_squares
    out = dl.run_damped_lm(Res(rosen), TH0, tests=tests)
    assert out['exit'] == 'test' and out['test'] in ('gtol', 'ftol', 'xtol', 'ftol and xtol')
    ref = least_squares(lambda x: rosen(torch.as_tensor(x)).numpy(), TH0.numpy(), method='lm')
    np.testing.assert_allclose(out['x'].numpy(), ref.x, atol=1e-6)
    assert out['exit_loss'] <= out['start_loss'] and out['jacobians'] == out['iterations']


def test_unknown_tests_are_refused():
    with pytest.raises(ValueError):
        dl.run_damped_lm(Res(rosen), TH0, tests='dogbox')


def test_gtol_minpack_is_the_largest_cosine():
    J = torch.tensor([[1.0, 0.0], [0.0, 2.0], [1.0, 1.0]])
    r = torch.tensor([1.0, 0.0, 0.0])
    # columns: (1, 0, 1) and (0, 2, 1); J^T r = (1, 0); cosines 1 / sqrt(2) and 0
    assert dl.gtol_value(J, r, 'minpack') == pytest.approx(1 / math.sqrt(2), rel=1e-15)
    assert dl.gtol_value(J, r, 'trf') == 1.0
    assert dl.gtol_value(J, torch.zeros(3), 'minpack') == 0.0


def test_a_consistent_linear_system_ends_by_gtol_at_its_solution():
    A = torch.tensor([[2.0, 1.0], [1.0, 3.0], [0.0, 1.0]])
    x = torch.tensor([0.5, -1.0])
    b = A @ x
    out = dl.run_damped_lm(Res(lambda th: A @ th - b), torch.zeros(2))
    assert out['exit'] == 'test'
    np.testing.assert_allclose(out['x'].numpy(), x.numpy(), atol=1e-9)


def test_first_damping_overflow_is_optimizer_stall():
    """An ascent Jacobian: every trial step raises the loss; with the tests off (tol 0) the damping overflows,
    and the run ends there with the start parameters (no restart)."""
    th0 = torch.tensor([0.3, -0.2])
    res = Res(lambda th: th - 1.0, jac=lambda th: -torch.eye(2))
    out = dl.run_damped_lm(res, th0, tol=0.0)
    assert out['exit'] == 'optimizer_stall' and out['mu_final'] > dl.MU_MAX
    assert torch.equal(out['x'], th0) and out['jacobians'] == 1


def test_non_finite_trial_loss_is_a_failure_at_the_last_parameters():
    th0 = torch.tensor([2.0])

    def fn(th):
        return th if bool(th[0] == 2.0) else torch.tensor([float('nan')])
    out = dl.run_damped_lm(Res(fn, jac=lambda th: torch.eye(1)), th0)
    assert out['exit'] == 'failure' and torch.equal(out['x'], th0)


def test_budget_before_the_first_jacobian():
    out = dl.run_damped_lm(Res(rosen), TH0, deadline=time.perf_counter() - 1.0)
    assert out['exit'] == 'budget' and torch.equal(out['x'], TH0) and out['jacobians'] == 0


def test_xtol_definitions():
    J = torch.eye(2) * 3.0
    r = torch.tensor([1.0, 1.0])
    theta = torch.tensor([1.0, 0.0])
    tiny = torch.tensor([1e-10, 0.0])
    d = torch.diagonal(J.T @ J)
    names, _ = dl.trial_tests(J, r, 2.0, theta, tiny, 2.0, 1.0, d, 'minpack')
    assert 'xtol' in names            # ||S p|| = 3e-10 <= 1e-8 ||S theta|| = 3e-8
    names, _ = dl.trial_tests(J, r, 2.0, theta, tiny, 2.0, 1.0, d, 'trf')
    assert 'xtol' in names            # ||p|| = 1e-10 < 1e-8 (1e-8 + 1)
    big = torch.tensor([1e-3, 0.0])
    assert 'xtol' not in dl.trial_tests(J, r, 2.0, theta, big, 2.0, 1.0, d, 'minpack')[0]


def test_ftol_minpack_needs_actual_and_predicted_small():
    J = torch.eye(1)
    r = torch.tensor([1.0])
    d = torch.ones(1)
    step = torch.tensor([-1e-5])      # prered = (1e-10 + 2 mu 1e-10) / 1 = 3e-10 (mu = 1)
    names, info = dl.trial_tests(J, r, 1.0, torch.tensor([5.0]), step, 1.0 - 3e-10, 1.0, d, 'minpack')
    assert names == ('ftol',) and info['prered'] == pytest.approx(3e-10) and info['ratio'] == pytest.approx(1.0)
    names, _ = dl.trial_tests(J, r, 1.0, torch.tensor([5.0]), step, 0.5, 1.0, d, 'minpack')
    assert 'ftol' not in names        # actual reduction 0.5: not small
    names, _ = dl.trial_tests(J, r, 1.0, torch.tensor([5.0]), step, 1.0 - 3e-11, 1.0, d, 'minpack')
    assert 'ftol' in names            # actred / prered = 0.1 <= 2
    names, _ = dl.trial_tests(J, r, 1.0, torch.tensor([5.0]), torch.tensor([-1e-9]), 1.0 - 2e-9, 1.0, d, 'minpack')
    assert 'ftol' not in names        # actred / prered = 2e-9 / 3e-18: MINPACK's ratio condition fails
