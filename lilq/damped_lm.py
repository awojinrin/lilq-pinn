"""
The damped Levenberg-Marquardt of Package 2 (F2), and its run ended by SciPy's three tests (Package 6)
=====================================================================================================

**The damped step (F2)** (:func:`damped_step`), used by Package 2's ``p2_8_lm_networks.lm`` and by
:func:`run_damped_lm`:
- the step solves (J^T J + mu D^2) dtheta = -J^T r by Cholesky, D^2 = diag(J^T J) floored at
  ``DIAG_FLOOR``;
- a step is accepted if and only if the loss r . r decreases; mu is multiplied by ``MU_DOWN`` on an
  accepted step and by ``MU_UP`` on a rejected step or a failed factorization;
- the damping overflows when mu exceeds ``MU_MAX`` without an accepted step.

**Item 6's run** (:func:`run_damped_lm`): the advisor's reply to the first report (9 December 2026),
Section 1.1, "your option (b)": ``p2_8_lm_networks.lm`` with three tests added at ``tol`` = 1e-8, those of
``scipy.optimize._lsq.common.check_termination`` and the gradient test of ``trf``. With F = r . r / 2,
g = J^T r, H = J^T J, s the accepted step and theta the parameters before it:

- ``gtol``: before each step, stop when max |g_i| < tol;
- ``ftol``: after an accepted step, stop when F_old - F_new < tol F_old and ratio > 0.25, with
  ratio = (F_old - F_new) / (-(g . s + s . H s / 2)) (0 if that denominator is not positive);
- ``xtol``: after an accepted step, stop when ||s|| < tol (tol + ||theta||).

``ftol`` and ``xtol`` holding at the same step is recorded as ``ftol and xtol``. Everything else is
``p2_8_lm_networks.lm``'s: the damping and its updates, and its exit, the damping overflow after one restart
(the first overflow resets mu to ``MU0``; a second one with no accepted step in between ends the run),
flagged ``optimizer_stall``. The loss target, the 2,000-iteration cap and the 15-minute cap are off, and
no error is evaluated in the loop. A non-finite loss at a trial step ends the run as ``failure``
(Package 6, 8.6), and the safeguard as ``budget``. Float64.

**The clock.** ``deadline`` (``time.perf_counter()`` seconds) is checked before each Jacobian and after each
rejected trial step (as F2 checks its wall cap), so a ``budget`` run can pass it by up to one Jacobian and
one residual evaluation. The parameters returned on any exit are the current ones: only steps that lower
the loss are taken, so they have the smallest loss evaluated.
"""

import math
import time
from dataclasses import dataclass

import torch

MU0, MU_UP, MU_DOWN, MU_MAX, DIAG_FLOOR = 1e-3, 5.0, 0.2, 1e16, 1e-12
TOL = 1e-8
TESTS = "SciPy's check_termination (ftol, xtol) and trf's gradient test (gtol), at 1e-8"


@dataclass
class Step:
    theta: torch.Tensor
    r: torch.Tensor
    loss: float
    mu: float
    accepted: bool
    lost: bool                  # the damping overflowed
    out_of_time: bool
    evaluations: int
    stop: object = None         # what ``on_trial`` returned to end the run (None: go on)
    step: torch.Tensor = None   # the accepted step


def damped_step(res, theta, r, loss, J, mu, timed_out, on_trial=None):
    """One F2 iteration from the Jacobian ``J`` at ``theta``: trial steps with growing damping until one lowers
    the loss, the damping overflows or ``timed_out()`` (checked after each rejected step). ``on_trial(loss_new)``,
    if given, sees every trial loss before the step is accepted or rejected and may return a value that ends
    the iteration (``Step.stop``) without taking the step."""
    H = J.T @ J
    g = J.T @ r
    d = torch.diagonal(H).clamp_min(DIAG_FLOOR)
    evaluations = 0
    while True:
        A = H.clone()
        A.diagonal().add_(mu * d)
        Lc, info = torch.linalg.cholesky_ex(A)
        if info.item() == 0:
            step = -torch.cholesky_solve(g.unsqueeze(1), Lc).squeeze(1)
            r_new = res.vector(theta + step)
            evaluations += 1
            loss_new = float(r_new @ r_new)
            stop = on_trial(loss_new) if on_trial is not None else None
            if stop is not None:
                return Step(theta, r, loss, mu, False, False, False, evaluations, stop)
            if loss_new < loss:
                return Step(theta + step, r_new, loss_new, mu * MU_DOWN, True, False, False, evaluations, None, step)
        mu *= MU_UP
        if mu > MU_MAX:
            return Step(theta, r, loss, mu, False, True, False, evaluations)
        if timed_out():
            return Step(theta, r, loss, mu, False, False, True, evaluations)


def accepted_step_tests(J, g, F_old, F_new, theta, step, tol=TOL):
    """``ftol`` and ``xtol`` after an accepted step (module docstring): the names of those that hold (a tuple,
    possibly empty) and the quantities they compared."""
    Js = J @ step
    pred = -(float(g @ step) + 0.5 * float(Js @ Js))
    dF = F_old - F_new
    ratio = dF / pred if pred > 0 else 0.0
    step_norm, theta_norm = float(torch.linalg.norm(step)), float(torch.linalg.norm(theta))
    ftol = dF < tol * F_old and ratio > 0.25
    xtol = step_norm < tol * (tol + theta_norm)
    names = tuple(n for n, ok in (('ftol', ftol), ('xtol', xtol)) if ok)
    return names, {'dF': dF, 'F_old': F_old, 'predicted': pred, 'ratio': ratio, 'step_norm': step_norm,
                   'theta_norm': theta_norm}


def run_damped_lm(res, theta0, deadline=None, tol=TOL, mu0=MU0):
    """Item 6's Levenberg-Marquardt (module docstring). ``res`` has ``vector(theta)`` (r, with loss r . r) and
    ``jacobian(theta)``. Returns a dict: ``x`` (the exit parameters), ``exit``, ``test``, ``iterations`` (the
    Jacobians), ``evaluations`` (residual evaluations, the start's included), ``jacobians``, ``restarts``,
    ``solver_s``, ``start_loss``, ``exit_loss``, ``mu_final`` and the quantities of the test that fired."""
    deadline = math.inf if deadline is None else deadline
    t0 = time.perf_counter()
    timed_out = lambda: time.perf_counter() > deadline  # noqa: E731
    theta = theta0.clone()
    r = res.vector(theta)
    loss = float(r @ r)
    start_loss = loss
    evaluations, jacobians, restarts, restarted, mu = 1, 0, 0, False, mu0
    exit_, test, detail = None, None, {}
    if not math.isfinite(loss):
        exit_ = 'failure'
    while exit_ is None:
        if timed_out():
            exit_ = 'budget'
            break
        J = res.jacobian(theta)
        jacobians += 1
        g = J.T @ r
        gmax = float(g.abs().max())
        if gmax < tol:
            exit_, test, detail = 'test', 'gtol', {'g_max': gmax}
            break
        s = damped_step(res, theta, r, loss, J, mu, timed_out,
                        lambda loss_new: None if math.isfinite(loss_new) else {'loss_new': loss_new})
        evaluations += s.evaluations
        if s.stop is not None:
            exit_, detail = 'failure', s.stop
        elif s.accepted:
            names, info = accepted_step_tests(J, g, loss / 2, s.loss / 2, theta, s.step, tol)
            theta, r, loss, mu, restarted = s.theta, s.r, s.loss, s.mu, False
            if names:
                exit_, test, detail = 'test', ' and '.join(names), info
        elif s.lost:
            if restarted:
                exit_, mu = 'optimizer_stall', s.mu
            else:
                mu, restarted = mu0, True
                restarts += 1
        elif s.out_of_time:
            exit_, mu = 'budget', s.mu
    return {'x': theta, 'exit': exit_, 'test': test, 'iterations': jacobians, 'evaluations': evaluations,
            'jacobians': jacobians, 'restarts': restarts, 'solver_s': time.perf_counter() - t0,
            'start_loss': start_loss, 'exit_loss': loss, 'mu_final': mu, 'tests': TESTS, 'tol': tol,
            'test_detail': detail}
