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

**Item 6's run** (:func:`run_damped_lm`; Package 6, 8.2: "your ``p2_8_lm_networks.lm`` with the three tests of
SciPy's ``least_squares`` at 1e-8 ... the damping overflow is flagged ``optimizer_stall``"). The run ends by
the first of: one of the three tests (exit ``test``), the first damping overflow (``optimizer_stall``; no
restart, the user's decision of 9 December 2026), a non-finite loss (``failure``), the clock (``budget``).
No iteration cap, no target. The tests, at ``tol`` = 1e-8 each:

- ``tests='minpack'`` (the default: SciPy's ``method='lm'``, i.e. MINPACK's ``lmder``, carried onto the damped
  step):
  - ``gtol``, at each new Jacobian: the largest cosine between r and a column of J,
    max_j |J_j . r| / (||J_j|| ||r||) <= gtol (columns of norm zero skipped; 0 if r = 0). As MINPACK.
  - ``ftol``, at each trial step: actred = 1 - (||r_new|| / ||r||)^2 (-1 if 0.1 ||r_new|| >= ||r||),
    prered = (||J p||^2 + 2 mu ||D p||^2) / ||r||^2, the model's predicted relative reduction (for the
    damped step this is MINPACK's formula with par = mu); the test is |actred| <= ftol, prered <= ftol and
    actred / prered <= 2. As MINPACK.
  - ``xtol``, at each trial step: ||S p|| <= xtol ||S theta||, S = the column norms of J, sqrt(diag(J^T J)).
    MINPACK compares its trust-region radius with xtol ||S x||; the damped step has no radius, so the trial
    step's scaled length takes its place (the user's decision, 9 December 2026). MINPACK's S is the
    running maximum of the column norms; here it is the current Jacobian's, as decided.
  - ``ftol`` and ``xtol`` together: test ``ftol and xtol`` (MINPACK's info 3).
- ``tests='trf'`` (SciPy's ``method='trf'`` definitions, unbounded):
  - ``gtol``, at each new Jacobian: ||J^T r||_inf < gtol;
  - ``ftol``, at each trial step: dF < ftol F and ratio > 0.25, with F = r . r / 2, dF its actual reduction
    and ratio = dF over the model's predicted reduction;
  - ``xtol``, at each trial step: ||p|| < xtol (xtol + ||theta||).

A test that fires on a rejected trial step ends the run at the current parameters (the step is not taken),
as in both SciPy methods.

**The clock.** ``deadline`` (``time.perf_counter()`` seconds) is checked before each Jacobian and after each
rejected trial step (as F2 checks its wall cap), so a ``budget`` run can pass it by up to one Jacobian and
one residual evaluation. The parameters returned on a ``budget``, ``failure`` or ``optimizer_stall`` exit
are the current ones: only steps that lower the loss are taken, so they have the smallest loss evaluated.
"""

import math
import time
from dataclasses import dataclass

import torch

MU0, MU_UP, MU_DOWN, MU_MAX, DIAG_FLOOR = 1e-3, 5.0, 0.2, 1e16, 1e-12
TOL = 1e-8
TESTS = ('minpack', 'trf')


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


def damped_step(res, theta, r, loss, J, mu, timed_out, on_trial=None):
    """One F2 iteration from the Jacobian ``J`` at ``theta``: trial steps with growing damping until one lowers
    the loss, the damping overflows or ``timed_out()`` (checked after each rejected step). ``on_trial(step,
    loss_new, mu, d)``, if given, sees every trial step before it is accepted or rejected and may return a
    value that ends the iteration (``Step.stop``); the step is then taken only if it lowered the loss."""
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
            stop = on_trial(step, loss_new, mu, d) if on_trial is not None else None
            if loss_new < loss:
                return Step(theta + step, r_new, loss_new, mu * MU_DOWN, True, False, False, evaluations, stop)
            if stop is not None:
                return Step(theta, r, loss, mu, False, False, False, evaluations, stop)
        mu *= MU_UP
        if mu > MU_MAX:
            return Step(theta, r, loss, mu, False, True, False, evaluations)
        if timed_out():
            return Step(theta, r, loss, mu, False, False, True, evaluations)


def gtol_value(J, r, tests):
    """The quantity the ``gtol`` test compares: MINPACK's largest cosine, or ``trf``'s ||J^T r||_inf."""
    g = J.T @ r
    if tests == 'trf':
        return float(g.abs().max())
    rn = float(torch.linalg.norm(r))
    if rn == 0.0:
        return 0.0
    cols = torch.linalg.norm(J, dim=0)
    nz = cols > 0
    if not bool(nz.any()):
        return 0.0
    return float((g[nz].abs() / (cols[nz] * rn)).max())


def trial_tests(J, r, loss, theta, step, loss_new, mu, d, tests, tol=TOL):
    """The ``ftol`` and ``xtol`` tests at one trial step: the names of those that hold (a tuple, possibly
    empty), and the quantities they compared."""
    Jp = J @ step
    jp2 = float(Jp @ Jp)
    damp2 = float(mu * torch.sum(d * step * step))
    if tests == 'trf':
        F = loss / 2
        dF = (loss - loss_new) / 2
        pred = (jp2 + 2 * damp2) / 2
        ratio = dF / pred if pred > 0 else 0.0
        ftol = dF < tol * F and ratio > 0.25
        xtol = float(torch.linalg.norm(step)) < tol * (tol + float(torch.linalg.norm(theta)))
        info = {'dF': dF, 'F': F, 'ratio': ratio}
    else:
        actred = 1.0 - loss_new / loss if (math.isfinite(loss_new) and 0.1 * math.sqrt(loss_new) < math.sqrt(loss)) else -1.0
        prered = (jp2 + 2 * damp2) / loss if loss > 0 else 0.0
        ratio = actred / prered if prered != 0 else 0.0
        ftol = abs(actred) <= tol and prered <= tol and 0.5 * ratio <= 1
        S = torch.sqrt(torch.diagonal(J.T @ J))
        xtol = float(torch.linalg.norm(S * step)) <= tol * float(torch.linalg.norm(S * theta))
        info = {'actred': actred, 'prered': prered, 'ratio': ratio}
    names = tuple(n for n, ok in (('ftol', ftol), ('xtol', xtol)) if ok)
    return names, info


def run_damped_lm(res, theta0, deadline=None, tests='minpack', tol=TOL, mu0=MU0):
    """Item 6's Levenberg-Marquardt (module docstring). ``res`` has ``vector(theta)`` (r, with loss r . r) and
    ``jacobian(theta)``. Returns a dict: ``x`` (the exit parameters), ``exit``, ``test``, ``iterations`` (the
    Jacobians), ``evaluations`` (residual evaluations, the start's included), ``jacobians``, ``solver_s``,
    ``start_loss``, ``exit_loss``, ``mu_final``, ``tests`` and the quantities of the test that fired."""
    if tests not in TESTS:
        raise ValueError(f'tests must be one of {TESTS}')
    deadline = math.inf if deadline is None else deadline
    t0 = time.perf_counter()
    timed_out = lambda: time.perf_counter() > deadline  # noqa: E731
    theta = theta0.clone()
    r = res.vector(theta)
    loss = float(r @ r)
    start_loss = loss
    evaluations, jacobians, mu = 1, 0, mu0
    exit_, test, detail = None, None, {}
    if not math.isfinite(loss):
        exit_ = 'failure'
    while exit_ is None:
        if timed_out():
            exit_ = 'budget'
            break
        J = res.jacobian(theta)
        jacobians += 1
        gval = gtol_value(J, r, tests)
        if (gval < tol) if tests == 'trf' else (gval <= tol):
            exit_, test, detail = 'test', 'gtol', {'gtol_value': gval}
            break

        def on_trial(step, loss_new, mu_t, d, J=J, r=r, loss=loss, theta=theta):
            if not math.isfinite(loss_new):
                return ('failure', None, {'loss_new': loss_new})
            names, info = trial_tests(J, r, loss, theta, step, loss_new, mu_t, d, tests, tol)
            return ('test', ' and '.join(names), info) if names else None

        s = damped_step(res, theta, r, loss, J, mu, timed_out, on_trial)
        evaluations += s.evaluations
        theta, r, loss, mu = s.theta, s.r, s.loss, s.mu
        if s.stop is not None:
            exit_, test, detail = s.stop
        elif s.lost:
            exit_ = 'optimizer_stall'
        elif s.out_of_time:
            exit_ = 'budget'
    return {'x': theta, 'exit': exit_, 'test': test, 'iterations': jacobians, 'evaluations': evaluations,
            'jacobians': jacobians, 'solver_s': time.perf_counter() - t0, 'start_loss': start_loss,
            'exit_loss': loss, 'mu_final': mu, 'tests': tests, 'tol': tol, 'test_detail': detail}
