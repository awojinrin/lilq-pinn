"""
Library solvers ended by their own stopping tests (Package 5, Addendum 3)
=========================================================================

Addendum 3 asks how long each method takes "stopped the way users normally stop
it": every optimizer is the library's, called so that the library's own test can
end the run, at its default tolerances. This module holds the generic drivers;
the problem (the loss, the linearization) comes in as callables.

**PyTorch L-BFGS** (Section 2.1): ``torch.optim.LBFGS`` with ``lr=1``,
``max_iter = max_eval = 10**9``, ``tolerance_grad = 1e-7``,
``tolerance_change = 1e-9``, ``history_size = 100``, strong-Wolfe line search,
and ONE call of ``step``: the library ends it. Its tests, in the order PyTorch
applies them: the largest gradient component at most ``tolerance_grad``; the
direction not a descent direction (``gtd > -tolerance_change``); the step
``max|t d|`` at most ``tolerance_change``; the loss changing by less than
``tolerance_change``. The addendum names the first ``gradient`` and the others
``change``. PyTorch keeps no gradient of the point it stops at (the last one is
a local of ``step``, and the parameters' ``.grad`` can belong to a rejected
line-search trial), so the exit is read with one more evaluation at the
returned point, off the clock (:func:`exit_state`).

**The safeguard** (Section 4): the closure raises :class:`Safeguard` once the
clock passes the deadline; the run then ends at the parameters with the
smallest loss the closure evaluated (``budget``). A non-finite loss raises
:class:`NonFinite` at once (``failure``; the parameters are set to the
smallest finite loss evaluated, so that the record stays readable). PyTorch's
strong-Wolfe search does not recover from a non-finite trial point (every
comparison with NaN is false, so it extrapolates further), so stopping at the
first one changes no run that could have gone on.

**Adam then L-BFGS** (2.2): ``torch.optim.Adam(lr=1e-3)``, 10,000 full-batch
steps, then the L-BFGS call from the parameters Adam ends with.

**SciPy's least squares** (:func:`run_least_squares`): MINPACK
Levenberg-Marquardt for the networks (:func:`run_minpack_lm`) and the trust
region for LiL-Q's system (:func:`run_trf`, ``method='trf'`` at its defaults:
``ftol = xtol = gtol = 1e-8``, ``max_nfev`` = 100 n). Its status 0 (the
evaluation limit) is the exit ``limit``; statuses 1 to 4 (the tolerances) are
``test``.

**MINPACK Levenberg-Marquardt** (2.4): ``scipy.optimize.least_squares(fun,
theta0, jac=jac, method='lm', x_scale='jac')``, every other argument at its
default (``ftol = xtol = gtol = 1e-8``; ``max_nfev`` = 100 times the number of
parameters). ``fun`` and ``jac`` are wrapped to read the clock before each
evaluation, to count them and to remember the point of the last completed
Jacobian evaluation: a budget or failure exit ends there (Section 4). SciPy
1.17 evaluates ``fun`` and ``jac`` at the start before calling MINPACK, and
``jac`` once more at the returned point; both belong to the library's call and
stay on the clock. The exit loss is ``r . r`` at the exit point, evaluated off
the clock.

**NiL-Q** (2.3, the updated addendum of 19 November 2026): the outer loop
relinearizes, then makes one L-BFGS call on the linearized loss with the inner
cap of item 3 as ``max_iter``. It ends by the termination rule of the
manuscript (Algorithm 1), on quantities of the outer iteration only. With
r^(k) the linearized residual vector after the inner solve and N^(k+1) the
nonlinear one at the new parameters (both with the loss's row weights, so
that their squared norms are the losses), and
chi_k = ||N^(k+1) - r^(k)|| / ||r^(k)|| (``lilq.instrumentation.phase_indicator``):
- ``converged``, tested first as in Algorithm 1: ||N^(k+1)|| <= sqrt(eps_mach) ||N^(0)||;
- ``stalled``: the stall detector (``lilq.instrumentation.stall_flag``,
  tau_chi = 0.1, tau_r = 0.01) holds at n_s = 2 successive steps, the first
  possible at k = 2 (the LiL-Q runs' ``p4_common.iterate_to_rule``);
- ``optimizer_stall``: an outer iteration that leaves the parameters unchanged
  (Package 1's exit, kept).
chi_k, ||r^(k)|| and ||N^(k+1)|| are recorded at every outer step. By
default ONE optimizer serves the whole run, as in Package 1 and item 3 (its
curvature pairs carry over); ``fresh_per_linearization`` gives each
linearized problem a new one (the user's decision of 18 November 2026: A by
default, B available, the question put to the advisor). Its safeguard exit
is the outer iterate with the smallest nonlinear loss: the closure evaluates
the linearized loss, whose values on different linearizations do not
compare.
"""

import math
import time

import torch
from torch.nn.utils import parameters_to_vector, vector_to_parameters

LBFGS_SETTINGS = dict(lr=1.0, max_iter=10 ** 9, max_eval=10 ** 9, tolerance_grad=1e-7, tolerance_change=1e-9,
                      history_size=100, line_search_fn='strong_wolfe')
ADAM_STEPS = 10_000
ADAM_LR = 1e-3
SAFEGUARD_S = 3600.0
EXITS = ('test', 'budget', 'failure')
MINPACK_TESTS = (1, 2, 3, 4)       # SciPy's statuses for gtol, ftol, xtol, ftol and xtol
LIFTED_NFEV = 10 ** 9              # Package 6, 8.2: trf's evaluation cap lifted (the network cross-check's value)


class Safeguard(Exception):
    """The clock passed the deadline (Section 4)."""


class NonFinite(Exception):
    """An evaluation gave a non-finite loss."""


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def lbfgs(params, max_iter=None):
    """The library L-BFGS of Section 2.1 (``max_iter``: NiL-Q's inner cap)."""
    settings = dict(LBFGS_SETTINGS)
    if max_iter is not None:
        settings['max_iter'] = max_iter
    return torch.optim.LBFGS(params, **settings)


class Tracker:
    """The evaluations of one run: their count, the first and the smallest loss and
    the parameters that gave it, and the clock's deadline (``None``: no safeguard)."""

    def __init__(self, params, deadline=None):
        self.params = list(params)
        self.deadline = deadline
        self.evaluations = 0
        self.first_loss = None
        self.best_loss = math.inf
        self.best_x = None

    def check_clock(self):
        if self.deadline is not None and time.perf_counter() > self.deadline:
            raise Safeguard

    def seen(self, value, keep_best=True):
        self.evaluations += 1
        if self.first_loss is None:
            self.first_loss = value
        if not math.isfinite(value):
            raise NonFinite
        if keep_best and value < self.best_loss:
            self.best_loss = value
            self.best_x = parameters_to_vector(self.params).detach().clone()

    def offer(self, value):
        """An outer iterate's loss (NiL-Q): kept if it is the smallest so far."""
        if math.isfinite(value) and value < self.best_loss:
            self.best_loss = value
            self.best_x = parameters_to_vector(self.params).detach().clone()

    def restore_best(self):
        if self.best_x is not None:
            with torch.no_grad():
                vector_to_parameters(self.best_x, self.params)


def _closure(optimizer, loss_fn, tracker, keep_best=True):
    def closure():
        tracker.check_clock()
        optimizer.zero_grad()
        loss = loss_fn()
        loss.backward()
        tracker.seen(loss.item(), keep_best)
        return loss
    return closure


def _iterations(optimizer):
    return optimizer.state[optimizer._params[0]].get('n_iter', 0)


def lbfgs_call(optimizer, loss_fn, tracker, keep_best=True):
    """One ``step`` call: the library ends it. Returns the iterations it made."""
    before = _iterations(optimizer)
    optimizer.step(_closure(optimizer, loss_fn, tracker, keep_best))
    return _iterations(optimizer) - before


def exit_state(params, loss_fn, tolerance_grad=LBFGS_SETTINGS['tolerance_grad']):
    """``(loss, largest absolute gradient component, test)`` at the current
    parameters: one evaluation, for the record (off the clock). ``test`` is
    ``gradient`` if that component is at most ``tolerance_grad``, else ``change``."""
    params = list(params)
    for p in params:
        p.grad = None
    loss = loss_fn()
    loss.backward()
    g = max(float(p.grad.abs().max()) for p in params if p.grad is not None)
    for p in params:
        p.grad = None
    return float(loss.item()), g, ('gradient' if g <= tolerance_grad else 'change')


def _result(exit_, tracker, iterations, solver_s, **extra):
    return {'exit': exit_, 'iterations': int(iterations), 'evaluations': int(tracker.evaluations),
            'solver_s': solver_s, 'first_loss': tracker.first_loss, **extra}


def _finish(exit_, tracker, params, loss_fn, iterations, t0, **extra):
    """The exit record: the clock stops, the parameters are the library's (test) or
    the smallest-loss ones (budget, failure), then the off-clock exit evaluation."""
    _sync()
    solver_s = time.perf_counter() - t0
    if exit_ != 'test':
        tracker.restore_best()
    loss, gmax, test = exit_state(params, loss_fn)
    return _result(exit_, tracker, iterations, solver_s, exit_loss=loss, grad_max=gmax,
                   test=test if exit_ == 'test' else None, **extra)


def run_lbfgs(params, loss_fn, deadline=None, adam_steps=0, adam_lr=ADAM_LR):
    """NiL-N or LiL-N by the library: ``adam_steps`` Adam steps (2.2; 0 for plain
    L-BFGS), then one L-BFGS call to its own test. The clock runs from the call;
    ``deadline`` is the safeguard's absolute ``time.perf_counter()`` value."""
    params = list(params)
    tracker = Tracker(params, deadline)
    t0 = time.perf_counter()
    adam_done, opt = 0, None
    try:
        if adam_steps:
            adam = torch.optim.Adam(params, lr=adam_lr)
            step = _closure(adam, loss_fn, tracker)
            for _ in range(adam_steps):
                step()
                adam.step()
                adam_done += 1
        opt = lbfgs(params)
        lbfgs_call(opt, loss_fn, tracker)
        exit_ = 'test'
    except Safeguard:
        exit_ = 'budget'
    except NonFinite:
        exit_ = 'failure'
    iterations = _iterations(opt) if opt is not None else 0      # a step cut short counts
    return _finish(exit_, tracker, params, loss_fn, iterations, t0, adam_steps=adam_done, start_loss=tracker.first_loss)


def run_nil_q(params, relinearize, linearized_loss_fn, inner_cap, full_residual_fn, outer_residuals_fn,
              deadline=None, fresh_per_linearization=False, tau_chi=None, tau_r=None, n_s=None):
    """NiL-Q by the library, ended by Algorithm 1's rule (2.3). ``relinearize()`` freezes the
    linearization at the current parameters; ``linearized_loss_fn()`` returns the linearized loss
    tensor; ``full_residual_fn()`` the weighted nonlinear residual vector N at the current
    parameters; ``outer_residuals_fn()`` the pair ``(r, N)``, r the weighted linearized residual
    vector of the current linearization, both at the current parameters."""
    from lilq.instrumentation import (DEFAULT_N_S, DEFAULT_TAU_CHI, DEFAULT_TAU_R, EPS_MACH, phase_indicator,
                                      stall_flag)
    tau_chi = DEFAULT_TAU_CHI if tau_chi is None else tau_chi
    tau_r = DEFAULT_TAU_R if tau_r is None else tau_r
    n_s = DEFAULT_N_S if n_s is None else n_s
    params = list(params)
    tracker = Tracker(params, deadline)
    t0 = time.perf_counter()
    iterations, outer, steps = 0, 0, []
    opt, start, exit_, test = None, None, None, None
    norm = lambda v: float(torch.linalg.vector_norm(v.detach()))      # noqa: E731
    try:
        tracker.check_clock()
        n0 = norm(full_residual_fn())
        start = n0 * n0
        if not math.isfinite(start):
            raise NonFinite
        tracker.offer(start)
        r_prev, run = None, 0
        while True:
            relinearize()
            if opt is None or fresh_per_linearization:
                opt = lbfgs(params, max_iter=inner_cap)
            before = parameters_to_vector(params).detach().clone()
            inner = lbfgs_call(opt, linearized_loss_fn, tracker, keep_best=False)
            iterations += inner
            tracker.check_clock()
            r, N = outer_residuals_fn()
            rn, Nn = norm(r), norm(N)
            if not math.isfinite(Nn):
                raise NonFinite
            chi = phase_indicator(N.detach().cpu().numpy(), r.detach().cpu().numpy())
            flag = r_prev is not None and stall_flag(chi, rn, r_prev, tau_chi, tau_r)
            run = run + 1 if flag else 0
            steps.append({'k': outer, 'chi': chi, 'norm_r': rn, 'norm_N_next': Nn, 'loss': Nn * Nn,
                          'stall_flag': bool(flag), 'inner_iterations': int(inner)})
            tracker.offer(Nn * Nn)
            outer += 1
            if Nn <= math.sqrt(EPS_MACH) * n0:
                exit_, test = 'test', 'converged'
            elif run >= n_s:
                exit_, test = 'test', 'stalled'
            elif torch.equal(parameters_to_vector(params).detach(), before):
                exit_, test = 'test', 'optimizer_stall'
            if exit_:
                break
            r_prev = rn
    except Safeguard:
        exit_ = 'budget'
    except NonFinite:
        exit_ = 'failure'
    _sync()
    solver_s = time.perf_counter() - t0
    if exit_ != 'test':
        tracker.restore_best()
    nx = norm(full_residual_fn())
    return _result(exit_, tracker, iterations, solver_s, exit_loss=nx * nx, grad_max=None, start_loss=start,
                   test=test, outer_iterations=outer, outer_steps=steps,
                   rule={'tau_chi': tau_chi, 'tau_r': tau_r, 'n_s': n_s, 'converged': 'sqrt(eps_mach) ||N^(0)||'},
                   fresh_per_linearization=bool(fresh_per_linearization))


def run_minpack_lm(fun, jac, theta0, deadline=None):
    """Network Levenberg-Marquardt by MINPACK (2.4): :func:`run_least_squares` with
    ``method='lm', x_scale='jac'``."""
    return run_least_squares(fun, jac, theta0, deadline=deadline, method='lm', x_scale='jac')


def run_trf(fun, jac, theta0, deadline=None, max_nfev=None, x_scale=None):
    """LiL-Q's system by the library trust region (2, 3.1): :func:`run_least_squares`
    with ``method='trf'`` and every other argument at its default. Package 6 (8.2) lifts the evaluation
    cap (``max_nfev=LIFTED_NFEV``) and, for the networks' cross-check, adds ``x_scale='jac'``; None keeps
    SciPy's default."""
    options = {'method': 'trf'}
    if max_nfev is not None:
        options['max_nfev'] = max_nfev
    if x_scale is not None:
        options['x_scale'] = x_scale
    return run_least_squares(fun, jac, theta0, deadline=deadline, **options)


def run_least_squares(fun, jac, theta0, deadline=None, **options):
    """``scipy.optimize.least_squares(fun, theta0, jac=jac, **options)``, the clock read
    before each evaluation. ``fun(x)`` returns the residual vector and ``jac(x)`` its
    Jacobian, both float64 NumPy arrays; ``x`` is a NumPy vector. Returns the exit
    record with ``x``, the exit parameters."""
    import numpy as np                     # here, not at the top: lilq.blas_threads must load first
    from scipy.optimize import least_squares
    theta0 = np.asarray(theta0, dtype=np.float64)
    seen = {'evaluations': 0, 'jacobians': 0, 'first': None, 'last_jac_x': None}

    def clock():
        if deadline is not None and time.perf_counter() > deadline:
            raise Safeguard

    def f(x):
        clock()
        r = fun(x)
        seen['evaluations'] += 1
        value = float(r @ r)
        if seen['first'] is None:
            seen['first'] = value
        if not math.isfinite(value):
            raise NonFinite
        return r

    def J(x):
        clock()
        out = jac(x)
        seen['jacobians'] += 1
        seen['last_jac_x'] = np.array(x, dtype=np.float64, copy=True)
        return out

    t0 = time.perf_counter()
    res, status, message = None, None, None
    try:
        res = least_squares(f, theta0, jac=J, **options)
        status, message = int(res.status), str(res.message)
        exit_ = 'test' if status in MINPACK_TESTS else 'limit'
        x = np.array(res.x, dtype=np.float64, copy=True)
    except Safeguard:
        exit_ = 'budget'
    except NonFinite:
        exit_ = 'failure'
    solver_s = time.perf_counter() - t0
    if res is None:
        x = seen['last_jac_x'] if seen['last_jac_x'] is not None else theta0.copy()
    r = fun(x)
    return {'exit': exit_, 'test': message if exit_ in ('test', 'limit') else None, 'status': status,
            'message': message, 'nfev': None if res is None else int(res.nfev),
            'njev': None if res is None or res.njev is None else int(res.njev),
            'iterations': int(seen['jacobians']), 'evaluations': int(seen['evaluations']),
            'jacobians': int(seen['jacobians']), 'solver_s': solver_s, 'start_loss': seen['first'],
            'first_loss': seen['first'], 'exit_loss': float(r @ r), 'grad_max': None,
            'optimality': None if res is None else float(res.optimality), 'options': dict(options), 'x': x}
