"""The two-level error estimate (Package 6, item 3, Section 5.1).

Let V be a trial space with returned coefficients c (the iterate Algorithm 1 returns) and V+ a larger
space containing V.

1. Embed c in V+ (zero coefficients for the added functions): c0.
2. Assemble the linearized system of V+ at c0 on a point set: A+ and f+, with the row weights of the
   solve.
3. Solve min ||A+ c+ - f+|| with the solver of the iteration: one quasilinearized step in V+ from the
   returned function.
4. The step is d = c+ - c0; the **estimate** is ||d||_X, the norm of X of the function with
   coefficients d (a lifting, where the space has one, cancels in d).
5. The **ratio q** = ||A+ c+ - f+|| / ||A+ d|| in the Euclidean norm of the weighted rows.

Point sets (5.2): ``'own'``, the point set the problem's configuration assigns to V+; ``'same'``, the
point set of the solve in V with the basis of V+ evaluated on it.

Nothing here knows the problem. The caller passes a *problem configuration* with:

- ``system(space, points_of=None)``: an object with ``assemble(c) -> (A, f)`` (the weighted linearized
  system at c; a linear problem ignores c) on the point set of ``points_of`` (None: ``space``'s own),
  with the basis of ``space``;
- ``embed(c, space, plus)``: c in ``plus``, zero for the added functions;
- ``norm(space, c, lifted)``: the norm of X of the function with coefficients c, absolute (``lifted``:
  with the space's lifting, if it has one). A float, or ``{field: float}`` for a system (the norms in
  which the problem's errors were delivered);
- ``error(space, c)``: the absolute error of the function with coefficients c (lifted), same shape;
- ``reference_norm()``: the norm of X of the reference, same shape (Section 2: "report every norm as an
  absolute number together with the norm of the reference").

The least-squares solver is the iteration's: ``gelsy`` with rcond = eps (Section 2).
"""

import statistics
import time

import numpy as np
import scipy.linalg as sla

EPS = np.finfo(float).eps


def lstsq(A, f, driver='gelsy'):
    """The iteration's solver: ``(c, rank)``."""
    c, _, rank, _ = sla.lstsq(A, f, lapack_driver=driver, cond=EPS, check_finite=False)
    return c, int(rank)


def _relative(num, den):
    if isinstance(num, dict):
        return {k: num[k] / den[k] for k in num}
    return num / den


def enriched_step(config, space, c, plus, points='own', return_rows=False):
    """Steps 1 to 3: ``(c0, c_plus, A, f, rank)``, and the rows of V+ (to continue the iteration there,
    Package 6 item 4) when ``return_rows``."""
    if points not in ('own', 'same'):
        raise ValueError(f"points must be 'own' or 'same', not {points!r}")
    c0 = config.embed(np.asarray(c, float), space, plus)
    rows = config.system(plus, None if points == 'own' else space)
    A, f = rows.assemble(c0)
    c_plus, rank = lstsq(A, f)
    return (c0, c_plus, A, f, rank, rows) if return_rows else (c0, c_plus, A, f, rank)


def estimate(config, space, c, plus, points='own', repeats=3, t_solve=None):
    """The quantities of Section 5.1 for the returned coefficients ``c`` of ``space``, enriched to
    ``plus`` on the ``points`` set. ``repeats``: the timed repetitions of steps 2 and 3 (their median is
    reported; 0 times nothing). ``t_solve``: the clean time of the solve that returned c, recorded
    beside it."""
    c0, c_plus, A, f, rank = enriched_step(config, space, c, plus, points)
    d = c_plus - c0
    res_after = float(np.linalg.norm(A @ c_plus - f))
    res_step = float(np.linalg.norm(A @ d))
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        rows = config.system(plus, None if points == 'own' else space)
        A2, f2 = rows.assemble(c0)
        lstsq(A2, f2)
        times.append(time.perf_counter() - t0)
        del A2, f2
    ref = config.reference_norm()
    est = config.norm(plus, d, False)
    err = config.error(space, c)
    err_after = config.error(plus, c_plus)
    out = {'points': points, 'P': int(np.size(c)), 'P_plus': int(np.size(c_plus)), 'rows': int(A.shape[0]),
           'rank': rank, 'estimate': est, 'norm_after': config.norm(plus, c_plus, True), 'reference_norm': ref,
           'error_returned': err, 'error_after': err_after,
           'estimate_relative': _relative(est, ref), 'error_returned_relative': _relative(err, ref),
           'estimate_over_error': _relative(est, err), 'error_after_over_error': _relative(err_after, err),
           'q': res_after / res_step if res_step > 0 else float('inf'),
           'residual_after': res_after, 'residual_step': res_step,
           't_estimate_s': statistics.median(times) if times else None, 't_estimate_runs_s': times,
           't_solve_s': t_solve}
    if t_solve and times:
        out['t_estimate_over_solve'] = out['t_estimate_s'] / t_solve
    return out, c_plus
