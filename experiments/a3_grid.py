"""
Package 5, Addendum 3: each problem's test grid, and the error of a saved solution
==================================================================================

Sections 4 and 8 of the addendum: no run computes the error. At the exit, a run saves
its solution on the problem's test grid (``solution.npz``, the values ``u`` in
the order of :attr:`Grid.points`); the error is computed afterwards from that
file (``a3_errors``). The grids and the errors are item 3's and item 2's:

- ``burgers``: the Cole-Hopf reference on its 201 x 201 (x, t) grid
  (``burgers_cole_hopf.npz``; ``p4_1_burgers_gauss.Errors``);
- ``bl``: the stored finite-difference reference, viscous, nu = 0.1
  (``bl_fd_ref_viscous_nu0.1.npz``; ``p3_2_bl_certified.error_fn``);
- ``bratu_type`` (Package 6, item 6): u* on the 201 x 201 grid of the Bratu runs
  (``bratu_type.test_grid_reference``);
- ``bl_gravity30`` (Package 6, item 6): item 2's finite-difference reference, gravity with the step of
  steepness 30 (``bl_fd_ref_gravity30_nu0.1.npz`` in the folder given as ``reference_dir``);
- ``pb``: the exact solution at item 2's fine quadrature, 70 x 420 polar
  Gauss nodes outside the inclusions (``poisson_boltzmann.Norms``), weighted.

The error is ``||(u - u_ref) w|| / ||u_ref w||``, with w the square roots of
the quadrature weights (``pb``) or 1 (the grids): the relative L2 error of
items 2 and 3. Grid points are flattened in ``meshgrid(x, t, indexing='ij')``
order, as item 3's network error (``p2_8_lm_networks.eps_ref_function``).
"""

import os
import sys

_proj = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _proj not in sys.path:
    sys.path.insert(0, _proj)

import lilq.blas_threads  # noqa: F401  (must import before numpy)
import numpy as np

SOLUTION_FILE = 'solution.npz'


class Grid:
    """``points`` (N, 2), ``u_ref`` (N,), ``sw`` (N,) or None; :meth:`error` of values on the points."""

    def __init__(self, bench, reference_dir=None):
        self.bench = bench
        if bench in ('burgers', 'bl'):
            if bench == 'burgers':
                from experiments.p4_1_burgers_gauss import load_reference
                x, t, u = load_reference(reference_dir)
            else:
                from experiments.p3_2_bl_certified import load_reference
                (x, t), u = load_reference(reference_dir, 'viscous')
            X, T = np.meshgrid(x, t, indexing='ij')
            self.points = np.stack([X.ravel(), T.ravel()], 1)
            self.u_ref, self.sw, self.shape = np.asarray(u, dtype=float).ravel(), None, tuple(u.shape)
        elif bench in ('bratu_type', 'bl_gravity30'):    # Package 6, item 6
            if bench == 'bratu_type':                     # u* on the 201 x 201 grid of the Bratu runs
                from problems.bratu_type import test_grid_reference
                (x, t), u = test_grid_reference()
            else:                                         # item 2's finite-difference reference (its folder)
                from experiments.p3_2_bl_certified import load_reference
                (x, t), u = load_reference(reference_dir, 'gravity30')
            X, T = np.meshgrid(x, t, indexing='ij')
            self.points = np.stack([X.ravel(), T.ravel()], 1)
            self.u_ref, self.sw, self.shape = np.asarray(u, dtype=float).ravel(), None, tuple(u.shape)
        elif bench == 'pb':
            from problems.poisson_boltzmann import Norms
            norms = Norms()
            self.points = np.stack([norms.X, norms.Y], 1)
            self.u_ref, self.sw, self.shape = np.asarray(norms.ref[0], dtype=float), norms.sw, (len(norms.X),)
        else:
            raise ValueError(f'no Addendum 3 test grid for {bench!r}')

    def error(self, u):
        u = np.asarray(u, dtype=float).ravel()
        if u.shape != self.u_ref.shape:
            raise ValueError(f'{u.size} values for a grid of {self.u_ref.size} points')
        w = 1.0 if self.sw is None else self.sw
        return float(np.linalg.norm((u - self.u_ref) * w) / np.linalg.norm(self.u_ref * w))


def save_solution(run_dir, bench, u):
    """``solution.npz`` in the run's folder: the values on the grid and the problem's name."""
    path = os.path.join(run_dir, SOLUTION_FILE)
    np.savez(path, u=np.asarray(u, dtype=np.float64).ravel(), bench=bench)
    return path


def load_solution(run_dir):
    with np.load(os.path.join(run_dir, SOLUTION_FILE)) as z:
        return z['u'].copy(), str(z['bench'])
