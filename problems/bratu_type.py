"""
The Bratu-type problem with a manufactured solution (Package 6, item 1)
=======================================================================

On the unit square,

    u_xx + u_yy + lambda exp(u) = s,   u = 0 on the boundary,

with the source s computed from the exact solution

    u*(x, y) = A sin(pi x) sin(pi y) (1 + tanh(k (x + y - c))).

The paper's data are A = 0.5, k = 4, c = 1, lambda = 6.2 (a mild internal layer along x + y = 1);
item 5 varies all four. u* vanishes on the boundary.

As the instructions say (and the advisor's ``ref_bratu_type.py`` does), the derivatives and the source
are computed symbolically with sympy, not by finite differences: u* is a sympy expression, each
component is ``sympy.diff`` of it, and the source is the single expression
``diff(u, x, 2) + diff(u, y, 2) + lambda exp(u)``. Each is turned into a NumPy function by
``sympy.lambdify``. The data enter as exact rationals of their decimal values (0.5 -> 1/2), as in the
advisor's script.

Nothing here knows the trial space or the point set: the LiL rows (``experiments.p2_16_certified``)
take the source as values at their interior points, and the networks take the same values.
"""

import functools
from dataclasses import dataclass

import numpy as np

COMPONENTS = ('u', 'u_x', 'u_y', 'u_xx', 'u_xy', 'u_yy')


@functools.lru_cache(maxsize=32)
def _lambdified(amplitude, steepness, center, lam):
    """``({component: f(x, y)}, s(x, y))`` from sympy, for one data set (cached: lambdify is slow)."""
    import sympy as sp
    X, Y = sp.symbols('x y')
    r = lambda v: sp.Rational(repr(float(v)))  # noqa: E731  (0.5 -> 1/2, 1.3 -> 13/10)
    u = r(amplitude) * sp.sin(sp.pi * X) * sp.sin(sp.pi * Y) * (1 + sp.tanh(r(steepness) * (X + Y - r(center))))
    d = {'u': u, 'u_x': sp.diff(u, X), 'u_y': sp.diff(u, Y), 'u_xx': sp.diff(u, X, 2), 'u_xy': sp.diff(u, X, Y),
         'u_yy': sp.diff(u, Y, 2)}
    comps = {k: sp.lambdify((X, Y), v, 'numpy') for k, v in d.items()}
    source = sp.lambdify((X, Y), sp.diff(u, X, 2) + sp.diff(u, Y, 2) + float(lam) * sp.exp(u), 'numpy')
    return comps, source


def _values(f, x, y):
    return np.broadcast_to(np.asarray(f(x, y), float), np.shape(x)).copy()


@dataclass(frozen=True)
class Manufactured:
    """The exact solution and its source. Defaults: the paper's data (Package 6, item 1)."""
    amplitude: float = 0.5
    steepness: float = 4.0
    center: float = 1.0
    lam: float = 6.2

    def _fns(self):
        return _lambdified(float(self.amplitude), float(self.steepness), float(self.center), float(self.lam))

    def components(self, x, y):
        """``{component: values}`` of u* at the points: u and its first and second derivatives."""
        x, y = np.asarray(x, float), np.asarray(y, float)
        return {k: _values(f, x, y) for k, f in self._fns()[0].items()}

    def source(self, x, y):
        """s = u*_xx + u*_yy + lambda exp(u*) at the points (one symbolic expression)."""
        return _values(self._fns()[1], np.asarray(x, float), np.asarray(y, float))

    def describe(self):
        return {'u_star': 'A sin(pi x) sin(pi y) (1 + tanh(k (x + y - c)))', 'A': self.amplitude,
                'k': self.steepness, 'c': self.center, 'lambda': self.lam,
                'equation': 'u_xx + u_yy + lambda exp(u) = s, u = 0 on the boundary of the unit square',
                'derivatives_and_source': 'sympy: diff of u*, lambdified'}


PAPER = Manufactured()
TEST_GRID = 201                     # the Bratu runs' 201 x 201 test grid (item 6: "against u* on the 201 x 201 test grid")


def test_grid_reference(problem=PAPER, n=TEST_GRID):
    """``((x, y), u)`` with u[i, j] = u*(x[i], y[j]) on the uniform n x n grid of the unit square: the
    shape of ``p2_16_certified.load_reference``, so its ``error_fn`` and ``delta_P`` apply."""
    x = np.linspace(0.0, 1.0, n)
    X, Y = np.meshgrid(x, x, indexing='ij')
    return (x, x.copy()), problem.components(X.ravel(), Y.ravel())['u'].reshape(n, n)
