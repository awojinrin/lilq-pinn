"""
Package 6, item 6: the measures after each run (8.6), from the saved exit state, off the clock
==============================================================================================

8.6: "After each run, for every class: (i) the error in the norm of X as well as in L2, with the
derivatives of a network taken by automatic differentiation at the quadrature points of that norm; (ii) the
validation residual: the root mean square of the nonlinear interior residual at those quadrature points,
and of the boundary (and initial) residual at the boundary points of the largest LiL run of the problem."

One :class:`Measures` per problem holds what every class shares, so a network and a LiL trial function are
measured by the same code (:meth:`Measures.of_fields`); only the components differ in origin (automatic
differentiation of the network, :func:`network_components`, or the basis matrices of a LiL space).

**The norm of X** (Section 2; the objects items 1 to 5 measured with):
- Bratu-type: H2 against u* on Package 5 item 1's Gauss-Legendre rule (``p6_problems.BratuType``);
- Buckley-Leverett, both cases: H^{2,1} against the case's fine reference on its rule
  (``p6_2_bl_gravity30.context``: Package 5 item 1's for the viscous case, item 2's for the gravity case);
- Poisson-Boltzmann: H2 of Package 4 (``poisson_boltzmann.Norms``, the polar rule outside the inclusions).
Each error is recorded absolute, with the reference's norm and the ratio (Section 2: "every norm as an
absolute number together with the norm of the reference").

**L2**: the relative L2 error of Addendum 3 on the problem's test grid, from ``solution.npz``
(``a3_grid.Grid.error``), with the absolute error and the reference's norm on the same grid.

**The validation residual**, two numbers:
- interior: sqrt(mean(r^2)) of the nonlinear residual at the quadrature points of the norm of X, the plain
  root mean square over the points, as 8.6 words it (no quadrature weights). The residuals, from the
  components of the norm (which hold every derivative they need):
  - Bratu-type: u_xx + u_yy + lambda exp(u) - s (``problems.bratu_type.PAPER``);
  - Buckley-Leverett: u_t + f'(u) u_x + D u_xx with the case's physics (``p3_2_bl_certified.physics_for``,
    the LiL runs' definition; a test checks Package 1's network physics is the same);
  - Poisson-Boltzmann: -(u_xx + u_yy) + kappa^2 sinh(u) - rho.
- boundary: sqrt(mean((u - g)^2)) over the boundary (and initial) points of the problem's largest LiL run
  of 8.3 (``LARGEST_LIL``), every condition a value: Bratu-type p = 33 (P2-16's four edges, value 0);
  Buckley-Leverett p = 48 (the initial line and both lateral lines of ``certified.bl_grid``, the case's
  data); Poisson-Boltzmann p = 30 (Package 4's 12 p = 360 boundary points, g = u*).
"""

import json
import math
import os
import sys
from pathlib import Path

_proj = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _proj not in sys.path:
    sys.path.insert(0, _proj)

import lilq.blas_threads  # noqa: F401  (must import before numpy)
import numpy as np
import torch

POST_FILE = 'post.json'
EXITS_FILE = 'exits.csv'
# Section 11's columns, in its order, then the absolute errors and reference norms (Section 2) and provenance
EXITS_COLUMNS = ('problem', 'method', 'solver', 'size', 'n_params', 'n_points', 'weight', 'lambda_bc', 'seed',
                 'device', 'exit', 'test', 'iterations', 'evaluations', 'time_s', 'solver_s', 'exit_loss',
                 'l2_error', 'xnorm', 'xnorm_error_relative', 'validation_interior_rms', 'validation_boundary_rms',
                 'job', 'commit',
                 'l2_error_absolute', 'l2_reference', 'xnorm_error', 'xnorm_reference', 'setup_s', 'pretrain_s',
                 'safeguard_s', 'source', 'note')
LARGEST_LIL = {'bratu_type': 33, 'bl': 48, 'bl_gravity30': 48, 'pb': 30}     # p of the largest LiL run (8.3)
BL_CASE = {'bl': 'viscous', 'bl_gravity30': 'gravity30'}
# the autograd derivatives (u, d/dz0, d/dz1, d2/dz0^2, d2/dz0dz1, d2/dz1^2) under each norm's names
H2_NAMES = {'u': 'u', 'u_x': 'd0', 'u_y': 'd1', 'u_xx': 'd00', 'u_xy': 'd01', 'u_yy': 'd11'}
H21_NAMES = {'u': 'u', 'u_x': 'd0', 'u_xx': 'd00', 'u_t': 'd1'}
PB_NAMES = {'v': 'u', 'x': 'd0', 'y': 'd1', 'xx': 'd00', 'xy': 'd01', 'yy': 'd11'}


def network_components(model, x, y, chunk=20000):
    """u and its first and second derivatives at the points (x, y) by automatic differentiation, float64
    NumPy: keys u, d0, d1, d00, d01, d11 (0 the first input, 1 the second: y, or t)."""
    model = model.double().eval()
    out = {k: [] for k in ('u', 'd0', 'd1', 'd00', 'd01', 'd11')}
    for i in range(0, len(x), chunk):
        z = torch.tensor(np.column_stack([x[i:i + chunk], y[i:i + chunk]]), dtype=torch.float64, requires_grad=True)
        u = model(z).reshape(-1)
        g = torch.autograd.grad(u.sum(), z, create_graph=True)[0]
        h0 = torch.autograd.grad(g[:, 0].sum(), z, retain_graph=True)[0]
        h1 = torch.autograd.grad(g[:, 1].sum(), z)[0]
        for k, v in (('u', u), ('d0', g[:, 0]), ('d1', g[:, 1]), ('d00', h0[:, 0]), ('d01', h0[:, 1]),
                     ('d11', h1[:, 1])):
            out[k].append(v.detach().numpy())
    return {k: np.concatenate(v) for k, v in out.items()}


def network_values(model, x, y):
    model = model.double().eval()
    with torch.no_grad():
        return model(torch.tensor(np.column_stack([x, y]), dtype=torch.float64)).reshape(-1).numpy()


def rms(r):
    """sqrt(mean(r^2)), scaled by the largest |r| so that the squares cannot overflow: a network that ends
    with large values between its points (exp(u) on the Bratu-type problem at u ~ 580) has a finite RMS
    whose squares exceed float64. A non-finite entry gives inf or nan, as the plain formula does."""
    r = np.asarray(r, float).ravel()
    s = float(np.max(np.abs(r))) if r.size else 0.0
    if s == 0.0 or not np.isfinite(s):
        return float(np.sqrt(np.mean(r * r))) if r.size else 0.0
    return s * float(np.sqrt(np.mean((r / s) ** 2)))


class Measures:
    """The measures of 8.6 for one problem. ``out_root``: the results root holding item 2
    (``P6_2_bl_gravity30``; the gravity case's references); ``package5_root``: Package 5's (the viscous
    fine reference); ``reference_dir``: Package 2's reference folder (viscous finite differences)."""

    def __init__(self, bench, out_root=None, package5_root=None, reference_dir=None):
        self.bench = bench
        p = LARGEST_LIL[bench]
        if bench == 'bratu_type':
            from experiments import p2_16_certified as p216
            from experiments import p5_1_weights as p51
            from experiments.p6_problems import BratuType
            from problems.bratu_type import PAPER
            bt = BratuType()
            self.x, self.y, xn = bt.x, bt.y, bt.xn
            self.names, self.lam, self.problem = H2_NAMES, PAPER.lam, PAPER
            self.source = PAPER.source(self.x, self.y)
            self._norm = (xn.sw, xn.ref, xn.components)
            blocks = p216.grid('bratu', p * p, p51.RATIO)['blocks']
            xb = np.concatenate([blocks[e][0] for e in ('bottom', 'top', 'left', 'right')])
            yb = np.concatenate([blocks[e][1] for e in ('bottom', 'top', 'left', 'right')])
            self.boundary = (xb, yb, np.zeros_like(xb))
        elif bench in BL_CASE:
            from experiments import p3_2_bl_certified as p32
            from experiments import p5_1_weights as p51
            from experiments import p6_2_bl_gravity30 as p62
            from lilq import certified as cf
            case = BL_CASE[bench]
            ctx = p62.context(f'bl_cheb_{case}', out_root, package5_root, reference_dir)
            self.x, self.y, xn = ctx.x, ctx.y, ctx.xnorm
            self.names, self.p_ref = H21_NAMES, ctx.p_ref
            _, self.physics = p32.physics_for(case)
            self._norm = (xn.sw, xn.ref, xn.components)
            blocks = cf.bl_grid(p * p, p51.RATIO, p32.case_info(case)['T'])['blocks']
            pts, g = [], []
            for name in ('initial', 'left', 'right'):
                xt = blocks[name]['points']
                pts.append(xt)
                g.append(self.physics.initial_condition(xt[:, 0]) if name == 'initial' else
                         self.physics.bc_left(xt[:, 1]) if name == 'left' else self.physics.bc_right(xt[:, 1]))
            xt = np.vstack(pts)
            self.boundary = (xt[:, 0], xt[:, 1], np.concatenate([np.asarray(v, float) for v in g]))
        elif bench == 'pb':
            from problems import poisson_boltzmann as pb
            norms = pb.Norms()
            self.x, self.y, self.names, self.pb = norms.X, norms.Y, PB_NAMES, pb
            self._norm = (norms.sw, dict(zip(pb.KEYS, norms.ref)), tuple(pb.KEYS))
            self.rho = pb.rho(self.x, self.y)
            xb, yb, _ = pb.boundary(12 * p)
            self.boundary = (xb, yb, pb.u_exact(xb, yb))
        else:
            raise ValueError(f'unknown problem {bench!r}')
        sw, ref, comps = self._norm
        self.components = tuple(comps)
        self.reference_norm = float(np.sqrt(sum(np.sum((np.asarray(ref[c]) * sw) ** 2) for c in comps)))

    # ------------------------------------------------------------ from components

    def interior_residual(self, f):
        """The nonlinear interior residual at the quadrature points, from the components ``f`` (keyed by the
        norm's names)."""
        if self.bench == 'bratu_type':
            return f['u_xx'] + f['u_yy'] + self.lam * np.exp(f['u']) - self.source
        if self.bench == 'pb':
            return -(f['xx'] + f['yy']) + self.pb.KAP2 * np.sinh(f['v']) - self.rho
        fp = self.physics.flux_derivative(torch.as_tensor(f['u'], dtype=torch.float64)).numpy()
        return f['u_t'] + fp * f['u_x'] + self.physics.D * f['u_xx']

    def xnorm_error(self, f):
        sw, ref, comps = self._norm
        return float(np.sqrt(sum(np.sum(((np.asarray(f[c]) - np.asarray(ref[c])) * sw) ** 2) for c in comps)))

    def of_fields(self, f, boundary_values):
        """The measures of a trial function given by its components at the quadrature points ``f`` and its
        values at the boundary points."""
        err = self.xnorm_error(f)
        return {'xnorm': 'H^{2,1}' if self.bench in BL_CASE else 'H2', 'xnorm_error': err,
                'xnorm_reference': self.reference_norm, 'xnorm_error_relative': err / self.reference_norm,
                'validation_interior_rms': rms(self.interior_residual(f)),
                'validation_boundary_rms': rms(np.asarray(boundary_values) - self.boundary[2]),
                'n_quadrature': int(len(self.x)), 'n_boundary': int(len(self.boundary[0])),
                'largest_lil_p': LARGEST_LIL[self.bench]}

    # ------------------------------------------------------------ LiL trial functions

    def lil_fields(self, P, beta, variant='sine'):
        """The components at the quadrature points and the values at the boundary points of the LiL trial
        function with coefficients ``beta`` in the problem's space of size P (tensor Chebyshev for the
        Bratu-type problem and Poisson-Boltzmann; Buckley-Leverett's ``variant``, lifted sine x Chebyshev by
        default, lifting included). Poisson-Boltzmann: ``P`` may instead be a space object with ``basis``
        (``poisson_boltzmann.RandomFeatures`` or ``Features``: item 6's one-hidden-layer networks are
        ``Features`` at their trained a, b, c with coefficients beta)."""
        beta = np.asarray(beta, float)
        xb, yb, _ = self.boundary
        if self.bench == 'pb':
            space = int(round(math.sqrt(P))) if isinstance(P, (int, np.integer)) else P
            b = self.pb.space_basis(self.x, self.y, space)
            return {k: b[k] @ beta for k in self.components}, self.pb.space_basis(xb, yb, space, ['v'])['v'] @ beta
        p = int(round(math.sqrt(P)))
        if self.bench == 'bratu_type':
            from experiments import p5_1_weights as p51
            mats = p51.scalar_mats('bratu', p, self.x, self.y)
            return {c: mats[c] @ beta for c in self.components}, p51.scalar_mats('bratu', p, xb, yb)['u'] @ beta
        from experiments import p3_2_bl_certified as p32
        from experiments import p5_1_weights as p51
        space = p32.TrialSpace(variant, p, p32.case_info(BL_CASE[self.bench])['T'])
        mats, lift = p51.bl_mats(space, self.x, self.y)
        f = {c: mats[c] @ beta + (0 if lift is None else lift[c]) for c in self.components}
        return f, space.evaluate(xb, yb) @ beta + space.lift(xb)

    def of_lil(self, P, beta, variant='sine'):
        return self.of_fields(*self.lil_fields(P, beta, variant))

    # ------------------------------------------------------------ networks

    def network_fields(self, model):
        d = network_components(model, self.x, self.y)
        return {name: d[key] for name, key in self.names.items()}

    def of_network(self, model):
        return self.of_fields(self.network_fields(model), network_values(model, *self.boundary[:2]))


def l2_measures(grid, u):
    """Addendum 3's relative L2 error on the test grid (``a3_grid.Grid``), with its absolute error and the
    reference's norm there (Euclidean over the grid, or weighted on Poisson-Boltzmann's quadrature)."""
    u = np.asarray(u, float).ravel()
    w = 1.0 if grid.sw is None else grid.sw
    err, ref = float(np.linalg.norm((u - grid.u_ref) * w)), float(np.linalg.norm(grid.u_ref * w))
    return {'l2_error': grid.error(u), 'l2_error_absolute': err, 'l2_reference': ref}


def measure_network_run(run_dir, measures, grid):
    """``post.json`` of one network run: the measures from its saved ``network.pt`` and ``solution.npz``.
    Returns the record."""
    from experiments import a3_grid
    from lilq.saved_models import load_network
    run_dir = Path(run_dir)
    model = load_network(run_dir)['model']
    u, bench = a3_grid.load_solution(run_dir)
    if bench != measures.bench:
        raise ValueError(f'{run_dir}: solution of {bench}, measures of {measures.bench}')
    rec = {**l2_measures(grid, u), **measures.of_network(model)}
    (run_dir / POST_FILE).write_text(json.dumps(rec, indent=2))
    return rec


def network_rows(out_roots, measures_of, grid_of, recompute=False):
    """One ``exits.csv`` row per item 6 network run (``<root>/P6_6/networks/*/*/run.json`` of each root),
    with its measures: ``post.json`` if present (else computed and written; ``recompute`` always computes).
    ``measures_of(bench)`` and ``grid_of(bench)`` give the problem's :class:`Measures` and test grid. A run
    under two roots raises."""
    from experiments.a3_errors import _job, roots_of
    rows, seen = [], {}
    for root in roots_of(out_roots):
        for rj in sorted((root / 'P6_6' / 'networks').glob('*/*/run.json')):
            d = rj.parent
            rel = d.relative_to(root).as_posix()
            if rel in seen:
                raise ValueError(f'{rel} is under two roots: {seen[rel]} and {root}')
            seen[rel] = root
            rec = json.loads(rj.read_text())
            bench = rec['benchmark']
            if (d / POST_FILE).exists() and not recompute:
                m, note = json.loads((d / POST_FILE).read_text()), ''
            elif (d / 'network.pt').exists():
                m, note = measure_network_run(d, measures_of(bench), grid_of(bench)), ''
            else:
                m, note = {}, 'no network.pt'
            rows.append({**{k: rec.get(k) for k in ('method', 'solver', 'size', 'n_params', 'n_points', 'weight',
                                                     'lambda_bc', 'seed', 'device', 'exit', 'test', 'iterations',
                                                     'evaluations', 'time_s', 'solver_s', 'exit_loss', 'setup_s',
                                                     'pretrain_s', 'safeguard_s', 'commit')},
                         **m, 'problem': bench, 'job': _job(rec), 'source': f'{root.name}/{rel}', 'note': note})
    return rows


def write_exits(path, rows):
    from experiments.a3_errors import write_exits as write
    return write(path, rows, EXITS_COLUMNS)
