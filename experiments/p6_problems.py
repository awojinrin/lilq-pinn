"""
Package 6: the problem configurations of items 3, 4 and 5
=========================================================

Each class is one problem in its delivered configuration, in the interface of ``lilq.estimate``
(``system``, ``embed``, ``norm``, ``error``, ``reference_norm``) plus what the ladders and the reuse
study need: ``start(space)`` (the problem's initial coefficients), ``size(space)`` and ``label(space)``.
A *space* is whatever names a trial space of the problem: p (modes per direction) for the tensor
spaces, a feature set for random features.

The systems are the delivered ones (no new operator):
- **Bratu-type** (item 1): P2-16's Bratu rows with the manufactured source, CGL set, N/P = 10, weight
  10^4; the norm of X is H2 against u* (sympy).
- **Burgers**: P2-16's tensor Chebyshev rows (Package 5 item 1's configuration), weight 10^4; H^{2,1}
  against Cole-Hopf.
- **Buckley-Leverett**: Package 5 item 1's rows (``bl_setup``), both spaces, any case of
  ``p3_2.case_info``; weight 10^4; H^{2,1} against the case's fine reference; the delivered start.
- **Poisson-Boltzmann**: Package 4's LiL-Q set (8 P Halton points of the seed, 12 p boundary points,
  weight 10^3), tensor Chebyshev (seeds 0, 1, 2) or random features (Package 5 item 4b: Halton seed 0);
  H2 on Package 4's polar rule.

The "same" point set (item 3, 5.2) is the point set of the solve in V with the basis of V+: the
builders take the size of the point set separately (``points_P``).
"""

import math
import os
import sys
from pathlib import Path

_proj = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _proj not in sys.path:
    sys.path.insert(0, _proj)

import numpy as np

from experiments import p2_16_certified as p216
from experiments import p3_2_bl_certified as p32
from experiments import p5_1_weights as p51
from lilq.xnorm import XNorm

LAM = 1e4


def embed_block(c, shape, shape_plus):
    """Coefficients of a tensor space with factor sizes ``shape`` (row-major, first factor outer, as
    ``lilq.basis``'s tensor bases) in the nested one of sizes ``shape_plus``: each factor's functions are
    the leading ones of the larger factor's, so c fills the leading block, zeros elsewhere."""
    B = np.zeros(tuple(shape_plus))
    B[tuple(slice(0, n) for n in shape)] = np.asarray(c, float).reshape(tuple(shape))
    return B.ravel()


def embed_tensor(c, p, p_plus):
    """Coefficients of the p x p tensor space in the p_plus x p_plus one (x-index outer)."""
    return embed_block(c, (p, p), (p_plus, p_plus))


class _Tensor:
    """What the tensor-space problems share: p -> P = p^2, the embedding, absolute norms from an XNorm."""

    def size(self, p):
        return int(p) * int(p)

    def label(self, p):
        return f'p{int(p)}'

    def embed(self, c, p, p_plus):
        return embed_tensor(c, int(p), int(p_plus))

    def _fields(self, p, c, lifted):
        mats, lift = self.mats(p)
        return {k: mats[k] @ c + (lift[k] if (lifted and lift is not None) else 0) for k in self.xn.components}

    def norm(self, p, c, lifted):
        return self.xn.norm(self._fields(p, c, lifted)) * self.xn.den

    def error(self, p, c):
        return self.xn.error(self._fields(p, c, True)) * self.xn.den

    def reference_norm(self):
        return self.xn.den


class BratuType(_Tensor):
    def __init__(self, problem=None, lam=LAM, ratio=p51.RATIO):
        from problems.bratu_type import PAPER
        self.problem, self.lam, self.ratio = problem or PAPER, lam, ratio
        x, y, w = p51.quadrature('bratu')
        self.x, self.y = x, y
        self.xn = XNorm(w, self.problem.components(x, y), p51.H2)
        self._m = {}

    def name(self):
        return 'bratu_type'

    def system(self, p, points_of=None):
        q = int(points_of) if points_of is not None else int(p)
        return p51.ScalarRows('bratu', int(p) ** 2, self.lam, problem=self.problem, ratio=self.ratio,
                              points_P=q * q)

    def start(self, p):
        return np.zeros(self.size(p))

    def mats(self, p):
        if p not in self._m:
            self._m = {p: (p51.scalar_mats('bratu', int(p), self.x, self.y), None)}
        return self._m[p]


class Burgers(_Tensor):
    def __init__(self, lam=LAM, ratio=p51.RATIO):
        self.lam, self.ratio = lam, ratio
        x, t, w = p51.quadrature('burgers')
        self.x, self.y = x, t
        ref, self.pde_check = p51.burgers_reference_x(x, t)
        self.xn = XNorm(w, ref, p51.H21)
        self._m = {}

    def name(self):
        return 'burgers'

    def system(self, p, points_of=None):
        q = int(points_of) if points_of is not None else int(p)
        return p51.ScalarRows('burgers', int(p) ** 2, self.lam, ratio=self.ratio, points_P=q * q)

    def start(self, p):
        return np.zeros(self.size(p))

    def mats(self, p):
        if p not in self._m:
            self._m = {p: (p51.scalar_mats('burgers', int(p), self.x, self.y), None)}
        return self._m[p]


class BuckleyLeverett(_Tensor):
    """``family``: 'bl_<cheb|sine>_<case>'. ``reference_dir``: the case's finite-difference reference;
    ``refs_root``: the results root holding its fine reference (Package 5 item 1's ``bl_reference``);
    or ``ctx``, a ready ``p5_1.Context`` (item 2's ``context``)."""

    def __init__(self, family, reference_dir=None, refs_root=None, p_ref=None, lam=LAM, ctx=None):
        self.family, self.lam = family, lam
        self.variant, self.case = p51.bl_parts(family)
        self.ctx = ctx if ctx is not None else p51.Context(family, reference_dir, refs_root, p_ref)
        self.xn = self.ctx.xnorm
        self._m = {}

    def name(self):
        return self.family

    def system(self, p, points_of=None):
        q = int(points_of) if points_of is not None else int(p)
        return p51.bl_setup(self.variant, self.case, int(p) ** 2, self.lam, points_P=q * q)[3]

    def start(self, p):
        space, physics, _, _ = p51.bl_setup(self.variant, self.case, int(p) ** 2, self.lam)
        return p32.initial_guess(space, physics, p32.case_info(self.case)['guess'])

    def mats(self, p):
        if p not in self._m:
            self._m = {p: self.ctx.mats(int(p) ** 2)}
        return self._m[p]


class PoissonBoltzmann:
    """``kind`` 'cheb' (a space is p; Halton points of ``seed``, Package 4 item 2a) or 'rf' (a space is a
    feature set; Halton seed 0, Package 5 item 4b: pass ``seed=0``). ``data``: ``pb.Data`` (Package 6, item 5), default
    the delivered data."""

    def __init__(self, kind, seed=0, points_dir=None, data=None):
        from experiments import p4_2_pb_inclusions as p42
        from problems import poisson_boltzmann as pb
        self.pb, self.kind, self.seed, self.data = pb, kind, int(seed), data
        # Package 5's shipped draws: 16,000 points per seed, whose first 8,000 are Package 4's (checked
        # when Package 5 shipped them); p > 31 needs more than 8,000 interior points.
        self.halton = p42.Halton(points_dir or Path(_proj) / 'data' / 'package5')
        self.norms = pb.Norms() if data is None else pb.Norms(data=data)

    def name(self):
        return f'pb_{self.kind}'

    def size(self, space):
        return self.pb.space_size(space)

    def label(self, space):
        return f'p{space}' if self.kind == 'cheb' else f'P{self.size(space)}'

    def _p_of(self, space):
        return int(space) if self.kind == 'cheb' else int(round(self.size(space) ** 0.5))

    def system(self, space, points_of=None):
        on = space if points_of is None else points_of
        n = int(round(self.pb.RATIO * self.size(on)))
        kw = {} if self.data is None else {'data': self.data}
        return self.pb.lilq_system(space, self.seed, ratio=n / self.size(space),
                                   interior=self.halton.take(self.seed, n), nb=12 * self._p_of(on), **kw)

    def start(self, space):
        return np.zeros(self.size(space))

    def embed(self, c, space, plus):
        if self.kind == 'cheb':
            return embed_tensor(c, int(space), int(plus))
        return np.concatenate([np.asarray(c, float), np.zeros(self.size(plus) - self.size(space))])

    def _vals(self, space, c):
        b = self.pb.space_basis(self.norms.X, self.norms.Y, space)
        return [b[k] @ c for k in self.pb.KEYS]

    def norm(self, space, c, lifted):
        sw = self.norms.sw
        return float(np.sqrt(sum(np.sum((v * sw) ** 2) for v in self._vals(space, c))))

    def error(self, space, c):
        sw = self.norms.sw
        return float(np.sqrt(sum(np.sum(((v - r) * sw) ** 2) for v, r in zip(self._vals(space, c), self.norms.ref))))

    def reference_norm(self):
        return float(self.norms.den2)


class Elasticity:
    """Elasticity with P2-10's compatible manufactured solution (Package 2, item 8): the paper's operator,
    bases (u_x cosine-sine, u_y sine-Chebyshev), boundary conditions and collocation (k_ratio 10). A space
    is N (N x N functions per field, P = 2 N^2); the coefficients are [theta_u; theta_v]. Linear: one
    least-squares solve, the rows do not depend on c. Norms per field (u_x, u_y), the ones its errors were
    delivered in: the root mean square on P2-10's 200 x 200 test grid, absolute (relative = P2-10's
    rel_l2)."""

    FIELDS = ('u_x', 'u_y')
    linear = True

    def __init__(self, k_ratio=None):
        from experiments.run_elasticity import K_RATIO
        from problems import elasticity as el
        self.el, self.k_ratio = el, K_RATIO if k_ratio is None else k_ratio
        cfg = self.config(1)
        self.physics = el.CompatibleManufacturedElasticityPhysics(cfg)
        self.axes = [np.linspace(*cfg.x_domain, el.TEST_GRID[0]), np.linspace(*cfg.y_domain, el.TEST_GRID[1])]
        X, Y = np.meshgrid(*self.axes, indexing='ij')
        self.exact = {'u_x': self.physics.exact_ux(X, Y), 'u_y': self.physics.exact_uy(X, Y)}

    def name(self):
        return 'elasticity'

    def config(self, N):
        return self.el.ElasticityConfig(N_x=int(N), N_y=int(N), k_ratio=self.k_ratio)

    def bases(self, N):
        from lilq.basis import create_basis_2d
        cfg = self.config(N)
        return (create_basis_2d(cfg.basis_u, cfg.N_x, cfg.N_y, cfg.x_domain, cfg.y_domain),
                create_basis_2d(cfg.basis_v, cfg.N_x, cfg.N_y, cfg.x_domain, cfg.y_domain))

    def size(self, N):
        return 2 * int(N) ** 2

    def label(self, N):
        return f'N{int(N)}'

    def system(self, N, points_of=None):
        """The solve's rows with the bases of N on the collocation set of ``points_of`` (None: N's own,
        ``_generate_collocation`` at P = 2 N^2)."""
        on = int(N) if points_of is None else int(points_of)
        pts = self.el._generate_collocation(self.config(on), self.physics, self.size(on))
        bu, bv = self.bases(N)
        rows = self.el.assemble_elasticity(self.config(N), self.physics, bu, bv, pts)
        return _Fixed(rows['A_sys'], rows['b_sys'])

    def solve(self, N):
        """The returned coefficients in V: the one least-squares solve (``lilq.estimate.lstsq``)."""
        from lilq.estimate import lstsq
        return lstsq(*self.system(N).assemble(None))[0]

    def start(self, N):
        return np.zeros(self.size(N))

    def embed(self, c, N, N_plus):
        n = int(N) ** 2
        c = np.asarray(c, float)
        return np.concatenate([embed_tensor(c[:n], int(N), int(N_plus)), embed_tensor(c[n:], int(N), int(N_plus))])

    def fields(self, N, c):
        bu, bv = self.bases(N)
        n = int(N) ** 2
        from lilq.test_errors import tensor_grid_values
        return {'u_x': tensor_grid_values(bu, c[:n], self.axes), 'u_y': tensor_grid_values(bv, c[n:], self.axes)}

    def norm(self, N, c, lifted):
        return {k: _rms(v) for k, v in self.fields(N, c).items()}

    def error(self, N, c):
        return {k: _rms(v - self.exact[k]) for k, v in self.fields(N, c).items()}

    def reference_norm(self):
        return {k: _rms(v) for k, v in self.exact.items()}


class Kovasznay:
    """Kovasznay in the paper configuration (``KovasznayConfig`` defaults: Re = 40, tensor Chebyshev of N
    per direction for u, v and p, the equispaced collocation set of k_ratio 10, the pressure pin). A space
    is N; theta = [theta_u; theta_v; theta_p]. Rows: ``problems.kovasznay.KovasznayRows`` (the solve's
    own). Norms per field (u, v, p): root mean square on the paper's 200 x 200 grid, the pressure as
    solved (pinned), so the relative values are the delivered rel_l2_u/v/p."""

    FIELDS = ('u', 'v', 'p')

    def __init__(self, n_eval=200):
        from problems import kovasznay as kz
        self.kz = kz
        self.physics = kz.KovasznayPhysics(self.config(2))
        ph = self.physics
        self.axes = [np.linspace(*ph.x_domain, n_eval), np.linspace(*ph.y_domain, n_eval)]
        X, Y = np.meshgrid(*self.axes, indexing='ij')
        self.exact = {'u': ph.exact_u(X, Y), 'v': ph.exact_v(X, Y), 'p': ph.exact_p(X, Y)}

    def name(self):
        return 'kovasznay'

    def config(self, N):
        return self.kz.KovasznayConfig(N_x=int(N), N_y=int(N))

    def bases(self, N):
        from lilq.basis import create_basis_2d
        cfg = self.config(N)
        return tuple(create_basis_2d(cfg.basis_type, cfg.N_x, cfg.N_y, cfg.x_domain, cfg.y_domain)
                     for _ in self.FIELDS)

    def size(self, N):
        return 3 * int(N) ** 2

    def label(self, N):
        return f'N{int(N)}'

    def system(self, N, points_of=None):
        on = int(N) if points_of is None else int(points_of)
        pts = self.kz._generate_collocation(self.config(on), self.size(on))
        return self.kz.KovasznayRows(self.config(N), self.physics, *self.bases(N), pts)

    def start(self, N):
        return np.zeros(self.size(N))

    def embed(self, c, N, N_plus):
        n, c = int(N) ** 2, np.asarray(c, float)
        return np.concatenate([embed_tensor(c[i * n:(i + 1) * n], int(N), int(N_plus)) for i in range(3)])

    def fields(self, N, c):
        from lilq.test_errors import tensor_grid_values
        n = int(N) ** 2
        return {f: tensor_grid_values(b, c[i * n:(i + 1) * n], self.axes)
                for i, (f, b) in enumerate(zip(self.FIELDS, self.bases(N)))}

    def norm(self, N, c, lifted):
        return {f: _rms(v) for f, v in self.fields(N, c).items()}

    def error(self, N, c):
        return {f: _rms(v - self.exact[f]) for f, v in self.fields(N, c).items()}

    def reference_norm(self):
        return {f: _rms(v) for f, v in self.exact.items()}


class Beltrami:
    """Beltrami on Package 3 item 1's stable sets (CC-weighted CGL grids, level 1) at the weight of
    Package 5 item 1's runs (lambda_bc = lambda_ic = ``lam``). A space is a size name, 'B1', 'B2' or 'B3'
    (P3-1's ``SIZES``: N_vel and N_p per direction); the velocity and the pressure spaces are enriched
    together (B1 -> B2: 4 -> 5 and 5 -> 6). theta = [theta_u; theta_v; theta_w; theta_p]. Rows:
    ``p3_1.System`` (the runs' own, pins at pin_scale 1). Norms per field (u, v, w, p) on the paper's
    21^3 x 11 grid, in the metric of the delivered errors (``p3_1.field_errors``): the Euclidean norm
    over the grid, the pressure with its mean removed per time level (the paper's shift; the pressure is
    known up to a function of t). ``M_of``: grid size per space (default level 1; the tests use small
    grids)."""

    FIELDS = ('u', 'v', 'w', 'p')

    def __init__(self, lam=LAM, M_of=None):
        from experiments import p3_1_beltrami_certified as p31
        self.p31, self.lam = p31, float(lam)
        self.M_of = M_of or {k: v[2][0] for k, v in p31.SIZES.items()}
        self._bases = {}
        sys0 = self._bases_of('B1')
        self.axes = p31.eval_axes(sys0.physics)
        self.exact = p31.exact_on_grid(sys0.physics)

    def name(self):
        return 'beltrami'

    def config(self, size):
        return self.p31.config_for(size, self.lam, self.lam)

    def _bases_of(self, size):
        """A System on a 3-point grid: its bases (``p3_1.terminal_row``'s device)."""
        from lilq import certified as cf
        if size not in self._bases:
            self._bases[size] = self.p31.System(self.config(size), cf.beltrami_grid(3, self.p31.INTERVALS)['blocks'],
                                                pins=False)
        return self._bases[size]

    def size(self, size):
        nv, npr, _ = self.p31.SIZES[size]
        return 3 * nv ** 4 + npr ** 4

    def label(self, size):
        return str(size)

    def system(self, size, points_of=None):
        from lilq import certified as cf
        on = size if points_of is None else points_of
        return self.p31.System(self.config(size), cf.beltrami_grid(self.M_of[on], self.p31.INTERVALS)['blocks'],
                               pins=True, pin_scale=1.0)

    def start(self, size):
        return np.zeros(self.size(size))

    def _parts(self, c, size):
        nv, npr, _ = self.p31.SIZES[size]
        n = nv ** 4
        return [c[i * n:(i + 1) * n] for i in range(3)] + [c[3 * n:]], nv, npr

    def embed(self, c, size, plus):
        parts, nv, npr = self._parts(np.asarray(c, float), size)
        _, nv2, npr2 = self._parts(np.zeros(self.size(plus)), plus)
        return np.concatenate([embed_block(x, (nv,) * 4, (nv2,) * 4) for x in parts[:3]]
                              + [embed_block(parts[3], (npr,) * 4, (npr2,) * 4)])

    def fields(self, size, c):
        from lilq.test_errors import tensor_grid_values
        s = self._bases_of(size)
        tu, tv, tw, tp = s.split(np.asarray(c, float))
        got = {'u': tensor_grid_values(s.bv, tu, self.axes), 'v': tensor_grid_values(s.bv, tv, self.axes),
               'w': tensor_grid_values(s.bv, tw, self.axes), 'p': tensor_grid_values(s.bp, tp, self.axes)}
        return got

    @staticmethod
    def _level_mean_free(p):
        return p - p.mean(axis=(0, 1, 2))

    def norm(self, size, c, lifted):
        f = self.fields(size, c)
        f['p'] = self._level_mean_free(f['p'])
        return {k: float(np.linalg.norm(v)) for k, v in f.items()}

    def error(self, size, c):
        """``p3_1.field_errors``' absolute errors (the pressure shifted per time level)."""
        f = self.fields(size, c)
        e = {k: f[k] - self.exact[k] for k in self.FIELDS}
        e['p'] = self._level_mean_free(e['p'])
        return {k: float(np.linalg.norm(v)) for k, v in e.items()}

    def reference_norm(self):
        return {k: float(np.linalg.norm(v)) for k, v in self.exact.items()}

    def delivered(self, run_dir):
        """The iterate Algorithm 1 returns in a delivered run (``<size>_L1_lam1e4``): beta^(k) with k the
        step at which the rule fires plus one (P3-1's ``k_rule``; its ``returned_iterate`` column is the
        paper's 1e-9 criterion). ``(c, k, iterates logged)``."""
        from experiments.p4_common import read_csv, to_float
        from lilq.instrumentation import stall_rule_index
        log = read_csv(Path(run_dir) / 'iterations.csv')
        solve = [r for r in log if r.get('rel_dbeta') not in ('', None)]
        i = stall_rule_index([to_float(r['chi']) for r in solve], [to_float(r['norm_Rlin_h']) for r in solve])
        if i is None:
            raise ValueError(f'{run_dir}: the rule never fired')
        return np.load(Path(run_dir) / 'coefficients' / f'beta_{i + 1}.npy'), i + 1, len(solve)


class Darcy:
    """Darcy (SPE10 geometry) on one permeability field (S1, S2, S3, SPE10), the delivered LiL-Q
    configuration: one order for h~, u and v, collocation at the 60 x 220 cell centres (so the own and
    the same point sets coincide). theta = [c_h~; c_u; c_v]; the bases nest with the order (each factor's
    functions are the leading ones; the augmented cosine factor keeps its linear function first). No exact
    solution: the norm is the one its error was delivered in, delta_FV's, i.e. the pressure
    p = (y + h~) dP + p_bot at the cell centres, Euclidean, and its reference ||p_FV - p_bot||; the error
    is ||p - p_FV||, so error / reference is delta_FV."""

    FIELDS = ('p',)
    linear = True

    def __init__(self, field):
        from problems import darcy as dc
        self.dc, self.field = dc, field
        self.physics = dc.DarcyPhysics(self.config(32), verbose=False)
        cfg = self.physics.config
        self.x_c = (np.arange(cfg.NX_CELLS) + 0.5) / cfg.NX_CELLS
        self.y_c = (np.arange(cfg.NY_CELLS) + 0.5) / cfg.NY_CELLS
        Xg, Yg = np.meshgrid(self.x_c, self.y_c, indexing='ij')
        self.x_pde, self.y_pde = Xg.ravel(), Yg.ravel()
        self.P_fvm = dc.solve_fvm(self.physics)

    def name(self):
        return f'darcy_{self.field}'

    def config(self, order):
        o = int(order)
        return self.dc.DarcyConfig(ORDER_H=o, ORDER_U=o, ORDER_V=o, perm_file=f'perm_field_{self.field}.txt')

    def bases(self, order):
        dc, o = self.dc, int(order)
        return dc._create_basis_h_tilde(o), dc._create_basis_u(o), dc._create_basis_v(o)

    def shapes(self, order):
        o = int(order)
        return (o, o), (o, o + 1), (o + 1, o + 1)

    def size(self, order):
        return sum(a * b for a, b in self.shapes(order))

    def label(self, order):
        return f'order{int(order)}'

    def system(self, order, points_of=None):
        return _Fixed(*self.dc.assemble_darcy(self.physics, *self.bases(order), self.x_pde, self.y_pde))

    def solve(self, order):
        from lilq.estimate import lstsq
        return lstsq(*self.system(order).assemble(None))[0]

    def start(self, order):
        return np.zeros(self.size(order))

    def _split(self, c, order):
        out, i = [], 0
        for a, b in self.shapes(order):
            out.append(np.asarray(c, float)[i:i + a * b])
            i += a * b
        return out

    def embed(self, c, order, plus):
        return np.concatenate([embed_block(x, s, s2) for x, s, s2 in
                               zip(self._split(c, order), self.shapes(order), self.shapes(plus))])

    def pressure_increment(self, order, c):
        """dP h~ at the cell centres, (NX, NY): the pressure without its lifting."""
        from lilq.test_errors import tensor_grid_values
        return self.physics.DELTA_P * tensor_grid_values(self.bases(order)[0], self._split(c, order)[0],
                                                         [self.x_c, self.y_c])

    def pressure(self, order, c):
        cfg = self.physics.config
        return self.pressure_increment(order, c) + self.y_c[None, :] * self.physics.DELTA_P + cfg.P_BOTTOM

    def norm(self, order, c, lifted):
        v = self.pressure(order, c) if lifted else self.pressure_increment(order, c)
        return {'p': float(np.linalg.norm(v))}

    def error(self, order, c):
        return {'p': float(np.linalg.norm(self.pressure(order, c) - self.P_fvm))}

    def reference_norm(self):
        return {'p': float(np.linalg.norm(self.P_fvm - self.physics.config.P_BOTTOM))}


def _rms(v):
    return float(np.sqrt(np.mean(np.square(v))))


class _Fixed:
    """The rows of a linear problem: ``assemble`` ignores c."""

    def __init__(self, A, f):
        self.A, self.f = A, f

    def assemble(self, c):
        return self.A, self.f


def rf_space(P, sigma, draw):
    """Package 5 item 4b's random-feature space."""
    from problems import poisson_boltzmann as pb
    return pb.RandomFeatures(P, sigma, draw)


def rf_enriched(space, draw):
    """Item 3's enrichment of a random-feature space: ``RandomFeatures(P // 2, sigma, 50 + draw)`` appended."""
    from problems import poisson_boltzmann as pb
    return pb.append_features(space, pb.RandomFeatures(space.P // 2, space.sigma, 50 + draw))


def p_of(P):
    p = int(round(math.sqrt(P)))
    assert p * p == P, P
    return p
