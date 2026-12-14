"""
Package 6, item 6: one-hidden-layer networks on the random-feature spaces (8.4, new)
=====================================================================================

"This set isolates the effect of training the inner weights: the trial functions, the points and the
objective are those of the LiL random-feature runs, and the only difference is that all weights are free."

- **Problem and spaces**: Poisson-Boltzmann; widths m = 100, 200, 400, 800; sigma = 4; draws 0, 1, 2
  (``WIDTHS``, ``SIGMA``, ``DRAWS``).
- **Network**: u = sum_j beta_j tanh(a_j x + b_j y + c_j), no output bias. It starts with (a, b, c) at
  Package 5 item 4b's draw (``poisson_boltzmann.RandomFeatures(m, 4, draw)``) and beta = 0, and trains all of
  a, b, c and beta. The parameter vector is theta = [a; b; c; beta] (4 m entries).
- **Objective**: the weighted residual sum of squares of that run's LiL system (``poisson_boltzmann.lilq_system``
  as item 4b built it):
  - the same 8 m Halton points of seed 0 (``data/package5``) and 12 round(sqrt(m)) boundary points;
  - interior rows (-(u_xx + u_yy) + kappa^2 sinh(u) - rho) w_i and boundary rows (u - g) w_b, boundary
    weight 1,000 (the system's ``wi``, ``wb``, ``rho`` and ``g``);
  - the derivatives in closed form, u_xx = sum_j beta_j q_j a_j^2 with q = -2 t (1 - t^2), as the basis of
    ``RandomFeatures``.
- **The start check (8.4)**: the loss at the start equals ||N(0)||^2 of the LiL system, to 1e-12 relative
  (:func:`start_check`).
- **Methods** (8.2; NiL-Q is not run):
  - L-BFGS and Adam then L-BFGS (``library_stopping.run_lbfgs``), on the CPU and the A100;
  - the Levenberg-Marquardt (``lilq.damped_lm``, the advisor's 1.1) on the A100, with the Jacobian of r
    one point at a time (``vmap(jacrev(point))``, as ``p2_8_lm_networks``; memory N x 4 m).
  The draw is the run's seed. One run per width, draw, method and device. The set is not doubled in weight
  (8.5).
- **The clock** is item 6's (8.6). It runs from the starting data: building the system and moving it to the
  device are setup. The safeguard is 1,200 s. One untimed warm-up per process (:func:`warm_up`).
- **After the run**, off the clock: ``theta.npz`` (a, b, c, beta at the exit) and the solution on
  Poisson-Boltzmann's test grid (``solution.npz``). The errors come afterwards (:func:`measure`): L2 and H2
  (``Norms.errors`` of the trained features ``Features(a, b, c)`` with coefficients beta), and the
  measures of 8.6 (``p6_6_post.Measures``).

**Output**: ``<out>/P6_6/rf_networks/m<m>_draw<d>/<method>_<device>/``.

**LiL-Q beside the set** (:func:`time_lilq`): the 12 item 4b runs (m = 100 to 800, sigma 4), timed by the
usual protocol (``p4_common.timed``: warm-up, three timings, a median of five for runs under 1 s; the
system is built inside the timed region, as Package 4's ``run_timing``). The re-timed run must reach the
delivered rule step, and its returned coefficients must lie within 10 kappa eps of the delivered ones
(relative). The record also holds the re-timed iterate's own L2 and H2 errors (off the clock): at m = 800,
kappa is about 6e11 and the laptop's coefficients differ from Grace's by 1 to 2 % after four steps while the
H2 errors agree to three figures (14 December 2026), so the errors show whether the returned function is
the same when the coefficients are not. Here kappa is the delivered run's ``kappa_retained_returned`` (``terminal_4b.csv``): a least-squares
solve moves by about kappa eps between machines' roundings, and the factor 10 covers the few iterations
before the rule. The rule was set before any comparison was made. The record also says whether the rule fired
within K_max (the reply to the first report, Section 3), and the delivered errors are kept.
"""

import json
import os
import sys
import time
from pathlib import Path

_proj = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _proj not in sys.path:
    sys.path.insert(0, _proj)

import lilq.blas_threads  # noqa: F401  (must import before numpy)
import numpy as np

from experiments import p6_6_networks as p66

ITEM = p66.ITEM
WIDTHS = (100, 200, 400, 800)
SIGMA = 4.0
DRAWS = (0, 1, 2)
HALTON_SEED = 0                     # item 4b's
METHODS = ('nil_n', 'nil_n_adam', 'lm')
DEVICES = {m: p66.DEVICES[m] for m in METHODS}
LABELS = {'nil_n': 'NiL-N (L-BFGS), one hidden layer on the random features',
          'nil_n_adam': 'NiL-N (Adam, then L-BFGS), one hidden layer on the random features',
          'lm': 'NiL-N (Levenberg-Marquardt), one hidden layer on the random features'}
START_TOL = 1e-12
POINTS_DIR = Path(_proj) / 'data' / 'package5'
WARMUP_S = 2.0
LIL_Q_KAPPA_FACTOR = 10.0           # the re-timed returned iterate against the delivered one: 10 kappa eps (relative)


def space(m, draw):
    from problems import poisson_boltzmann as pb
    return pb.RandomFeatures(m, SIGMA, draw)


def system(m, draw, points_dir=None):
    """Item 4b's LiL system of width m and draw (``p5_4_pb.rf_run``)."""
    from experiments import p4_2_pb_inclusions as p42
    from problems import poisson_boltzmann as pb
    halton = p42.Halton(points_dir or POINTS_DIR)
    return pb.lilq_system(space(m, draw), HALTON_SEED, interior=halton.take(HALTON_SEED, int(round(pb.RATIO * m))))


class Residual:
    """The weighted residual of the LiL system ``S`` for the network theta = [a; b; c; beta], on ``device``:
    ``vector(theta)``, ``jacobian(theta)`` (``torch.func.jacrev``) and ``loss(theta)`` = r . r."""

    def __init__(self, S, device):
        import torch
        from problems import poisson_boltzmann as pb
        on = lambda v: torch.as_tensor(np.ascontiguousarray(v, dtype=float), device=device)  # noqa: E731
        Xi, Yi, _ = S.points['interior']
        Xb, Yb, _ = S.points['boundary']
        self.Xi, self.Yi, self.Xb, self.Yb = on(Xi), on(Yi), on(Xb), on(Yb)
        self.wi, self.wb, self.rho, self.g = on(S.wi), on(S.wb), on(S.rho), on(S.g)
        self.kap2, self.m = float(S.kap2), int(S.P)

    def _point_pde(self, theta, x, y, w, rho):
        import torch
        m = self.m
        a, b, c, beta = theta[:m], theta[m:2 * m], theta[2 * m:3 * m], theta[3 * m:]
        t = torch.tanh(x * a + y * b + c)
        q = -2 * t * (1 - t * t)
        return (-(q * (a * a + b * b)) @ beta + self.kap2 * torch.sinh(t @ beta) - rho) * w

    def _point_value(self, theta, x, y, w, g):
        import torch
        m = self.m
        return (torch.tanh(x * theta[:m] + y * theta[m:2 * m] + theta[2 * m:3 * m]) @ theta[3 * m:] - g) * w

    def parts(self, theta):
        import torch
        from torch.func import vmap
        return (vmap(self._point_pde, (None, 0, 0, 0, 0))(theta, self.Xi, self.Yi, self.wi, self.rho),
                vmap(self._point_value, (None, 0, 0, 0, 0))(theta, self.Xb, self.Yb, self.wb, self.g))

    def vector(self, theta):
        import torch
        return torch.cat(self.parts(theta))

    def jacobian(self, theta):
        """One row per point, as ``p2_8_lm_networks`` (``vmap(jacrev(point))``): memory N x 4m."""
        import torch
        from torch.func import jacrev, vmap
        return torch.cat([vmap(jacrev(self._point_pde), (None, 0, 0, 0, 0))(theta, self.Xi, self.Yi, self.wi, self.rho),
                          vmap(jacrev(self._point_value), (None, 0, 0, 0, 0))(theta, self.Xb, self.Yb, self.wb, self.g)])

    def loss(self, theta):
        r = self.vector(theta)
        return r @ r


def theta0(m, draw, device):
    import torch
    sp = space(m, draw)
    return torch.as_tensor(np.concatenate([sp.a, sp.b, sp.c, np.zeros(m)]), dtype=torch.float64, device=device)


def start_check(m, draw, device='cpu', points_dir=None):
    """8.4: the network's loss at the start against ||N(0)||^2 of the LiL system (relative, at most
    ``START_TOL``)."""
    import torch
    S = system(m, draw, points_dir)
    r0 = S.residual(np.zeros(m))
    lil = float(r0 @ r0)
    net = float(Residual(S, torch.device(device)).loss(theta0(m, draw, torch.device(device))))
    rel = abs(net - lil) / lil
    return {'m': m, 'draw': draw, 'device': device, 'network_start_loss': net, 'lil_residual_norm_sq': lil,
            'rel_diff': rel, 'tol': START_TOL, 'passed': bool(rel <= START_TOL)}


def solve(m, draw, method, device='cpu', safeguard_s=p66.SAFEGUARD_S, points_dir=None):
    """One run. Returns ``(theta at the exit as NumPy, record)``."""
    import torch
    from lilq import library_stopping as ls
    if method not in METHODS:
        raise ValueError(f'method must be one of {METHODS}')
    if device not in DEVICES[method]:
        raise ValueError(f'{method} runs on {DEVICES[method]} (8.4)')
    torch.set_default_dtype(torch.float64)
    dev = torch.device(device)
    ls._sync()
    t0 = time.perf_counter()
    deadline = t0 + safeguard_s
    S = system(m, draw, points_dir)
    res = Residual(S, dev)
    th = theta0(m, draw, dev)
    ls._sync()
    setup_s = time.perf_counter() - t0
    if method == 'lm':
        from lilq.damped_lm import run_damped_lm
        out = run_damped_lm(res, th, deadline=deadline)
        x = out.pop('x')
    else:
        param = torch.nn.Parameter(th.clone())
        out = ls.run_lbfgs([param], lambda: res.loss(param), deadline=deadline,
                           adam_steps=ls.ADAM_STEPS if method == 'nil_n_adam' else 0)
        x = param.detach()
    record = {'item': ITEM, 'set': 'one hidden layer on the random features (8.4)', 'benchmark': 'pb',
              'm': m, 'sigma': SIGMA, 'draw': draw, 'seed': draw, 'size': f'm{m}', 'method': LABELS[method],
              'method_key': method, 'device': device, 'n_params': 4 * m, 'n_points': int(S.N),
              'weight': 'lil', 'lambda_bc': 1000.0,
              'exit': out['exit'], 'test': out.get('test'), 'iterations': out['iterations'],
              'evaluations': out['evaluations'], 'setup_s': setup_s, 'pretrain_s': 0.0,
              'solver_s': out['solver_s'], 'time_s': setup_s + out['solver_s'], 'safeguard_s': safeguard_s,
              'start_loss': out.get('start_loss', out.get('first_loss')), 'exit_loss': out['exit_loss'],
              'grad_max': out.get('grad_max'), 'adam_steps': out.get('adam_steps'),
              'lm_restarts': out.get('restarts'), 'lm_tests': out.get('tests'), 'lm_test_detail': out.get('test_detail'),
              'lbfgs_settings': None if method == 'lm' else ls.LBFGS_SETTINGS, 'torch_threads': torch.get_num_threads()}
    return x.cpu().numpy(), record


def run_dir_of(out_root, m, draw, method, device):
    return Path(out_root) / ITEM / 'rf_networks' / f'm{m}_draw{draw}' / f'{method}_{device}'


def run(m, draw, method, out_root, device='cpu', safeguard_s=p66.SAFEGUARD_S, points_dir=None, tag=''):
    """One run into its folder (module docstring); returns its record. A run this commit already finished
    with the same safeguard is not run again."""
    from experiments import a3_grid
    from experiments.a3_networks import _versions
    from experiments.p5_3_networks import finished
    from lilq.source_lock import current_commit
    d = run_dir_of(out_root, m, draw, method, device)
    held = finished(d, safeguard_s=safeguard_s)
    if held is not None:
        return held
    x, record = solve(m, draw, method, device, safeguard_s, points_dir)
    d.mkdir(parents=True, exist_ok=True)
    a, b, c, beta = np.split(x, 4)
    np.savez(d / 'theta.npz', a=a, b=b, c=c, beta=beta)
    grid = a3_grid.Grid('pb')
    a3_grid.save_solution(d, 'pb', np.tanh(np.outer(grid.points[:, 0], a) + np.outer(grid.points[:, 1], b) + c) @ beta)
    record.update(commit=current_commit(), tag=tag, slurm_job_id=os.environ.get('SLURM_JOB_ID'), versions=_versions())
    (d / 'run.json').write_text(json.dumps(record, indent=2, default=str))
    return record


def trained_space(run_dir):
    """The exit network as ``(Features(a, b, c), beta)``."""
    from problems import poisson_boltzmann as pb
    with np.load(Path(run_dir) / 'theta.npz') as z:
        return pb.Features(z['a'], z['b'], z['c'], SIGMA, f'trained ({Path(run_dir).name})'), z['beta'].copy()


def measure(run_dir, measures=None, norms=None):
    """``post.json`` of a run: L2 and H2 (8.4: ``Norms.errors``), and 8.6's measures. Returns the record."""
    from experiments import a3_grid
    from experiments import p6_6_post as post
    from problems import poisson_boltzmann as pb
    run_dir = Path(run_dir)
    feats, beta = trained_space(run_dir)
    norms = norms or pb.Norms()
    measures = measures or post.Measures('pb')
    eL2, eH2 = norms.errors(beta, feats)
    u, _ = a3_grid.load_solution(run_dir)
    rec = {'eL2': float(eL2), 'eH2': float(eH2), **post.l2_measures(a3_grid.Grid('pb'), u),
           **measures.of_lil(feats, beta)}
    (run_dir / post.POST_FILE).write_text(json.dumps(rec, indent=2))
    return rec


def warm_up(device, safeguard_s=WARMUP_S, points_dir=None):
    """Every method of the device once, untimed, at m = 100 and a short safeguard."""
    out = {}
    for method in METHODS:
        if device in DEVICES[method]:
            t = time.perf_counter()
            solve(WIDTHS[0], 0, method, device, safeguard_s, points_dir)
            out[method] = time.perf_counter() - t
    return out


# ---------------------------------------------------------------- LiL-Q beside the set: the 4b runs, timed

def time_lilq(m, draw, out_root, delivered_root, points_dir=None):
    """One 4b run timed by the usual protocol (module docstring): ``<out>/P6_6/rf_lilq/m<m>_draw<d>/timing.json``.
    ``delivered_root``: the folder holding Package 5's ``P5_4_pb/random_features``."""
    from experiments import p4_2_pb_inclusions as p42
    from experiments.p4_common import N_S, iterate_to_rule, timed
    from lilq.provenance import capture_blas_thread_env
    from problems import poisson_boltzmann as pb
    delivered = Path(delivered_root) / 'P5_4_pb' / 'random_features' / f'P{m}_sigma{SIGMA:g}_draw{draw}'
    halton = p42.Halton(points_dir or POINTS_DIR)
    interior = halton.take(HALTON_SEED, int(round(pb.RATIO * m)))
    sp = space(m, draw)
    got = {}

    def once():
        t0 = time.perf_counter()
        S = pb.lilq_system(sp, HALTON_SEED, interior=interior)
        beta, k_s, _, _ = iterate_to_rule(S, np.zeros(S.P), N_S)
        s = time.perf_counter() - t0
        got['beta'], got['k_s'] = beta, k_s
        return s, None if k_s is None else k_s + 1
    out = timed(once)
    k_del, beta_del = p42.returned_iterate(delivered)
    diff = float(np.linalg.norm(got['beta'] - beta_del) / np.linalg.norm(beta_del))
    run = json.loads((delivered / 'run.json').read_text())
    from experiments.p4_common import read_csv
    row = [r for r in read_csv(Path(delivered_root) / 'P5_4_pb' / 'terminal_4b.csv')
           if int(r['P']) == m and float(r['sigma']) == SIGMA and int(r['draw']) == draw][0]
    kappa = float(row['kappa_retained_returned'])
    tol = LIL_Q_KAPPA_FACTOR * kappa * np.finfo(float).eps
    eL2, eH2 = pb.Norms().errors(got['beta'], sp)          # off the clock: the re-timed iterate's own errors
    rec = {**out, 'm': m, 'sigma': SIGMA, 'draw': draw, 'rule_fired_within_k_max': got['k_s'] is not None,
           'rule_step': got['k_s'], 'delivered_rule_step': k_del, 'same_rule_step': got['k_s'] == k_del,
           'returned_beta_rel_diff': diff, 'returned_beta_tol': tol, 'kappa_retained_returned': kappa,
           'same_returned_iterate': bool(got['k_s'] == k_del and diff <= tol),
           'eL2': float(eL2), 'eH2': float(eH2), 'delivered_eL2': float(row['eL2']), 'delivered_eH2': float(row['eH2']),
           'delivered_rule_fires_at_step': run.get('package5', {}).get('rule_fires_at_step'),
           'delivered': f'P5_4_pb/random_features/{delivered.name}', 'thread_env': capture_blas_thread_env()}
    d = Path(out_root) / ITEM / 'rf_lilq' / f'm{m}_draw{draw}'
    d.mkdir(parents=True, exist_ok=True)
    (d / 'timing.json').write_text(json.dumps(rec, indent=2, default=str))
    return rec
