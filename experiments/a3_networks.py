"""
Package 5, Addendum 3: the network runs, each solver ended by its own test
==========================================================================

The addendum (18 November 2026) asks, for each method, the time and the error at
the stop of its library's standard test. Sections 2 to 4.

**The same problems as item 3, by construction.** As in item 3
(``p5_3_networks``), each problem's own ``run_nil_n`` / ``run_nil_q`` is called
with the four-method configuration (``p2_8_lm_networks.setup``) and the seed;
only its solver is replaced, so the network, the pretraining, the collocation
set, the boundary and initial data and the loss weights are Package 1's. The
replacement solvers are :mod:`lilq.library_stopping`'s:

- ``nil_n``: PyTorch L-BFGS, one ``step`` call (2.1);
- ``nil_n_adam``: 10,000 Adam steps, then that call (2.2);
- ``nil_q``: Package 1's outer loop with one L-BFGS call per linearization, the
  inner cap of item 3 (``max_inner_iters_nn``) as ``max_iter``, ended by
  Algorithm 1's rule on the outer iteration (2.3 as updated on 19 November
  2026; r and N are item 3's weighted residual vectors). ``fresh`` gives each
  linearization a new optimizer (the question put to the advisor; default: one
  optimizer, as Package 1);
- ``lm``: MINPACK Levenberg-Marquardt through SciPy (2.4), on item 3's residual
  and Jacobian (``p2_8_lm_networks.Residual``); CPU only. Building the residual
  is setup; ``solver_s`` is the ``least_squares`` call.

Check S3 (:func:`s3_check`): at the start, ``fun . fun`` equals the L-BFGS loss
and ``jac`` agrees with central differences of ``fun``.
Check S4 (:func:`s4_check`): Poisson-Boltzmann's network residual is exact on
the manufactured solution.

The deep network (3.2) is ``deep=True``: 8 hidden layers of width 20
(``nn_hidden_layers``, ``nn_hidden_dim``), at the point counts of P = 3,025.

**The clock** (Section 4) runs from the starting data to the exit: setup,
pretraining, the Adam steps and the solver. ``time_s`` is all of it;
``solver_s`` the solver alone; ``setup_s`` and ``pretrain_s`` beside them. The
safeguard is measured on the same clock (``safeguard_s`` after the run's
start). No error is computed during a run.

**Output** (Section 8) under
``<out>/A3/networks/<bench>_P<P or 8x20>/<method>_s<seed>_<device>/`` (NiL-Q
with ``fresh``: ``nil_q_fresh_...``): ``run.json`` (written last; a
resubmitted job skips the runs it holds, ``p5_3_networks.finished``), the
network at the exit (``network.pt``, ``lilq.saved_models.save_network``) and
its solution on the problem's test grid (``solution.npz``,
:mod:`experiments.a3_grid`), both evaluated after the clock stops. The errors
are computed afterwards from ``solution.npz``.

Usage::

    python experiments/a3_networks.py run --bench burgers --out <root> --reference-dir <dir> \
        [--P 25 100] [--deep] [--methods nil_n lm] [--seeds 0 1 2 3 4] [--device cpu|cuda] [--fresh]
"""

import argparse
import dataclasses
import json
import os
import sys
import time
from pathlib import Path
from unittest import mock

import numpy as np

_proj = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _proj not in sys.path:
    sys.path.insert(0, _proj)

import lilq.blas_threads  # noqa: F401  (must import before numpy)
import numpy  # noqa: F401  (before torch, as Package 1 and item 3: the GCC module's OpenMP library)
import torch

from experiments import a3_grid
from experiments import p2_8_lm_networks as p28
from experiments.p5_3_networks import finished
from lilq import library_stopping as ls
from lilq.metrics import _synchronize
from lilq.provenance import capture_blas_thread_env
from lilq.source_lock import current_commit
from lilq.solvers import weighted_loss
from torch.nn.utils import parameters_to_vector, vector_to_parameters

METHODS = ('nil_n', 'nil_n_adam', 'nil_q', 'lm')
LABELS = {'nil_n': 'NiL-N (L-BFGS)', 'nil_n_adam': 'NiL-N (Adam, then L-BFGS)', 'nil_q': 'NiL-Q (L-BFGS)',
          'lm': 'NiL-N (Levenberg-Marquardt)'}
SOLVERS = {'nil_n': 'torch.optim.LBFGS', 'nil_n_adam': 'torch.optim.LBFGS after torch.optim.Adam',
           'nil_q': 'torch.optim.LBFGS', 'lm': "scipy.optimize.least_squares(method='lm')"}
S3_LOSS_TOL = 1e-12                 # S3: fun . fun against the L-BFGS loss, relative
S3_JAC_TOL = 1e-6                   # S3: jac against central differences, relative (Frobenius)
S4_TOL = 1e-10                      # S4: the interior residual of u* against rho, relative
DEEP = {'nn_hidden_layers': 8, 'nn_hidden_dim': 20}
DEEP_P = 3025                       # the deep network's point counts: those of P = 3,025 (n = 55)
POINTS_DIR = os.path.join(_proj, 'data', 'addendum3')   # Poisson-Boltzmann: the shipped Halton draw (seed 42)
HALTON_N = 10 * 4900                # interior points of the largest size, k_ratio P at P = 4,900
ITEM = 'A3'
SIZES = {'burgers': (25, 100, 225, 400, 625, 2500, 4900),       # Section 3.2's table
         'bl': (64, 256, 576, 1024, 2500, 4900),
         'pb': (100, 225, 400, 625, 2500, 4900)}
SEEDS = (0, 1, 2, 3, 4)
WARMUP_S = 2.0                      # the warm-up's safeguard: every method once, untimed, at the smallest size


def size_label(P, deep):
    return '8x20' if deep else str(P)


def solve(bench, P, method, seed, device='cpu', deep=False, safeguard_s=ls.SAFEGUARD_S, fresh=False,
          adam_steps=ls.ADAM_STEPS):
    """One run. Returns ``(model, record)``; the model holds the exit parameters."""
    if method not in METHODS:
        raise ValueError(f'method must be one of {METHODS}')
    if method == 'lm' and device != 'cpu':
        raise ValueError('Levenberg-Marquardt runs on the CPU (2.4)')
    torch.set_default_dtype(torch.float64)
    mod, config, opt = _setup(bench, P, seed, deep)
    dev = torch.device(device)
    got, record = {}, {}
    real_pretrain = mod.pretrain_nn

    def timed_pretraining(*args, **kwargs):
        _synchronize()
        t = time.perf_counter()
        out = real_pretrain(*args, **kwargs)
        _synchronize()
        record['pretrain_s'] = time.perf_counter() - t
        return out

    def nil_n(pde_fn, bc_fn, model, x_pde, y_pde, bc_data, lambda_pde=1.0, lambda_bc=10.0, lambda_ic=10.0, **_):
        got['solver_start'] = time.perf_counter()
        got['n_points'] = _count_points(x_pde, bc_data)
        model.train()
        loss = lambda: weighted_loss(pde_fn(model, x_pde, y_pde), bc_fn, model, bc_data,
                                     lambda_pde, lambda_bc, lambda_ic)[0]
        got['result'] = ls.run_lbfgs(model.parameters(), loss, deadline=got['deadline'],
                                     adam_steps=adam_steps if method == 'nil_n_adam' else 0)
        return model, None, {}

    def nil_q(pde_fn, lin_fn, bc_fn, model, x_pde, y_pde, bc_data, lambda_pde=1.0, lambda_bc=10.0, lambda_ic=10.0,
              max_inner_iters=None, **_):
        got['n_points'] = _count_points(x_pde, bc_data)
        lambdas = (lambda_pde, lambda_bc, lambda_ic)
        res = _residual(bench, config, model, x_pde, y_pde, bc_data, lambdas)   # the rule's N: setup, as LM's
        n_int = int(x_pde.shape[0])
        frozen = {}
        got['solver_start'] = time.perf_counter()

        def relinearize():                       # Package 1's: the frozen data at the current iterate
            model.eval()
            frozen['data'] = lin_fn(model, x_pde, y_pde, None)
            model.train()

        def theta():
            return parameters_to_vector(model.parameters()).detach()

        def full_residual():                     # N: item 3's weighted residual vector (check S3)
            return res.vector(theta())

        def outer_residuals():                   # (r, N): r is N with the linearized interior rows
            N = full_residual()
            r_int = res.w_pde * lin_fn(model, x_pde, y_pde, frozen['data']).reshape(-1).detach()
            return torch.cat([r_int, N[n_int:]]), N
        lin = lambda: weighted_loss(lin_fn(model, x_pde, y_pde, frozen['data']), bc_fn, model, bc_data, *lambdas)[0]
        model.train()
        got['inner_cap'] = max_inner_iters
        got['result'] = ls.run_nil_q(model.parameters(), relinearize, lin, max_inner_iters, full_residual,
                                     outer_residuals, deadline=got['deadline'], fresh_per_linearization=fresh)
        return model, None, {}

    def lm(pde_fn, bc_fn, model, x_pde, y_pde, bc_data, lambda_pde=1.0, lambda_bc=10.0, lambda_ic=10.0, **_):
        got['n_points'] = _count_points(x_pde, bc_data)
        res = _residual(bench, config, model, x_pde, y_pde, bc_data, (lambda_pde, lambda_bc, lambda_ic))
        theta0 = parameters_to_vector(model.parameters()).detach().clone()
        got['solver_start'] = time.perf_counter()        # building the residual is setup
        fun, jac = _numpy_pair(res, dev)
        out = ls.run_minpack_lm(fun, jac, theta0.cpu().numpy(), deadline=got['deadline'])
        # off the clock: S3's L-BFGS loss at the start (not under no_grad: the residual differentiates
        # the network), then the exit parameters
        with torch.no_grad():
            vector_to_parameters(theta0, model.parameters())
        lbfgs_start = weighted_loss(pde_fn(model, x_pde, y_pde), bc_fn, model, bc_data,
                                    lambda_pde, lambda_bc, lambda_ic)[0].item()
        with torch.no_grad():
            vector_to_parameters(torch.from_numpy(out.pop('x')).to(dev), model.parameters())
        r0 = fun(theta0.cpu().numpy())
        out['lbfgs_start_loss'], out['fun_dot_fun_start'] = lbfgs_start, float(r0 @ r0)
        out['s3_rel_diff'] = abs(out['fun_dot_fun_start'] - lbfgs_start) / abs(lbfgs_start)
        got['result'] = out
        return model, None, {}

    name, solver, runner = {'nil_q': ('solve_nil_q', nil_q, mod.run_nil_q),
                            'lm': ('solve_nil_n', lm, mod.run_nil_n)}.get(method, ('solve_nil_n', nil_n, mod.run_nil_n))
    _synchronize()
    t0 = time.perf_counter()
    got['deadline'] = t0 + safeguard_s
    with mock.patch.object(mod, 'pretrain_nn', timed_pretraining), mock.patch.object(mod, name, solver):
        model, _, summary = runner(config, opt, device=dev, verbose=False)
    res = got['result']
    setup_s = got['solver_start'] - t0 - record.get('pretrain_s', 0.0)
    record.update({
        'benchmark': bench, 'P': P if not deep else DEEP_P, 'size': size_label(P, deep), 'deep': bool(deep),
        'method': LABELS[method], 'method_key': method, 'solver': SOLVERS[method],
        'seed': seed, 'collocation_seed': config.seed, 'device': device,
        'n_params': int(sum(p.numel() for p in model.parameters())),
        'n_points': got['n_points'],
        'exit': res['exit'], 'test': res['test'], 'iterations': res['iterations'], 'evaluations': res['evaluations'],
        'solver_s': res['solver_s'], 'setup_s': setup_s, 'time_s': setup_s + record.get('pretrain_s', 0.0) + res['solver_s'],
        'safeguard_s': safeguard_s, 'start_loss': res['start_loss'], 'exit_loss': res['exit_loss'],
        'grad_max': res['grad_max'], 'pretrain_loss': summary.get('pretrain_loss'),
        'adam_steps': res.get('adam_steps'), 'nil_q_outer_iterations': res.get('outer_iterations'),
        'nil_q_inner_cap': got.get('inner_cap'), 'nil_q_fresh_per_linearization': res.get('fresh_per_linearization'),
        'nil_q_outer_steps': res.get('outer_steps'), 'nil_q_rule': res.get('rule'),
        'lm_status': res.get('status'), 'lm_message': res.get('message'), 'lm_nfev': res.get('nfev'),
        'lm_njev': res.get('njev'), 'lm_jacobians': res.get('jacobians'), 'lm_optimality': res.get('optimality'),
        'lbfgs_start_loss': res.get('lbfgs_start_loss'), 'fun_dot_fun_start': res.get('fun_dot_fun_start'),
        's3_rel_diff': res.get('s3_rel_diff'),
        'lbfgs_settings': None if method == 'lm' else ls.LBFGS_SETTINGS, 'thread_env': capture_blas_thread_env(),
        'torch_threads': torch.get_num_threads(),
    })
    return model, record


def run_dir_of(out_root, bench, P, method, seed, device, deep=False, fresh=False):
    key = method + ('_fresh' if fresh else '')
    return Path(out_root) / ITEM / 'networks' / f'{bench}_P{size_label(P, deep)}' / f'{key}_s{seed}_{device}'


def network_values(model, points, device):
    """The network's values at ``points`` (N, 2), off the clock, as float64 NumPy."""
    model.eval()
    with torch.no_grad():
        u = model(torch.as_tensor(points, dtype=torch.float64, device=torch.device(device)))
    return u.reshape(-1).cpu().numpy()


def run(bench, P, method, seed, out_root, reference_dir=None, device='cpu', deep=False,
        safeguard_s=ls.SAFEGUARD_S, fresh=False, tag='', grid=None):
    """One run into its folder; returns its record. A run this commit already finished (same
    safeguard) is not run again. ``grid``: the problem's :class:`a3_grid.Grid` (built if None)."""
    d = run_dir_of(out_root, bench, P, method, seed, device, deep, fresh)
    held = finished(d, safeguard_s=safeguard_s)
    if held is not None:
        return held
    model, record = solve(bench, P, method, seed, device, deep, safeguard_s, fresh)
    grid = grid or a3_grid.Grid(bench, reference_dir)
    d.mkdir(parents=True, exist_ok=True)
    from lilq.saved_models import save_network
    _, config, opt = _setup(bench, P, seed, deep)
    save_network(d, model, config, opt)
    a3_grid.save_solution(d, bench, network_values(model, grid.points, device))
    record.update(commit=current_commit(), tag=tag, slurm_job_id=os.environ.get('SLURM_JOB_ID'),
                  versions=_versions())
    (d / 'run.json').write_text(json.dumps(record, indent=2, default=str))
    return record


def _versions():
    import scipy
    return {'python': sys.version.split()[0], 'numpy': np.__version__, 'scipy': scipy.__version__,
            'torch': torch.__version__, 'cuda': torch.version.cuda}


def warm_up(bench, device, methods=METHODS, safeguard_s=WARMUP_S):
    """Every method once on the device, untimed, at the bench's smallest size and a short safeguard,
    before the process's first timed run (Section 4: the clock excludes the warm-up). Returns the
    seconds. Levenberg-Marquardt only on the CPU."""
    out = {}
    for method in methods:
        if method == 'lm' and device != 'cpu':
            continue
        t = time.perf_counter()
        solve(bench, SIZES[bench][0], method, 0, device, safeguard_s=safeguard_s)
        out[method] = time.perf_counter() - t
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('run')
    r.add_argument('--bench', required=True, choices=sorted(SIZES))
    r.add_argument('--P', type=int, nargs='+')
    r.add_argument('--deep', action='store_true', help='the 8 x 20 network at the points of P = 3,025')
    r.add_argument('--methods', nargs='+', choices=METHODS, default=list(METHODS))
    r.add_argument('--seeds', type=int, nargs='+', default=list(SEEDS))
    r.add_argument('--device', default='cpu')
    r.add_argument('--fresh', action='store_true', help='NiL-Q: a new optimizer per linearization')
    r.add_argument('--out', required=True)
    r.add_argument('--reference-dir')
    r.add_argument('--safeguard', type=float, default=ls.SAFEGUARD_S)
    r.add_argument('--tag', default='')
    a = ap.parse_args(argv)
    if a.bench != 'pb' and not a.reference_dir:
        ap.error('--reference-dir is required for burgers and bl')
    if a.device != 'cpu' and 'lm' in a.methods:
        ap.error('Levenberg-Marquardt runs on the CPU (2.4)')
    if a.deep and a.P:
        ap.error('--deep runs at the points of P = 3,025; give no --P')
    grid = a3_grid.Grid(a.bench, a.reference_dir)
    print(json.dumps({'warm_up_s': warm_up(a.bench, a.device, a.methods)}), flush=True)
    for P in ([DEEP_P] if a.deep else a.P or SIZES[a.bench]):
        for method in a.methods:
            for seed in a.seeds:
                rec = run(a.bench, P, method, seed, a.out, a.reference_dir, a.device, a.deep, a.safeguard,
                          a.fresh and method == 'nil_q', a.tag, grid)
                print(json.dumps({k: rec.get(k) for k in ('benchmark', 'size', 'method_key', 'seed', 'device',
                                                          'exit', 'test', 'iterations', 'time_s', 'exit_loss')}),
                      flush=True)


def _setup(bench, P, seed, deep):
    """Package 1's ``(module, config, opt)`` at P (the deep network: at the points of P = 3,025), with the
    network seed; Poisson-Boltzmann reads the shipped Halton draw."""
    mod, config, opt = p28.setup(bench, DEEP_P if deep else P)
    config = dataclasses.replace(config, init_seed=seed)
    if bench == 'pb':
        config = dataclasses.replace(config, halton_dir=POINTS_DIR)
    if deep:
        opt = dataclasses.replace(opt, **DEEP)
    return mod, config, opt


def draw_points(out_dir=POINTS_DIR, n=HALTON_N, seed=42):
    """The Poisson-Boltzmann networks' Halton draw, drawn once on the laptop and shipped (as Packages 4 and 5):
    the first n points in Omega of seed 42. Every network's interior set is a prefix of it."""
    import scipy
    from problems import poisson_boltzmann as pb
    os.makedirs(out_dir, exist_ok=True)
    x, y = pb.halton(n, seed)
    path = os.path.join(out_dir, f'halton_seed{seed}.npz')
    np.savez(path, x=x, y=y, scipy_version=scipy.__version__, n=n, seed=seed)
    return path


def _count_points(x_pde, bc_data):
    """The collocation points the solver receives: interior, and each boundary and initial set
    (``bc_data``'s ``x_*`` tensors)."""
    return int(x_pde.shape[0]) + sum(int(v.shape[0]) for k, v in bc_data.items()
                                     if k.startswith('x_') and torch.is_tensor(v))


def _residual(bench, config, model, x_pde, y_pde, bc_data, lambdas):
    """Item 3's residual of the NiL-N loss (``r . r``), built from what the runner hands its solver."""
    X = torch.cat([x_pde.reshape(-1, 1), y_pde.reshape(-1, 1)], 1).detach()
    return p28.Residual(p28.Net(model), p28.pde_function(bench, config), X, p28.boundary_blocks(bench, bc_data), lambdas,
                        source=p28.interior_source(bench, X))


def _numpy_pair(res, dev):
    """``fun`` and ``jac`` of 2.4: the residual vector and its Jacobian as float64 NumPy arrays."""
    def fun(x):
        return res.vector(torch.from_numpy(np.asarray(x, dtype=np.float64)).to(dev)).detach().cpu().numpy()

    def jac(x):
        return res.jacobian(torch.from_numpy(np.asarray(x, dtype=np.float64)).to(dev)).detach().cpu().numpy()
    return fun, jac


class _Start(Exception):
    pass


def s3_check(bench, P, seed=0, deep=False):
    """Check S3 at the start of one run: ``fun . fun`` against the L-BFGS loss (relative,
    at most ``S3_LOSS_TOL``), and ``jac`` against central differences of ``fun`` (relative
    Frobenius norm, at most ``S3_JAC_TOL``; step ``eps**(1/3) * max(1, |theta_j|)`` per
    parameter). Off the clock; no solver runs."""
    torch.set_default_dtype(torch.float64)
    mod, config, opt = _setup(bench, P, seed, deep)
    out = {}

    def catch(pde_fn, bc_fn, model, x_pde, y_pde, bc_data, lambda_pde=1.0, lambda_bc=10.0, lambda_ic=10.0, **_):
        lambdas = (lambda_pde, lambda_bc, lambda_ic)
        lbfgs = weighted_loss(pde_fn(model, x_pde, y_pde), bc_fn, model, bc_data, *lambdas)[0].item()
        fun, jac = _numpy_pair(_residual(bench, config, model, x_pde, y_pde, bc_data, lambdas), torch.device('cpu'))
        x0 = parameters_to_vector(model.parameters()).detach().cpu().numpy().copy()
        r0, J = fun(x0), jac(x0)
        h = np.finfo(np.float64).eps ** (1 / 3) * np.maximum(1.0, np.abs(x0))
        fd = np.empty_like(J)
        for j in range(x0.size):
            e = np.zeros_like(x0)
            e[j] = h[j]
            fd[:, j] = (fun(x0 + e) - fun(x0 - e)) / (2 * h[j])
        col = np.linalg.norm(J - fd, axis=0) / np.maximum(np.linalg.norm(J, axis=0), np.finfo(np.float64).tiny)
        out.update(benchmark=bench, P=DEEP_P if deep else P, size=size_label(P, deep), seed=seed,
                   n_params=int(x0.size), n_rows=int(r0.size), lbfgs_loss=lbfgs, fun_dot_fun=float(r0 @ r0),
                   loss_rel_diff=abs(float(r0 @ r0) - lbfgs) / abs(lbfgs),
                   jac_rel_diff=float(np.linalg.norm(J - fd) / np.linalg.norm(J)), jac_worst_column=float(col.max()))
        out['passed'] = bool(out['loss_rel_diff'] <= S3_LOSS_TOL and out['jac_rel_diff'] <= S3_JAC_TOL)
        raise _Start

    with mock.patch.object(mod, 'solve_nil_n', catch):
        try:
            mod.run_nil_n(config, opt, device=torch.device('cpu'), verbose=False)
        except _Start:
            pass
    return out


def s4_check(P, deep=False):
    """Check S4 at one size: the manufactured solution and its exact derivatives in place of the network's.
    The interior residual of ``p2_8_lm_networks.pde_function('pb')`` minus rho, relative to rho (the largest
    absolute value and the 2-norm, each at most ``S4_TOL``), and the boundary residual of the boundary block
    (exactly zero), on the network's own points."""
    from problems import poisson_boltzmann as pb
    from problems import poisson_boltzmann_nn as pbn
    torch.set_default_dtype(torch.float64)
    _, config, _ = _setup('pb', P, 0, deep)
    x_pde, y_pde, bc_data, source = pbn.collocation(config, torch.device('cpu'))
    x, y = x_pde.detach().numpy().ravel(), y_pde.detach().numpy().ravel()
    d = {k: torch.tensor(v) for k, v in pb.exact(x, y).items()}
    pde = p28.pde_function('pb', config)
    X = torch.cat([x_pde, y_pde], 1).detach()
    r = pde(d['v'], torch.stack([d['x'], d['y']], -1), torch.stack([d['xx'], d['yy']], -1)) - p28.interior_source('pb', X)
    rho = source.reshape(-1)
    (_, _, Xb, g), = p28.boundary_blocks('pb', bc_data)
    xb = Xb.numpy()
    rb = torch.tensor(pb.u_exact(xb[:, 0], xb[:, 1])) - g
    out = {'P': DEEP_P if deep else P, 'n_interior': int(x.size), 'n_boundary': int(xb.shape[0]),
           'interior_max_rel': float(r.abs().max() / rho.abs().max()),
           'interior_2norm_rel': float(torch.linalg.norm(r) / torch.linalg.norm(rho)),
           'boundary_max_abs': float(rb.abs().max()),
           'source_matches_rho': bool(torch.equal(source.reshape(-1), p28.interior_source('pb', X)))}
    out['passed'] = bool(out['interior_max_rel'] <= S4_TOL and out['interior_2norm_rel'] <= S4_TOL
                         and out['boundary_max_abs'] == 0.0 and out['source_matches_rho'])
    return out


if __name__ == '__main__':
    main()
