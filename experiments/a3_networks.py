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
        [--sizes 25 100 8x20] [--methods nil_n lm] [--seeds 0 1 2 3 4] [--device cpu|cuda] [--fresh] \
        [--part 0/2] [--require-openmp module] [--tag t]
    python experiments/a3_networks.py solo --bench bl --size 4900 --device cuda --out <root> [--gate 0]
    python experiments/a3_networks.py gate --bench bl --size 4900 --gpu 0 --out <root>
    python experiments/a3_networks.py pairing --out <root>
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
from lilq.provenance import OPENMP_KINDS, capture_blas_thread_env, job_dir, require_openmp, save_provenance
from lilq.source_lock import current_commit
from lilq.solvers import weighted_loss
from torch.nn.utils import parameters_to_vector, vector_to_parameters

METHODS = ('nil_n', 'nil_n_adam', 'nil_q', 'lm')
ITEM6_METHODS = METHODS + ('trf',)   # Package 6, item 6 adds the library cross-check of the networks
LABELS = {'nil_n': 'NiL-N (L-BFGS)', 'nil_n_adam': 'NiL-N (Adam, then L-BFGS)', 'nil_q': 'NiL-Q (L-BFGS)',
          'lm': 'NiL-N (Levenberg-Marquardt)', 'trf': 'NiL-N (library trust region, cross-check)'}
SOLVERS = {'nil_n': 'torch.optim.LBFGS', 'nil_n_adam': 'torch.optim.LBFGS after torch.optim.Adam',
           'nil_q': 'torch.optim.LBFGS', 'lm': "scipy.optimize.least_squares(method='lm')",
           'trf': "scipy.optimize.least_squares(method='trf', x_scale='jac', max_nfev=10**9)"}
DAMPED_LM_SOLVER = ("p2_8_lm_networks.lm (F2 damping, one restart) with SciPy's check_termination ftol and xtol "
                    "and trf's gtol, at 1e-8 (lilq.damped_lm; Package 6 reply to report 1, 1.1)")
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


from experiments.p4_common import size_label  # noqa: E402,F401  (the size's folder name; torch-free there)


def solve(bench, P, method, seed, device='cpu', deep=False, safeguard_s=ls.SAFEGUARD_S, fresh=False,
          adam_steps=ls.ADAM_STEPS, window_s=None, setup=None, damped_lm=False):
    """One run. Returns ``(model, record)``; the model holds the exit parameters. ``window_s`` (the solo
    check and the pairing gate only): the solver stops ``window_s`` after it starts, whatever the setup and
    the pretraining took, in place of the safeguard counted from the starting data (Section 4).

    Package 6, item 6: ``setup(bench, P, seed, deep) -> (module, config, opt)`` replaces Addendum 3's
    ``_setup`` (item 6's problems, inner caps and weights); ``damped_lm`` makes ``lm``
    the damped Levenberg-Marquardt of Package 2 ended by SciPy's three tests (:mod:`lilq.damped_lm`), on any
    device, in place of MINPACK; ``method='trf'`` is the library cross-check of the networks
    (``least_squares(method='trf', x_scale='jac', max_nfev=10**9)``, CPU)."""
    if method not in ITEM6_METHODS:
        raise ValueError(f'method must be one of {ITEM6_METHODS}')
    if method == 'lm' and not damped_lm and device != 'cpu':
        raise ValueError('Levenberg-Marquardt (MINPACK) runs on the CPU (2.4)')
    if method == 'trf' and device != 'cpu':
        raise ValueError('the trf cross-check runs on the CPU (Package 6, 8.2)')
    torch.set_default_dtype(torch.float64)
    mod, config, opt = (setup or _setup)(bench, P, seed, deep)
    dev = torch.device(device)
    got, record = {}, {}
    real_pretrain = mod.pretrain_nn

    def deadline():
        """The safeguard from the starting data, or (``window_s``) the window from the solver's start."""
        return got['deadline'] if window_s is None else got['solver_start'] + window_s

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
        got['result'] = ls.run_lbfgs(model.parameters(), loss, deadline=deadline(),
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
                                     outer_residuals, deadline=deadline(), fresh_per_linearization=fresh)
        return model, None, {}

    def lm(pde_fn, bc_fn, model, x_pde, y_pde, bc_data, lambda_pde=1.0, lambda_bc=10.0, lambda_ic=10.0, **_):
        """Levenberg-Marquardt (MINPACK, or with ``damped_lm`` item 6's) and the trf cross-check."""
        got['n_points'] = _count_points(x_pde, bc_data)
        res = _residual(bench, config, model, x_pde, y_pde, bc_data, (lambda_pde, lambda_bc, lambda_ic))
        theta0 = parameters_to_vector(model.parameters()).detach().clone()
        got['solver_start'] = time.perf_counter()        # building the residual is setup
        fun, jac = _numpy_pair(res, dev)
        if method == 'trf':
            out = ls.run_trf(fun, jac, theta0.cpu().numpy(), deadline=deadline(), max_nfev=ls.LIFTED_NFEV,
                             x_scale='jac')
        elif damped_lm:
            from lilq.damped_lm import run_damped_lm
            out = run_damped_lm(res, theta0, deadline=deadline())
            out['x'] = out['x'].detach().cpu().numpy()
        else:
            out = ls.run_minpack_lm(fun, jac, theta0.cpu().numpy(), deadline=deadline())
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
                            'lm': ('solve_nil_n', lm, mod.run_nil_n),
                            'trf': ('solve_nil_n', lm, mod.run_nil_n)}.get(method, ('solve_nil_n', nil_n, mod.run_nil_n))
    _synchronize()
    t0 = time.perf_counter()
    got['deadline'] = t0 + safeguard_s
    with mock.patch.object(mod, 'pretrain_nn', timed_pretraining), mock.patch.object(mod, name, solver):
        model, _, summary = runner(config, opt, device=dev, verbose=False)
    res = got['result']
    setup_s = got['solver_start'] - t0 - record.get('pretrain_s', 0.0)
    record.update({
        'benchmark': bench, 'P': P if not deep else DEEP_P, 'size': size_label(P, deep), 'deep': bool(deep),
        'method': LABELS[method], 'method_key': method,
        'solver': DAMPED_LM_SOLVER if (method == 'lm' and damped_lm) else SOLVERS[method],
        'seed': seed, 'collocation_seed': config.seed, 'device': device,
        'n_params': int(sum(p.numel() for p in model.parameters())),
        'n_points': got['n_points'],
        'exit': res['exit'], 'test': res['test'], 'iterations': res['iterations'], 'evaluations': res['evaluations'],
        'solver_s': res['solver_s'], 'setup_s': setup_s, 'time_s': setup_s + record.get('pretrain_s', 0.0) + res['solver_s'],
        'safeguard_s': safeguard_s if window_s is None else None, 'window_s': window_s,
        'start_loss': res['start_loss'], 'exit_loss': res['exit_loss'],
        'grad_max': res.get('grad_max'), 'pretrain_loss': summary.get('pretrain_loss'),
        'adam_steps': res.get('adam_steps'), 'nil_q_outer_iterations': res.get('outer_iterations'),
        'nil_q_inner_cap': got.get('inner_cap'), 'nil_q_fresh_per_linearization': res.get('fresh_per_linearization'),
        'nil_q_outer_steps': res.get('outer_steps'), 'nil_q_rule': res.get('rule'),
        'lm_status': res.get('status'), 'lm_message': res.get('message'), 'lm_nfev': res.get('nfev'),
        'lm_njev': res.get('njev'), 'lm_jacobians': res.get('jacobians'), 'lm_optimality': res.get('optimality'),
        'lm_tests': res.get('tests'), 'lm_tol': res.get('tol'), 'lm_mu_final': res.get('mu_final'),
        'lm_restarts': res.get('restarts'),
        'lm_test_detail': res.get('test_detail'), 'trf_options': res.get('options') if method == 'trf' else None,
        'lbfgs_start_loss': res.get('lbfgs_start_loss'), 'fun_dot_fun_start': res.get('fun_dot_fun_start'),
        's3_rel_diff': res.get('s3_rel_diff'),
        'lbfgs_settings': None if method in ('lm', 'trf') else ls.LBFGS_SETTINGS, 'thread_env': capture_blas_thread_env(),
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
        safeguard_s=ls.SAFEGUARD_S, fresh=False, tag='', grid=None, run_dir=None, setup=None, damped_lm=False,
        extra=None):
    """One run into its folder; returns its record. A run this commit already finished (same
    safeguard) is not run again. ``grid``: the problem's :class:`a3_grid.Grid` (built if None).
    Package 6, item 6: ``run_dir`` (its own layout), ``setup`` and ``damped_lm`` as in :func:`solve`;
    ``extra`` is added to the record (the weight)."""
    d = Path(run_dir) if run_dir is not None else run_dir_of(out_root, bench, P, method, seed, device, deep, fresh)
    held = finished(d, safeguard_s=safeguard_s)
    if held is not None:
        return held
    model, record = solve(bench, P, method, seed, device, deep, safeguard_s, fresh, setup=setup, damped_lm=damped_lm)
    grid = grid or a3_grid.Grid(bench, reference_dir)
    d.mkdir(parents=True, exist_ok=True)
    from lilq.saved_models import save_network
    _, config, opt = (setup or _setup)(bench, P, seed, deep)
    save_network(d, model, config, opt)
    a3_grid.save_solution(d, bench, network_values(model, grid.points, device))
    record.update(commit=current_commit(), tag=tag, slurm_job_id=os.environ.get('SLURM_JOB_ID'),
                  versions=_versions(), **(extra or {}))
    (d / 'run.json').write_text(json.dumps(record, indent=2, default=str))
    return record


def record_error(run_dir, exc):
    """``error.json`` in a run's folder: the exception and its traceback. The run has no ``run.json``, so
    the run list reports it missing; the process goes on with its next run."""
    import traceback
    Path(run_dir).mkdir(parents=True, exist_ok=True)
    (Path(run_dir) / 'error.json').write_text(json.dumps(
        {'error': repr(exc), 'traceback': traceback.format_exc(), 'commit': current_commit(),
         'slurm_job_id': os.environ.get('SLURM_JOB_ID')}, indent=2))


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


# ---------------------------------------------------------------- the A100 pairs (item 3's layout)
# Two runs side by side on a two-A100 node, one per GPU (item 3's layout, the user's decision of
# 16 November 2026). The solo check runs one configuration alone for SOLO_S; the gate runs it on both
# GPUs at once before the job's runs; ``pairing`` compares, after the job, each paired run with its solo.
# The clock compared is seconds per evaluation over the solve (A3's runs keep no per-iteration history;
# an evaluation of the loss and its gradient costs the same throughout an L-BFGS run).
SOLO_S = 60.0
PAIR_RTOL = 0.05                    # item 3's: a paired run within 5% of the same run alone


def check_dir_of(out_root, bench, P, method, seed, device, deep=False, gate=None, item=ITEM, weight=None):
    """``weight`` (Package 6, item 6): the boundary weight's name, in the folder name after the size."""
    w = '' if weight is None else f'_w{weight}'
    name = f'{bench}_P{size_label(P, deep)}{w}_{method}_s{seed}_{device}'
    return Path(out_root) / item / 'networks_checks' / (f'solo_{name}' if gate is None else f'gate_{name}_gpu{gate}')


def solo(bench, P, method, seed, out_root, device='cuda', deep=False, gate=None, tag='', item=ITEM, weight=None,
         solve_kw=None, extra=None):
    """The solo check's run (``gate`` None) or a gate run on GPU ``gate``: the configuration for ``SOLO_S``.
    ``item``, ``weight``, ``solve_kw`` (``solve``'s ``setup`` and ``damped_lm``) and ``extra`` (added to the
    record): Package 6, item 6."""
    d = check_dir_of(out_root, bench, P, method, seed, device, deep, gate, item, weight)
    _, record = solve(bench, P, method, seed, device, deep, window_s=SOLO_S, **(solve_kw or {}))
    d.mkdir(parents=True, exist_ok=True)
    record.update(extra or {})
    record.update(commit=current_commit(), tag=tag, slurm_job_id=os.environ.get('SLURM_JOB_ID'))
    (d / 'run.json').write_text(json.dumps(record, indent=2, default=str))
    return record


def seconds_per_evaluation(rec):
    return rec['solver_s'] / rec['evaluations'] if rec.get('evaluations') else None


def compare_clocks(solo_rec, other_rec):
    """``other / solo - 1`` of the seconds per evaluation, within PAIR_RTOL either way."""
    a, b = seconds_per_evaluation(solo_rec), seconds_per_evaluation(other_rec)
    if a is None or b is None:
        return {'passed': None, 'reason': 'no evaluation on the clock'}
    ratio = b / a - 1.0
    return {'s_per_evaluation_solo': a, 's_per_evaluation_other': b, 'evaluations_solo': solo_rec['evaluations'],
            'evaluations_other': other_rec['evaluations'], 'other_over_solo_minus_1': ratio, 'rtol': PAIR_RTOL,
            'passed': bool(abs(ratio) <= PAIR_RTOL)}


def _read(d):
    rj = Path(d) / 'run.json'
    return json.loads(rj.read_text()) if rj.exists() else None


def gate(out_root, bench, P, method, seed, device, gpu, deep=False, item=ITEM, weight=None, attempt=None):
    """The pairing gate: the gate run on GPU ``gpu`` (the other GPU running the same, as load) against the
    solo run, all three from this job. Writes ``networks_checks/gate_<configuration>.json`` (one per
    configuration: several jobs may gate the same problem); a job goes on only if ``passed`` is True.
    ``attempt`` (Package 6, item 6: a job tries the solo check and the gate up to three times): the three
    records must carry this ``gate_attempt``, and the row is also kept as ``..._attempt<k>.json``."""
    solo_d = check_dir_of(out_root, bench, P, method, seed, device, deep, item=item, weight=weight)
    mine, other = (check_dir_of(out_root, bench, P, method, seed, device, deep, g, item, weight) for g in (gpu, 1 - gpu))
    recs = {d.name: _read(d) for d in (solo_d, mine, other)}
    job = os.environ.get('SLURM_JOB_ID')
    row = {'check': 'the pairing gate', 'benchmark': bench, 'size': size_label(P, deep), 'method_key': method,
           'seed': seed, 'gpu': gpu, 'slurm_job_id': job, 'commit': current_commit()}
    if attempt is not None:
        row['attempt'] = attempt
    missing = [k for k, v in recs.items() if v is None]
    stale = [k for k, v in recs.items() if v is not None and (v.get('slurm_job_id') != job
                                                              or (attempt is not None and v.get('gate_attempt') != attempt))]
    if missing or stale:
        row.update(passed=None, reason=f'not finished: {missing}; from another job or attempt: {stale}')
    else:
        row.update(compare_clocks(recs[solo_d.name], recs[mine.name]))
    out = Path(out_root) / item / 'networks_checks'
    out.mkdir(parents=True, exist_ok=True)
    name = solo_d.name.replace("solo_", "gate_", 1)
    (out / f'{name}.json').write_text(json.dumps(row, indent=2))
    if attempt is not None:
        (out / f'{name}_attempt{attempt}.json').write_text(json.dumps(row, indent=2))
    return row


def pairing(out_root, item=ITEM, paired_dir=None):
    """After the jobs: each solo run against the same configuration's paired run (``run_dir_of``, or
    ``paired_dir(out_root, solo_record)``: Package 6, item 6)."""
    rows = []
    paired_dir = paired_dir or (lambda root, s: run_dir_of(root, s['benchmark'], s['P'], s['method_key'], s['seed'],
                                                            s['device'], s['deep']))
    for d in sorted((Path(out_root) / item / 'networks_checks').glob('solo_*')):
        s = _read(d)
        if s is None:
            rows.append({'solo': d.name, 'passed': None, 'reason': 'the solo run did not finish'})
            continue
        paired = _read(paired_dir(out_root, s))
        rows.append({'solo': d.name} | ({'passed': None, 'reason': 'no finished paired run'} if paired is None
                                        else compare_clocks(s, paired)))
    verdicts = [r['passed'] for r in rows]
    result = {'check': 'a paired A100 run against the same run alone', 'rows': rows,
              'passed': all(v is True for v in verdicts) if verdicts else None}
    out = Path(out_root) / item / 'networks_checks'
    out.mkdir(parents=True, exist_ok=True)
    (out / 'pairing.json').write_text(json.dumps(result, indent=2))
    return result


# ---------------------------------------------------------------- the command line

def parse_size(token):
    """``(P, deep)`` of a size token: an integer P, or ``8x20`` (the deep network at P = 3,025's points)."""
    return (DEEP_P, True) if token == size_label(0, True) else (int(token), False)


from experiments.p4_common import part_of  # noqa: E402,F401  (the round robin of the jobs' parts; here since Package 6, item 6)


def _common(p):
    p.add_argument('--bench', required=True, choices=sorted(SIZES))
    p.add_argument('--device', default='cpu')
    p.add_argument('--out', required=True)
    p.add_argument('--reference-dir')
    p.add_argument('--tag', default='')
    p.add_argument('--require-openmp', choices=OPENMP_KINDS,
                   help="stop before any run unless the process loaded this OpenMP library ('module' on Grace)")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('run', help='runs, in the order sizes x methods x seeds')
    _common(r)
    r.add_argument('--sizes', nargs='+', help="P values and/or 8x20 (default: the bench's sizes, then 8x20)")
    r.add_argument('--methods', nargs='+', choices=METHODS, default=list(METHODS))
    r.add_argument('--seeds', type=int, nargs='+', default=list(SEEDS))
    r.add_argument('--fresh', action='store_true', help='NiL-Q: a new optimizer per linearization')
    r.add_argument('--safeguard', type=float, default=ls.SAFEGUARD_S)
    r.add_argument('--part', default='0/1', help="'i/n': this process's share of the runs (round robin)")
    so = sub.add_parser('solo', help="the solo check's run, or a gate run (--gate GPU)")
    _common(so)
    so.add_argument('--size', required=True)
    so.add_argument('--method', default='nil_n', choices=METHODS)
    so.add_argument('--seed', type=int, default=0)
    so.add_argument('--gate', type=int, choices=(0, 1))
    g = sub.add_parser('gate', help='the pairing gate: exit 1 unless it passed')
    g.add_argument('--bench', required=True, choices=sorted(SIZES))
    g.add_argument('--size', required=True)
    g.add_argument('--method', default='nil_n', choices=METHODS)
    g.add_argument('--seed', type=int, default=0)
    g.add_argument('--device', default='cuda')
    g.add_argument('--gpu', type=int, required=True, choices=(0, 1))
    g.add_argument('--out', required=True)
    pa = sub.add_parser('pairing', help='after the jobs: every solo run against its paired run')
    pa.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    if a.cmd == 'pairing':
        print(json.dumps(pairing(a.out), indent=2), flush=True)
        return
    if a.cmd == 'gate':
        P, deep = parse_size(a.size)
        res = gate(a.out, a.bench, P, a.method, a.seed, a.device, a.gpu, deep)
        print(json.dumps(res, indent=2), flush=True)
        if res['passed'] is not True:
            raise SystemExit(1)
        return
    if a.cmd == 'run' and a.device != 'cpu' and 'lm' in a.methods:
        ap.error('Levenberg-Marquardt runs on the CPU (2.4)')
    if a.cmd == 'run' and a.bench != 'pb' and not a.reference_dir:
        ap.error('--reference-dir is required for burgers and bl')
    if a.require_openmp:
        require_openmp(a.require_openmp)                     # before any run or record
    root = Path(a.out) / ITEM
    name = f'{a.bench}_{a.device}' + (f'_{a.tag}' if a.tag else '')
    if a.cmd == 'solo':
        P, deep = parse_size(a.size)
        save_provenance(job_dir(root / 'provenance' / name))
        warm_up(a.bench, a.device, (a.method,))
        rec = solo(a.bench, P, a.method, a.seed, a.out, a.device, deep, a.gate, a.tag)
        print(json.dumps({k: rec.get(k) for k in ('benchmark', 'size', 'method_key', 'evaluations', 'solver_s')}),
              flush=True)
        return
    sizes = [parse_size(t) for t in a.sizes] if a.sizes else [(P, False) for P in SIZES[a.bench]] + [(DEEP_P, True)]
    fresh = lambda m: a.fresh and m == 'nil_q'                # noqa: E731
    todo = part_of([(P, deep, m, s) for P, deep in sizes for m in a.methods for s in a.seeds], a.part)
    done = [t for t in todo if finished(run_dir_of(a.out, a.bench, t[0], t[2], t[3], a.device, t[1], fresh(t[2])),
                                        safeguard_s=a.safeguard) is not None]
    if done:
        print(f'{len(done)} of {len(todo)} runs already done here (run.json of this commit): not rerun', flush=True)
        todo = [t for t in todo if t not in done]
    if not todo:
        return
    save_provenance(job_dir(root / 'provenance' / name))
    grid = a3_grid.Grid(a.bench, a.reference_dir)
    w = warm_up(a.bench, a.device, sorted({m for _, _, m, _ in todo}))
    (root / 'warmup').mkdir(parents=True, exist_ok=True)
    (root / 'warmup' / f'{name}_{a.part.replace("/", "of")}.json').write_text(
        json.dumps({'seconds': w, 'safeguard_s': WARMUP_S, 'P': SIZES[a.bench][0], 'part': a.part}, indent=2))
    print(json.dumps({'warm_up_s': w}), flush=True)
    failed = 0
    for P, deep, method, seed in todo:
        try:
            rec = run(a.bench, P, method, seed, a.out, a.reference_dir, a.device, deep, a.safeguard, fresh(method),
                      a.tag, grid)
        except Exception as exc:                             # noqa: BLE001  (recorded; the next run goes on)
            record_error(run_dir_of(a.out, a.bench, P, method, seed, a.device, deep, fresh(method)), exc)
            print(f'RUN FAILED: {a.bench} {size_label(P, deep)} {method} s{seed} {a.device}: {exc!r}', flush=True)
            failed += 1
            continue
        print(json.dumps({k: rec.get(k) for k in ('benchmark', 'size', 'method_key', 'seed', 'device',
                                                  'exit', 'test', 'iterations', 'time_s', 'exit_loss')}), flush=True)
    if failed:
        raise SystemExit(f'{failed} run(s) failed: see error.json in their folders')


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
                        source=p28.interior_source(bench, X, config))


def _numpy_pair(res, dev):
    """``fun`` and ``jac`` of 2.4: the residual vector and its Jacobian as float64 NumPy arrays."""
    def fun(x):
        return res.vector(torch.from_numpy(np.asarray(x, dtype=np.float64)).to(dev)).detach().cpu().numpy()

    def jac(x):
        return res.jacobian(torch.from_numpy(np.asarray(x, dtype=np.float64)).to(dev)).detach().cpu().numpy()
    return fun, jac


class _Start(Exception):
    pass


def s3_check(bench, P, seed=0, deep=False, setup=None):
    """Check S3 at the start of one run: ``fun . fun`` against the L-BFGS loss (relative,
    at most ``S3_LOSS_TOL``), and ``jac`` against central differences of ``fun`` (relative
    Frobenius norm, at most ``S3_JAC_TOL``; step ``eps**(1/3) * max(1, |theta_j|)`` per
    parameter). Off the clock; no solver runs. ``setup`` as in :func:`solve` (Package 6, item 6).
    The residual and Jacobian checked are the ones both the damped Levenberg-Marquardt and the trf
    cross-check use."""
    torch.set_default_dtype(torch.float64)
    mod, config, opt = (setup or _setup)(bench, P, seed, deep)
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
