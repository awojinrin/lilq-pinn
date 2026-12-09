"""
Package 5, Addendum 3: the LiL runs, each solver ended by its own test (Section 3.1)
===================================================================================

The systems are item 3's (``p5_3_lil.Problem``): Burgers on Package 4's sine x
Chebyshev Gauss-Legendre set; Buckley-Leverett, viscous, on Package 3's lifted
sine x Chebyshev set with the weight 10^4; Poisson-Boltzmann around three
inclusions on item 2's set (seed 0, Package 4's shipped Halton points: the
seed-0 set of Package 4 item 2a). All on the CPU.

**Methods** (Section 2):
- ``lilq``: Algorithm 1 to its rule, timed by item 3's protocol
  (``p5_3_lil.run_lilq``). Run only at Buckley-Leverett's new sizes
  (``NEW_LILQ``); Burgers and Buckley-Leverett's other sizes reuse item 3
  (check S6, in the assembly). Poisson-Boltzmann reuses Package 4 item 2a
  (p = 10 to 30, three seeds, timed) and Package 5 item 4a (p = 34, 38, 42):
  no new runs (3.1 as updated on 19 November 2026);
- ``trf``: ``scipy.optimize.least_squares(method='trf')`` at its defaults
  (:func:`lilq.library_stopping.run_trf`), with item 3's analytic Jacobian,
  the linearized collocation matrix A(beta);
- ``lbfgs`` (LiL-N): PyTorch L-BFGS with one ``step`` call
  (:func:`lilq.library_stopping.run_lbfgs`) on item 3's loss ||N(beta)||^2, its
  gradient by autograd through the torch residual; no cap.
LiL-N and ``trf`` start where LiL-Q starts.

**The clock** (Section 4): ``setup_s`` builds the system and the initial
coefficients (and, for L-BFGS, the torch residual); ``solver_s`` is the
solver; ``time_s`` is both. The safeguard (3,600 s) runs from the start of the
setup. One timed run per configuration, after an untimed warm-up of every
method in the process (:func:`warm_up`). No error is computed during a run.
Every run saves its exit coefficients (``beta.npy``) and, after the clock
stops, their solution on the problem's test grid (``solution.npz``,
:mod:`experiments.a3_grid`); the errors are computed afterwards from it.

**Output** under ``<out>/A3/lil/<bench>_P<P>/<method>_cpu/``: ``run.json``,
``beta.npy`` and ``solution.npz`` (LiL-Q: item 3's files, and ``solution.npz``
of the returned iterate).

Usage::

    python experiments/a3_lil.py run --bench burgers --out <root> --reference-dir <dir> [--P 36 100] [--methods trf lbfgs]
"""

import argparse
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
import scipy

from experiments import a3_grid
from experiments import p5_3_lil as p53
from experiments.p5_3_networks import finished
from lilq import library_stopping as ls
from lilq.provenance import OPENMP_KINDS, capture_blas_thread_env, job_dir, require_openmp, save_provenance
from lilq.source_lock import current_commit

ITEM = 'A3'
SIZES = {'burgers': p53.SIZES['burgers'],                       # item 3's seven, p = 6 to 30
         'bl': (64, 256, 576, 1024, 1600, 2304),                # item 3's, and p = 40, 48
         'pb': tuple(p * p for p in (10, 14, 18, 22, 26, 30))}  # Package 4 item 2a's (the updated addendum)
NEW_LILQ = {'burgers': (), 'bl': (1600, 2304), 'pb': ()}       # PB: LiL-Q reuses P4 2a and P5 4a, no new runs
METHODS = ('lilq', 'trf', 'lbfgs')
LABELS = {'lilq': 'LiL-Q', 'trf': 'LiL-Q, library solver (trf)', 'lbfgs': 'LiL-N (L-BFGS)'}
SOLVERS = {'lilq': 'Algorithm 1 (rule: tau_chi 0.1, tau_r 0.01, n_s 2)',
           'trf': "scipy.optimize.least_squares(method='trf')", 'lbfgs': 'torch.optim.LBFGS'}
WARMUP_S = 2.0                                                  # the warm-up's L-BFGS: a short safeguard


def run_dir_of(out_root, bench, P, method):
    return Path(out_root) / ITEM / 'lil' / f'{bench}_P{P}' / f'{method}_cpu'


def _record(prob, method, **fields):
    return {'benchmark': prob.bench, 'P': prob.P, 'p': prob.p, 'size': str(prob.P), 'method': LABELS[method],
            'method_key': method, 'solver': SOLVERS[method], 'device': 'cpu', 'n_params': prob.P,
            'n_points': int(prob.residual(prob.beta0).size),
            'seed': p53.PB_SEED if prob.bench == 'pb' else None,     # Poisson-Boltzmann: the point set's seed
            'trial_space': prob.space,
            'boundary_weight': prob.weight, 'initial_coefficients': prob.guess, **fields}


def _save(d, record, beta, prob, tag='', bench=None):
    """``bench``: the name the solution is saved under (Package 6, item 6: its problem names); default
    the problem's."""
    d.mkdir(parents=True, exist_ok=True)
    record['tag'] = tag
    np.save(d / 'beta.npy', np.asarray(beta))
    a3_grid.save_solution(d, bench or prob.bench, prob.values(beta))
    record.update(commit=current_commit(), thread_env=capture_blas_thread_env(), scipy_version=scipy.__version__,
                  slurm_job_id=os.environ.get('SLURM_JOB_ID'))
    (d / 'run.json').write_text(json.dumps(record, indent=2, default=p53._plain))
    return record


def solve_trf(prob, deadline, max_nfev=None):
    """``max_nfev``: None keeps SciPy's default (Addendum 3); Package 6 lifts it (``ls.LIFTED_NFEV``)."""
    res = ls.run_trf(prob.residual, prob.jacobian, prob.beta0, deadline=deadline, max_nfev=max_nfev)
    return res.pop('x'), res


def solve_lbfgs(prob, deadline):
    """LiL-N: the parameters are the coefficients, the loss item 3's ||N(beta)||^2 by autograd."""
    import torch
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        t = time.perf_counter()
        loss = p53.TorchLoss(prob.torch_residual(torch.device('cpu')))
        beta = torch.nn.Parameter(torch.tensor(prob.beta0, dtype=torch.float64))
        torch_setup_s = time.perf_counter() - t
        res = ls.run_lbfgs([beta], lambda: loss(beta)[0], deadline=deadline)
        res['torch_setup_s'], res['torch_threads'] = torch_setup_s, torch.get_num_threads()
        return beta.detach().numpy().copy(), res
    finally:
        torch.set_default_dtype(old)


def run(bench, P, method, out_root, reference_dir, safeguard_s=ls.SAFEGUARD_S, points_dir=None, tag=''):
    """One run; returns its record. A run this commit already finished is not run again (LiL-Q: any
    safeguard; the others: the same one)."""
    d = run_dir_of(out_root, bench, P, method)
    held = finished(d, **({} if method == 'lilq' else {'safeguard_s': safeguard_s}))
    if held is not None and (d / a3_grid.SOLUTION_FILE).exists():   # LiL-Q: item 3 writes run.json first
        return held
    if method == 'lilq':
        return run_lilq(bench, P, out_root, reference_dir, points_dir, tag)
    t0 = time.perf_counter()
    prob = p53.Problem(bench, P, reference_dir, points_dir=points_dir)
    deadline = t0 + safeguard_s                                # the clock starts with the setup
    beta, res = (solve_trf if method == 'trf' else solve_lbfgs)(prob, deadline)
    setup_s = prob.setup_s + res.get('torch_setup_s', 0.0)
    record = _record(prob, method, exit=res['exit'], test=res['test'], iterations=res['iterations'],
                     evaluations=res['evaluations'], setup_s=setup_s, solver_s=res['solver_s'],
                     time_s=setup_s + res['solver_s'], safeguard_s=safeguard_s, start_loss=res['start_loss'],
                     exit_loss=res['exit_loss'], grad_max=res.get('grad_max'),
                     loss='||N(beta)||^2 (item 3)', solver_record={k: v for k, v in res.items() if k != 'x'})
    return _save(run_dir_of(out_root, bench, P, method), record, beta, prob, tag)


def run_lilq(bench, P, out_root, reference_dir, points_dir=None, tag=''):
    """LiL-Q at a new size: item 3's protocol (a logged pass, then three timed passes); the record gains the
    exit fields of the other methods."""
    prob = p53.Problem(bench, P, reference_dir, points_dir=points_dir)
    d = run_dir_of(out_root, bench, P, 'lilq')
    rec = p53.run_lilq(prob, out_root, timing=True, run_dir=d, tag=tag)
    a3_grid.save_solution(d, bench, prob.values(np.load(d / 'beta.npy')))     # the returned iterate's
    fired = rec['rule_step'] is not None
    loss0 = prob.loss(prob.beta0)
    rec.update(_record(prob, 'lilq'), exit='test' if fired else 'limit',
               test='rule fired' if fired else 'K_max', iterations=rec['iterates'], evaluations=rec['iterates'],
               protocol_time_s=rec['time_s'], solver_s=rec['time_s'], setup_s=prob.setup_s,
               time_s=prob.setup_s + rec['time_s'], start_loss=loss0,
               exit_loss=rec['final_loss'], timing_protocol='item 3 (p5_3_lil.protocol)')
    (d / 'run.json').write_text(json.dumps(rec, indent=2, default=p53._plain))
    return rec


def warm_up(bench, reference_dir, methods=METHODS, points_dir=None):
    """Every method once, untimed, at the bench's smallest size, before the process's first timed run
    (Section 4: the clock excludes the warm-up run). L-BFGS stops at a short safeguard."""
    prob = p53.Problem(bench, SIZES[bench][0], reference_dir, points_dir=points_dir)
    out = {}
    for method in methods:
        t = time.perf_counter()
        if method == 'lilq':
            p53.lilq_pass(prob)
        elif method == 'trf':
            solve_trf(prob, None)
        else:
            solve_lbfgs(prob, time.perf_counter() + WARMUP_S)
        out[method] = time.perf_counter() - t
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('run')
    r.add_argument('--bench', required=True, choices=sorted(SIZES))
    r.add_argument('--P', type=int, nargs='+')
    r.add_argument('--methods', nargs='+', choices=METHODS, default=list(METHODS))
    r.add_argument('--out', required=True)
    r.add_argument('--reference-dir', required=True)
    r.add_argument('--points-dir')
    r.add_argument('--safeguard', type=float, default=ls.SAFEGUARD_S)
    r.add_argument('--tag', default='')
    r.add_argument('--require-openmp', choices=OPENMP_KINDS,
                   help="stop before any run unless the process loaded this OpenMP library ('module' on Grace)")
    a = ap.parse_args(argv)
    if a.require_openmp:
        require_openmp(a.require_openmp)                     # before any run or record
    save_provenance(job_dir(Path(a.out) / ITEM / 'provenance' / (f'lil_{a.bench}' + (f'_{a.tag}' if a.tag else ''))))
    warm = warm_up(a.bench, a.reference_dir, a.methods, a.points_dir)
    print(json.dumps({'warm_up_s': warm}), flush=True)
    failed = 0
    for P in a.P or SIZES[a.bench]:
        for method in a.methods:
            if method == 'lilq' and P not in NEW_LILQ[a.bench]:
                continue                                       # reused from items 2 and 3
            try:
                rec = run(a.bench, P, method, a.out, a.reference_dir, a.safeguard, a.points_dir, a.tag)
            except Exception as exc:                         # noqa: BLE001  (recorded; the next run goes on)
                from experiments.a3_networks import record_error
                record_error(run_dir_of(a.out, a.bench, P, method), exc)
                print(f'RUN FAILED: {a.bench} P={P} {method}: {exc!r}', flush=True)
                failed += 1
                continue
            print(json.dumps({k: rec.get(k) for k in ('benchmark', 'P', 'method_key', 'exit', 'test', 'iterations',
                                                      'time_s', 'solver_s', 'exit_loss')}), flush=True)
    if failed:
        raise SystemExit(f'{failed} run(s) failed: see error.json in their folders')


if __name__ == '__main__':
    main()
