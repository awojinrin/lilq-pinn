"""
Package 6, item 6: the LiL runs (8.3), the library trust region and LiL-N, each stopped by its own test
=========================================================================================================

8.3's table, CPU, safeguard 1,200 s (8.6):

| Problem | Sizes | LiL-Q (reused, not run here) |
|---|---|---|
| Bratu-type | p = 5, 9, ..., 33 (item 1's) | item 1's runs at weight 10^4 |
| Buckley-Leverett viscous, lifted sine x Chebyshev | P = 64, 256, 576, 1,024; p = 40, 48 | Package 5 item 3; item 2 for p = 40, 48 |
| Buckley-Leverett gravity (item 2), lifted sine x Chebyshev | p = 8, 16, ..., 48 | item 2 |
| Poisson-Boltzmann, Chebyshev, seed 0 | p = 10, 14, ..., 30 | Package 4 item 2a |

**The systems** are those of the reused LiL-Q runs, built by ``p5_3_lil.Problem`` (Addendum 3's builder):
- Bratu-type: P2-16's Bratu rows with item 1's source, N/P = 10, weight 10^4, from zero;
- Buckley-Leverett: Package 5 item 1's rows (``p5_1_weights.bl_setup``), lifted sine x Chebyshev, weight 10^4,
  from the case's delivered start (``p3_2.initial_guess``);
- Poisson-Boltzmann: Package 4 item 2a's LiL-Q set of seed 0 on the shipped Halton points, weight 10^3, from
  zero.
Both methods start where LiL-Q starts. On viscous Buckley-Leverett that start is a least-squares fit of the
initial data, computed on each machine (at p = 48 two machines' fits differ by about 1e-8), so the runs start
from the reused runs' delivered iterate 0, shipped in ``data/package6/bl_viscous_lilq_starts.npz``
(:func:`write_starts`; the user's decision of 9 December 2026). The other problems start from zero. The
assembly checks that each system is the reused run's (:func:`same_system`).

**Methods** (8.2):
- ``trf``: ``scipy.optimize.least_squares(method='trf')`` with the analytic Jacobian (the linearized
  collocation matrix), ``ftol = xtol = gtol = 1e-8``, and ``max_nfev`` lifted to 10^9
  (``library_stopping.LIFTED_NFEV``);
- ``lbfgs`` (LiL-N): PyTorch L-BFGS, one ``step`` call on ||N(beta)||^2 (Addendum 3's ``a3_lil.solve_lbfgs``).

**The clock** is Addendum 3's (Section 4). ``setup_s`` builds the system and the start, ``solver_s`` is the
solver, and ``time_s`` is both. The safeguard runs from the start of the setup. Each process runs one untimed
warm-up of both methods (:func:`warm_up`) before its first timed run.

**Output**: ``<out>/P6_6/lil/<bench>_P<P>/<method>_cpu/`` holds ``run.json``, ``beta.npy`` (the exit
coefficients) and ``solution.npz`` (their values on the problem's test grid, :mod:`experiments.a3_grid`).
The measures of 8.6 (``p6_6_post.Measures.of_lil``) are computed afterwards from ``beta.npy``.
"""

import os
import sys
import time
from pathlib import Path

_proj = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _proj not in sys.path:
    sys.path.insert(0, _proj)

import lilq.blas_threads  # noqa: F401  (must import before numpy)

from experiments import p6_6_networks as p66      # light (the job generator and tests read SIZES without torch)

ITEM = p66.ITEM
SIZES = {'bratu_type': tuple(p * p for p in range(5, 34, 4)),
         'bl': (64, 256, 576, 1024, 1600, 2304),
         'bl_gravity30': tuple(p * p for p in range(8, 49, 8)),
         'pb': tuple(p * p for p in range(10, 31, 4))}
METHODS = ('trf', 'lbfgs')
LABELS = {'trf': 'LiL-Q, library solver (trf)', 'lbfgs': 'LiL-N (L-BFGS)'}
SOLVERS = {'trf': "scipy.optimize.least_squares(method='trf', max_nfev=10**9)", 'lbfgs': 'torch.optim.LBFGS'}
LIL_Q_SOURCE = {'bratu_type': 'Package 6 item 1 (weight 10^4)',
                'bl': 'Package 5 item 3 (P = 64 to 1,024); Package 6 item 2 (p = 40, 48)',
                'bl_gravity30': 'Package 6 item 2', 'pb': 'Package 4 item 2a (seed 0)'}
WARMUP_S = 2.0
STARTS_FILE = Path(_proj) / 'data' / 'package6' / 'bl_viscous_lilq_starts.npz'
# where the reused viscous LiL-Q runs are published, under the results root of each package
STARTS_SOURCES = {P: f'package5_results/P5_3_cost/lil/bl_P{P}/lilq_cpu/betas.npy' for P in (64, 256, 576, 1024)}
STARTS_SOURCES.update({P: f'package6_results/P6_2_bl_gravity30/P5_1_weights/bl_sine_viscous/P{P}_lam10000/betas.npy'
                       for P in (1600, 2304)})


def problem(bench, P, out_root, reference_dir, points_dir=None):
    """The LiL system of 8.3 (module docstring) as ``p5_3_lil.Problem``. ``reference_dir``: Package 2's
    reference folder (viscous Buckley-Leverett's test grid); the gravity case reads item 2's reference
    under ``out_root``."""
    from experiments import p5_3_lil as p53
    if bench not in SIZES:
        raise ValueError(f'bench must be one of {tuple(SIZES)}')
    if bench == 'bratu_type':
        return p53.Problem('bratu_type', P, None, lam=1e4)
    if bench == 'pb':
        return p53.Problem('pb', P, None, points_dir=points_dir)
    case = 'viscous' if bench == 'bl' else 'gravity30'
    ref = p66.grid_reference_dir(bench, out_root, reference_dir)
    prob = p53.Problem('bl', P, ref, lam=1e4, bl_variant='sine', bl_case=case)
    if bench == 'bl':                        # the delivered start (module docstring); loading it is setup
        import numpy as np
        t = time.perf_counter()
        with np.load(STARTS_FILE) as z:
            prob.beta0 = z[f'P{P}'].copy()
        prob.setup_s += time.perf_counter() - t
        prob.guess = "the reused LiL-Q run's iterate 0 (data/package6/bl_viscous_lilq_starts.npz)"
    return prob


def run_dir_of(out_root, bench, P, method):
    return Path(out_root) / ITEM / 'lil' / f'{bench}_P{P}' / f'{method}_cpu'


def run(bench, P, method, out_root, reference_dir=None, safeguard_s=p66.SAFEGUARD_S, points_dir=None, tag=''):
    """One run (module docstring); returns its record. A run this commit already finished with the same
    safeguard is not run again."""
    from experiments import a3_grid
    from experiments import a3_lil
    from experiments.p5_3_networks import finished
    from lilq import library_stopping as ls
    if method not in METHODS:
        raise ValueError(f'method must be one of {METHODS}')
    if P not in SIZES[bench]:
        raise ValueError(f'{bench}: P = {P} is not a size of 8.3 {SIZES[bench]}')
    d = run_dir_of(out_root, bench, P, method)
    held = finished(d, safeguard_s=safeguard_s)
    if held is not None and (d / a3_grid.SOLUTION_FILE).exists():
        return held
    t0 = time.perf_counter()
    prob = problem(bench, P, out_root, reference_dir, points_dir)
    deadline = t0 + safeguard_s                                 # the clock starts with the setup
    if method == 'trf':
        beta, res = a3_lil.solve_trf(prob, deadline, max_nfev=ls.LIFTED_NFEV)
    else:
        beta, res = a3_lil.solve_lbfgs(prob, deadline)
    setup_s = prob.setup_s + res.get('torch_setup_s', 0.0)
    record = a3_lil._record(prob, 'trf' if method == 'trf' else 'lbfgs',
                            exit=res['exit'], test=res['test'], iterations=res['iterations'],
                            evaluations=res['evaluations'], setup_s=setup_s, solver_s=res['solver_s'],
                            time_s=setup_s + res['solver_s'], safeguard_s=safeguard_s,
                            start_loss=res['start_loss'], exit_loss=res['exit_loss'], grad_max=res.get('grad_max'),
                            loss='||N(beta)||^2', solver_record={k: v for k, v in res.items() if k != 'x'})
    record.update(benchmark=bench, method=LABELS[method], solver=SOLVERS[method], item=ITEM,
                  lil_q_reused_from=LIL_Q_SOURCE[bench])
    return a3_lil._save(d, record, beta, prob, tag, bench=bench)


def warm_up(bench, out_root, reference_dir=None, points_dir=None):
    """Both methods once, untimed, at the problem's smallest size, before the process's first timed run."""
    from experiments import a3_lil
    from lilq import library_stopping as ls
    prob = problem(bench, SIZES[bench][0], out_root, reference_dir, points_dir)
    out = {}
    for method in METHODS:
        t = time.perf_counter()
        if method == 'trf':
            a3_lil.solve_trf(prob, time.perf_counter() + WARMUP_S, max_nfev=ls.LIFTED_NFEV)
        else:
            a3_lil.solve_lbfgs(prob, time.perf_counter() + WARMUP_S)
        out[method] = time.perf_counter() - t
    return out


SAME_SYSTEM_RTOL = 1e-10     # one least-squares step: rounding of the solve and the assembly, scale of beta


def same_system(prob, betas):
    """Whether ``prob`` is the system a reused LiL-Q run solved, from that run's stored iterates ``betas``
    (iterate 0 first): one LiL-Q step on ``prob``'s rows from the delivered iterate 0 (``gelsy``, rcond = eps,
    as Algorithm 1) gives the delivered iterate 1 within ``SAME_SYSTEM_RTOL`` relative to its norm. The
    difference of ``prob``'s own start from iterate 0 is recorded beside it, not tested: viscous
    Buckley-Leverett's start is a least-squares fit of the initial data (``p3_2.initial_guess``), computed
    on each machine, and at p = 48 two machines' fits differ by about 1e-8."""
    import numpy as np
    from lilq.estimate import lstsq
    betas = np.asarray(betas, float)
    start = float(np.linalg.norm(prob.beta0 - betas[0]) / max(np.linalg.norm(betas[0]), np.finfo(float).tiny))
    A, f = prob.rows.assemble(betas[0])
    step = float(np.linalg.norm(lstsq(A, f)[0] - betas[1]) / np.linalg.norm(betas[1]))
    return {'first_step_rel_diff': step, 'tol': SAME_SYSTEM_RTOL, 'passed': bool(step <= SAME_SYSTEM_RTOL),
            'start_rel_diff': start}


def write_starts(results_root, reference_dir, out=STARTS_FILE):
    """``data/package6/bl_viscous_lilq_starts.npz``: iterate 0 of each reused viscous LiL-Q run
    (``STARTS_SOURCES`` under ``results_root``, the laptop's results folder), one array per size (``P64``,
    ...), and ``meta``: each source, its SHA-256 and :func:`same_system`'s record against this code's rows.
    Raises if a system differs."""
    import hashlib
    import json
    import numpy as np
    from lilq.references import save_npz_atomic
    arrays, meta = {}, {}
    for P, rel in STARTS_SOURCES.items():
        path = Path(results_root) / rel
        betas = np.load(path)
        prob = _bl_rows_only(P, reference_dir)
        check = same_system(prob, betas)
        if not check['passed']:
            raise RuntimeError(f'P = {P}: not the system of {rel}: {check}')
        arrays[f'P{P}'] = betas[0]
        meta[f'P{P}'] = {'source': rel, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(), 'same_system': check}
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    save_npz_atomic(out, **arrays, meta=np.array(json.dumps(meta)))
    return meta


def _bl_rows_only(P, reference_dir):
    """Viscous Buckley-Leverett's system with its own start (the one :func:`write_starts` compares)."""
    from experiments import p5_3_lil as p53
    return p53.Problem('bl', P, reference_dir, lam=1e4, bl_variant='sine', bl_case='viscous')
