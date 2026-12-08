"""
Package 6, item 1: the Bratu-type problem (LiL)
===============================================

The advisor's instructions of 7 December 2026, Section 3. The problem is ``problems.bratu_type``
(u* = 0.5 sin(pi x) sin(pi y)(1 + tanh(4(x + y - 1))), lambda = 6.2, source by sympy); everything
else is the Bratu configuration of Package 5 item 1: P2-16's tensor Chebyshev space on the CGL set with
Clenshaw-Curtis weights, the source in the interior rows only, from zero coefficients.

**Runs** (``runs``):
- p = 5, 9, ..., 33 at N/P = 10, boundary weight 10^4; weights 10, 10^3, 10^6 at p = 5 to 25;
- p = 5 to 25 at N/P = 5 and 20, weight 10^4 (for the realized ratio along the iterates).
Logged with termination disabled, K_max = 60 (Package 5 item 1's ``logged_run``); the rule is read
from the log; the coefficients of every iterate in ``betas.npy``. Untimed.

**Clean timings** (``time``): weight 10^4, every size, by Package 5 item 3's protocol (one logged pass
as the warm-up, three timed passes with the diagnostics off, each the median of five if under 1 s;
``p5_3_lil.run_lilq``), on a dedicated CPU node.

**Errors** of the returned iterate (the iterate after the rule's step):
- H2 on the 96 x 96 Gauss-Legendre rule of Package 5 item 1 (``lilq.xnorm``), against u*'s
  symbolic components; delta_P in H2 with ``gelsy`` and ``gelsd``;
- L2 two ways: on the same Gauss-Legendre rule (``eL2_quad``, the measure of the advisor's
  ``expected_bratu_type.json``) and on the 201 x 201 grid of the delivered Bratu runs (``eL2``, with
  P2-16's ``delta_P``), with delta_P on the Gauss-Legendre rule beside the first.

**Square collocation** (``square``; Addendum 1 of 8 December 2026): P2-3's ``SQ-CGL`` (Newton from zero,
relative change below 1e-9) on this problem at p = 5, 9, ..., 33, timed by Package 2's protocol in the job of
the clean LiL-Q timings, errors in H2 and L2 by item 1's norms; ``square_vs_lilq.csv`` puts LiL-Q at
weight 10^4 beside it.

**P2-16's constants and realized ratio** (``constants``): c1, c2 (m = 2, and 3 at N/P = 20, as P2-16)
on each run's interior points, and rho_r at every iterate of the N/P = 5, 10, 20 runs at weight 10^4,
p = 5 to 25. rho_r's quadrature carries the run's boundary weight (P2-16: "weighted as the collocation
norm"; there both were 10) and the source at its interior nodes.

**For the figures** (``plot``): u* and the returned iterate at p = 17 on the 201 x 201 grid
(``solution_plot.npz``).

Outputs under ``<out>/P6_1_bratu_type/``: ``runs/p<p>_NP<r>_lam<w>/{run.json, iterations.csv,
betas.npy, errors_by_iterate.csv}``; ``timing/p<p>/`` (``p5_3_lil``'s record); ``square/p<p>/{run.json,
history.csv, solution.npz}``, ``square_vs_lilq.csv``; ``terminal.csv``,
``constants.csv``, ``rho_r.csv``, ``compare_expected.csv``, ``solution_plot.npz``.

Usage::

    python experiments/p6_1_bratu_type.py runs --out <root> [--p 5 9] [--weights 1e4] [--ratios 10]
    python experiments/p6_1_bratu_type.py time --out <root> [--p 5 9]
    python experiments/p6_1_bratu_type.py square --out <root> [--p 5 9]
    python experiments/p6_1_bratu_type.py constants --out <root>
    python experiments/p6_1_bratu_type.py plot --out <root>
    python experiments/p6_1_bratu_type.py summarize --out <root> [--expected expected_bratu_type.json]
"""

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

_proj = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _proj not in sys.path:
    sys.path.insert(0, _proj)

import lilq.blas_threads  # noqa: F401  (must import before numpy)
import numpy as np

from experiments import p2_16_certified as p216
from experiments import p5_1_weights as p51
from experiments.p4_common import logged_run, read_csv, to_float, write_csv
from lilq.instrumentation import EPS_MACH, stall_rule_index
from lilq.provenance import capture_blas_thread_env, save_provenance
from lilq.run_metadata import build_run_metadata, first_stall_iteration, write_run_json
from lilq.source_lock import current_commit
from lilq.xnorm import XNorm
from problems.bratu_type import PAPER, test_grid_reference

ITEM = 'P6_1_bratu_type'
SIZES = (5, 9, 13, 17, 21, 25, 29, 33)
MAIN_WEIGHT = 1e4
OTHER_WEIGHTS = (10.0, 1e3, 1e6)
OTHER_SIZES = (5, 9, 13, 17, 21, 25)
RATIO = 10
RHO_RATIOS = (5, 10, 20)
RHO_SIZES = OTHER_SIZES
PLOT_P = 17
K_MAX = 60


def plan():
    """Every logged run of item 1: ``(p, ratio, weight)``."""
    runs = [(p, RATIO, MAIN_WEIGHT) for p in SIZES]
    runs += [(p, RATIO, w) for w in OTHER_WEIGHTS for p in OTHER_SIZES]
    runs += [(p, r, MAIN_WEIGHT) for r in RHO_RATIOS if r != RATIO for p in RHO_SIZES]
    return runs


def run_dir_of(out_root, p, ratio, weight):
    return Path(out_root) / ITEM / 'runs' / f'p{p}_NP{ratio}_lam{weight:g}'


class Norms:
    """H2 and L2 on Package 5 item 1's Gauss-Legendre rule against u*, and L2 on the 201 x 201 grid."""

    def __init__(self, problem=PAPER):
        x, y, w = p51.quadrature('bratu')
        self.x, self.y = x, y
        ref = problem.components(x, y)
        self.h2 = XNorm(w, ref, p51.H2)
        self.l2 = XNorm(w, {'u': ref['u']}, ('u',))
        self.grid = test_grid_reference(problem)
        self._mats = {}

    def mats(self, p):
        if p not in self._mats:
            self._mats = {p: p51.scalar_mats('bratu', p, self.x, self.y)}
        return self._mats[p]

    def errors(self, p):
        grid = p216.error_fn('bratu', p, self.grid)
        return lambda b: {'eH2': self.h2.error_of(self.mats(p), b), 'eL2_quad': self.l2.error_of(self.mats(p), b),
                          'eL2': grid(b)}

    def deltas(self, p):
        m = self.mats(p)
        return {'delta_H2_gelsy': self.h2.best(m, None, 'gelsy'), 'delta_H2_gelsd': self.h2.best(m, None, 'gelsd'),
                'delta_L2_quad': self.l2.best(m, None, 'gelsy'), 'delta_L2': p216.delta_P('bratu', p, self.grid)}


def run(p, ratio, weight, out_root, norms=None, problem=PAPER, k_max=K_MAX):
    norms = norms or Norms(problem)
    P = p * p
    rows = p51.ScalarRows('bratu', P, weight, problem=problem, ratio=ratio)
    run_dir = run_dir_of(out_root, p, ratio, weight)
    err = norms.errors(p)
    t0 = time.perf_counter()
    _, k_s, stall, chi, tracker, logger, scaled = logged_run(
        rows, np.zeros(P), run_dir, lambda b: err(b)['eL2'], k_max=k_max, extra_fn=err)
    g = rows.grid
    thread_env = capture_blas_thread_env()
    meta = build_run_metadata(
        N_total=g['N'], N_composition={n: len(b[0]) for n, b in g['blocks'].items()}, P_total=P,
        P_composition={'u': P},
        row_weights=f'Clenshaw-Curtis; boundary lines lambda = {weight:g} x 1D weights x |e|/|dOmega|',
        collocation_construction={'method': 'CGL tensor grid with Clenshaw-Curtis weights (P2-16)',
                                  'ratio_target': ratio, 'ratio_actual': g['ratio_actual'], 'M': g['M']},
        basis_description={'family': 'tensor Chebyshev', 'modes_per_direction': p}, initial_coefficients='zero',
        solver_driver='gelsy', rcond=EPS_MACH,
        stopping_rule={'type': 'none: K_max iterations; the termination rule is read from the log'},
        K_max=k_max, stopping_reason='iteration_cap', first_stall_iteration=first_stall_iteration(logger.rows),
        b2_check=tracker.b2_check, kappa_qr_raw_ratio=None, device='cpu',
        thread_count=int(thread_env.get('OMP_NUM_THREADS') or os.cpu_count() or 1))
    write_run_json(run_dir / 'run.json', {**meta, 'package6': {
        'item': '1', 'p': p, 'P': P, 'ratio': ratio, 'lam': weight, 'problem': problem.describe(),
        'rule_fires_at_step': k_s, 'identity_scaled_max': scaled, 'wall_time_s': time.perf_counter() - t0}})
    return run_dir


def run_all(out_root, runs=None):
    norms = Norms()
    for p, r, w in runs or plan():
        if (run_dir_of(out_root, p, r, w) / 'run.json').exists():
            print(f'  p = {p} N/P = {r} lam = {w:g}: done before, skipped', flush=True)
            continue
        d = run(p, r, w, out_root, norms)
        print(f'  {d.name}', flush=True)
    save_provenance(Path(out_root) / ITEM)


# ---------------------------------------------------------------- clean timings

def time_runs(out_root, sizes=SIZES):
    from experiments import p5_3_lil as p53
    for p in sizes:
        d = Path(out_root) / ITEM / 'timing' / f'p{p}'
        if (d / 'run.json').exists():
            continue
        prob = p53.Problem('bratu_type', p * p, None, lam=MAIN_WEIGHT)
        rec = p53.run_lilq(prob, out_root, timing=True, run_dir=d)
        print(f"  p = {p}: {rec['time_s']:.4g} s, iterates {rec['iterates']}, matches {rec['timing_matches']}",
              flush=True)
    save_provenance(Path(out_root) / ITEM / 'timing')


# ---------------------------------------------------------------- Addendum 1: square collocation

def square_dir(out_root, p=None):
    d = Path(out_root) / ITEM / 'square'
    return d if p is None else d / f'p{p}'


def square_runs(out_root, sizes=SIZES, problem=PAPER, repeats=None):
    """Addendum 1 (8 December 2026): square Chebyshev collocation (P2-3's ``SQ-CGL``, settings unchanged:
    Newton from zero, relative change of the unknowns below 1e-9) on the Bratu-type problem at item 1's
    sizes. One diagnostic run (residuals, kappa, rank), then Package 2's clean time (``p2_3.timed``: one
    warm-up, the median of three; assembly and solve summed to the stop, setup apart). Errors in H2 and in
    L2 with item 1's quadrature and norms (``Norms``; the coefficients are those of item 1's tensor
    Chebyshev basis). Stored: the solution values at the p x p collocation points (boundary included)."""
    import baselines.square_chebyshev as sc
    from experiments import p2_3_classical as p23
    from lilq.references import save_npz_atomic, write_text_atomic
    repeats = p23.REPEATS if repeats is None else repeats
    norms = Norms(problem)
    for p in sizes:
        d = square_dir(out_root, p)
        if (d / 'run.json').exists():
            continue
        d.mkdir(parents=True, exist_ok=True)
        r = sc.newton('SQ-CGL', p, problem=problem)
        clean = []

        def one():
            c = sc.newton('SQ-CGL', p, problem=problem, diagnostics=False)
            clean.append(c)
            return c
        t = p23.timed(one, r['k_stop'], repeats)
        e = norms.errors(p)(r['beta'])
        g = sc.cgl(p)
        save_npz_atomic(d / 'solution.npz', x=g, y=g.copy(), u=r['space'].grid_values(r['beta'], g), beta=r['beta'],
                        meta=np.array(json.dumps({'grid': f'{p} x {p} CGL points on [0, 1], u[i, j] at (x[i], y[j])',
                                                  'beta': 'tensor Chebyshev T_i(2x - 1) T_j(2y - 1), x-index outer'})))
        write_csv(d / 'history.csv', [{k: h.get(k) for k in ('k', 'norm_R', 'norm_Rlin', 'rel_dbeta', 'chi',
                                                             't_assemble_s', 't_solve_s')} for h in r['history']])
        rec = {'addendum': 'Package 6, Addendum 1 (8 December 2026)', 'method': 'SQ-CGL (P2-3)', 'p': p,
               'unknowns': r['free_coeff'], 'P_trial': r['P_trial'], 'N': r['N'], 'newton_steps': r['k_stop'],
               'stop': r['stop'], 'tol': sc.TOL, 'K_max': sc.K_MAX, 'kappa': r['kappa'], 'rank': r['rank'],
               **e, 'time_s': t['t_stop_s'], 't_assemble_s': t['t_assemble_s'], 't_solve_s': t['t_solve_s'],
               'time_runs_s': json.loads(t['t_stop_runs_s']),
               'setup_s': float(np.median([c['t_setup_s'] for c in clean[1:]])),
               'timing_matches': t['k_stop_clean'] == [r['k_stop']], 'k_stop_clean': t['k_stop_clean'],
               'timing': f"Package 2's: one warm-up, then the median of {repeats} clean runs; assembly and solve "
                         'summed to the stop; setup (the basis at the rows) apart',
               'problem': problem.describe(), 'thread_env': capture_blas_thread_env(), 'commit': current_commit(),
               'slurm_job_id': os.environ.get('SLURM_JOB_ID')}
        write_text_atomic(d / 'run.json', json.dumps(rec, indent=2, default=float))   # the resume marker, last
        print(f"  square p = {p}: {r['k_stop']} steps, H2 {e['eH2']:.3e}, L2 {e['eL2_quad']:.3e}, "
              f"{t['t_stop_s']:.4g} s", flush=True)
    save_provenance(square_dir(out_root))


def square_table(out_root, lilq_rows=None):
    """Addendum 1's table: p, unknowns, Newton steps, H2 error, L2 error, time; beside it LiL-Q at weight
    10^4 (item 1's N/P = 10 runs: the returned iterate's errors and its clean time from the same job)."""
    lil = {r['p']: r for r in (lilq_rows or []) if r['ratio'] == RATIO and r['lam'] == MAIN_WEIGHT}
    out = []
    for p in SIZES:
        f = square_dir(out_root, p) / 'run.json'
        if not f.exists():
            continue
        s = json.loads(f.read_text())
        q = lil.get(p, {})
        out.append({'p': p, 'unknowns': s['unknowns'], 'newton_steps': s['newton_steps'], 'eH2': s['eH2'],
                    'eL2_quad': s['eL2_quad'], 'eL2_grid': s['eL2'], 'time_s': s['time_s'], 'setup_s': s['setup_s'],
                    'timing_matches': s['timing_matches'],
                    'lilq_P': q.get('P'), 'lilq_returned_iterate': q.get('returned_iterate'),
                    'lilq_eH2': q.get('eH2'), 'lilq_eL2_quad': q.get('eL2_quad'), 'lilq_time_s': q.get('time_s'),
                    'lilq_timing_matches': q.get('timing_matches')})
    if out:
        write_csv(Path(out_root) / ITEM / 'square_vs_lilq.csv', out)
    return out


def compare_square_expected(rows, expected):
    """Our square rows beside the advisor's (``expected``: ``{p: {'steps', 'eH2', 'eL2'}}``, his
    ``expected_square_bratu_type.json`` or the table of Addendum 1); two figures expected."""
    out = []
    for r in rows:
        e = expected.get(r['p']) or expected.get(str(r['p']))
        if e is None:
            continue
        row = {'p': r['p'], 'newton_steps': r['newton_steps'], 'newton_steps_advisor': e['steps']}
        for ours, theirs in (('eH2', 'eH2'), ('eL2_quad', 'eL2')):
            row[ours], row[f'{ours}_advisor'] = r[ours], e[theirs]
            row[f'{ours}_rel_diff'] = abs(r[ours] - e[theirs]) / abs(e[theirs])
        row['two_figures'] = all(row[f'{k}_rel_diff'] <= 0.05 for k in ('eH2', 'eL2_quad'))
        out.append(row)
    return out


# ---------------------------------------------------------------- the terminal values

def terminal_row(run_dir, deltas):
    log = read_csv(run_dir / 'iterations.csv')
    solve = [r for r in log if r['norm_Rlin_h'] not in ('', None)]
    ex = read_csv(run_dir / 'errors_by_iterate.csv')
    meta = json.loads((run_dir / 'run.json').read_text())['package6']
    k_s = stall_rule_index([to_float(r['chi']) for r in solve], [to_float(r['norm_Rlin_h']) for r in solve])
    row = {'p': meta['p'], 'P': meta['P'], 'ratio': meta['ratio'], 'lam': meta['lam'], 'rule_step': k_s,
           'returned_iterate': None if k_s is None else k_s + 1, **deltas}
    i = (k_s + 1) if k_s is not None else len(ex) - 1        # the rule never fired: the last iterate, flagged
    e = ex[i]
    row.update({'rule_fired': k_s is not None,
                'stall_level': to_float(solve[k_s]['norm_Rlin_h']) if k_s is not None else None,
                'rank_gelsy': solve[k_s]['num_rank_gelsy'] if k_s is not None else None,
                'eH2': to_float(e['eH2']), 'eL2_quad': to_float(e['eL2_quad']), 'eL2': to_float(e['eL2']),
                'eH2_over_delta': to_float(e['eH2']) / deltas['delta_H2_gelsy'],
                'eH2_over_delta_gelsd': to_float(e['eH2']) / deltas['delta_H2_gelsd'],
                'eL2_quad_over_delta': to_float(e['eL2_quad']) / deltas['delta_L2_quad'],
                'eL2_over_delta': to_float(e['eL2']) / deltas['delta_L2'],
                'eH2_last': to_float(ex[-1]['eH2'])})
    return row


def summarize(out_root, expected=None, expected_square=None):
    root = Path(out_root) / ITEM
    norms, deltas, rows = Norms(), {}, []
    for p, r, w in plan():
        d = run_dir_of(out_root, p, r, w)
        if not (d / 'run.json').exists():
            continue
        if p not in deltas:
            deltas[p] = norms.deltas(p)
        row = terminal_row(d, deltas[p])
        t = root / 'timing' / f'p{p}' / 'run.json'
        if r == RATIO and w == MAIN_WEIGHT and t.exists():
            tj = json.loads(t.read_text())
            row.update(time_s=tj['time_s'], timing_matches=tj['timing_matches'],
                       timed_returned_iterate=tj['returned_iterate'])
        rows.append(row)
    write_csv(root / 'terminal.csv', rows)
    if expected:
        write_csv(root / 'compare_expected.csv', compare_expected(rows, expected))
    square = square_table(out_root, rows)
    if expected_square and square:
        write_csv(root / 'compare_square_expected.csv',
                  compare_square_expected(square, json.loads(Path(expected_square).read_text())))
    return rows


def compare_expected(rows, path):
    """Our values beside ``expected_bratu_type.json`` (the advisor's update test in place of the rule:
    agreement to two figures is expected, Section 3). Keys ``<weight>_<p>``."""
    exp = json.loads(Path(path).read_text())
    out = []
    for r in rows:
        if r['ratio'] != RATIO:
            continue
        e = exp.get(f"{r['lam']:g}_{r['p']}")
        if e is None:
            continue
        row = {'p': r['p'], 'lam': r['lam'], 'iterations_advisor': e['it'], 'returned_iterate': r['returned_iterate']}
        for ours, theirs in (('eH2', 'errX'), ('delta_H2_gelsy', 'deltaX'), ('eH2_over_delta', 'ratioX'),
                             ('eL2_quad', 'errL2')):
            row[ours], row[f'{theirs}_advisor'] = r[ours], e[theirs]
            row[f'{ours}_rel_diff'] = abs(r[ours] - e[theirs]) / abs(e[theirs])
        row['two_figures'] = all(row[f'{k}_rel_diff'] <= 0.05 for k in ('eH2', 'delta_H2_gelsy', 'eL2_quad'))
        out.append(row)
    return out


# ---------------------------------------------------------------- P2-16's constants and the realized ratio

def constants(out_root):
    """c1, c2 per run (m = 2; 3 at N/P = 20), and rho_r at every iterate of the weight-10^4 runs."""
    root = Path(out_root) / ITEM
    consts, rho = [], []
    quad = {}
    for p in RHO_SIZES:
        if p not in quad:
            quad[p] = p216.Rows('bratu', p, p216.quadrature('bratu', lam_aux=MAIN_WEIGHT), PAPER)
        for r in RHO_RATIOS:
            d = run_dir_of(out_root, p, r, MAIN_WEIGHT)
            if not (d / 'betas.npy').exists():
                continue
            g = p216.grid('bratu', p * p, r, lam_aux=MAIN_WEIGHT)
            for m in ((2, 3) if r == 20 else (2,)):
                consts.append(p216.constants('bratu', p * p, r, g, m))
            betas = np.load(d / 'betas.npy')
            for k in range(len(betas) - 1):
                ratio, got, best = p216.rho_r(quad[p], betas[k], betas[k + 1])
                rho.append({'p': p, 'P': p * p, 'NP': r, 'k': k, 'rho_r': ratio, 'Y_residual_collocation': got,
                            'Y_residual_best': best})
    write_csv(root / 'constants.csv', consts)
    write_csv(root / 'rho_r.csv', rho)
    return consts, rho


def plot(out_root, p=PLOT_P):
    d = run_dir_of(out_root, p, RATIO, MAIN_WEIGHT)
    row = terminal_row(d, Norms().deltas(p))
    beta = np.load(d / 'betas.npy')[row['returned_iterate'] if row['rule_fired'] else -1]
    (x, y), u_star = test_grid_reference()
    Vx, Vy = p216.cheb(x, p, 0.0, 1.0)[0], p216.cheb(y, p, 0.0, 1.0)[0]
    u = Vx @ beta.reshape(p, p) @ Vy.T
    np.savez_compressed(Path(out_root) / ITEM / 'solution_plot.npz', x=x, y=y, u_star=u_star, u=u, p=p,
                        returned_iterate=row['returned_iterate'], weight=MAIN_WEIGHT,
                        meta=np.array(json.dumps({'grid': '201 x 201, u[i, j] at (x[i], y[j])',
                                                  'problem': PAPER.describe(), 'commit': current_commit()})))


def main(argv=None):
    ap = argparse.ArgumentParser(description='Package 6, item 1: the Bratu-type problem.')
    ap.add_argument('stage', choices=('runs', 'time', 'square', 'constants', 'plot', 'summarize'))
    ap.add_argument('--out', required=True)
    ap.add_argument('--p', type=int, nargs='+')
    ap.add_argument('--weights', type=float, nargs='+')
    ap.add_argument('--ratios', type=int, nargs='+')
    ap.add_argument('--expected')
    ap.add_argument('--expected-square', help="Addendum 1's expected values: {p: {steps, eH2, eL2}}")
    a = ap.parse_args(argv)
    if a.stage == 'runs':
        runs = [(p, r, w) for p, r, w in plan() if (not a.p or p in a.p) and (not a.weights or w in a.weights)
                and (not a.ratios or r in a.ratios)]
        run_all(a.out, runs)
    elif a.stage == 'time':
        time_runs(a.out, tuple(a.p) if a.p else SIZES)
    elif a.stage == 'square':
        square_runs(a.out, tuple(a.p) if a.p else SIZES)
    elif a.stage == 'constants':
        constants(a.out)
    elif a.stage == 'plot':
        plot(a.out)
    else:
        summarize(a.out, a.expected, a.expected_square)


if __name__ == '__main__':
    main()
