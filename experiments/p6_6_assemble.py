"""
Package 6, item 6: the assembly of the second report (Section 11)
================================================================

Section 11, "Second report. As Addendum 3, Section 8": ``exits.csv`` (one row per run), the exit state of
every run, a table per problem for each of the two weights (8.5), library versions, hardware, SUs, and the
outcome of K5. Everything is computed on the laptop from Grace's files; nothing here runs a solver.

**The stages** (Grace's results folders, copied unchanged under ``<out>/P6_6/stages/<name>``): the seed-0
stage (``package6_item6_seed0``, with its repeats), the remaining seeds (``package6_item6_rest1`` and
``package6_item6_rest2``, the second on the second account), the one-hidden-layer set
(``package6_item6_onehidden``) and, later, the gravity case. Each stage keeps its own ``P6_6/`` tree, so
Grace's checks and logs stay where Grace wrote them.

**The rows** (``exits.csv``, the columns of ``p6_6_post.EXITS_COLUMNS``):
- every network run, with the measures of 8.6 from its saved exit state (``p6_6_post.network_rows``);
- every LiL run of 8.3 (``trf`` and LiL-N), measured from ``beta.npy`` by the same ``Measures`` (:func:`lil_rows`);
- LiL-Q's reused rows (:func:`reused_rows`): the delivered runs 8.3 names, measured from their delivered
  returned iterate on this item's system (checked to be the system the delivered run solved,
  ``p6_6_lil.same_system``), with the delivered rule step and time. Their time is the delivered timing of
  the paper's protocol (median of three to the rule), not item 6's clock.

**The tables** (:func:`tables`): per problem and weight, for each method, device and size, the runs, how
many ended by a test, the other exits, and the medians of the time (with setup, and of the solver alone),
the L2 error and the error in the norm of X at the exit. The LiL rows have one weight (the problem's LiL
weight) and appear in the tables of that weight.

**The one-hidden-layer set** (8.4; :func:`rf_rows`, :func:`rf_lilq_rows`): its network runs and, beside
them, LiL-Q in the frozen random-feature space of the same draw (the item 4b runs, re-timed). Its own table
(:func:`rf_tables`), the errors beside LiL-Q's per draw (:func:`rf_beside_lilq`, ``rf_beside_lilq.json``),
the start check and whether each LiL-Q run's rule fired within K_max (:func:`rf_checks`, in ``checks.json``).

**K5** (Section 9): S1 (:func:`s1`), S2 on viscous Buckley-Leverett (:func:`s2`), S3 (Grace's
``checks/s3.json`` of each stage, ``checks/s3_bl_gravity30.json`` of the gravity stage), S5 (:func:`s5`,
the seed-0 stage's ``repeat``), S6 (:func:`s6`, the reused rows). K1 for the networks is Grace's
``P6_checks/k1_networks.json``; K5's gravity check is Grace's ``P6_checks/k5_gravity.json``
(:func:`k5_gravity`).

``TABLE_RTOL`` (Addendum 3's, 5e-4: half a unit of the tables' third significant figure) is the cutoff of
S5's loss and S6's recomputed errors, as in Addendum 3.

Usage::

    python experiments/p6_6_assemble.py --out <package6 results folder> --grace <stage folder> [...] \\
        --package5 <Package 5 results> --package4 <Package 4 results> --reference-dir <Package 2 references>
"""

import argparse
import csv
import json
import math
import os
import shutil
import statistics
import sys
from pathlib import Path

_proj = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _proj not in sys.path:
    sys.path.insert(0, _proj)

import lilq.blas_threads  # noqa: F401  (must import before numpy)
import numpy as np

from experiments import a3_checks as a3c
from experiments import p6_6_post as post

ITEM = 'P6_6'
STAGES_DIR = 'stages'
TABLE_RTOL = a3c.TABLE_RTOL
LIL_WEIGHT = {'bratu_type': 1e4, 'bl': 1e4, 'bl_gravity30': 1e4, 'pb': 1e3}
LILQ_LABEL = 'LiL-Q'
LIL_LABELS = (LILQ_LABEL, 'LiL-Q, library solver (trf)', 'LiL-N (L-BFGS)')
NET_LABELS = ('NiL-N (L-BFGS)', 'NiL-N (Adam, then L-BFGS)', 'NiL-Q (L-BFGS)', 'NiL-N (Levenberg-Marquardt)',
              'NiL-N (library trust region, cross-check)')
METHOD_ORDER = LIL_LABELS + NET_LABELS
RF_SUFFIX = ', one hidden layer on the random features'          # p6_6_rf.LABELS
RF_LILQ_LABEL = 'LiL-Q on the random features (item 4b, re-timed)'
LM_TESTS = ('gtol', 'ftol', 'xtol', 'ftol and xtol')          # the reply of 9 December, 1.1
S2_RTOL = a3c.S2_RTOL
S2_SIZES = (64, 256, 576, 1024)                                # Package 5 item 3's viscous network sizes
TITLES = {'bratu_type': 'Bratu-type', 'bl': 'Buckley-Leverett, viscous', 'bl_gravity30': 'Buckley-Leverett, gravity',
          'pb': 'Poisson-Boltzmann with inclusions'}


# ---------------------------------------------------------------- the stages

def copy_stages(grace_roots, out):
    """Each stage folder under ``<out>/P6_6/stages/<its name>``, copied once (an existing copy is kept).
    Returns the copies."""
    dest = Path(out) / ITEM / STAGES_DIR
    roots = []
    for g in grace_roots:
        g = Path(g)
        d = dest / g.name
        if not d.exists():
            shutil.copytree(g, d)
        roots.append(d)
    return roots


class References:
    """The measures and test grid of each problem, built once."""

    def __init__(self, package6, package5, reference_dir):
        self.args = (str(package6), str(package5), str(reference_dir))
        self._m, self._g = {}, {}

    def measures(self, bench):
        if bench not in self._m:
            self._m[bench] = post.Measures(bench, *self.args)
        return self._m[bench]

    def grid(self, bench):
        if bench not in self._g:
            from experiments import a3_grid
            from experiments import p6_6_networks as p66
            self._g[bench] = a3_grid.Grid(bench, p66.grid_reference_dir(bench, self.args[0], self.args[2]))
        return self._g[bench]


# ---------------------------------------------------------------- LiL rows

def _lil_measures(d, rec, refs, recompute=False):
    from experiments import a3_grid
    path = d / post.POST_FILE
    if path.exists() and not recompute:
        return json.loads(path.read_text())
    bench = rec['benchmark']
    u, _ = a3_grid.load_solution(d)
    m = {**post.l2_measures(refs.grid(bench), u), **refs.measures(bench).of_lil(rec['P'], np.load(d / 'beta.npy'))}
    path.write_text(json.dumps(m, indent=2))
    return m


def _row(rec, m, root, rel, **over):
    from experiments.a3_errors import _job
    keys = ('method', 'solver', 'size', 'n_params', 'n_points', 'seed', 'device', 'exit', 'test', 'iterations',
            'evaluations', 'time_s', 'solver_s', 'exit_loss', 'setup_s', 'pretrain_s', 'safeguard_s', 'commit')
    row = {**{k: rec.get(k) for k in keys}, **m, 'problem': rec['benchmark'], 'job': _job(rec),
           'source': f'{Path(root).name}/{rel}', 'note': ''}
    row.update(over)
    return row


def lil_rows(roots, refs, recompute=False):
    """One row per LiL run of 8.3 (``P6_6/lil/*/*/run.json`` under each root), measured from ``beta.npy``."""
    rows = []
    for root in roots:
        for rj in sorted((Path(root) / ITEM / 'lil').glob('*/*/run.json')):
            rec = json.loads(rj.read_text())
            w = LIL_WEIGHT[rec['benchmark']]
            rows.append(_row(rec, _lil_measures(rj.parent, rec, refs, recompute), root,
                             rj.parent.relative_to(root).as_posix(), weight='lil', lambda_bc=w))
    return rows


# ---------------------------------------------------------------- LiL-Q's reused rows

def _csv(path):
    with open(path, newline='', encoding='utf-8') as fh:
        return list(csv.DictReader(fh))


# The advisor's reply to the gravity rows (15 December 2026), Section 2: LiL-Q at larger sizes, added to
# exits.csv. Poisson-Boltzmann p = 34, 38, 42 (seed 0, Package 4 item 2a's protocol) were delivered by
# Package 5's item 4a and are reused ("If a size was already delivered ..., reuse it"); gravity p = 56, 64 are
# stage p6x's runs (item 2's code, ``p6_2_bl_gravity30.EXTENSION_SIZES``).
REPLY_SIZES = 'the reply to the gravity rows, Section 2'
PB_LARGER_P = (34, 38, 42)


def reused_sources(bench, package6, package5, package4, lilq_sizes=None):
    """The delivered LiL-Q runs 8.3 reuses for ``bench``: one dict per size with the folder of the stored
    iterates, the returned iterate, the rule step, the delivered time and the delivered errors. With
    ``lilq_sizes`` (stage p6x's extracted root), the larger sizes of the reply to the gravity rows too."""
    package6, package5, package4 = Path(package6), Path(package5), Path(package4)
    out = []
    if bench == 'bratu_type':                                  # item 1 at weight 10^4, N/P = 10
        for t in _csv(package6 / 'P6_1_bratu_type' / 'terminal.csv'):
            if float(t['lam']) == 1e4 and t['ratio'] == '10':
                timing = json.loads((package6 / 'P6_1_bratu_type' / 'timing' / f"p{t['p']}" / 'run.json').read_text())
                out.append({'P': int(t['P']), 'dir': package6 / 'P6_1_bratu_type' / 'runs' / f"p{t['p']}_NP10_lam10000",
                            'delivered_setup_s': timing.get('setup_s'), 'build_in_time': False,
                            'returned': int(t['returned_iterate']), 'rule_step': t['rule_step'],
                            'rule_fired': t['rule_fired'] == 'True', 'time_s': float(t['time_s']),
                            'published': {'xnorm_error_relative': float(t['eH2'])},
                            'from': 'Package 6 item 1 (P6_1_bratu_type/terminal.csv)'})
    elif bench == 'bl':                                         # Package 5 item 3 (64 to 1,024); item 2 (40, 48)
        for P in (64, 256, 576, 1024):
            d = package5 / 'P5_3_cost' / 'lil' / f'bl_P{P}' / 'lilq_cpu'
            r = json.loads((d / 'run.json').read_text())
            out.append({'P': P, 'dir': d, 'returned': int(r['returned_iterate']), 'rule_step': r['rule_step'],
                        'delivered_setup_s': r.get('setup_s'), 'build_in_time': False,
                        'rule_fired': r['stopping_reason'] == 'rule fired', 'time_s': float(r['time_s']),
                        'published': {'l2_error': float(r['final_error'])},
                        'from': f'Package 5 item 3 (P5_3_cost/lil/bl_P{P}/lilq_cpu)'})
        for t in _csv(package6 / 'P6_2_bl_gravity30' / 'terminal.csv'):
            if t['family'] == 'bl_sine_viscous':
                P = int(t['P'])
                timing = json.loads((package6 / 'P6_2_bl_gravity30' / 'timing' / f'bl_sine_viscous_P{P}' / 'run.json').read_text())
                out.append({'delivered_setup_s': timing.get('setup_s'), 'build_in_time': False,
                            'P': P, 'dir': package6 / 'P6_2_bl_gravity30' / 'P5_1_weights' / 'bl_sine_viscous' /
                            f'P{P}_lam10000', 'returned': int(t['returned_iterate']), 'rule_step': t['rule_step'],
                            'rule_fired': t['rule_step'] not in ('', 'None'), 'time_s': float(t['time_s']),
                            'published': {'xnorm_error_relative': float(t['eX'])},
                            'from': 'Package 6 item 2 (P6_2_bl_gravity30/terminal.csv)'})
    elif bench == 'bl_gravity30':                               # item 2, lifted sine, weight 10^4, p = 8 to 48
        from experiments.p6_2_bl_gravity30 import EXTENSION_SIZES
        for root, sizes, words in ((package6, None, 'Package 6 item 2 (P6_2_bl_gravity30/terminal.csv)'),
                                   (lilq_sizes, EXTENSION_SIZES,
                                    f'stage p6x, item 2 at p = 56 and 64 ({REPLY_SIZES}; P6_2_bl_gravity30/terminal.csv)')):
            if root is None:
                continue
            root = Path(root)
            for t in _csv(root / 'P6_2_bl_gravity30' / 'terminal.csv'):
                if t['family'] != 'bl_sine_gravity30' or float(t['lam']) != 1e4:
                    continue
                P = int(t['P'])
                if (sizes is None) == (P in EXTENSION_SIZES):      # each size from its own source only
                    continue
                timing = json.loads((root / 'P6_2_bl_gravity30' / 'timing' / f'bl_sine_gravity30_P{P}' / 'run.json').read_text())
                run_dir = root / 'P6_2_bl_gravity30' / 'P5_1_weights' / 'bl_sine_gravity30' / f'P{P}_lam10000'
                fired = t['rule_step'] not in ('', 'None')
                # a run the rule did not stop within K_max is a result (the reply, Section 2): its last iterate
                returned = int(t['returned_iterate']) if fired else len(_csv(run_dir / 'iterations.csv')) - 1
                eX = t['eX'] if fired else t['eX_last']
                out.append({'delivered_setup_s': timing.get('setup_s'), 'build_in_time': False,
                            'P': P, 'dir': run_dir, 'returned': returned, 'rule_step': t['rule_step'],
                            'rule_fired': fired, 'time_s': float(t['time_s']),
                            'published': {'xnorm_error_relative': float(eX)}, 'from': words,
                            'larger': sizes is not None,
                            'terminal': {**t, 'kappa_at_rule': _kappa_at(run_dir, t['rule_step'], P)} if sizes else None})
    elif bench == 'pb':                                         # Package 4 item 2a, seed 0
        folder = package4 / 'P4_2_pb_inclusions' / 'lilq'
        for t in _csv(folder / 'terminal.csv'):
            if t['seed'] == '0':
                out.append({'P': int(t['P']), 'dir': folder / f"p{t['p']}_seed0", 'returned': int(t['returned_iterate']),
                            'delivered_setup_s': None, 'build_in_time': True,          # run_timing builds inside once()
                            'rule_step': t['rule_step'], 'rule_fired': t['rule_step'] not in ('', 'None'),
                            'time_s': float(t['median_time_s']),
                            'published': {'l2_error': float(t['eL2']), 'xnorm_error_relative': float(t['eH2'])},
                            'from': 'Package 4 item 2a (P4_2_pb_inclusions/lilq/terminal.csv)'})
        folder = package5 / 'P5_4_pb' / 'lilq'                 # Package 5 item 4a: Package 4 item 2a at p = 34 to 42
        for t in _csv(package5 / 'P5_4_pb' / 'terminal_4a.csv'):
            if t['seed'] == '0' and int(t['p']) in PB_LARGER_P:
                out.append({'P': int(t['P']), 'dir': folder / f"p{t['p']}_seed0", 'returned': int(t['returned_iterate']),
                            'delivered_setup_s': None, 'build_in_time': True,          # Package 4's run_timing
                            'rule_step': t['rule_step'], 'rule_fired': t['rule_step'] not in ('', 'None'),
                            'time_s': float(t['median_time_s']),
                            'published': {'l2_error': float(t['eL2']), 'xnorm_error_relative': float(t['eH2'])},
                            'from': f'Package 5 item 4a (P5_4_pb/terminal_4a.csv; {REPLY_SIZES}: a delivered size, reused)',
                            'larger': True, 'terminal': t})
    else:
        raise ValueError(f'no reused LiL-Q rows for {bench!r}')
    return sorted(out, key=lambda s: s['P'])


KAPPA_LOGGED = 'logged by the run'
KAPPA_AFTER = ('computed after the run: the SVD of the system at the rule step\'s iterate (betas.npy), as the log '
               'computes it; the log computes it only for P <= 3,200 (DEFAULT_SVD_CONDITIONING_THRESHOLD)')


def _gravity_system_kappa(run_dir, P, k):
    """``conditioning_via_svd`` of item 2's gravity system at iterate ``k`` of the run (its ``betas.npy``): the
    matrix the log would have conditioned at that step."""
    import numpy as np
    from experiments import p5_1_weights as p51
    from lilq.instrumentation import conditioning_via_svd
    _, _, _, rows = p51.bl_setup('sine', 'gravity30', P, 1e4)
    A, _ = rows.assemble(np.load(Path(run_dir) / 'betas.npy')[k])
    return conditioning_via_svd(A)


def _kappa_at(run_dir, rule_step, P=None, compute=_gravity_system_kappa):
    """The condition numbers at the rule step (the retained columns' and the raw) and their source: the log
    (``iterations.csv``), or, where the log has none (P above the log's SVD cutoff), ``compute``. Nones when the
    rule did not fire."""
    if rule_step in ('', 'None', None):
        return {'kappa_retained': None, 'kappa_raw': None, 'kappa_source': None}
    row = next(r for r in _csv(Path(run_dir) / 'iterations.csv') if int(r['k']) == int(rule_step))
    if row['kappa_retained'] not in ('', None):
        return {**{k: float(row[k]) for k in ('kappa_retained', 'kappa_raw')}, 'kappa_source': KAPPA_LOGGED}
    c = compute(run_dir, P, int(rule_step))
    return {'kappa_retained': c['kappa_retained'], 'kappa_raw': c['kappa_raw'], 'kappa_source': KAPPA_AFTER}


def delivered_residual(folder, k):
    """The delivered run's residual norm at iterate ``k`` and at iterate 0, from its log: ``iterations.csv``
    (``norm_R_h``, Algorithm 1's runs) or ``history.csv`` (``loss`` = ||N||^2, Package 5 item 3)."""
    folder = Path(folder)
    if (folder / 'iterations.csv').exists():
        rows = {int(r['k']): float(r['norm_R_h']) for r in _csv(folder / 'iterations.csv')}
    else:
        rows = {int(r['iteration']): float(r['loss']) ** 0.5 for r in _csv(folder / 'history.csv')}
    return rows[k], rows[0]


def system_check(prob, betas, k, folder):
    """Whether ``prob`` is the delivered run's system: this item's residual norm at the delivered iterate
    ``k`` equals the delivered log's at ``k``, within ``TABLE_RTOL`` of the delivered residual norm at the
    start (the scale of the system's residual). Evaluating the residual is well conditioned. Beside it,
    ``p6_6_lil.same_system``'s first step from iterate 0, as information: on Poisson-Boltzmann that step is
    a solve with a condition number up to 1e18 (Package 4's ``kappa_raw``), so it is not reproduced
    across machines."""
    from experiments import p6_6_lil as lil
    r = np.asarray(prob.residual(betas[k]), float)
    here = float(np.linalg.norm(r))
    there, start = delivered_residual(folder, k)
    diff = abs(here - there) / start
    return {'residual_here': here, 'residual_delivered': there, 'delivered_start_residual': start,
            'diff_over_start': diff, 'tol': TABLE_RTOL, 'passed': bool(diff <= TABLE_RTOL),
            'first_step': lil.same_system(prob, betas)}


def reused_rows(benches, refs, package6, package5, package4, reference_dir, points_dir, lilq_sizes=None):
    """One row per reused LiL-Q run: its delivered returned iterate measured on this item's system, with
    ``same_system`` and the published errors beside the measured ones (for S6). ``lilq_sizes``: see
    ``reused_sources``."""
    from experiments import p6_6_lil as lil
    rows = []
    for bench in benches:
        for s in reused_sources(bench, package6, package5, package4, lilq_sizes):
            prob = lil.problem(bench, s['P'], package6, reference_dir, points_dir)
            betas = np.load(s['dir'] / 'betas.npy')
            beta = betas[s['returned']]
            r = np.asarray(prob.residual(beta), float)
            m = {**post.l2_measures(refs.grid(bench), prob.values(beta)), **refs.measures(bench).of_lil(s['P'], beta)}
            rows.append({'problem': bench, 'method': LILQ_LABEL, 'solver': 'Algorithm 1 (gelsy, rcond = eps)',
                         'size': str(s['P']), 'n_params': s['P'], 'n_points': int(prob.rows.assemble(beta)[0].shape[0]),
                         'weight': 'lil', 'lambda_bc': LIL_WEIGHT[bench], 'seed': None, 'device': 'cpu',
                         'exit': 'test' if s['rule_fired'] else 'K_max', 'test': 'rule fired' if s['rule_fired'] else '',
                         'iterations': s['returned'], 'evaluations': None, 'time_s': s['time_s'], 'solver_s': s['time_s'],
                         'exit_loss': float(r @ r), **m, 'job': '', 'commit': '', 'source': s['from'],
                         'note': (f'{REPLY_SIZES}: a larger LiL-Q size' if s.get('larger') else 'reused (8.3)')
                                 + ': time to the rule by the paper protocol (median of three)',
                         '_same_system': system_check(prob, betas, s['returned'], s['dir']),
                         '_published': s['published'],
                         '_rule_step': s['rule_step'], '_build_in_time': s['build_in_time'],
                         '_delivered_setup_s': s['delivered_setup_s'], '_larger': bool(s.get('larger')),
                         '_terminal': s.get('terminal')})
    return rows


def fill_lilq_setup(rows):
    """The reply to the second report, Section 2: ``setup_s`` of each reused LiL-Q row, the time to build its
    system, taken from the ``trf`` run of the same size (8.3), which builds the same system (S6 checks it is
    the delivered run's). Where the delivered time already includes the build (Package 4's ``run_timing``
    builds the system inside the timed region), ``setup_s`` stays empty, so that the build is not counted
    twice. The note says which, with the delivered run's own build where it recorded one. With no ``trf`` run at
    the size (the larger sizes of the reply to the gravity rows), the run's own recorded build is ``setup_s``
    (that reply: "with setup_s recorded"); where the time includes the build, it stays empty."""
    trf = {(r['problem'], str(r['size'])): r for r in rows if r['method'] == 'LiL-Q, library solver (trf)'}
    for r in rows:
        if r['method'] != LILQ_LABEL or r.get('_set') == 'rf':
            continue
        t = trf.get((r['problem'], str(r['size'])))
        trf_s = None if t is None or t.get('setup_s') in (None, '') else float(t['setup_s'])
        own = r.get('_delivered_setup_s')
        if r.get('_build_in_time'):
            r['setup_s'] = None
            r['note'] += ('; setup_s empty: the delivered time already includes the system build (Package 4 timed it '
                          'inside the protocol)' + (f'; the trf run builds the same system in {trf_s:.3g} s'
                                                    if trf_s is not None else '; no trf run at this size'))
        elif trf_s is not None:
            r['setup_s'] = trf_s
            r['note'] += ('; setup_s: the trf run of the same size builds the same system (S6)'
                          + (f'; the delivered run recorded its own build: {float(own):.3g} s' if own is not None else ''))
        elif own is not None:
            r['setup_s'] = float(own)
            r['note'] += "; setup_s: the run's own recorded build (no trf run at this size)"
        else:
            r['setup_s'] = None
            r['note'] += '; setup_s empty: no trf run at this size'
    return rows


# ---------------------------------------------------------------- the one-hidden-layer set (8.4)

def rf_rows(roots, refs, recompute=False):
    """One row per run of the one-hidden-layer set (``P6_6/rf_networks/*/*/run.json``), with its measures
    (``p6_6_rf.measure``: ``post.json`` if present). On Poisson-Boltzmann the L2 and H2 errors of 8.4
    (``Norms.errors``) are the test grid's L2 error and 8.6's H2 error, so they go in those columns."""
    from experiments import p6_6_rf as rf
    from problems import poisson_boltzmann as pb
    norms, rows = None, []
    for root in roots:
        for rj in sorted((Path(root) / ITEM / 'rf_networks').glob('*/*/run.json')):
            rec, d = json.loads(rj.read_text()), rj.parent
            path = d / post.POST_FILE
            if path.exists() and not recompute:
                m = json.loads(path.read_text())
            else:
                norms = norms or pb.Norms()
                m = rf.measure(d, refs.measures('pb'), norms)
            m = {k: v for k, v in m.items() if k not in ('eL2', 'eH2')}
            rows.append(_row(rec, m, root, d.relative_to(root).as_posix(), weight='lil', lambda_bc=rec['lambda_bc'],
                             _set='rf', _m=rec['m'], _draw=rec['draw']))
    return rows


def _rf_provenance(root):
    p = Path(root) / ITEM / 'provenance' / 'rf_lilq' / 'hardware.json'
    if not p.exists():
        return '', ''
    h = json.loads(p.read_text())
    return (h.get('scheduler') or {}).get('SLURM_JOB_ID') or '', (h.get('git') or {}).get('commit') or ''


def rf_lilq_rows(roots, refs, package5):
    """One row per re-timed item 4b run (``P6_6/rf_lilq/*/timing.json``): LiL-Q in the frozen random-feature
    space of the same draw. Time: the re-timing (median, the system built inside the timed region). Errors:
    the re-timed iterate's own L2 and H2. The validation residual is the delivered returned iterate's (the
    re-timing does not keep its coefficients); ``rf_checks`` says how far the two iterates are apart."""
    from experiments import p4_2_pb_inclusions as p42
    from experiments import p6_6_rf as rf
    rows = []
    for root in roots:
        job, commit = _rf_provenance(root)
        for tj in sorted((Path(root) / ITEM / 'rf_lilq').glob('*/timing.json')):
            t = json.loads(tj.read_text())
            m, draw, fired = t['m'], t['draw'], bool(t['rule_fired_within_k_max'])
            delivered = Path(package5) / t['delivered']
            _, beta = p42.returned_iterate(delivered)
            val = refs.measures('pb').of_lil(rf.space(m, draw), beta)
            n_points = json.loads((delivered / 'run.json').read_text()).get('N_total')
            rows.append({'problem': 'pb', 'method': RF_LILQ_LABEL, 'solver': 'Algorithm 1 (gelsy, rcond = eps)',
                         'size': f'm{m}', 'n_params': m, 'n_points': n_points, 'weight': 'lil', 'lambda_bc': 1000.0,
                         'seed': draw, 'device': 'cpu', 'exit': 'test' if fired else 'K_max',
                         'test': 'rule fired' if fired else '',
                         'iterations': t['rule_step'] + 1 if fired else None, 'evaluations': None,
                         'time_s': t['median_s'], 'solver_s': t['median_s'], 'exit_loss': None,
                         'l2_error': t.get('eL2'), 'xnorm': 'H2', 'xnorm_error_relative': t.get('eH2'),
                         'validation_interior_rms': val['validation_interior_rms'],
                         'validation_boundary_rms': val['validation_boundary_rms'],
                         'job': job, 'commit': commit, 'source': f'{Path(root).name}/{tj.parent.relative_to(root).as_posix()}',
                         'note': 'item 4b re-timed (8.4): the system built inside the timed region; validation residual '
                                 'of the delivered returned iterate',
                         '_set': 'rf', '_m': m, '_draw': draw})
    return rows


def rf_checks(roots):
    """8.4's start check (``rf_checks/start_<device>.json``) and, per re-timed LiL-Q run, whether the rule
    fired within K_max (the reply to the first report, Section 3) and how the re-timed run compares with the
    delivered one."""
    start, lilq = [], []
    for root in roots:
        for p in sorted((Path(root) / ITEM / 'rf_checks').glob('start_*.json')):
            start += json.loads(p.read_text())
        for tj in sorted((Path(root) / ITEM / 'rf_lilq').glob('*/timing.json')):
            t = json.loads(tj.read_text())
            rel = {k: (abs(t[k] - t[f'delivered_{k}']) / abs(t[f'delivered_{k}'])
                       if t.get(k) is not None and t.get(f'delivered_{k}') else None) for k in ('eL2', 'eH2')}
            lilq.append({k: t.get(k) for k in ('m', 'draw', 'rule_fired_within_k_max', 'rule_step', 'delivered_rule_step',
                                               'same_rule_step', 'returned_beta_rel_diff', 'returned_beta_tol',
                                               'kappa_retained_returned', 'same_returned_iterate', 'eL2', 'eH2',
                                               'delivered_eL2', 'delivered_eH2', 'median_s')}
                        | {'error_rel_diff_to_delivered': rel})
    lilq.sort(key=lambda r: (r['m'], r['draw']))
    return {'start': {'n': len(start), 'passed': bool(start) and all(r['passed'] for r in start),
                      'worst_rel_diff': max((r['rel_diff'] for r in start), default=None),
                      'tol': start[0]['tol'] if start else None, 'devices': sorted({r['device'] for r in start})},
            'lilq': lilq,
            'rule_fired_within_k_max': f"{sum(bool(r['rule_fired_within_k_max']) for r in lilq)} of {len(lilq)}",
            'same_returned_iterate': f"{sum(bool(r['same_returned_iterate']) for r in lilq)} of {len(lilq)}"}


def rf_tables(rows):
    """8.4: per width, method and device, the medians over the three draws."""
    groups = {}
    for r in rows:
        if r.get('_set') == 'rf':
            groups.setdefault((r['_m'], r['method'], r['device']), []).append(r)
    order = [RF_LILQ_LABEL] + [f'{lab}{RF_SUFFIX}' for lab in ('NiL-N (L-BFGS)', 'NiL-N (Adam, then L-BFGS)',
                                                              'NiL-N (Levenberg-Marquardt)')]
    out = []
    for (m, method, device), rs in sorted(groups.items(), key=lambda kv: (kv[0][0], order.index(kv[0][1])
                                                                           if kv[0][1] in order else 99, kv[0][2])):
        others = {}
        for r in rs:
            if r['exit'] != 'test':
                others[r['exit']] = others.get(r['exit'], 0) + 1
        out.append({'m': m, 'method': method, 'device': device, 'runs': len(rs),
                    'by_test': sum(r['exit'] == 'test' for r in rs), 'other_exits': others,
                    'median_time_s': _median(r['time_s'] for r in rs), 'median_solver_s': _median(r['solver_s'] for r in rs),
                    'median_l2_error': _median(r['l2_error'] for r in rs),
                    'median_h2_error': _median(r['xnorm_error_relative'] for r in rs)})
    return out


def rf_beside_lilq(rows):
    """8.4: "Report the L2 and H2 errors at each exit, beside LiL-Q in the frozen space of the same draw"."""
    lilq = {(r['_m'], r['_draw']): r for r in rows if r.get('_set') == 'rf' and r['method'] == RF_LILQ_LABEL}
    out = []
    for r in rows:
        if r.get('_set') != 'rf' or r['method'] == RF_LILQ_LABEL:
            continue
        q = lilq.get((r['_m'], r['_draw']))
        ratio = (lambda k: float(r[k]) / float(q[k]) if q and r[k] not in (None, '') and q[k] else None)
        out.append({'m': r['_m'], 'draw': r['_draw'], 'method': r['method'], 'device': r['device'], 'exit': r['exit'],
                    'test': r['test'], 'l2_error': r['l2_error'], 'h2_error': r['xnorm_error_relative'],
                    'lilq_l2_error': q and q['l2_error'], 'lilq_h2_error': q and q['xnorm_error_relative'],
                    'l2_over_lilq': ratio('l2_error'), 'h2_over_lilq': ratio('xnorm_error_relative'),
                    'time_s': r['time_s'], 'lilq_time_s': q and q['time_s']})
    return sorted(out, key=lambda o: (o['m'], o['draw'], o['method'], o['device']))


def rf_markdown(tab):
    g = a3c._g3
    lines = ['### Poisson-Boltzmann, one hidden layer on the random features (8.4), boundary weight 1,000', '',
             '| m | Method | Device | Runs | Ended by a test | Other exits | Median time (s) | Median solver time (s) | '
             'Median L2 error | Median H2 error |', '|---|---|---|---|---|---|---|---|---|---|']
    for t in tab:
        other = ', '.join(f'{k} {v}' for k, v in sorted(t['other_exits'].items())) or '-'
        lines.append(f"| {t['m']} | {t['method']} | {t['device']} | {t['runs']} | {t['by_test']} | {other} | "
                     f"{g(t['median_time_s'])} | {g(t['median_solver_s'])} | {g(t['median_l2_error'])} | "
                     f"{g(t['median_h2_error'])} |")
    lines += ['', 'Medians over the draws 0, 1, 2. LiL-Q: the item 4b run in the frozen space of the same draw, '
                  're-timed (the system built inside the timed region); its errors are the re-timed iterate\'s.', '']
    return '\n'.join(lines)


# ---------------------------------------------------------------- the tables

def _median(values):
    v = [float(x) for x in values if x not in ('', None)]
    return statistics.median(v) if v else None


def _size_key(size):
    return (1, 0) if str(size) == '8x20' else (0, int(size))


def tables(rows):
    """Per problem and weight (``nominal``, ``lil``): one row per method, device and size."""
    groups = {}
    for r in rows:
        if r.get('_set') == 'rf':                              # the one-hidden-layer set: rf_tables
            continue
        groups.setdefault((r['problem'], r['weight'], r['method'], r['device'], str(r['size'])), []).append(r)
    out = {}
    for (problem, weight, method, device, size), rs in sorted(
            groups.items(), key=lambda kv: (kv[0][0], kv[0][1], METHOD_ORDER.index(kv[0][2])
                                            if kv[0][2] in METHOD_ORDER else 99, kv[0][3], _size_key(kv[0][4]))):
        others = {}
        for r in rs:
            if r['exit'] != 'test':
                others[r['exit']] = others.get(r['exit'], 0) + 1
        out.setdefault(problem, {}).setdefault(weight, []).append({
            'method': method, 'device': device, 'size': size, 'runs': len(rs),
            'by_test': sum(r['exit'] == 'test' for r in rs), 'other_exits': others,
            'median_time_s': _median(r['time_s'] for r in rs), 'median_solver_s': _median(r['solver_s'] for r in rs),
            'median_l2_error': _median(r['l2_error'] for r in rs),
            'median_xnorm_error': _median(r['xnorm_error_relative'] for r in rs)})
    return out


def tables_markdown(tabs):
    g = a3c._g3
    lines = []
    for problem in ('bratu_type', 'bl', 'bl_gravity30', 'pb'):
        for weight in ('nominal', 'lil'):
            if weight not in tabs.get(problem, {}):
                continue
            w = 'network weight 10' if weight == 'nominal' else f'the LiL-Q weight, {LIL_WEIGHT[problem]:g}'
            xn = 'H^{2,1}' if problem in post.BL_CASE else 'H2'
            lines += [f'### {TITLES[problem]}, {w}', '',
                      f'| Method | Device | Size | Runs | Ended by a test | Other exits | Median time (s) | '
                      f'Median solver time (s) | Median L2 error | Median {xn} error |',
                      '|---|---|---|---|---|---|---|---|---|---|']
            for t in tabs[problem][weight]:
                other = ', '.join(f'{k} {v}' for k, v in sorted(t['other_exits'].items())) or '-'
                lines.append(f"| {t['method']} | {t['device']} | {t['size']} | {t['runs']} | {t['by_test']} | {other} | "
                             f"{g(t['median_time_s'])} | {g(t['median_solver_s'])} | {g(t['median_l2_error'])} | "
                             f"{g(t['median_xnorm_error'])} |")
            lines.append('')
    lines.append('Times: with setup (and pretraining and the Adam steps, networks) and of the solver alone; medians over '
                 'the seeds. Errors: relative, at the exit. LiL-Q: the delivered runs 8.3 reuses, timed to the rule by '
                 'the paper protocol (median of three, setup not timed).')
    return '\n'.join(lines) + '\n'


# ---------------------------------------------------------------- K5

def _named(row):
    method, test = row['method'], row['test'] or ''
    if method == RF_LILQ_LABEL:
        method = LILQ_LABEL
    elif method.endswith(RF_SUFFIX):
        method = method[:-len(RF_SUFFIX)]
    if method in ('NiL-N (L-BFGS)', 'NiL-N (Adam, then L-BFGS)', 'LiL-N (L-BFGS)'):
        return test in a3c.LBFGS_TESTS
    if method == 'NiL-Q (L-BFGS)':
        return test in a3c.NIL_Q_TESTS
    if method == 'NiL-N (Levenberg-Marquardt)':
        return test in LM_TESTS
    if method in ('NiL-N (library trust region, cross-check)', 'LiL-Q, library solver (trf)'):
        return 'termination condition is satisfied' in test
    return method == LILQ_LABEL and test == 'rule fired'


def s1(rows):
    """Every row flagged ``test`` ended before the safeguard, with its test named."""
    bad, counts = [], {}
    for r in rows:
        counts[r['exit']] = counts.get(r['exit'], 0) + 1
        if r['exit'] != 'test':
            continue
        sg = r.get('safeguard_s')
        before = sg in (None, '') or float(r['time_s']) < float(sg)
        if not (before and _named(r)):
            bad.append({'run': r['source'], 'test': r['test'], 'time_s': r['time_s'], 'before_safeguard': before})
    return {'exits': counts, 'failing': bad, 'passed': not bad}


def s2(roots, package5):
    """Viscous Buckley-Leverett (K5: "S2 on viscous Buckley-Leverett only"): at network weight 10, seeds 0 to
    2, Package 5 item 3's sizes, the loss before the first iteration equals row 0 of item 3's ``history.csv``
    (the same size, seed, device; Adam then L-BFGS against L-BFGS), relative difference at most 1e-12."""
    item3 = Path(package5) / 'P5_3_cost'
    rows = []
    for root in roots:
        for rj in sorted((Path(root) / ITEM / 'networks').glob('bl_P*_wnominal/*/run.json')):
            rec = json.loads(rj.read_text())
            if rec['deep'] or rec['seed'] not in a3c.S2_SEEDS or rec['P'] not in S2_SIZES \
                    or rec['method_key'] not in a3c.ITEM3_METHOD:
                continue
            ref = a3c._item3_row0(item3, 'bl', rec['P'], rec['method_key'], rec['seed'], rec['device'])
            start = rec.get('start_loss')
            rel = None if ref is None or start is None else abs(start - ref) / abs(ref)
            rows.append({'run': rj.parent.relative_to(root).as_posix(), 'start_loss': start, 'item3_row0': ref,
                         'rel_diff': rel, 'passed': rel is not None and rel <= S2_RTOL})
    have = [r for r in rows if r['item3_row0'] is not None]
    return {'n': len(rows), 'compared': len(have), 'not_in_item3': len(rows) - len(have),
            'worst_rel_diff': max((r['rel_diff'] for r in have), default=None), 'tolerance': S2_RTOL,
            'rows': rows, 'passed': bool(have) and all(r['passed'] for r in have)}


def s3(roots):
    """Grace's S3 records: ``checks/s3.json`` (the seed-0 stage) and ``checks/s3_<bench>.json`` (the gravity
    stage), keyed by stage, or by stage/bench for the latter."""
    out = {}
    for root in roots:
        for p in sorted((Path(root) / ITEM / 'checks').glob('s3*.json')):
            key = Path(root).name if p.stem == 's3' else f'{Path(root).name}/{p.stem[3:]}'
            out[key] = json.loads(p.read_text())
    return {'stages': out, 'passed': bool(out) and all(v.get('passed') for v in out.values())}


def k5_gravity(roots):
    """K5's gravity check (Section 9), run on Grace: with ``ic_steepness`` = 100 the loss before the first
    iteration equals the Package 1 gravity run's at the same size and seed (``P6_checks/k5_gravity.json``)."""
    out = {}
    for root in roots:
        p = Path(root) / 'P6_checks' / 'k5_gravity.json'
        if p.exists():
            out[Path(root).name] = json.loads(p.read_text())
    return {'stages': out, 'passed': bool(out) and all(v.get('passed') for v in out.values())} if out else None


def s5(roots):
    """The seed-0 stage's repeats (``repeat/P6_6/...``) against the same runs: same exit, test and
    iterations, loss within ``TABLE_RTOL``."""
    pairs = {}
    for root in roots:
        rep = Path(root) / 'repeat'
        for rj in sorted(rep.glob(f'{ITEM}/*/*/*/run.json')):
            rel = rj.parent.relative_to(rep)
            first = Path(root) / rel / 'run.json'
            if not first.exists():
                pairs[rel.as_posix()] = {'passed': False, 'missing': str(first)}
                continue
            a, b = json.loads(first.read_text()), json.loads(rj.read_text())
            res = a3c._same(a, b)
            res['time_s'] = [a['time_s'], b['time_s']]
            pairs[rel.as_posix()] = res
    return {'pairs': pairs, 'tolerance': TABLE_RTOL, 'passed': bool(pairs) and all(p['passed'] for p in pairs.values())}


def s6(rows):
    """Reused rows: the system is the delivered run's, and the measured errors equal the published ones
    within ``TABLE_RTOL``."""
    out = []
    for r in rows:
        if r['method'] != LILQ_LABEL or r.get('_set') == 'rf':
            continue
        diffs = {k: abs(float(r[k]) - v) / abs(v) for k, v in r['_published'].items()}
        out.append({'row': f"{r['problem']} P = {r['size']}", 'source': r['source'], 'same_system': r['_same_system'],
                    'published': r['_published'], 'measured': {k: r[k] for k in r['_published']}, 'rel_diff': diffs,
                    'passed': bool(r['_same_system']['passed'] and all(d <= TABLE_RTOL for d in diffs.values()))})
    return {'rows': out, 'n': len(out), 'tolerance': TABLE_RTOL, 'passed': bool(out) and all(o['passed'] for o in out)}


def k1(roots):
    out = {}
    for root in roots:
        p = Path(root) / 'P6_checks' / 'k1_networks.json'
        if p.exists():
            out[Path(root).name] = json.loads(p.read_text()).get('passed')
    return {'stages': out, 'passed': bool(out) and all(out.values())}


# ---------------------------------------------------------------- 8.3: trf beside LiL-Q

def trf_beside_lilq(rows):
    """8.3: "Report for trf also the error in the norm of X beside that of LiL-Q at the same size"."""
    by = {}
    for r in rows:
        if r['method'] in (LILQ_LABEL, 'LiL-Q, library solver (trf)') and r.get('_set') != 'rf':
            by.setdefault((r['problem'], int(r['size'])), {})['lilq' if r['method'] == LILQ_LABEL else 'trf'] = r
    out = []
    for (problem, P), d in sorted(by.items()):
        a, b = d.get('lilq'), d.get('trf')
        out.append({'problem': problem, 'P': P,
                    'lilq_xnorm_error': a and a['xnorm_error_relative'], 'trf_xnorm_error': b and b['xnorm_error_relative'],
                    'trf_over_lilq': (b['xnorm_error_relative'] / a['xnorm_error_relative']) if a and b else None,
                    'lilq_l2_error': a and a['l2_error'], 'trf_l2_error': b and b['l2_error'],
                    'trf_exit': b and b['exit'], 'trf_test': b and b['test'], 'trf_time_s': b and b['time_s'],
                    'lilq_time_s': a and a['time_s']})
    return out


# ---------------------------------------------------------------- the reply to the gravity rows, Section 2

LARGER_COLUMNS = ('problem', 'P', 'p', 'exit', 'rule_step', 'returned_iterate', 'rank', 'kappa_retained_at_rule',
                  'kappa_raw_at_rule', 'kappa_source', 'l2_error', 'xnorm_error', 'xnorm_name', 'l2_error_item6',
                  'xnorm_error_relative_item6', 'delta_X', 'reference_own_X', 'three_times_reference',
                  'below_three_times_reference', 'x_ratio_reported', 'xnorm_over_delta', 'setup_s', 'time_s', 'source')


def _num(v):
    return None if v in ('', 'None', None) else float(v)


def larger_sizes(rows):
    """One row per LiL-Q run of the reply's Section 2, as returned: the rule's exit, the rank and the condition
    number at the rule, the errors in L2 and in the norm of X by the item's own protocol (item 2's: against
    the finite-difference reference and the fine reference p = 88; Package 4 item 2a's: L2 and H2 on the
    70 x 420 polar rule), beside this item's measures of 8.6. Gravity: item 2's factor-of-three rule
    (``x_ratio_reported``: a ratio only where delta_X exceeds three times the fine references' own
    difference) and the reply's flag, an error below three times that difference (1.38e-5 in H^{2,1})."""
    out = []
    for r in rows:
        if not r.get('_larger'):
            continue
        t, P = r['_terminal'], int(r['size'])
        fired = t['rule_step'] not in ('', 'None')
        row = {'problem': r['problem'], 'P': P, 'p': int(round(math.sqrt(P))),
               'exit': f"rule fired at step {t['rule_step']}" if fired else 'K_max (the rule did not fire)',
               'rule_step': _num(t['rule_step']), 'returned_iterate': r['iterations'],
               'rank': _num(t['rank_gelsy']), 'l2_error_item6': r['l2_error'],
               'xnorm_error_relative_item6': r['xnorm_error_relative'], 'setup_s': r.get('setup_s'),
               'time_s': r['time_s'], 'source': r['source']}
        if r['problem'] == 'pb':
            row.update(kappa_retained_at_rule=_num(t['kappa_retained_at_rule']), kappa_raw_at_rule=_num(t['kappa_raw_at_rule']),
                       kappa_source='Package 5 item 4a (terminal_4a.csv)',
                       l2_error=_num(t['eL2']), xnorm_error=_num(t['eH2']), xnorm_name='H2', delta_X=_num(t['delta_H2']))
        else:
            gate = _num(t['gate_h21_fine_difference'])
            eX = _num(t['eX'] if fired else t['eX_last'])
            row.update(kappa_retained_at_rule=t['kappa_at_rule']['kappa_retained'],
                       kappa_raw_at_rule=t['kappa_at_rule']['kappa_raw'], kappa_source=t['kappa_at_rule']['kappa_source'],
                       l2_error=_num(t['eL2'] if fired else t['eL2_last']), xnorm_error=eX, xnorm_name='H^{2,1}',
                       delta_X=_num(t['delta_X']), reference_own_X=gate, three_times_reference=3 * gate,
                       below_three_times_reference=bool(eX < 3 * gate), x_ratio_reported=t['x_ratio_reported'] == 'True',
                       xnorm_over_delta=_num(t['eX_over_delta']))
        out.append(row)
    return sorted(out, key=lambda o: (o['problem'], o['P']))


# ---------------------------------------------------------------- the assembly

def assemble(out, grace_roots, package5, package4, reference_dir, points_dir=None, recompute=False, lilq_sizes=None):
    """``lilq_sizes``: stage p6x's extracted root (the reply to the gravity rows, Section 2); with it, the larger
    LiL-Q sizes join exits.csv and ``lilq_sizes.csv`` is written. The Poisson-Boltzmann systems are built from
    Package 5's shipped points (``data/package5``: 16,000 per seed, of which Package 4's 8,000 are the first;
    p = 42 needs 14,112)."""
    out = Path(out)
    points_dir = points_dir or Path(_proj) / 'data' / 'package5'
    roots = copy_stages(grace_roots, out)
    refs = References(out, package5, reference_dir)
    net = post.network_rows(roots, refs.measures, refs.grid, recompute=recompute)
    lil = lil_rows(roots, refs, recompute)
    benches = sorted({r['problem'] for r in lil})
    reused = reused_rows(benches, refs, out, package5, package4, reference_dir, points_dir, lilq_sizes)
    rf = rf_lilq_rows(roots, refs, package5) + rf_rows(roots, refs, recompute)
    rows = fill_lilq_setup(reused + lil + net + rf)
    item = out / ITEM
    post.write_exits(item / 'exits.csv', [{k: v for k, v in r.items() if not k.startswith('_')} for r in rows])
    tabs = tables(rows)
    rf_tab = rf_tables(rows)
    md = tables_markdown(tabs) + ('\n' + rf_markdown(rf_tab) if rf_tab else '')
    (item / 'tables.md').write_text(md, encoding='utf-8', newline='\n')
    (item / 'tables.json').write_text(json.dumps({**tabs, **({'pb_one_hidden_layer': rf_tab} if rf_tab else {})},
                                                 indent=2) + '\n', newline='\n')
    if rf_tab:
        (item / 'rf_beside_lilq.json').write_text(json.dumps(rf_beside_lilq(rows), indent=2, default=float) + '\n',
                                                   newline='\n')
    larger = larger_sizes(rows)
    if larger:
        from experiments.a3_errors import write_exits as write_rows
        write_rows(item / 'lilq_sizes.csv', larger, LARGER_COLUMNS)
    (item / 'trf_beside_lilq.json').write_text(json.dumps(trf_beside_lilq(rows), indent=2, default=float) + '\n',
                                                newline='\n')
    checks = {'K1_networks': k1(roots), 'S1': s1(rows), 'S2': s2(roots, package5), 'S3': s3(roots), 'S5': s5(roots),
              'S6': s6(rows), 'stages': [r.name for r in roots], 'runs': len(rows)}
    if rf_tab:
        checks['one_hidden_layer'] = rf_checks(roots)
    gravity = k5_gravity(roots)
    if gravity:
        checks['K5_gravity'] = gravity
    (item / 'checks.json').write_text(json.dumps(checks, indent=2, default=float) + '\n', newline='\n')
    return rows, checks


def main(argv=None):
    ap = argparse.ArgumentParser(description="Package 6, item 6's assembly (Section 11), from Grace's stage folders.")
    ap.add_argument('--out', required=True, help="Package 6's results folder (P6_6/ is written in it)")
    ap.add_argument('--grace', nargs='+', required=True, help="the stages' extracted results folders")
    ap.add_argument('--package5', required=True)
    ap.add_argument('--package4', required=True)
    ap.add_argument('--reference-dir', required=True, help="Package 2 stage 2's reference folder")
    ap.add_argument('--recompute', action='store_true', help='compute every post.json again')
    ap.add_argument('--lilq-sizes', help="stage p6x's extracted root (the reply to the gravity rows, Section 2)")
    a = ap.parse_args(argv)
    rows, checks = assemble(a.out, a.grace, a.package5, a.package4, a.reference_dir, recompute=a.recompute,
                            lilq_sizes=a.lilq_sizes)
    print(json.dumps({k: (v.get('passed') if isinstance(v, dict) else v) for k, v in checks.items()}, indent=2))
    return 0


if __name__ == '__main__':
    sys.exit(main())
