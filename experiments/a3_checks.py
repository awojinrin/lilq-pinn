"""
Package 5, Addendum 3: checks S1 to S6, the run list and the tables (Sections 6 and 8)
=====================================================================================

- **S1** (:func:`s1`): every run flagged ``test`` ended before the safeguard,
  with its test named: ``gradient`` or ``change`` (PyTorch L-BFGS); a MINPACK or
  trf status of 1 to 4 and its message; ``converged``, ``stalled`` or
  ``optimizer_stall`` (NiL-Q); ``rule fired`` (LiL-Q).
- **S2** (:func:`s2`): for seeds 0 to 2 at item 3's network sizes, the loss
  before the first iteration equals row 0 of item 3's ``history.csv`` (same
  problem, size, seed and device; Adam then L-BFGS against item 3's L-BFGS),
  relative difference at most 1e-12.
- **S3, S4** (:func:`s3_s4`): ``a3_networks.s3_check`` on one run per problem
  (seed 0, the smallest size) and ``a3_networks.s4_check`` at every
  Poisson-Boltzmann size and the deep network's points; before any network job.
- **S5** (:func:`repeat`, :func:`s5`): one CPU configuration per method run a
  second time (Burgers, seed 0, the smallest size; into ``<out>/repeat``):
  the same exit, test and iteration count, and the loss within ``TABLE_RTOL``.
  LiL-Q's repeatability is item 3's protocol: every timed pass reaches the
  logged pass's iterate (``timing_matches``).
- **S6** (:func:`s6`): the reused LiL-Q rows of ``exits.csv`` equal the
  published rows, and their errors recomputed from the saved iterates
  (``a3_errors.recomputed_error``) are within ``TABLE_RTOL``.
- **The run list** (:func:`expected_runs`, :func:`missing`): 660 L-BFGS-type
  and 110 Levenberg-Marquardt network runs, and 40 LiL runs.
- **The tables** (:func:`tables`): per problem, for each method, device and
  size, the runs, how many ended by a test, the median time (with setup, and
  of the solver alone) and the median error at the exit.

``TABLE_RTOL`` = 5e-4: the tables print three significant figures; half a unit
of the third figure is the largest difference no reader of them can act on.
It is set by that precision alone (DECISIONS, batch 5a/5b).

Usage::

    python experiments/a3_checks.py s3s4 --out <root>
    python experiments/a3_checks.py repeat --out <root> --reference-dir <dir>
    python experiments/a3_checks.py assemble --out <root> --reference-dir <dir> --item3 <P5_3_cost> \\
        --p4-2a <P4_2_pb_inclusions> --p5-4a <P5_4_pb> [--roots <package5_a3_estimate> <package5_a3_full>]
"""

import argparse
import csv
import json
import os
import statistics
import sys
from pathlib import Path

_proj = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _proj not in sys.path:
    sys.path.insert(0, _proj)

import lilq.blas_threads  # noqa: F401  (must import before numpy)
import numpy  # noqa: F401  (before torch: the GCC module's OpenMP library, as the drivers)

from experiments import a3_errors as ae
from experiments import a3_lil as a3l
from experiments import a3_networks as a3n
from lilq.provenance import OPENMP_KINDS, require_openmp

ITEM = 'A3'
S2_RTOL = 1e-12                                     # the addendum's (S2)
TABLE_RTOL = 5e-4                                   # half a unit of the tables' third significant figure
GPU_METHODS = ('nil_n', 'nil_n_adam', 'nil_q')      # 3.2: the L-BFGS-type methods on both devices; LM on the CPU
DEVICES = ('cpu', 'cuda')
ITEM3_SIZES = {'burgers': (25, 100, 225, 400, 625), 'bl': (64, 256, 576, 1024)}   # item 3's network sizes
ITEM3_METHOD = {'nil_n': 'nil_n', 'nil_n_adam': 'nil_n', 'nil_q': 'nil_q', 'lm': 'lm'}
S2_SEEDS = (0, 1, 2)
LBFGS_TESTS = ('gradient', 'change')
NIL_Q_TESTS = ('converged', 'stalled', 'optimizer_stall')
MINPACK_STATUS = (1, 2, 3, 4)
S5_NETWORK = ('burgers', 25, 0)                     # problem, P, seed
S5_LIL = ('burgers', 36)
CHECKS_DIR = 'checks'


def _records(out_roots, kind):
    """``(name, folder, run.json)`` of each run under the roots (``a3_errors.run_folders``)."""
    return [(name, d, json.loads((d / 'run.json').read_text())) for name, d in ae.run_folders(out_roots, kind)]


def _find(out_roots, rel):
    """The folder ``rel`` under the first root that has its ``run.json`` (else under the first root)."""
    roots = ae.roots_of(out_roots)
    return next((r / rel for r in roots if (r / rel / 'run.json').exists()), roots[0] / rel)


# ---------------------------------------------------------------- S1

def _named(rec):
    """Whether a ``test`` exit names its test (S1)."""
    key, test = rec['method_key'], rec['test']
    if key in ('nil_n', 'nil_n_adam', 'lbfgs'):
        return test in LBFGS_TESTS
    if key == 'nil_q':
        return test in NIL_Q_TESTS
    if key == 'lm':
        return rec.get('lm_status') in MINPACK_STATUS and bool(test)
    if key == 'trf':
        return rec['solver_record'].get('status') in MINPACK_STATUS and bool(test)
    return key == 'lilq' and test == 'rule fired'


def s1(out_roots):
    rows, counts = [], {}
    for kind in ('networks', 'lil'):
        for name, d, rec in _records(out_roots, kind):
            counts[rec['exit']] = counts.get(rec['exit'], 0) + 1
            if rec['exit'] != 'test':
                continue
            before = rec.get('safeguard_s') is None or rec['time_s'] < rec['safeguard_s']
            named = _named(rec)
            if not (before and named):
                rows.append({'run': name, 'test': rec['test'],
                             'time_s': rec['time_s'], 'before_safeguard': before, 'named': named})
    return {'exits': counts, 'failing': rows, 'passed': not rows}


# ---------------------------------------------------------------- S2

def _item3_row0(item3_dir, bench, P, method, seed, device):
    path = Path(item3_dir) / 'networks' / f'{bench}_P{P}' / f'{ITEM3_METHOD[method]}_s{seed}_{device}' / 'history.csv'
    if not path.exists():
        return None
    with open(path, newline='') as fh:
        return float(next(csv.DictReader(fh))['loss'])


def s2(out_roots, item3_dir):
    rows = []
    for name, d, rec in _records(out_roots, 'networks'):
        bench, P, seed = rec['benchmark'], rec['P'], rec['seed']
        if rec['deep'] or seed not in S2_SEEDS or P not in ITEM3_SIZES.get(bench, ()):
            continue
        ref = _item3_row0(item3_dir, bench, P, rec['method_key'], seed, rec['device'])
        start = rec['start_loss']
        rel = None if ref is None or start is None else abs(start - ref) / abs(ref)
        rows.append({'run': name, 'start_loss': start, 'item3_row0': ref,
                     'rel_diff': rel, 'passed': rel is not None and rel <= S2_RTOL})
    return {'rows': rows, 'n': len(rows), 'worst_rel_diff': max((r['rel_diff'] for r in rows
                                                                  if r['rel_diff'] is not None), default=None),
            'tolerance': S2_RTOL, 'passed': bool(rows) and all(r['passed'] for r in rows)}


# ---------------------------------------------------------------- S3, S4

def s3_s4(out_root):
    """S3 at one run per problem and S4 at every Poisson-Boltzmann size; written to checks/s3_s4.json."""
    s3 = [a3n.s3_check(bench, a3n.SIZES[bench][0], 0) for bench in sorted(a3n.SIZES)]
    s4 = [a3n.s4_check(P) for P in a3n.SIZES['pb']] + [a3n.s4_check(a3n.DEEP_P, deep=True)]
    out = {'S3': {'runs': s3, 'passed': all(r['passed'] for r in s3)},
           'S4': {'sizes': s4, 'passed': all(r['passed'] for r in s4)}}
    d = Path(out_root) / ITEM / CHECKS_DIR
    d.mkdir(parents=True, exist_ok=True)
    (d / 's3_s4.json').write_text(json.dumps(out, indent=2))
    return out


# ---------------------------------------------------------------- S5

def repeat(out_root, reference_dir, methods=a3n.METHODS, lil_methods=('trf', 'lbfgs')):
    """S5's second runs, into ``<out>/repeat`` (the first ones are the addendum's own)."""
    bench, P, seed = S5_NETWORK
    root = Path(out_root) / 'repeat'
    for method in methods:
        a3n.run(bench, P, method, seed, root, reference_dir)
    for method in lil_methods:
        a3l.run(S5_LIL[0], S5_LIL[1], method, root, reference_dir)


def _same(first, second):
    rel = abs(first['exit_loss'] - second['exit_loss']) / abs(first['exit_loss'])
    same = (first['exit'], first['test'], first['iterations']) == (second['exit'], second['test'], second['iterations'])
    return {'exit': [first['exit'], second['exit']], 'test': [first['test'], second['test']],
            'iterations': [first['iterations'], second['iterations']], 'loss_rel_diff': rel,
            'passed': bool(same and rel <= TABLE_RTOL)}


def s5(out_roots, methods=a3n.METHODS, lil_methods=('trf', 'lbfgs')):
    """Each first run is looked for under every root (the stages), its repeat under every root's ``repeat``."""
    bench, P, seed = S5_NETWORK
    rows = {}
    repeats = [r / 'repeat' for r in ae.roots_of(out_roots)]
    rels = [(f'networks {m}', a3n.run_dir_of('', bench, P, m, seed, 'cpu').as_posix()) for m in methods]
    rels += [(f'lil {m}', a3l.run_dir_of('', *S5_LIL, m).as_posix()) for m in lil_methods]
    pairs = [(name, _find(out_roots, rel), _find(repeats, rel)) for name, rel in rels]
    for name, a, b in pairs:
        if not (a / 'run.json').exists() or not (b / 'run.json').exists():
            rows[name] = {'passed': False, 'missing': [str(p) for p in (a, b) if not (p / 'run.json').exists()]}
            continue
        rows[name] = _same(json.loads((a / 'run.json').read_text()), json.loads((b / 'run.json').read_text()))
    lilq = {name: rec.get('timing_matches') for name, _, rec in _records(out_roots, 'lil') if rec['method_key'] == 'lilq'}
    rows['lil lilq (item 3 protocol: timing_matches)'] = {'runs': lilq, 'passed': all(v is True for v in lilq.values())}
    return {'pairs': rows, 'tolerance': TABLE_RTOL, 'passed': all(r['passed'] for r in rows.values())}


# ---------------------------------------------------------------- S6

def _published(row, item3_dir, pb_folders):
    """The published values a reused row copies: ``(error, solver_s, exit_loss, iterations)``."""
    P = int(row['size'])
    if row['source'].startswith('item 3'):
        rec = json.loads((Path(item3_dir) / 'lil' / f"{row['problem']}_P{P}" / 'lilq_cpu' / 'run.json').read_text())
        return rec['final_error'], rec['time_s'], rec['final_loss'], rec['iterates']
    which = 'p4_2a' if row['job'] == ae.PB_REUSED['p4_2a'][2] else 'p5_4a'
    with open(Path(pb_folders[which]) / ae.PB_REUSED[which][0], newline='') as fh:
        t, = [t for t in csv.DictReader(fh) if int(t['P']) == P and t['seed'] == row['seed']]
    return float(t['eL2']), float(t['median_time_s']), float(t['norm_N_returned']) ** 2, int(t['returned_iterate'])


def s6(exits_rows, reference_dir, item3_dir, pb_folders):
    grids, rows = ae.Grids(reference_dir), []
    for r in exits_rows:
        if not (r['source'].startswith('item 3') or r['source'].startswith('Package')):
            continue
        pub = _published(r, item3_dir, pb_folders)
        copied = (float(r['error']), float(r['solver_s']), float(r['exit_loss']), int(r['iterations'])) == pub
        e = ae.recomputed_error(r, grids, reference_dir, item3_dir, pb_folders)
        rel = abs(e - pub[0]) / abs(pub[0])
        rows.append({'row': r['source'], 'copied': copied, 'recomputed_error': e, 'published_error': pub[0],
                     'rel_diff': rel, 'passed': bool(copied and rel <= TABLE_RTOL)})
    return {'rows': rows, 'n': len(rows), 'worst_rel_diff': max((r['rel_diff'] for r in rows), default=None),
            'tolerance': TABLE_RTOL, 'passed': len(rows) == 38 and all(r['passed'] for r in rows)}


# ---------------------------------------------------------------- the run list

def expected_runs():
    """``(kind, folder relative to <out>)`` of every run Section 3 asks for."""
    out = []
    for bench, sizes in a3n.SIZES.items():
        for P, deep in [(P, False) for P in sizes] + [(a3n.DEEP_P, True)]:
            for method in a3n.METHODS:
                for device in DEVICES if method in GPU_METHODS else ('cpu',):
                    for seed in a3n.SEEDS:
                        out.append(('networks', a3n.run_dir_of('', bench, P, method, seed, device, deep).as_posix()))
    for bench, sizes in a3l.SIZES.items():
        for P in sizes:
            for method in ('trf', 'lbfgs') + (('lilq',) if P in a3l.NEW_LILQ[bench] else ()):
                out.append(('lil', a3l.run_dir_of('', bench, P, method).as_posix()))
    return out


def missing(out_roots):
    """The runs of Section 3 with no ``run.json`` under any of the roots."""
    roots = ae.roots_of(out_roots)
    return [d for _, d in expected_runs() if not any((r / d / 'run.json').exists() for r in roots)]


# ---------------------------------------------------------------- the tables

def _g3(x):
    return 'n/r' if x is None else f'{x:.3g}'


def _median(values):
    v = [float(x) for x in values if x not in ('', None)]
    return statistics.median(v) if v else None


def _size_key(size):
    return (1, 0) if size == '8x20' else (0, int(size))


def tables(exits_rows):
    """Per problem: a list of rows (method, device, size, runs, by test, other exits, medians)."""
    order = [a3n.LABELS[m] for m in a3n.METHODS] + [a3l.LABELS[m] for m in ('lilq', 'trf', 'lbfgs')]
    groups = {}
    for r in exits_rows:
        groups.setdefault((r['problem'], r['method'], r['device'], r['size']), []).append(r)
    out = {}
    for (problem, method, device, size), rs in sorted(
            groups.items(), key=lambda kv: (kv[0][0], order.index(kv[0][1]) if kv[0][1] in order else 99,
                                            kv[0][2], _size_key(kv[0][3]))):
        others = {}
        for r in rs:
            if r['exit'] != 'test':
                others[r['exit']] = others.get(r['exit'], 0) + 1
        out.setdefault(problem, []).append({
            'method': method, 'device': device, 'size': size, 'runs': len(rs),
            'by_test': sum(r['exit'] == 'test' for r in rs), 'other_exits': others,
            'median_time_s': _median(r['time_s'] for r in rs), 'median_solver_s': _median(r['solver_s'] for r in rs),
            'median_error': _median(r['error'] for r in rs)})
    return out


TITLES = {'burgers': 'Burgers', 'bl': 'Buckley-Leverett, viscous', 'pb': 'Poisson-Boltzmann with inclusions'}


def tables_markdown(tabs):
    lines = []
    for problem in ('burgers', 'bl', 'pb'):
        if problem not in tabs:
            continue
        lines += [f'### {TITLES[problem]}', '',
                  '| Method | Device | Size | Runs | Ended by a test | Other exits | Median time (s) | '
                  'Median solver time (s) | Median error |', '|---|---|---|---|---|---|---|---|---|']
        for t in tabs[problem]:
            other = ', '.join(f'{k} {v}' for k, v in sorted(t['other_exits'].items())) or '-'
            lines.append(f"| {t['method']} | {t['device']} | {t['size']} | {t['runs']} | {t['by_test']} | {other} | "
                         f"{_g3(t['median_time_s'])} | {_g3(t['median_solver_s'])} | {_g3(t['median_error'])} |")
        lines.append('')
    lines.append('Times: with setup (and pretraining and Adam, networks) and of the solver alone; medians over the '
                 'seeds. n/r: not recorded (Packages 4 and 5 timed the solves to the rule, not the setup).')
    return '\n'.join(lines) + '\n'


# ---------------------------------------------------------------- assembly

def assemble(out_root, reference_dir, item3_dir, pb_folders, roots=None):
    """exits.csv, the tables and checks.json under ``<out>/A3``, from the runs under ``roots`` (the stages'
    results folders; by default ``out_root`` alone)."""
    roots = ae.roots_of(roots if roots is not None else out_root)
    grids = ae.Grids(reference_dir)
    rows = ae.run_rows(roots, grids) + ae.item3_rows(item3_dir, reference_dir) + \
        ae.pb_rows(pb_folders['p4_2a'], 'p4_2a') + ae.pb_rows(pb_folders['p5_4a'], 'p5_4a')
    a3 = Path(out_root) / ITEM
    ae.write_exits(a3 / ae.EXITS_FILE, rows)
    exits = ae.read_exits(a3 / ae.EXITS_FILE)
    tabs = tables(exits)
    (a3 / 'tables.md').write_text(tables_markdown(tabs), encoding='utf-8')
    (a3 / 'tables.json').write_text(json.dumps(tabs, indent=2))
    s34 = next((p for p in (r / ITEM / CHECKS_DIR / 's3_s4.json' for r in roots) if p.exists()), None)
    checks = {'S1': s1(roots), 'S2': s2(roots, item3_dir),
              'S3_S4': json.loads(s34.read_text()) if s34 else {'passed': False, 'missing': 'checks/s3_s4.json'},
              'S5': s5(roots), 'S6': s6(exits, reference_dir, item3_dir, pb_folders),
              'missing_runs': missing(roots), 'roots': [str(r) for r in roots]}
    (a3 / CHECKS_DIR).mkdir(parents=True, exist_ok=True)
    (a3 / CHECKS_DIR / 'checks.json').write_text(json.dumps(checks, indent=2, default=str))
    return checks


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('s3s4')
    s.add_argument('--out', required=True)
    r = sub.add_parser('repeat')
    r.add_argument('--out', required=True)
    r.add_argument('--reference-dir', required=True)
    for p in (s, r):
        p.add_argument('--require-openmp', choices=OPENMP_KINDS,
                       help="stop before any run unless the process loaded this OpenMP library ('module' on Grace)")
    a_ = sub.add_parser('assemble')
    a_.add_argument('--out', required=True)
    a_.add_argument('--reference-dir', required=True)
    a_.add_argument('--item3', required=True)
    a_.add_argument('--p4-2a', required=True)
    a_.add_argument('--p5-4a', required=True)
    a_.add_argument('--roots', nargs='+', help="the stages' results folders (default: --out)")
    a = ap.parse_args(argv)
    if getattr(a, 'require_openmp', None):
        require_openmp(a.require_openmp)                     # before any run or record
    if a.cmd == 's3s4':
        out = s3_s4(a.out)
        print(json.dumps({k: v['passed'] for k, v in out.items()}))
        if not all(v['passed'] for v in out.values()):      # Section 7: a check that fails stops the work
            raise SystemExit(1)
    elif a.cmd == 'repeat':
        repeat(a.out, a.reference_dir)
    else:
        checks = assemble(a.out, a.reference_dir, a.item3, {'p4_2a': a.p4_2a, 'p5_4a': a.p5_4a}, a.roots)
        print(json.dumps({k: (v['passed'] if isinstance(v, dict) else len(v)) for k, v in checks.items()}))


if __name__ == '__main__':
    main()
