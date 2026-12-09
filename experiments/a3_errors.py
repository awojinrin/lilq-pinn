"""
Package 5, Addendum 3: the errors at the exits, and ``exits.csv`` (Sections 4 and 8)
====================================================================================

The separate script of Section 4: no run computes its error; this script
computes it afterwards from each run's saved solution on the test grid
(``solution.npz``, :mod:`experiments.a3_grid`), and writes ``exits.csv``, one
row per run, with Section 8's columns and two more: ``source`` (the run's
folder, or the reused table) and ``note``.

**Rows.**
- The runs of this addendum: every ``run.json`` under ``<out>/A3/networks``
  and ``<out>/A3/lil``.
- The reused LiL-Q rows (3.1), when their folders are given:
  item 3's (``P5_3_cost/lil/<bench>_P<P>/lilq_cpu``: Burgers, and
  Buckley-Leverett at P = 64 to 1,024), Package 4 item 2a's
  (``P4_2_pb_inclusions/lilq``, p = 10 to 30, seeds 0 to 2) and Package 5 item
  4a's (``P5_4_pb``, p = 34, 38, 42). They are the published rows (check S6:
  "the LiL-Q rows equal those of items 2 and 3"): times, iterations, losses
  and errors as published. Check S6 also recomputes their errors from the
  saved returned iterates (:func:`recomputed_error`). Packages 4 and 5 (4a)
  timed the solves to the rule only, not the system's construction: their
  ``time_s`` (time with setup) is empty and ``solver_s`` holds the published
  median time.

Usage::

    python experiments/a3_errors.py --out <root> --reference-dir <dir> \\
        [--item3 <.../P5_3_cost>] [--p4-2a <.../P4_2_pb_inclusions>] [--p5-4a <.../P5_4_pb>]
"""

import argparse
import csv
import json
import os
import sys
from pathlib import Path

_proj = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _proj not in sys.path:
    sys.path.insert(0, _proj)

import lilq.blas_threads  # noqa: F401  (must import before numpy)
import numpy as np

from experiments import a3_grid

ITEM = 'A3'
EXITS_FILE = 'exits.csv'
COLUMNS = ('problem', 'method', 'solver', 'size', 'n_params', 'n_points', 'seed', 'device', 'exit', 'test',
           'iterations', 'evaluations', 'time_s', 'solver_s', 'exit_loss', 'error', 'job', 'commit', 'source',
           'note')
LILQ = 'LiL-Q'
LILQ_SOLVER = 'Algorithm 1 (rule: tau_chi 0.1, tau_r 0.01, n_s 2)'
PB_REUSED = {'p4_2a': ('lilq/terminal.csv', 'lilq', 'Package 4 item 2a (P4_2_pb_inclusions/lilq)'),
             'p5_4a': ('terminal_4a.csv', 'lilq', 'Package 5 item 4a (P5_4_pb/lilq)')}


class Grids:
    """One :class:`a3_grid.Grid` per problem, built on first use."""

    def __init__(self, reference_dir):
        self.reference_dir, self._g = reference_dir, {}

    def __getitem__(self, bench):
        if bench not in self._g:
            self._g[bench] = a3_grid.Grid(bench, self.reference_dir)
        return self._g[bench]


def _job(rec):
    job = rec.get('slurm_job_id') or ''
    return f"{job} ({rec['tag']})" if job and rec.get('tag') else job


def roots_of(out_roots):
    """One results root (the addendum's stages each have one) or several, as a list of paths."""
    return [Path(out_roots)] if isinstance(out_roots, (str, Path)) else [Path(r) for r in out_roots]


def run_folders(out_roots, kind):
    """``(name, folder)`` of every ``run.json`` under ``<root>/A3/<kind>`` of each root. ``name`` is
    ``<root's folder name>/<path under the root>``: the stage a run came from. A run present under two
    roots raises (a stage must not repeat another's run)."""
    out, seen = [], {}
    for root in roots_of(out_roots):
        for rj in sorted((root / ITEM / kind).glob('*/*/run.json')):
            rel = rj.parent.relative_to(root).as_posix()
            if rel in seen:
                raise ValueError(f'{rel} is under two roots: {seen[rel]} and {root}')
            seen[rel] = root
            out.append((f'{root.name}/{rel}', rj.parent))
    return out


def run_rows(out_roots, grids):
    """A row per ``run.json`` of this addendum (one root, or the stages' roots); the error from its
    ``solution.npz``. ``source``: the run's folder as ``<root's folder name>/A3/...``."""
    rows = []
    for kind in ('networks', 'lil'):
        for name, d in run_folders(out_roots, kind):
            rec = json.loads((d / 'run.json').read_text())
            note = ''
            if (d / a3_grid.SOLUTION_FILE).exists():
                u, bench = a3_grid.load_solution(d)
                if bench != rec['benchmark']:
                    raise ValueError(f'{d}: solution of {bench}, run of {rec["benchmark"]}')
                error = grids[bench].error(u)
            else:
                error, note = None, 'no solution.npz'
            rows.append({
                'problem': rec['benchmark'], 'method': rec['method'], 'solver': rec['solver'],
                'size': rec['size'], 'n_params': rec['n_params'], 'n_points': rec['n_points'],
                'seed': rec['seed'], 'device': rec['device'], 'exit': rec['exit'], 'test': rec['test'],
                'iterations': rec['iterations'], 'evaluations': rec['evaluations'], 'time_s': rec['time_s'],
                'solver_s': rec['solver_s'], 'exit_loss': rec['exit_loss'], 'error': error, 'job': _job(rec),
                'commit': rec.get('commit'), 'source': name, 'note': note})
    return rows


def item3_rows(item3_dir, reference_dir, benches=('burgers', 'bl')):
    """Item 3's LiL-Q runs (``lilq_cpu``), as published (``run.json``); the point count from the system."""
    from experiments import p5_3_lil as p53
    rows = []
    for bench in benches:
        for P in p53.SIZES[bench]:
            d = Path(item3_dir) / 'lil' / f'{bench}_P{P}' / 'lilq_cpu'
            if not (d / 'run.json').exists():
                continue
            rec = json.loads((d / 'run.json').read_text())
            prob = p53.Problem(bench, P, reference_dir)
            fired = rec['rule_step'] is not None
            rows.append({
                'problem': bench, 'method': LILQ, 'solver': LILQ_SOLVER, 'size': str(P), 'n_params': P,
                'n_points': int(prob.residual(prob.beta0).size), 'seed': None, 'device': 'cpu',
                'exit': 'test' if fired else 'limit', 'test': 'rule fired' if fired else 'K_max',
                'iterations': rec['iterates'], 'evaluations': rec['iterates'],
                'time_s': rec['setup_s'] + rec['time_s'], 'solver_s': rec['time_s'], 'exit_loss': rec['final_loss'],
                'error': rec['final_error'], 'job': _job(rec),
                'commit': rec.get('commit'), 'source': f'item 3 (P5_3_cost/lil/{bench}_P{P}/lilq_cpu)',
                'note': 'time: item 3 protocol (median of three timed passes) plus its setup'})
    return rows


def pb_rows(folder, which):
    """Package 4 item 2a's or Package 5 item 4a's LiL-Q rows on Poisson-Boltzmann (``which``: ``PB_REUSED``),
    as published (the terminal table; the commit from each run's ``run.json``)."""
    table, runs, label = PB_REUSED[which]
    rows = []
    with open(Path(folder) / table, newline='') as fh:
        for t in csv.DictReader(fh):
            p, seed, P = int(t['p']), int(t['seed']), int(t['P'])
            d = Path(folder) / runs / f'p{p}_seed{seed}'
            rec = json.loads((d / 'run.json').read_text())
            fired = t['rule_step'] not in ('', 'None')
            k = int(t['returned_iterate'])
            note = f"published median time of {t['timed_solves']} timed solves; setup not timed"
            if t.get('timing_matches_logged') not in ('True', True):
                note += '; the timed passes took a different number of solves from the logged run'
            rows.append({
                'problem': 'pb', 'method': LILQ, 'solver': LILQ_SOLVER, 'size': str(P), 'n_params': P,
                'n_points': int(t['N']), 'seed': seed, 'device': 'cpu',
                'exit': 'test' if fired else 'limit', 'test': 'rule fired' if fired else 'K_max',
                'iterations': k, 'evaluations': k, 'time_s': None, 'solver_s': float(t['median_time_s']),
                'exit_loss': float(t['norm_N_returned']) ** 2,
                'error': float(t['eL2']), 'job': label,
                'commit': rec.get('commit'), 'source': f'{label}: p{p}_seed{seed}', 'note': note})
    return rows


def recomputed_error(row, grids, reference_dir, item3_dir=None, pb_folders=None):
    """A reused LiL-Q row's error recomputed from its saved returned iterate by this addendum's route
    (:class:`a3_grid.Grid`), for check S6. ``pb_folders``: ``{'p4_2a': folder, 'p5_4a': folder}``."""
    from experiments import p5_3_lil as p53
    P = int(row['size'])
    if row['problem'] in ('burgers', 'bl'):
        prob = p53.Problem(row['problem'], P, reference_dir)
        beta = np.load(Path(item3_dir) / 'lil' / f"{row['problem']}_P{P}" / 'lilq_cpu' / 'beta.npy')
        return grids[row['problem']].error(prob.values(beta))
    from problems.poisson_boltzmann import Norms
    p = int(round(P ** 0.5))
    which = 'p4_2a' if row['job'] == PB_REUSED['p4_2a'][2] else 'p5_4a'
    d = Path(pb_folders[which]) / PB_REUSED[which][1] / f"p{p}_seed{row['seed']}"
    return grids['pb'].error(Norms().values(np.load(d / 'beta_returned.npy'), p))


def write_exits(path, rows, columns=COLUMNS):
    """``columns``: Addendum 3's by default (Package 6, item 6 passes its own)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=columns, lineterminator='\n')
        w.writeheader()
        for r in rows:
            w.writerow({k: ('' if r.get(k) is None else repr(r[k]) if isinstance(r[k], float) else r[k])
                        for k in columns})
    return path


def read_exits(path):
    with open(path, newline='') as fh:
        return list(csv.DictReader(fh))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', required=True, help='the root holding A3/')
    ap.add_argument('--reference-dir', required=True)
    ap.add_argument('--item3', help="item 3's P5_3_cost folder")
    ap.add_argument('--p4-2a', help="Package 4's P4_2_pb_inclusions folder")
    ap.add_argument('--p5-4a', help="Package 5's P5_4_pb folder")
    a = ap.parse_args(argv)
    grids = Grids(a.reference_dir)
    rows = run_rows(a.out, grids)
    if a.item3:
        rows += item3_rows(a.item3, a.reference_dir)
    for which in ('p4_2a', 'p5_4a'):
        if getattr(a, which):
            rows += pb_rows(getattr(a, which), which)
    path = write_exits(Path(a.out) / ITEM / EXITS_FILE, rows)
    print(json.dumps({'exits': str(path), 'rows': len(rows)}))


if __name__ == '__main__':
    main()
