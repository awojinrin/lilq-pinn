"""
Package 6, items 1 to 5 (and Addendum 1): the results folder, from Grace's tarball
==================================================================================

Assembles ``package6_results/`` in the layout of the advisor's instructions of 7 December 2026
(Section 2: one folder per item), from the extracted ``results/package6.tar.gz`` of the report job.
The helpers every package's assembly shares are in ``assemble_common.py``.

- **The run folders, as Grace wrote them** at the runs' commit (``COMMIT``): ``P6_1_bratu_type/``
  (item 1 and Addendum 1's square collocation), ``P6_2_bl_gravity30/`` (item 2), ``P6_3_estimate/``
  (item 3), ``P6_4_ladders/`` (item 4), ``P6_5_reuse/`` (item 5), ``P6_checks/`` (K1 to K3),
  ``provenance/`` (every job's record), ``slurm_logs/``, ``sacct.txt``, ``su_per_job.csv``,
  ``report_log.txt``.
- **The comparisons with the advisor's values.** The cluster had none of his files, so the assembly
  reruns the five summaries on Grace's files with them (``compare_expected.csv`` and the like). The
  summaries also rewrite Grace's tables: those stay Grace's, and the assembly stops if a number
  differs by more than ``TABLE_RTOL`` (relative), but for the columns of delta_P, whose round-off is
  recorded (``table_rerun_differences.json``). Grace's JSON summaries are checked the same way on
  the keys they share with the rerun; the rerun's (which add the comparisons) are kept.
- **Item 2's summary** was stopped on Grace by the report job's 5-minute limit (its delta_X least
  squares take about half an hour), so its tables (``terminal.csv``, ``references.json``) are this
  assembly's, from Grace's run records (the user's decision, 8 December 2026).
- **Addendum 1.** Its ``expected_square_bratu_type.json`` was not in the advisor's folder; the
  comparison uses the addendum's printed table, transcribed (``--expected-square``), and says so.
- **The checks** (``checks.json``): K1 and K2 as Grace ran them; K3's three rows compared here with
  ``expected_estimate.json`` (Grace recorded ours without his values; ``P6_checks/k3_compared.json``),
  with Grace's linear half; K4 from item 4's ladders. Section 9: only K1 to K3 stop the package.
- **The reference norms** (``reference_norms.json``; Section 2 asks every norm absolute, with the
  reference's): for items 1, 2 and 5, whose tables give relative errors, from the objects the runs
  measured with; item 4's from its own records; item 3's records carry them.
- **The records:** ``su.csv`` (every job at Grace's rates, the report job from ``--sacct-extra``),
  ``hardware.json``, ``environment.txt``, ``DECISIONS_package6.md``, ``provenance.json`` (the
  commits, and the SHA-256 of the advisor's files, which are not copied).

Refuses a Grace tree whose commit is not an ancestor of this checkout's HEAD. Can be run again: it
rewrites what it writes.

Usage::

    python experiments/p6_assemble.py --grace <extracted>/package6 --out ../package6_results \\
        --package5 <package5> --reference-dir <package2_stage2>/reference \\
        --advisor <send_to_gbenga> --expected-square <transcribed table> [--sacct-extra <file>]
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from experiments.assemble_common import (blas_line, cell_diff, compare_tables, copy_grace,  # noqa: E402
                                         decisions, extra_rows, job_table, log_start, modules, preflight_lines,
                                         read_json, runs_and_head, su_rows, tables, write_lf, write_provenance,
                                         write_su)

ITEMS = ('P6_1_bratu_type', 'P6_2_bl_gravity30', 'P6_3_estimate', 'P6_4_ladders', 'P6_5_reuse', 'P6_checks')
GRACE_FOLDERS = ITEMS + ('provenance', 'slurm_logs')
GRACE_FILES = ('COMMIT', 'sacct.txt', 'su_per_job.csv', 'report_log.txt')
TIMED = ('provenance/timed_a', 'provenance/timed_b')    # the two whole-node jobs: every clean timing
TABLE_RTOL = 1e-8
ROUNDOFF = (lambda name: 'delta' in name)               # delta_P (delta_L2, delta_X, ...) and the ratios to it
RECORD = 'table_rerun_differences.json'
K3_COMPARED = 'P6_checks/k3_compared.json'


def _flat(obj, path=''):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from _flat(v, f'{path}/{k}')
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from _flat(v, f'{path}[{i}]')
    else:
        yield path, obj


def json_files(out, folders):
    """Every JSON under ``folders`` of ``out`` outside the run folders' records: its bytes, by path."""
    return {p: p.read_bytes() for d in folders for p in (Path(out) / d).glob('*.json')}


def compare_json(before, rtol):
    """Grace's JSON summaries against the rerun's: every key of Grace's is in the rerun's, and every
    value within ``rtol`` but delta_P's (round-off, returned). The rerun's are kept (they add the
    comparisons with the advisor's files). Exits otherwise. Returns ({file key: difference}, worst)."""
    recorded, worst, worst_at = {}, 0.0, None
    for path, grace_bytes in before.items():
        old, new = dict(_flat(json.loads(grace_bytes))), dict(_flat(json.loads(path.read_text())))
        missing = sorted(set(old) - set(new))
        if missing:
            sys.exit(f'{path}: the rerun lacks keys of Grace\'s summary: {missing[:5]}')
        for k, v in old.items():
            d = cell_diff(str(v), str(new[k]))
            if ROUNDOFF(k):
                recorded[f'{path.parent.name}/{path.name} {k}'] = d
            elif d > worst:
                worst, worst_at = d, f'{path.name} {k}'
    if worst > rtol:
        sys.exit(f"a rerun summary differs from Grace's by {worst:.1e} relative ({worst_at})")
    return recorded, worst


def lf_json(out, folders):
    """The JSON files the summaries wrote (``Path.write_text``: CRLF on Windows) with LF endings."""
    for d in folders:
        for p in (Path(out) / d).glob('*.json'):
            b = p.read_bytes()
            if b'\r\n' in b:
                p.write_bytes(b.replace(b'\r\n', b'\n'))


def rerun_summaries(out, package5, reference_dir, advisor, expected_square, log):
    """The five summaries with the advisor's files; Grace's tables must hold. Item 2's tables are new
    (its summary did not finish on Grace)."""
    import experiments.p6_1_bratu_type as item1
    import experiments.p6_2_bl_gravity30 as item2
    import experiments.p6_3_estimate as item3
    import experiments.p6_4_ladders as item4
    import experiments.p6_5_reuse as item5
    out, advisor = Path(out), Path(advisor)
    before, before_json = tables(out, ITEMS), json_files(out, ITEMS)
    had_item2 = (out / item2.ITEM / 'terminal.csv').exists()
    item1.summarize(out, expected=advisor / 'expected_bratu_type.json', expected_square=expected_square)
    log.append('item 1: summarized with expected_bratu_type.json and, for Addendum 1, the transcribed table '
               f'{Path(expected_square).name} (the advisor\'s expected_square_bratu_type.json was not in his folder)')
    item2.summarize(out, package5, reference_dir, expected=advisor / 'expected_bl_gravity30.json')
    log.append('item 2: summarized here' + ('' if had_item2 else
               " (Grace's summary was stopped by the report job's 5-minute limit: terminal.csv and "
               "references.json are this assembly's, from Grace's run records)"))
    item3.summarize(out, advisor / 'expected_estimate.json')
    item4.summarize(out, advisor)
    item5.summarize(out, advisor)
    lf_json(out, ITEMS)
    new = sorted(str(p.relative_to(out)).replace('\\', '/')
                 for d in ITEMS for p in (out / d).glob('*.*') if p.suffix in ('.csv', '.json')
                 and p not in before and p not in before_json)
    _, recorded = compare_tables(before, log, TABLE_RTOL, ROUNDOFF, RECORD)
    json_recorded, json_worst = compare_json(before_json, TABLE_RTOL)
    log.append(f"JSON summaries: Grace's {len(before_json)} files hold in the rerun within {json_worst:.0e} relative "
               "(but delta_P's round-off); the rerun's kept, with the comparisons")
    log.append('written at the assembly: ' + ', '.join(new))
    write_lf(out / RECORD, json.dumps({
        'note': ("The summaries rerun at the assembly (with the advisor's files) recompute delta_P, a least-squares "
                 "projection (gelsy and gelsd, rcond = eps), on this machine. Every other number equals Grace's to "
                 f"{TABLE_RTOL:g} relative; delta_P and the ratios to it differ by the round-off below. The CSV "
                 "tables are Grace's. Item 2 has no Grace tables to compare (its summary did not finish there)."),
        'largest_relative_difference_grace_vs_assembly': {f'{t} {c}': d for (t, c), d in sorted(recorded.items())},
        'json_summaries': {k: d for k, d in sorted(json_recorded.items()) if d > 0}}, indent=2) + '\n')


def checks(out, advisor, log):
    """K1 to K4 (Section 9). K3's rows are compared here; Grace's k3.json is kept as it wrote it."""
    from experiments.p6_checks import K3_RTOL, k3_compare
    out = Path(out)
    k1, k2 = read_json(out / 'P6_checks/k1_lil.json'), read_json(out / 'P6_checks/k2.json')
    k3 = read_json(out / 'P6_checks/k3.json')
    rows = k3_compare(k3['rows'], read_json(Path(advisor) / 'expected_estimate.json'))
    k3_ok = all(r['passed'] for r in rows) and k3['linear']['passed']
    write_lf(out / K3_COMPARED, json.dumps({
        'check': 'K3', 'rtol': K3_RTOL, 'rows': rows, 'rows_compared': True, 'linear': k3['linear'],
        'passed': k3_ok, 'note': ("Grace's k3.json with the advisor's values of expected_estimate.json filled in at "
                                  'the assembly (Grace had not his file); the rows and the linear half are Grace\'s.')},
        indent=2) + '\n')
    k4 = read_json(out / 'P6_4_ladders/summary.json')
    failed = sorted(k for k, v in k4['K4'].items() if not v['passed'])
    summary = {'K1': k1['passed'], 'K2': k2['passed'], 'K3': k3_ok, 'K4': k4['K4_passed']}
    write_lf(out / 'checks.json', json.dumps({
        **summary,
        'K4_ladders': {k: {'max_rel_diff': v['max_rel_diff'], 'rtol': v['rtol'], 'passed': v['passed']}
                       for k, v in sorted(k4['K4'].items())},
        'K3_rows': {r['row']: {c: v['relative_difference'] for c, v in r['columns'].items()} for r in rows},
        'note': ('K1 and K2 as Grace ran them (P6_checks/k1_lil.json, k2.json); K3 compared at the assembly '
                 f'({K3_COMPARED}); K4 from P6_4_ladders/summary.json. Section 9: only K1 to K3 stop the package; '
                 'K4 is reported.')}, indent=2) + '\n')
    log.append('checks.json: ' + ', '.join(f"{k} {({True: 'passed', False: 'FAILED', None: 'no verdict'})[v]}"
                                           for k, v in summary.items())
               + (f" (K4 fails on {', '.join(failed)})" if failed else ''))
    return summary


def reference_norms(out, package5, reference_dir, log):
    """The norm of each reference (Section 2: every norm as an absolute number with the reference's), for
    the tables that give relative errors only: items 1, 2 and 5 from the objects their runs measured with;
    item 4 from its own records (absolute error over relative, level 0). Item 3's records carry them."""
    import csv
    import numpy as np
    import experiments.p5_1_weights as p51
    import experiments.p6_1_bratu_type as item1
    import experiments.p6_2_bl_gravity30 as item2
    import experiments.p6_5_reuse as item5
    out = Path(out)
    n1 = item1.Norms()
    rec = {'note': ("Relative error = absolute error / the reference's norm below, in the same norm. The quadrature "
                    "norms (H2, H^{2,1}, L2 on the Gauss-Legendre rule of the norm of X) use weights that sum to 1 "
                    "over the domain; the grid L2 is the Euclidean norm over the 201 x 201 test grid, as the tables' "
                    "grid errors. Item 3's records (P6_3_estimate/*/*.json) give reference_norm per estimate."),
           'item1_bratu_type': {'H2': n1.h2.den, 'L2_quadrature': n1.l2.den,
                                'L2_grid_euclidean': float(np.linalg.norm(n1.grid[1]))}}
    item2_norms = {}
    for family in ('bl_sine_gravity30', 'bl_sine_viscous'):
        case = p51.bl_parts(family)[1]
        ctx = item2.context(family, out, package5, reference_dir)
        item2_norms[case] = {'H21': ctx.xnorm.den, 'p_ref': ctx.p_ref,
                             'L2_grid_euclidean': float(np.linalg.norm(ctx.l2_ref[1]))}
    rec['item2_buckley_leverett'] = item2_norms
    item4 = {}
    for path in sorted((out / 'P6_4_ladders').glob('*/levels.csv')):
        with open(path, newline='') as fh:
            row = next(csv.DictReader(fh))
        item4[path.parent.name] = {k[len('error_relative'):].lstrip('_') or 'X': float(row['error' + k[len('error_relative'):]])
                                   / float(row[k]) for k in row if k.startswith('error_relative') and float(row[k]) != 0}
    rec['item4_ladders_from_level0'] = item4
    item5_norms = []
    for problem in ('pb', 'bratu_type', 'bl'):
        for block, name, cfg, *_ in item5.cases(problem, out):
            item5_norms.append({'problem': problem, 'block': block, 'data': name, 'reference_norm': cfg.reference_norm()})
    rec['item5_reuse'] = item5_norms
    write_lf(out / 'reference_norms.json', json.dumps(rec, indent=2, default=float) + '\n')
    log.append(f"reference_norms.json: items 1, 2, 4 and 5 ({len(item5_norms)} item 5 data sets)")
    return rec


def hardware(out, extra):
    out = Path(out)
    timed = {}
    for t in TIMED:
        c = read_json(out / t / 'hardware.json')
        s = c['scheduler']
        timed[t] = {'job': s['SLURM_JOB_ID'], 'name': s['SLURM_JOB_NAME'], 'node': c['cpu']['hostname'],
                    'cpu': c['cpu'], 'partition': s['SLURM_JOB_PARTITION'], 'record': f'{t}/hardware.json'}
    return {'cluster': 'Grace (TAMU HPRC)',
            'cpu_source': ("Every clean timing ran in the two whole-node jobs: timed-a (items 1 and 2, Addendum 1's "
                           'square collocation beside item 1 in the same job, item 3) and timed-b (item 4). Both '
                           'nodes are of the same model. The other jobs (24 cores and 96 GB of a shared node, or a '
                           'whole node for the Beltrami step) ran no timings; their nodes are in jobs.'),
            'timed_jobs': timed, 'jobs': job_table(out, extra), 'gpu': None}


def environment(out, runs_commit):
    captured = read_json(Path(out) / TIMED[0] / 'hardware.json')
    return '\n'.join([
        "Package 6's software environment (items 1 to 5), from its jobs' own logs (the preflight's) and the "
        "timed jobs' records.",
        f'Code: commit {runs_commit} (the bundle, under the source lock of every job).',
        f'Modules (scripts/cluster/env.sh): {modules()}; the venv $SCRATCH/lilq-run/venv first on PYTHONPATH,',
        '  with sympy 1.14.0 installed into it for this package (the module brings 1.13.3, which the venv\'s',
        '  copy shadows; the preflight checks the version).',
        blas_line(captured, f'{TIMED[0]}/hardware.json', 'the timed-a job'),
        'OpenMP: every driver loaded the GCC module\'s libgomp (each job log, "OpenMP library: module").',
        'Threads: OMP, OpenBLAS and MKL set to the cores the job holds (48 for the whole-node jobs, 24 for the',
        '  others; each job log\'s second line).',
        '',
        'The preflight log (slurm_logs/lilq-p6-preflight.*.out):',
        *('  ' + l for l in preflight_lines(out, 'lilq-p6-preflight.*.out')),
        '',
        "The full record (numpy's and scipy's build configuration, the BLAS thread pools, the packages),",
        'written in every job: provenance/<job>/environment.txt.',
        ''])


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def assemble(grace, out, package5, reference_dir, advisor, expected_square, sacct_extra=None):
    grace, out, advisor = Path(grace), Path(out), Path(advisor)
    runs, head = runs_and_head(grace)
    out.mkdir(parents=True, exist_ok=True)
    log = log_start(6, grace, runs, head)
    copy_grace(grace, out, GRACE_FOLDERS, GRACE_FILES, log)
    rerun_summaries(out, package5, reference_dir, advisor, expected_square, log)
    summary = checks(out, advisor, log)
    reference_norms(out, package5, reference_dir, log)
    rows, total, cols = su_rows(out, sacct_extra)
    write_su(out, rows, cols)
    log.append(f"su.csv: {len(rows)} jobs, {total:.1f} SU charged at Grace's rates"
               + ('' if sacct_extra else "; the report job is not in it (it ran after its tarball's table: "
                                         'pass its sacct line with --sacct-extra)'))
    write_lf(out / 'hardware.json', json.dumps(hardware(out, extra_rows(out, rows)), indent=2) + '\n')
    write_lf(out / 'environment.txt', environment(out, runs['commit']))
    write_lf(out / 'DECISIONS_package6.md', decisions(6))
    advisor_files = sorted(p.name for p in advisor.glob('expected_*'))
    write_provenance(out, runs, head, (
        "Every run and log is Grace's, at the runs' commit, and so are the tables of items 1, 3, 4 and 5. The "
        "comparisons with the advisor's files, item 2's tables (its summary did not finish on Grace), K3's "
        "comparison and checks.json are written at the assembly on Grace's files."), log,
        advisor_files={name: sha256(advisor / name) for name in advisor_files},
        addendum1_expected={'file': Path(expected_square).name, 'sha256': sha256(expected_square),
                            'note': ("The addendum's printed table, transcribed: its expected_square_bratu_type.json "
                                     "was not in the advisor's folder.")})
    write_lf(out / 'assembly_log.txt', '\n'.join(log) + '\n')
    print('\n'.join(log))
    return summary, total


def main(argv=None):
    ap = argparse.ArgumentParser(description="Package 6's results folder (items 1 to 5), from Grace's tarball.")
    ap.add_argument('--grace', required=True, help='the extracted package6/ folder')
    ap.add_argument('--out', required=True)
    ap.add_argument('--package5', required=True, help="Package 5's results root (item 2's viscous references)")
    ap.add_argument('--reference-dir', required=True, help="Package 2 stage 2's reference folder")
    ap.add_argument('--advisor', required=True, help="the advisor's send_to_gbenga/ folder (expected_*)")
    ap.add_argument('--expected-square', required=True, help="Addendum 1's table, transcribed")
    ap.add_argument('--sacct-extra', default=None, help='sacct -X -P -n lines of jobs the tarball lacks')
    a = ap.parse_args(argv)
    summary, _ = assemble(a.grace, a.out, a.package5, a.reference_dir, a.advisor, a.expected_square, a.sacct_extra)
    return 0 if all(summary[k] for k in ('K1', 'K2', 'K3')) else 1   # Section 9: K4 is reported, not a stop


if __name__ == '__main__':
    sys.exit(main())
