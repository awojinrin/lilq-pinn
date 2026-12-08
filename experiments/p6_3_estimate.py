"""
Package 6, item 3: the two-level error estimate (Section 5)
===========================================================

Per row of Section 5.4's table: the returned iterate at every listed size (Algorithm 1 from the
problem's start, ``p4_common.iterate_to_rule``; the linear problems, one least-squares solve), then
the estimate (``lilq.estimate.estimate``) with every listed enrichment on every listed point set. The
problems are ``experiments.p6_problems``' configurations; nothing here knows a problem.

Per estimate (5.1): ||d||_X, the norm of X after the step, the reference's norm, the errors before and
after, q with its two residual norms, the rank of A+, the rows, and the time of steps 2 and 3 (clean,
median of three, after the untimed step itself) beside the time of the solve that returned c (clean: a
warm-up, then the median of three; building the
rows of V and iterating to the rule, as the advisor's ``ref_estimate.py`` / ``ref_ladder.py`` time it).
Beltrami starts from Package 5 item 1's stored coefficients (no new solve; the time beside it is that
run's logged seconds per iteration, marked as such). Linear problems also record the check of Section
5.4: the step against the solution in V+ minus the solution in V.

Groups (one Grace job each, or several on one node):

| group | rows |
|---|---|
| bratu_type | p = 5, 9, ..., 29; + 4, + 8; own, same |
| burgers | p = 5, 9, ..., 25; + 4, + 8; own, same |
| bl_viscous | sine and Chebyshev, p = 8, 16, ..., 40; + 4, + 8; own, same |
| bl_gravity30 | the same on item 2's case (its references) |
| pb_cheb | seeds 0, 1, 2; p = 10, 14, ..., 30; + 4, + 8; own, same |
| pb_rf | sigma 4, draws 0-2, P = 100-800; sigma 2 and 8 at P = 400, draw 0; + P // 2; own, same |
| kovasznay | N = 10, 15, 20; + 5; own |
| beltrami | B1 -> B2, B2 -> B3; own |
| elasticity | N = 5, 10, 15, 20; + 2, + 5; own |
| darcy | S1, S2, S3, SPE10; order 32 -> 36; own |

Writes ``P6_3_estimate/<group>/<config>_<label>.json`` (one per solve, with its estimates) and the
coefficients beside it (``coefficients/``). A row already written is skipped (a rerun resumes).

Usage::

    python experiments/p6_3_estimate.py run --group bratu_type --out <root>
    python experiments/p6_3_estimate.py run --group bl_viscous --out <root> --package5 <P5 root> --reference-dir <P2 refs>
    python experiments/p6_3_estimate.py run --group bl_gravity30 --out <root>            (after item 2)
    python experiments/p6_3_estimate.py run --group beltrami --out <root> --package5 <P5 root>
    python experiments/p6_3_estimate.py summarize --out <root> --expected expected_estimate.json
"""

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

_proj = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _proj not in sys.path:
    sys.path.insert(0, _proj)

import lilq.blas_threads  # noqa: F401  (must import before numpy)
import numpy as np

from experiments import p6_problems as pp
from experiments.p4_common import iterate_to_rule
from lilq import estimate as es
from lilq.references import write_text_atomic

ITEM = 'P6_3_estimate'
REPEATS = 3
GROUPS = ('bratu_type', 'burgers', 'bl_viscous', 'bl_gravity30', 'pb_cheb', 'pb_rf', 'kovasznay', 'beltrami',
          'elasticity', 'darcy')
BELTRAMI_RUNS = 'P3_1_beltrami_certified'


def _plus(k):
    return lambda space: space + k


def configs(group, out_root=None, package5=None, reference_dir=None):
    """``(config_id, cfg, [(space, [(plus_label, plus), ...], points), ...])`` for every configuration
    of the group."""
    both, own = ('own', 'same'), ('own',)
    tensor = lambda sizes, ks: [(s, [(f'+{k}', s + k) for k in ks], both) for s in sizes]  # noqa: E731
    if group == 'bratu_type':
        yield 'bratu_type', pp.BratuType(), tensor(range(5, 30, 4), (4, 8))
    elif group == 'burgers':
        yield 'burgers', pp.Burgers(), tensor(range(5, 26, 4), (4, 8))
    elif group in ('bl_viscous', 'bl_gravity30'):
        from experiments import p6_2_bl_gravity30 as p62
        for variant in ('sine', 'cheb'):
            family = f'bl_{variant}_{group[3:]}'
            ctx = p62.context(family, out_root, package5, reference_dir)
            yield family, pp.BuckleyLeverett(family, ctx=ctx), tensor(range(8, 41, 8), (4, 8))
    elif group == 'pb_cheb':
        for seed in (0, 1, 2):
            yield f'pb_cheb_s{seed}', pp.PoissonBoltzmann('cheb', seed=seed), tensor(range(10, 31, 4), (4, 8))
    elif group == 'pb_rf':
        cfg = pp.PoissonBoltzmann('rf', seed=0)
        rows = [(4.0, d, P) for d in (0, 1, 2) for P in (100, 200, 400, 800)] + [(2.0, 0, 400), (8.0, 0, 400)]
        for sigma, draw, P in rows:
            space = pp.rf_space(P, sigma, draw)
            yield f'pb_rf_sigma{sigma:g}_d{draw}', cfg, [(space, [('+50%', pp.rf_enriched(space, draw))], both)]
    elif group == 'kovasznay':
        yield 'kovasznay', pp.Kovasznay(), [(N, [('+5', N + 5)], own) for N in (10, 15, 20)]
    elif group == 'beltrami':
        yield 'beltrami', pp.Beltrami(), [('B1', [('B2', 'B2')], own), ('B2', [('B3', 'B3')], own)]
    elif group == 'elasticity':
        yield 'elasticity', pp.Elasticity(), [(N, [(f'+{k}', N + k) for k in (2, 5)], own) for N in (5, 10, 15, 20)]
    elif group == 'darcy':
        for field in ('S1', 'S2', 'S3', 'SPE10'):
            yield f'darcy_{field}', pp.Darcy(field), [(32, [('+4', 36)], own)]
    else:
        raise ValueError(f'unknown group {group!r}')


def _median_time(fn, n=REPEATS):
    """Section 2's clean time: one untimed warm-up call, then the median of ``n`` timed calls."""
    times, out = [], fn()
    for _ in range(n):
        t0 = time.perf_counter()
        out = fn()
        times.append(time.perf_counter() - t0)
    return out, statistics.median(times), times


def returned(cfg, space, package5=None):
    """``(c, solve record)``: the coefficients Algorithm 1 returns in ``space`` and the clean time."""
    if isinstance(cfg, pp.Beltrami):
        run_dir = Path(package5) / BELTRAMI_RUNS / f'{space}_L1_lam{cfg.lam:.0e}'.replace('e+0', 'e')
        c, k, n = cfg.delivered(run_dir)
        meta = json.loads((run_dir / 'run.json').read_text())['package3']
        return c, {'source': str(Path(BELTRAMI_RUNS) / run_dir.name), 'returned_iterate': k, 'iterates_logged': n,
                   'rule_step': k - 1, 't_solve_s': None,
                   'logged_seconds_per_iteration': meta.get('seconds_per_iteration'),
                   'note': 'stored coefficients of Package 5 item 1; time: the logged run, not clean'}
    if getattr(cfg, 'linear', False):
        def solve():
            A, f = cfg.system(space).assemble(None)
            return es.lstsq(A, f)
        (c, rank), t, ts = _median_time(solve)
        return c, {'linear': True, 'rank': rank, 't_solve_s': t, 't_solve_runs_s': ts}

    def solve():
        rows = cfg.system(space)
        return iterate_to_rule(rows, cfg.start(space))
    (c, k, rn, chi), t, ts = _median_time(solve)
    return c, {'rule_step': k, 'returned_iterate': None if k is None else k + 1, 'stall_level': rn, 'chi': chi,
               't_solve_s': t, 't_solve_runs_s': ts}


def _jsonable(v):
    if isinstance(v, dict):
        return {k: _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if isinstance(v, (np.floating, np.integer)):
        return v.item()
    return v


def row_path(out_root, group, config_id, label):
    return Path(out_root) / ITEM / group / f'{config_id}_{label}.json'


def run_group(group, out_root, package5=None, reference_dir=None, repeats=REPEATS):
    done = []
    for config_id, cfg, rows in configs(group, out_root, package5, reference_dir):
        for space, pluses, points in rows:
            label = cfg.label(space)
            path = row_path(out_root, group, config_id, label)
            if path.exists():
                print(f'skip {path.name} (written)', flush=True)
                continue
            coef = path.parent / 'coefficients'
            coef.mkdir(parents=True, exist_ok=True)
            c, solve = returned(cfg, space, package5)
            np.save(coef / f'{config_id}_{label}_c.npy', c)
            out = {'group': group, 'config': config_id, 'space': label, 'P': cfg.size(space), 'solve': solve,
                   'estimates': []}
            for plus_label, plus in pluses:
                c_ref = None
                if getattr(cfg, 'linear', False):
                    c_ref = es.lstsq(*cfg.system(plus).assemble(None))[0]       # the solution in V+
                for pts in points:
                    o, c_plus = es.estimate(cfg, space, c, plus, points=pts, repeats=repeats,
                                            t_solve=solve.get('t_solve_s'))
                    o.update({'enrichment': plus_label, 'plus': cfg.label(plus)})
                    if c_ref is not None:
                        c0 = cfg.embed(c, space, plus)
                        o['step_vs_difference'] = float(np.max(np.abs((c_plus - c0) - (c_ref - c0)))
                                                        / np.max(np.abs(c_ref)))
                    np.save(coef / f'{config_id}_{label}_cplus_{cfg.label(plus)}_{pts}.npy', c_plus)
                    out['estimates'].append(o)
                    print(f'{config_id} {label} {plus_label} {pts}: est/err {o["estimate_over_error"]} '
                          f'q {o["q"]:.3g}', flush=True)
            write_text_atomic(path, json.dumps(_jsonable(out), indent=2))   # the resume marker: whole or absent
            done.append(path)
    return done


# ---------------------------------------------------------------- summary

def _scalar(v, field=None):
    if isinstance(v, dict):
        return v.get(field) if field is not None else None
    return v


def summarize(out_root, expected_path=None):
    """``estimate.csv``: one line per estimate (per field for the systems), and, with the advisor's
    ``expected_estimate.json``, ``compare_expected.json`` (est/err and q at the file's enrichment, own
    points, to two figures; a report, not a gate: K3 is the gate)."""
    import csv
    root = Path(out_root) / ITEM
    lines = []
    for path in sorted(root.glob('*/*.json')):
        r = json.loads(path.read_text())
        for o in r['estimates']:
            fields = list(o['estimate'].keys()) if isinstance(o['estimate'], dict) else [None]
            for f in fields:
                lines.append({'group': r['group'], 'config': r['config'], 'space': r['space'], 'P': r['P'],
                              'enrichment': o['enrichment'], 'P_plus': o['P_plus'], 'points': o['points'],
                              'field': f or '', 'rows': o['rows'], 'rank': o['rank'],
                              'error_relative': _scalar(o['error_returned_relative'], f),
                              'estimate_relative': _scalar(o['estimate_relative'], f),
                              'estimate_over_error': _scalar(o['estimate_over_error'], f),
                              'error_after_over_error': _scalar(o['error_after_over_error'], f),
                              'q': o['q'], 't_estimate_s': o['t_estimate_s'], 't_solve_s': o['t_solve_s'],
                              't_estimate_over_solve': o.get('t_estimate_over_solve'),
                              'returned_iterate': r['solve'].get('returned_iterate'),
                              'step_vs_difference': o.get('step_vs_difference', '')})
    if lines:
        with open(root / 'estimate.csv', 'w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=list(lines[0]))
            w.writeheader()
            w.writerows(lines)
    out = {'rows': len(lines)}
    if expected_path is not None:
        out['compare_expected'] = compare_expected(lines, expected_path)
        (root / 'compare_expected.json').write_text(json.dumps(out['compare_expected'], indent=2))
    return out


EXPECTED_MAP = {  # the file's key -> (config, enrichment): "+4 modes; +8 on Buckley-Leverett; +50% features"
    'bratu_type': ('bratu_type', '+4'), 'burgers': ('burgers', '+4'), 'pb_cheb': ('pb_cheb_s0', '+4'),
    'pb_rf': ('pb_rf_sigma4_d0', '+50%'), 'bl_sine_viscous': ('bl_sine_viscous', '+8'),
    'bl_cheb_viscous': ('bl_cheb_viscous', '+8'), 'bl_sine_gravity30': ('bl_sine_gravity30', '+8'),
    'bl_cheb_gravity30': ('bl_cheb_gravity30', '+8')}


def compare_expected(lines, expected_path):
    exp = json.loads(Path(expected_path).read_text())
    out = []
    for key, (config, enrich) in EXPECTED_MAP.items():
        ours = {int(r['P']): r for r in lines if r['config'] == config and r['enrichment'] == enrich
                and r['points'] == 'own'}
        for e in exp.get(key, []):
            r = ours.get(int(e['P']))
            row = {'key': key, 'P': e['P'], 'expected_estimate_over_error': e['estimate_over_error'],
                   'expected_q': e['q'], 'present': r is not None}
            if r is not None:
                row.update({'estimate_over_error': r['estimate_over_error'], 'q': r['q'],
                            'two_figures': f"{r['estimate_over_error']:.2g}" == f"{e['estimate_over_error']:.2g}",
                            'q_two_figures': f"{r['q']:.2g}" == f"{e['q']:.2g}",
                            'estimate_over_error_relative_difference':
                                abs(r['estimate_over_error'] - e['estimate_over_error']) / abs(e['estimate_over_error']),
                            'q_relative_difference': abs(r['q'] - e['q']) / abs(e['q'])})
            out.append(row)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description='Package 6, item 3: the two-level error estimate.')
    ap.add_argument('stage', choices=('run', 'summarize'))
    ap.add_argument('--group', choices=GROUPS)
    ap.add_argument('--out', required=True)
    ap.add_argument('--package5', help="Package 5's results root (BL viscous references, Beltrami coefficients)")
    ap.add_argument('--reference-dir', help="Package 2's finite-difference references (BL viscous)")
    ap.add_argument('--expected', help="summarize: the advisor's expected_estimate.json")
    a = ap.parse_args(argv)
    if a.stage == 'run':
        if a.group is None:
            ap.error('run needs --group')
        if a.group in ('bl_viscous', 'beltrami') and a.package5 is None:
            ap.error(f'{a.group} needs --package5')
        if a.group == 'bl_viscous' and a.reference_dir is None:
            ap.error('bl_viscous needs --reference-dir')
        done = run_group(a.group, a.out, a.package5, a.reference_dir)
        print(f'{len(done)} rows written', flush=True)
    else:
        print(json.dumps(summarize(a.out, a.expected)), flush=True)


if __name__ == '__main__':
    main()
