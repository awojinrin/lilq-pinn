"""
Package 6, item 4: discovery of P by ladders (Section 6)
========================================================

Given nested spaces V_0, V_1, ..., a tolerance tol, theta and sigma (Section 6.1):

1. level 0: Algorithm 1 from the problem's start (``p4_common.iterate_to_rule``);
2. at level j: one enriched step in V_{j+1} from the returned function (item 3, own points,
   ``lilq.estimate.enriched_step``): the estimate relative to the norm of X of the function after the
   step, and q;
3. stop at level j if q <= theta and sigma x estimate <= tol;
4. otherwise continue Algorithm 1 in V_{j+1} from the enriched step, which counts as its first iterate
   (``iterate_to_rule(first_step=...)``; identical to iterating from the embedded c, without
   repeating the step), and go to 2.

Every ladder runs to its last level whatever the tolerance (6.2), so every tolerance is read from one
run (``decisions``). The last level is iterated too (its error, no estimate). theta = 0.4, sigma = 1.5,
both arguments.

**Clean times** (Section 2: a warm-up, then the median of three): the whole ladder is run once untimed,
then three times; per level, the cumulative time
from the start through that level's enriched step (the last level: through its iteration). On the
clock: building the rows, the solves, the rule, the enriched step. Off: errors, norms, q. Every level
also solved directly from the start, timed the same way (a warm-up solve, then three; building the rows +
iterating). The three
passes must give the same coefficients (recorded: ``passes_max_coefficient_difference``).

**Fields.** For a system (Kovasznay) the norms are per field; the rule and the tables use the largest
relative value over the fields (every delivered field meets the tolerance), and every field's value is
in ``levels.csv``.

**K4** (Section 9): at every level the ladder's returned error equals the direct solve's to within 1%
(relative; per field for a system).

Writes ``P6_4_ladders/<ladder>/``: ``levels.csv``, ``decisions.csv``, ``ladder.json`` (with K4),
``coefficients/level<j>.npy``.

Usage::

    python experiments/p6_4_ladders.py run --group bratu_type --out <root>
    python experiments/p6_4_ladders.py run --group bl_viscous --out <root> --package5 <P5 root> --reference-dir <P2 refs>
    python experiments/p6_4_ladders.py summarize --out <root> --expected-dir <send_to_gbenga>
"""

import argparse
import csv
import json
import math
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

ITEM = 'P6_4_ladders'
THETA, SIGMA = 0.4, 1.5
REPEATS = 3
K4_RTOL = 0.01
GROUPS = ('bratu_type', 'burgers', 'bl_viscous', 'bl_gravity30', 'pb_cheb', 'pb_rf', 'kovasznay')


def rf_ladder_spaces(draw, sigma=4.0, P0=100, levels=7):
    """Section 6.2: start at RandomFeatures(P0, sigma, draw); level j adds RandomFeatures(P // 2, sigma,
    50 + 10 draw + j). Draw 0 is ``ref_ladder.py``'s ladder (P = 100, 150, ..., 1,135)."""
    from problems import poisson_boltzmann as pb
    spaces = [pb.RandomFeatures(P0, sigma, draw)]
    for j in range(levels - 1):
        s = spaces[-1]
        spaces.append(pb.append_features(s, pb.RandomFeatures(s.P // 2, sigma, 50 + 10 * draw + j)))
    return spaces


def ladders(group, out_root=None, package5=None, reference_dir=None):
    """``(ladder_id, cfg, spaces)`` for every ladder of the group (Section 6.2's table)."""
    if group == 'bratu_type':
        yield 'bratu_type', pp.BratuType(), list(range(5, 34, 4))
    elif group == 'burgers':
        cfg = pp.Burgers()
        yield 'burgers', cfg, list(range(5, 30, 4))
        yield 'burgers_coarse', cfg, [5, 13, 21, 29]
    elif group in ('bl_viscous', 'bl_gravity30'):
        from experiments import p5_1_weights as p51
        from experiments import p6_2_bl_gravity30 as p62
        for variant in ('sine', 'cheb'):
            family = f'bl_{variant}_{group[3:]}'
            ctx = p62.context(family, out_root, package5, reference_dir)
            assert p51.bl_parts(family)[0] == variant
            yield family, pp.BuckleyLeverett(family, ctx=ctx), list(range(8, 49, 8))
    elif group == 'pb_cheb':
        for seed in (0, 1, 2):
            yield f'pb_cheb_s{seed}', pp.PoissonBoltzmann('cheb', seed=seed), list(range(6, 35, 4))
    elif group == 'pb_rf':
        cfg = pp.PoissonBoltzmann('rf', seed=0)
        for draw in (0, 1, 2):
            yield f'pb_rf_d{draw}', cfg, rf_ladder_spaces(draw)
    elif group == 'kovasznay':
        yield 'kovasznay', pp.Kovasznay(), [5, 10, 15, 20, 25]
    else:
        raise ValueError(f'unknown group {group!r}')


def worst(v):
    """The value the rule and the tables use: a float, or the largest over a system's fields."""
    return max(v.values()) if isinstance(v, dict) else float(v)


def _ratio(a, b):
    if isinstance(a, dict):
        return {k: a[k] / b[k] for k in a}
    return a / b


def k4_rel_diff(err, err_direct):
    """K4's measure at one level: the largest |e - e_direct| / e_direct over the fields. A direct error of
    exactly 0 (the level is the reference itself, as when the fine reference has the level's size) gives 0
    if the ladder's error is 0 too, otherwise infinity (fails)."""
    e = err if isinstance(err, dict) else {'e': err}
    d = err_direct if isinstance(err_direct, dict) else {'e': err_direct}
    return max((abs(e[k] - d[k]) / d[k]) if d[k] != 0 else (0.0 if e[k] == 0 else math.inf) for k in e)


def ladder_pass(cfg, spaces):
    """One pass of the ladder to its last level: per level the returned coefficients, the solves, the
    rule's step and the cumulative clean time; and the enriched step's pieces (off the clock)."""
    out, t_cum = [], 0.0
    t0 = time.perf_counter()
    c, k, _, _ = iterate_to_rule(cfg.system(spaces[0]), cfg.start(spaces[0]))
    t_cum += time.perf_counter() - t0
    solves, rule_step = (None if k is None else k + 1), k
    for j, space in enumerate(spaces):
        row = {'level': j, 'c': c, 'solves': solves, 'rule_step': rule_step}
        if j + 1 < len(spaces):
            t0 = time.perf_counter()
            c0, c_plus, A, f, rank, rows_plus = es.enriched_step(cfg, space, c, spaces[j + 1], 'own', return_rows=True)
            r0 = float(np.linalg.norm(A @ c_plus - f))
            t_cum += time.perf_counter() - t0
            row.update({'t_cum_s': t_cum, 'c0': c0, 'c_plus': c_plus, 'q': r0 / float(np.linalg.norm(A @ (c_plus - c0))),
                        'rank_plus': rank, 'rows_plus': int(A.shape[0])})
            del A, f
            t0 = time.perf_counter()
            c, k, _, _ = iterate_to_rule(rows_plus, None, first_step=(c_plus, r0))
            t_next = time.perf_counter() - t0
            solves, rule_step = (None if k is None else k + 1), k
            out.append(row)
            t_cum += t_next
        else:
            row['t_cum_s'] = t_cum
            out.append(row)
    return out


def direct(cfg, space, repeats=REPEATS):
    """The level solved from the start of the problem: one untimed warm-up solve, then the median of
    ``repeats`` timed ones (Section 2)."""
    times, res = [], iterate_to_rule(cfg.system(space), cfg.start(space))
    for _ in range(repeats):
        t0 = time.perf_counter()
        res = iterate_to_rule(cfg.system(space), cfg.start(space))
        times.append(time.perf_counter() - t0)
    c, k, _, _ = res
    return c, (None if k is None else k + 1), statistics.median(times), times


def run_ladder(cfg, spaces, theta=THETA, sigma=SIGMA, repeats=REPEATS):
    """Every level's record (``levels``), K4, and the passes' agreement."""
    ladder_pass(cfg, spaces)                       # Section 2: one untimed warm-up pass
    passes = [ladder_pass(cfg, spaces) for _ in range(max(1, repeats))]
    first = passes[0]
    diff = max(float(np.max(np.abs(p[j]['c'] - first[j]['c']))) for p in passes for j in range(len(spaces)))
    ref = cfg.reference_norm()
    levels = []
    for j, space in enumerate(spaces):
        row = first[j]
        c = row['c']
        err = cfg.error(space, c)
        cd, solves_d, t_d, t_d_runs = direct(cfg, space, repeats=max(1, repeats))
        err_d = cfg.error(space, cd)
        rec = {'level': j, 'space': cfg.label(space), 'P': cfg.size(space), 'solves': row['solves'],
               'rule_step': row['rule_step'], 'error': err, 'error_relative': _ratio(err, ref),
               't_cum_s': statistics.median(p[j]['t_cum_s'] for p in passes),
               't_cum_runs_s': [p[j]['t_cum_s'] for p in passes],
               'solves_direct': solves_d, 'error_direct': err_d, 'error_direct_relative': _ratio(err_d, ref),
               't_direct_s': t_d, 't_direct_runs_s': t_d_runs}
        if 'c_plus' in row:
            plus = spaces[j + 1]
            d = row['c_plus'] - row['c0']
            est = cfg.norm(plus, d, False)
            after = cfg.norm(plus, row['c_plus'], True)
            err_after = cfg.error(plus, row['c_plus'])
            rec.update({'estimate': est, 'norm_after': after, 'estimate_relative_after': _ratio(est, after),
                        'estimate_relative_reference': _ratio(est, ref), 'estimate_over_error': _ratio(est, err),
                        'q': row['q'], 'error_after_step_relative': _ratio(err_after, ref),
                        'rank_plus': row['rank_plus'], 'rows_plus': row['rows_plus']})
        rec['k4_rel_diff'] = k4_rel_diff(err, err_d)
        levels.append(rec)
    return {'levels': levels, 'theta': theta, 'sigma': sigma, 'passes': len(passes),
            'passes_max_coefficient_difference': diff,
            'K4': {'rtol': K4_RTOL, 'max_rel_diff': max(r['k4_rel_diff'] for r in levels),
                   'passed': all(r['k4_rel_diff'] <= K4_RTOL for r in levels)}}, first


def decisions(levels, theta=THETA, sigma=SIGMA):
    """Section 6.2's table: tolerances at half-decades between the ladder's largest and smallest error;
    per tolerance the level chosen (q <= theta and sigma x estimate <= tol, the estimate relative to the
    norm after the step), the smallest level whose error meets it, and the ladder's cumulative time at
    the chosen level over the direct solve's there."""
    e = np.array([worst(r['error_relative']) for r in levels])
    est = [worst(r['estimate_relative_after']) if 'q' in r else None for r in levels]
    out = []
    hi, lo = math.floor(math.log10(e.max())), math.floor(math.log10(e.min()))
    for tol in 10.0 ** np.arange(hi, lo - 0.1, -0.5):
        if tol > e.max() or tol < e.min():
            continue
        chosen = next((j for j, r in enumerate(levels) if 'q' in r and r['q'] <= theta and sigma * est[j] <= tol), None)
        truth = int(np.argmax(e <= tol))
        row = {'tol': float(tol), 'level_chosen': chosen, 'level_smallest_meeting': truth,
               'P_chosen': levels[chosen]['P'] if chosen is not None else None, 'P_smallest_meeting': levels[truth]['P'],
               'chosen_meets_tol': bool(e[chosen] <= tol) if chosen is not None else None,
               'cost_ratio': (levels[chosen]['t_cum_s'] / levels[chosen]['t_direct_s']) if chosen is not None else None}
        out.append(row)
    return out


def _flat(rec):
    out = {}
    for k, v in rec.items():
        if isinstance(v, dict):
            out.update({f'{k}_{f}': x for f, x in v.items()})
        elif isinstance(v, list):
            out[k] = json.dumps(v)
        else:
            out[k] = v
    return out


def _write_csv(path, rows):
    rows = [_flat(r) for r in rows]
    if not rows:
        return
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def run_group(group, out_root, package5=None, reference_dir=None, repeats=REPEATS):
    done = []
    for ladder_id, cfg, spaces in ladders(group, out_root, package5, reference_dir):
        d = Path(out_root) / ITEM / ladder_id
        if (d / 'ladder.json').exists():
            print(f'skip {ladder_id} (written)', flush=True)
            continue
        (d / 'coefficients').mkdir(parents=True, exist_ok=True)
        res, first = run_ladder(cfg, spaces, repeats=repeats)
        for j, row in enumerate(first):
            np.save(d / 'coefficients' / f'level{j}.npy', row['c'])
        res['decisions'] = decisions(res['levels'])
        res['ladder'] = ladder_id
        _write_csv(d / 'levels.csv', res['levels'])
        _write_csv(d / 'decisions.csv', res['decisions'])
        write_text_atomic(d / 'ladder.json', json.dumps(res, indent=2, default=float))   # the resume marker: whole or absent
        print(f"{ladder_id}: K4 {'pass' if res['K4']['passed'] else 'FAIL'} (max {res['K4']['max_rel_diff']:.2e}); "
              f"passes agree to {res['passes_max_coefficient_difference']:.1e}", flush=True)
        done.append(d)
    return done


EXPECTED = {'bratu_type': 'bratu_type', 'burgers': 'burgers', 'pb_cheb_s0': 'pb_cheb', 'pb_rf_d0': 'pb_rf',
            'bl_sine_viscous': 'bl_sine_viscous', 'bl_cheb_viscous': 'bl_cheb_viscous',
            'bl_sine_gravity30': 'bl_sine_gravity30', 'bl_cheb_gravity30': 'bl_cheb_gravity30'}


def summarize(out_root, expected_dir=None):
    """K4 over every ladder written, and with the advisor's ``expected_ladder_*.json``: per level his
    error and estimate (relative to the reference: ``ref_ladder.py``'s) beside ours, to two figures
    (a report, not a gate)."""
    root = Path(out_root) / ITEM
    out = {'K4': {}, 'compare_expected': {}}
    for path in sorted(root.glob('*/ladder.json')):
        res = json.loads(path.read_text())
        out['K4'][res['ladder']] = res['K4']
        key = EXPECTED.get(res['ladder'])
        if expected_dir is not None and key is not None:
            f = Path(expected_dir) / f'expected_ladder_{key}.json'
            if f.exists():
                rows = []
                ours = {r['P']: r for r in res['levels']}
                for e in json.loads(f.read_text()):
                    r = ours.get(e['P'])
                    if r is None or 'q' not in r:
                        rows.append({'P': e['P'], 'present': False})
                        continue
                    err, est = worst(r['error_relative']), worst(r['estimate_relative_reference'])
                    rows.append({'P': e['P'], 'present': True, 'error': err, 'expected_error': e['err'],
                                 'estimate_over_error': est / err, 'expected_estimate_over_error': e['est'] / e['err'],
                                 'q': r['q'], 'expected_q': e['q'],
                                 'two_figures': f'{est / err:.2g}' == f"{e['est'] / e['err']:.2g}"})
                out['compare_expected'][res['ladder']] = rows
    out['K4_passed'] = all(v['passed'] for v in out['K4'].values()) if out['K4'] else None
    (root / 'summary.json').write_text(json.dumps(out, indent=2))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description='Package 6, item 4: ladders.')
    ap.add_argument('stage', choices=('run', 'summarize'))
    ap.add_argument('--group', choices=GROUPS)
    ap.add_argument('--out', required=True)
    ap.add_argument('--package5')
    ap.add_argument('--reference-dir')
    ap.add_argument('--expected-dir', help="summarize: the folder with expected_ladder_*.json")
    a = ap.parse_args(argv)
    if a.stage == 'run':
        if a.group is None:
            ap.error('run needs --group')
        if a.group == 'bl_viscous' and (a.package5 is None or a.reference_dir is None):
            ap.error('bl_viscous needs --package5 and --reference-dir')
        done = run_group(a.group, a.out, a.package5, a.reference_dir)
        print(f'{len(done)} ladders written', flush=True)
    else:
        s = summarize(a.out, a.expected_dir)
        print(json.dumps({'K4_passed': s['K4_passed']}), flush=True)     # K4 is reported, not a stop (Section 9)


if __name__ == '__main__':
    main()
