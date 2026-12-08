"""
Package 6, item 5: reuse of a discovered size on changed data (Section 7)
========================================================================

For each changed data set: solve in the fixed space from the problem's start (Algorithm 1,
``iterate_to_rule``); one enriched step on own points (``lilq.estimate``); decide **reuse** if
q <= theta and sigma x estimate <= tol, **enrich** otherwise (theta = 0.4, sigma = 1.5, item 4's; the
estimate relative to the norm of X of the function after the step, as item 4). Reported: the error, the
estimate, q, the decision, and whether the error meets the tolerance; also the decision of the
advisor's reference scripts (``1.5 x estimate <= tol``, the estimate relative to the reference's norm,
no q condition), so his files compare directly. A decision is *unsafe* if it reuses and the error does
not meet the tolerance, *conservative* if it enriches and the error does.

| problem | fixed space (enrichment) | tol | data sets |
|---|---|---|---|
| Poisson-Boltzmann | Chebyshev p = 22, 26 (+ 4), seed 0; random features P = 505 of item 4's ladder, draw 0 (+ 50%: the ladder's next level) | 1e-3 | nine (``PB_DATA``) |
| Bratu-type | p = 21 (+ 4) | 1e-3 | ten (``p6_checks.ITEM5_BRATU``, checked by K1) |
| Buckley-Leverett gravity, lifted sine | p = 24 (+ 8) | 1e-1 | six (``BL_CASES``) |

The data are arguments (``poisson_boltzmann.Data``, ``bratu_type.Manufactured``, the named gravity
cases of ``p3_2.case_info``): no module state is changed. Each changed Buckley-Leverett case has its own
references by item 2's procedure (``p6_2_bl_gravity30``: the finite-difference reference, then the
lifted sine space at p = 64 and 56, their difference reported); they sit beside item 2's, under
``P6_2_bl_gravity30``. The unchanged case (k = 30, x0 = 0.4) uses item 2's references.

Usage::

    python experiments/p6_5_reuse.py references --out <root>             (the BL references; after item 2)
    python experiments/p6_5_reuse.py run --problem pb|bratu_type|bl --out <root>
    python experiments/p6_5_reuse.py summarize --out <root> --expected-dir <send_to_gbenga>
"""

import argparse
import csv
import json
import os
import re
import sys
from pathlib import Path

_proj = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _proj not in sys.path:
    sys.path.insert(0, _proj)

import lilq.blas_threads  # noqa: F401  (must import before numpy)
import numpy as np

from experiments import p6_problems as pp
from experiments.p4_common import iterate_to_rule
from experiments.p6_4_ladders import SIGMA, THETA, _ratio, rf_ladder_spaces, worst
from lilq import estimate as es
from lilq.references import write_text_atomic

ITEM = 'P6_5_reuse'
PB_TOL, BRATU_TOL, BL_TOL = 1e-3, 1e-3, 1e-1
BL_P_REF, BL_P_NEIGHBOUR = 64, 56

PB_DATA = (('baseline', {}), ('amplitudes (1.5, -2.0, 1.2)', {'ampl': (1.5, -2.0, 1.2)}),
           ('amplitudes halved', {'ampl': (1.0, -0.75, 0.4)}), ('amplitudes doubled', {'ampl': (4.0, -3.0, 1.6)}),
           ('kappa^2 = 8', {'kap2': 8.0}), ('kappa^2 = 1', {'kap2': 1.0}), ('width 9', {'width': 9.0}),
           ('width 12', {'width': 12.0}), ('width 4', {'width': 4.0}))
BL_CASES = (('baseline (k = 30, x0 = 0.4)', 30, 0.4), ('step at x0 = 0.5', 30, 0.5), ('step at x0 = 0.3', 30, 0.3),
            ('steepness 20', 20, 0.4), ('steepness 45', 45, 0.4), ('steepness 60', 60, 0.4))


def bl_case(k, x0):
    from experiments import p3_2_bl_certified as p32
    return p32.gravity_case_name(k, x0)


def changed_bl_cases():
    from experiments import p6_2_bl_gravity30 as p62
    return [bl_case(k, x0) for _, k, x0 in BL_CASES if bl_case(k, x0) != p62.CASE]


def bl_references(out_root):
    """Item 2's procedure for every changed case: the finite-difference reference, p = 64 and 56, the
    choice (Package 5 item 1's ``choose``, p_ref = 64), and the record (their difference)."""
    from experiments import p6_2_bl_gravity30 as p62
    out = {}
    for case in changed_bl_cases():
        p62.fd_reference(out_root, case=case)
        for p in (BL_P_REF, BL_P_NEIGHBOUR):
            p62.fine(out_root, p, case=case)
        p62.choose(out_root, p_ref=BL_P_REF, case=case)
        out[case] = p62.reference_record(out_root, case=case)
        print(f"{case}: references done ({out[case].get('chosen')})", flush=True)
    d = Path(out_root) / ITEM
    d.mkdir(parents=True, exist_ok=True)
    write_text_atomic(d / 'bl_references.json', json.dumps(out, indent=2, default=float))
    return out


def cases(problem, out_root=None):
    """``(block, data name, cfg, space, plus, tol)`` for every row of the problem."""
    if problem == 'pb':
        from dataclasses import replace
        from problems import poisson_boltzmann as pb
        rf = rf_ladder_spaces(0)
        rf_space, rf_plus = next((s, rf[i + 1]) for i, s in enumerate(rf) if s.P == 505)
        for block, kind, space, plus in (('cheb p=22', 'cheb', 22, 26), ('cheb p=26', 'cheb', 26, 30),
                                         ('rf P=505', 'rf', rf_space, rf_plus)):
            for name, kw in PB_DATA:
                data = replace(pb.delivered(), **kw)
                yield block, name, pp.PoissonBoltzmann(kind, seed=0, data=data), space, plus, PB_TOL
    elif problem == 'bratu_type':
        from experiments.p6_checks import ITEM5_BRATU
        from problems.bratu_type import Manufactured
        for name, kw in ITEM5_BRATU:
            yield 'p=21', name, pp.BratuType(problem=Manufactured(**kw)), 21, 25, BRATU_TOL
    elif problem == 'bl':
        from experiments import p6_2_bl_gravity30 as p62
        for name, k, x0 in BL_CASES:
            family = f'bl_sine_{bl_case(k, x0)}'
            ctx = p62.context(family, out_root, None, None)
            yield 'sine p=24', name, pp.BuckleyLeverett(family, ctx=ctx), 24, 32, BL_TOL
    else:
        raise ValueError(f'unknown problem {problem!r}')


def decide(cfg, space, plus, tol, theta=THETA, sigma=SIGMA):
    rows = cfg.system(space)
    c, k, _, _ = iterate_to_rule(rows, cfg.start(space))
    o, _ = es.estimate(cfg, space, c, plus, points='own', repeats=0)
    est_after = worst(_ratio(o['estimate'], o['norm_after']))
    est_ref = worst(o['estimate_relative'])
    err = worst(o['error_returned_relative'])
    reuse = o['q'] <= theta and sigma * est_after <= tol
    reuse_ref_script = sigma * est_ref <= tol
    meets = err <= tol
    return {'rule_step': k, 'solves': None if k is None else k + 1, 'error_relative': err,
            'estimate_relative_after': est_after, 'estimate_relative_reference': est_ref,
            'estimate_over_error': est_ref / err, 'q': o['q'], 'tol': tol,
            'decision': 'reuse' if reuse else 'enrich', 'decision_ref_script': 'reuse' if reuse_ref_script else 'enrich',
            'error_meets_tol': meets,
            'outcome': ('unsafe' if reuse and not meets else 'conservative' if (not reuse and meets) else 'right'),
            'error_after_step_relative': worst(_ratio(o['error_after'], o['reference_norm'])),
            'P': o['P'], 'P_plus': o['P_plus'], 'rank_plus': o['rank'], 'rows_plus': o['rows']}


def run_problem(problem, out_root):
    d = Path(out_root) / ITEM
    d.mkdir(parents=True, exist_ok=True)
    path = d / f'{problem}.json'
    if path.exists():
        print(f'skip {problem} (written)', flush=True)
        return json.loads(path.read_text())
    out = []
    for block, name, cfg, space, plus, tol in cases(problem, out_root):
        r = {'block': block, 'data': name, **decide(cfg, space, plus, tol)}
        out.append(r)
        print(f"{block:<10} {name:<30} err {r['error_relative']:.3e} est/err {r['estimate_over_error']:.2f} "
              f"q {r['q']:.3f} {r['decision']:<7} ({r['outcome']})", flush=True)
    with open(d / f'{problem}.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    # The resume marker last, whole or absent: a process stopped before it leaves no marker, so a
    # resubmitted job redoes the problem rather than skipping it with its CSV missing.
    write_text_atomic(path, json.dumps(out, indent=2, default=float))
    return out


# ---------------------------------------------------------------- comparison with the advisor's files

_ROW = re.compile(r'\s+(\d+)\s+([-\d.e+]+)\s+([-\d.e+]+)\s+([-\d.]+)\s+([-\d.]+)\s+(reuse|enrich)\s+(ok|too big)')


def read_expected(path):
    """The rows of an ``expected_reuse_*.txt``, in order: ``(error, est/err, q, decision, truth)``."""
    rows = []
    for line in Path(path).read_text().splitlines():
        m = _ROW.search(line)
        if m:
            rows.append({'error': float(m.group(2)), 'estimate_over_error': float(m.group(4)),
                         'q': float(m.group(5)), 'decision': m.group(6), 'truth': m.group(7)})
    return rows


EXPECTED = {'pb': 'expected_reuse_pb.txt', 'bratu_type': 'expected_reuse_bratu_type.txt',
            'bl': 'expected_reuse_bl_gravity.txt'}


def summarize(out_root, expected_dir=None):
    d = Path(out_root) / ITEM
    out = {}
    for problem in EXPECTED:
        f = d / f'{problem}.json'
        if not f.exists():
            continue
        ours = json.loads(f.read_text())
        s = {'rows': len(ours), 'unsafe': sum(r['outcome'] == 'unsafe' for r in ours),
             'conservative': sum(r['outcome'] == 'conservative' for r in ours),
             'estimate_over_error_range': [min(r['estimate_over_error'] for r in ours),
                                           max(r['estimate_over_error'] for r in ours)]}
        if expected_dir is not None and (Path(expected_dir) / EXPECTED[problem]).exists():
            exp = read_expected(Path(expected_dir) / EXPECTED[problem])
            s['compare_expected'] = [
                {'block': o['block'], 'data': o['data'], 'estimate_over_error': o['estimate_over_error'],
                 'expected_estimate_over_error': e['estimate_over_error'], 'error': o['error_relative'],
                 'expected_error': e['error'], 'decision': o['decision'], 'decision_ref_script': o['decision_ref_script'],
                 'expected_decision': e['decision']}
                for o, e in zip(ours, exp)]
            s['expected_rows'] = len(exp)
        out[problem] = s
    (d / 'summary.json').write_text(json.dumps(out, indent=2, default=float))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description='Package 6, item 5: reuse on changed data.')
    ap.add_argument('stage', choices=('references', 'run', 'summarize'))
    ap.add_argument('--problem', choices=('pb', 'bratu_type', 'bl'))
    ap.add_argument('--out', required=True)
    ap.add_argument('--expected-dir')
    a = ap.parse_args(argv)
    if a.stage == 'references':
        bl_references(a.out)
    elif a.stage == 'run':
        if a.problem is None:
            ap.error('run needs --problem')
        run_problem(a.problem, a.out)
    else:
        print(json.dumps(summarize(a.out, a.expected_dir), default=float)[:2000], flush=True)


if __name__ == '__main__':
    main()
