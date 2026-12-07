"""
Package 6: checks K1 and K2 (Section 9)
=======================================

**K1, the manufactured problem (LiL rows).** With u* and its exact derivatives in place of the trial
function, the Bratu-type interior residual (``p2_16_certified.bratu_residual``, the expression the rows
and their torch twin use) is at most ``K1_TOL`` relative to the source at the interior collocation
points, and u* on the boundary rows' points is zero (at most ``K1_BOUNDARY_TOL`` relative to max |u*|:
sin(pi) is 1.2e-16 in floating point, not 0). Checked at every size of item 1 and at the item 5 data.
The network half of K1 comes with item 6.

u*, its derivatives and the source come from sympy (``problems.bratu_type``, as the advisor's
``ref_bratu_type.py``): the components and the source are separate symbolic expressions, lambdified
separately, so the residual is a genuine sum that must cancel.

**K2, unchanged problems.** One delivered run each is made again with this package's code and
compared with its delivered ``terminal.csv`` row:
- Package 5 item 1: viscous Buckley-Leverett, P = 576, weight 10^4, both spaces;
- Package 4 item 2a: Poisson-Boltzmann, p = 18, seed 0.

The rule's step and the returned iterate must be equal; every other number must agree to ``K2_RTOL``
relative. The tolerance is set by the tables' precision (three figures), above the round-off spread
across machines recorded in Package 4 (``delta_P_across_machines.json``: the fourth digit at P >= 484).
It is set here, before any run.

Usage::

    python experiments/p6_checks.py k1 --out <root>
    python experiments/p6_checks.py k2 --out <root> --package5 <P5 results root> --package4 <P4 results root> --reference-dir <dir>
"""

import argparse
import json
import math
import os
import sys
from pathlib import Path

_proj = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _proj not in sys.path:
    sys.path.insert(0, _proj)

import lilq.blas_threads  # noqa: F401  (must import before numpy)
import numpy as np

from experiments import p2_16_certified as p216
from experiments.p4_common import read_csv, to_float
from problems.bratu_type import PAPER, Manufactured

ITEM = 'P6_checks'
K1_TOL = 1e-10
K1_BOUNDARY_TOL = 1e-14
K2_RTOL = 1e-3
ITEM1_SIZES = (5, 9, 13, 17, 21, 25, 29, 33)
ITEM1_RATIO = 10
# The ten data sets of item 5 (``ref_reuse_bratu_bl.py``): the paper's and nine changes.
ITEM5_BRATU = (('paper', {}), ('amplitude 0.25', {'amplitude': 0.25}), ('amplitude 1.0', {'amplitude': 1.0}),
               ('lambda 3', {'lam': 3.0}), ('lambda 10', {'lam': 10.0}), ('layer at 0.8', {'center': 0.8}),
               ('layer at 1.3', {'center': 1.3}), ('steepness 3', {'steepness': 3.0}),
               ('steepness 6', {'steepness': 6.0}), ('steepness 8', {'steepness': 8.0}))


def k1_rows(problem, p, ratio=ITEM1_RATIO, lam_aux=1e4):
    """K1 on the LiL point set of size p: the interior residual of u* relative to the source, and the
    largest |u*| on the boundary rows relative to max |u*| over the interior."""
    g = p216.grid('bratu', p * p, ratio, lam_aux=lam_aux)
    rows = p216.Rows('bratu', p, g['blocks'], problem)
    xi, yi, _ = g['blocks']['interior']
    exact = problem.components
    c = exact(xi, yi)
    r = p216.bratu_residual(c['u_xx'] + c['u_yy'], c['u'], rows.lam_pde, rows.source)
    interior = float(np.max(np.abs(r)) / np.max(np.abs(rows.source)))
    edge = max(float(np.max(np.abs(exact(x, y)['u']))) for name, (x, y, _) in g['blocks'].items()
               if name != 'interior')
    boundary = edge / float(np.max(np.abs(c['u'])))
    return {'p': p, 'N': g['N'], 'interior_relative': interior, 'boundary_relative': boundary,
            'passed': interior <= K1_TOL and boundary <= K1_BOUNDARY_TOL}


def k1(out_root=None):
    rows = [{'data': 'paper', **k1_rows(PAPER, p)} for p in ITEM1_SIZES]
    rows += [{'data': name, **k1_rows(Manufactured(**kw), 21)} for name, kw in ITEM5_BRATU if kw]
    out = {'check': 'K1 (LiL rows)', 'tol_interior': K1_TOL, 'tol_boundary': K1_BOUNDARY_TOL,
           'problem': PAPER.describe(), 'rows': rows, 'passed': all(r['passed'] for r in rows)}
    if out_root is not None:
        d = Path(out_root) / ITEM
        d.mkdir(parents=True, exist_ok=True)
        (d / 'k1_lil.json').write_text(json.dumps(out, indent=2))
    return out


# ---------------------------------------------------------------- K2

def _compare(new, old, keys_equal, keys_close):
    diffs, ok = {}, True
    for k in keys_equal:
        a, b = new.get(k), old.get(k)
        a = None if a in ('', None) else int(float(a))
        b = None if b in ('', None) else int(float(b))
        diffs[k] = {'new': a, 'delivered': b, 'equal': a == b}
        ok &= a == b
    for k in keys_close:
        a, b = to_float(new.get(k)), to_float(old.get(k))
        rel = abs(a - b) / abs(b) if b else abs(a - b)
        diffs[k] = {'new': a, 'delivered': b, 'relative_difference': rel, 'within': rel <= K2_RTOL}
        ok &= rel <= K2_RTOL
    return diffs, bool(ok)


def k2_bl(out_root, package5_root, reference_dir, family, P=576, lam=1e4):
    from experiments import p5_1_weights as p51
    case = p51.bl_parts(family)[1]
    p_ref = p51.p_ref_of(package5_root, case)
    ctx = p51.Context(family, reference_dir, package5_root, p_ref)          # the delivered fine reference
    run_dir = p51.run(family, P, lam, Path(out_root) / ITEM / 'k2', reference_dir, ctx=ctx)
    gate = p51.bl_reference_record(case, p_ref, package5_root)['h21_diff_neighbour']
    new = p51.terminal_row(run_dir, *ctx.deltas(P), gate)
    old = next(r for r in read_csv(Path(package5_root) / p51.ITEM / 'terminal.csv')
               if r['family'] == family and int(r['P']) == P and float(r['lam']) == lam)
    diffs, ok = _compare(new, old, ('rule_step', 'returned_iterate'),
                         ('delta_L2', 'delta_X', 'stall_level', 'eL2', 'eX'))
    return {'run': f'Package 5 item 1: {family}, P = {P}, weight {lam:g}', 'columns': diffs, 'passed': ok}


def k2_pb(out_root, package4_root, p=18, seed=0):
    from experiments import p4_2_pb_inclusions as p42
    from problems import poisson_boltzmann as pb
    halton = p42.Halton(Path(_proj) / 'data' / 'package4')
    S = p42.lilq_set(halton, p, seed)
    run_dir = Path(out_root) / ITEM / 'k2' / f'pb_p{p}_seed{seed}'
    norms = pb.Norms()
    p42.logged(S, run_dir, norms, seed, halton.scipy_version())
    new = p42.rule_row(run_dir, norms.best(p))
    old = next(r for r in read_csv(Path(package4_root) / p42.ITEM / 'lilq' / 'terminal.csv')
               if int(r['p']) == p and int(r['seed']) == seed)
    diffs, ok = _compare(new, old, ('rule_step', 'returned_iterate'),
                         ('delta_L2', 'delta_H2', 'stall_level', 'eL2', 'eH2'))
    return {'run': f'Package 4 item 2a: Poisson-Boltzmann, p = {p}, seed {seed}', 'columns': diffs, 'passed': ok}


def k2(out_root, package5_root, package4_root, reference_dir):
    runs = [k2_bl(out_root, package5_root, reference_dir, f) for f in ('bl_cheb_viscous', 'bl_sine_viscous')]
    runs.append(k2_pb(out_root, package4_root))
    out = {'check': 'K2', 'rtol': K2_RTOL, 'runs': runs, 'passed': all(r['passed'] for r in runs)}
    d = Path(out_root) / ITEM
    d.mkdir(parents=True, exist_ok=True)
    (d / 'k2.json').write_text(json.dumps(out, indent=2))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description='Package 6: checks K1 (LiL rows) and K2.')
    ap.add_argument('check', choices=('k1', 'k2'))
    ap.add_argument('--out', required=True)
    ap.add_argument('--package5')
    ap.add_argument('--package4')
    ap.add_argument('--reference-dir')
    a = ap.parse_args(argv)
    out = k1(a.out) if a.check == 'k1' else k2(a.out, a.package5, a.package4, a.reference_dir)
    print(json.dumps({'check': out['check'], 'passed': out['passed']}), flush=True)
    if not out['passed']:
        print(f'CHECK {a.check.upper()} FAILED: STOP AND WRITE TO THE ADVISOR (Section 9)', flush=True)
        raise SystemExit(1)


if __name__ == '__main__':
    main()
