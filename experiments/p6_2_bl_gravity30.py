"""
Package 6, item 2: gravity Buckley-Leverett with the gentler initial step (LiL)
===============================================================================

The advisor's instructions of 7 December 2026, Section 4. The gravity case as delivered (nu = 0.1,
T = 0.175, boundary values, flux) with the initial step 1 - 1/(1 + exp(-30 (x - 0.4))): the case
``gravity30`` of ``p3_2_bl_certified.case_info`` (steepness and position are arguments of the problem,
``BLConfig.ic_steepness`` / ``ic_center``; the delivered runs keep 100).

Everything runs through Package 5 item 1's code (``p5_1_weights``) with this item's folder as its
results root, so the layout under ``<out>/P6_2_bl_gravity30/`` is Package 5 item 1's
(``P5_1_weights/<family>/P<P>_lam<w>/``, ``P5_1_weights/bl_reference/``) plus:

- ``reference/bl_fd_ref_gravity30_nu0.1.npz``: the L2 reference, by our finite-difference procedure
  (``p2_2_nu_refinement.refine``: 4,000 intervals, doubled until two solutions agree to 1e-6; the
  8,000-interval solution is the check, and is the field stored, as for the delivered gravity file);
- ``references.json``: the fine references' figures (Section 4): the H^{2,1} difference of p = 80 and
  88, and the L2 difference of p = 88 from the finite-difference reference, overall and for t > 0;
- ``terminal.csv``, ``compare_expected.csv``, ``reference_plot.npz``; ``timing/<family>_P<P>/``.

**Stages** (each a Grace step; a resubmitted job skips what it has):
- ``fd-reference``; ``fine --p 88`` and ``fine --p 80`` (lifted sine x Chebyshev, weight 10^4, from
  zero coefficients, the rule's returned iterate); ``choose`` (Package 5 item 1's: keep 88 with 80 if
  both stop by the rule, otherwise its recorded fallback 64 with 56);
- ``runs``: both spaces at P = 64, 256, 576, 1,024, 1,600, 2,304 (weight 10^4), and weights 10, 10^3,
  10^6 at P = 64 to 1,024, from zero coefficients; the viscous case at p = 40, 48, both spaces,
  weight 10^4, against the delivered viscous references (``--package5``);
- ``time``: clean timings at weight 10^4 (Package 5 item 3's protocol);
- ``summarize``: per run the rule step, stall level, L2 and H^{2,1} errors with delta_P (``gelsy``
  and ``gelsd``) and their ratios, the time; an H^{2,1} ratio only where delta_X exceeds the fine
  references' difference three times (``x_ratio_reported``), as before;
- **The larger sizes** (the advisor's reply to the gravity rows, 15 December 2026, Section 2): ``runs``
  and ``time`` with ``--family bl_sine_gravity30 --P 3136 4096`` (``EXTENSION_SIZES``; never run unless
  named); ``summarize`` includes them where present;
- ``plot``: the reference at t = 0, T/2, T on 401 points and on the 201 x 201 space-time grid.

Usage::

    python experiments/p6_2_bl_gravity30.py fd-reference --out <root>
    python experiments/p6_2_bl_gravity30.py fine --p 88 --out <root>
    python experiments/p6_2_bl_gravity30.py choose --out <root>
    python experiments/p6_2_bl_gravity30.py runs --out <root> --package5 <P5 root> --reference-dir <P2 reference dir> [--family bl_sine_gravity30] [--P 64]
    python experiments/p6_2_bl_gravity30.py time --out <root> --package5 <P5 root> --reference-dir <dir> [--family ...] [--P ...]
    python experiments/p6_2_bl_gravity30.py summarize --out <root> --package5 <P5 root> --reference-dir <dir> [--expected expected_bl_gravity30.json]
    python experiments/p6_2_bl_gravity30.py plot --out <root>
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

from experiments import p3_2_bl_certified as p32
from experiments import p5_1_weights as p51
from experiments.p4_common import write_csv
from lilq.provenance import save_provenance
from lilq.references import write_text_atomic
from lilq.source_lock import current_commit

ITEM = 'P6_2_bl_gravity30'
CASE = 'gravity30'
GRAVITY_FAMILIES = (f'bl_cheb_{CASE}', f'bl_sine_{CASE}')
VISCOUS_FAMILIES = ('bl_cheb_viscous', 'bl_sine_viscous')
SIZES = tuple(p * p for p in (8, 16, 24, 32, 40, 48))
OTHER_WEIGHTS = (10.0, 1e3, 1e6)
OTHER_SIZES = tuple(p * p for p in (8, 16, 24, 32))
VISCOUS_SIZES = (1600, 2304)
# The advisor's reply to the gravity rows (15 December 2026), Section 2: LiL-Q only at p = 56 and 64, the
# lifted sine space at weight 10^4, by this item's protocol. Run only when named (``--P``): the delivered
# item's jobs (no ``--P``) never start them.
EXTENSION_SIZES = (56 * 56, 64 * 64)
MAIN_WEIGHT = 1e4
P_FINE, P_FINE_NEIGHBOUR = 88, 80
PLOT_X = 401


def item_root(out_root):
    """This item's folder: Package 5 item 1's code takes it as its results root."""
    return Path(out_root) / ITEM


def own_reference_dir(out_root):
    return item_root(out_root) / 'reference'


def plan(extension=False):
    """``(family, P, weight)`` of every logged run of item 2; with ``extension``, the larger sizes of the
    reply to the gravity rows after them (``EXTENSION_SIZES``)."""
    runs = [(f, P, MAIN_WEIGHT) for f in GRAVITY_FAMILIES for P in SIZES]
    runs += [(f, P, w) for f in GRAVITY_FAMILIES for w in OTHER_WEIGHTS for P in OTHER_SIZES]
    runs += [(f, P, MAIN_WEIGHT) for f in VISCOUS_FAMILIES for P in VISCOUS_SIZES]
    if extension:
        runs += [(f'bl_sine_{CASE}', P, MAIN_WEIGHT) for P in EXTENSION_SIZES]
    return runs


def _named_extension(sizes):
    """Whether ``sizes`` names one of the larger sizes (they run only when named)."""
    return bool(sizes) and bool(set(sizes) & set(EXTENSION_SIZES))


def is_gravity(family):
    return p51.bl_parts(family)[1] == CASE


def has_own_reference(case):
    """A named gravity case (item 2's, and item 5's changed ones) has its references here; the delivered
    cases (``p3_2.CASES``) have Package 2's and Package 5's."""
    return case not in p32.CASES


def context(family, out_root, package5_root, reference_dir):
    """Package 5 item 1's ``Context``: this item's references for the new case, the delivered ones for
    the viscous case (``package5_root``, the Package 2 ``reference_dir``)."""
    case = p51.bl_parts(family)[1]
    if has_own_reference(case):
        return p51.Context(family, own_reference_dir(out_root), item_root(out_root), require_chosen=True)
    return p51.Context(family, reference_dir, package5_root, p51.p_ref_of(package5_root, case))


# ---------------------------------------------------------------- references

def fd_reference(out_root, case=CASE, **refine_kw):
    """The finite-difference reference of the case (item 2's; item 5's changed cases by the same
    procedure), written as the delivered ones are. ``refine_kw``: ``refine``'s ``first``, ``last``,
    ``agreement`` (tests only; the defaults are the procedure's)."""
    from experiments.p2_2_nu_refinement import AGREEMENT, FIRST_INTERVALS, refine
    from lilq.references import save_npz_atomic
    from problems.buckley_leverett import TEST_GRID
    path = own_reference_dir(out_root) / f'bl_fd_ref_{case}_nu0.1.npz'
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    config, _ = p32.physics_for(case)
    u, rec = refine(config, **refine_kw)
    x = np.linspace(*config.x_domain, TEST_GRID[0])
    t = np.linspace(0.0, config.T_final, TEST_GRID[1])
    meta = {'problem': f'Buckley-Leverett, gravity with the initial step 1 - 1/(1 + exp(-{config.ic_steepness:g} '
                       f'(x - {config.ic_center:g}))), nu = 0.1 (D = {config.D_coef:g}), N_g = {config.N_g:g}, '
                       f'M = {config.M_param:g}, T = {config.T_final:g}',
            'method': 'finite differences (problems.buckley_leverett.reference_solution), refined by doubling from '
                      f'{FIRST_INTERVALS} intervals until two successive solutions agree to {AGREEMENT:g}',
            'grid': '201 x 201, u[i, j] at (x[i], t[j])', **rec, 'commit': current_commit()}
    save_npz_atomic(path, x=x, t=t, u=u, meta=np.array(json.dumps(meta)))
    if not rec['passed']:
        raise RuntimeError(f'the finite-difference reference did not converge: {rec}')
    return path


def fine(out_root, p, case=CASE):
    """One fine reference (p = 88 or 80; item 5: 64 and 56): Package 5 item 1's ``bl_reference_run``."""
    if p51.reference_ok(case, p, item_root(out_root)) is None:
        return
    p51.bl_reference_run(case, p, item_root(out_root), own_reference_dir(out_root))


def choose(out_root, p_ref=P_FINE, case=CASE):
    return p51.choose(case, item_root(out_root), own_reference_dir(out_root), p_ref=p_ref)


def reference_record(out_root, case=CASE):
    """Section 4's figures: Package 5 item 1's record (the H^{2,1} difference of the two fine solutions,
    their L2 differences from the finite-difference reference), and the L2 difference of the finer one
    from the finite-difference reference for t > 0 (t = 0 is the initial step itself, as stored)."""
    root = item_root(out_root)
    p_ref = p51.p_ref_of(root, case, require_chosen=True)
    rec = p51.bl_reference_record(case, p_ref, root)
    beta, _ = p51.load_bl_reference(case, p_ref, root)
    (x, t), u = p32.load_reference(own_reference_dir(out_root), case)
    space = p32.TrialSpace('sine', p_ref, p32.case_info(case)['T'])
    v = p32.values_fn(space, (x, t))(beta).reshape(len(x), len(t))
    pos = t > 0
    rec['l2_vs_fd_t_positive'] = float(np.linalg.norm(v[:, pos] - u[:, pos]) / np.linalg.norm(u[:, pos]))
    rec['l2_vs_fd_recomputed'] = float(np.linalg.norm(v - u) / np.linalg.norm(u))
    with np.load(own_reference_dir(out_root) / f'bl_fd_ref_{case}_nu0.1.npz') as z:
        rec['fd_refinement'] = json.loads(str(z['meta']))
    rec['chosen'] = p51.chosen_record(root).get(case)
    return rec


# ---------------------------------------------------------------- runs, timings

def runs(out_root, package5_root, reference_dir, families=None, sizes=None):
    ctxs = {}
    for family, P, lam in plan(_named_extension(sizes)):
        if (families and family not in families) or (sizes and P not in sizes):
            continue
        if (p51.run_dir_of(item_root(out_root), family, P, lam) / 'run.json').exists():
            continue
        if family not in ctxs:
            ctxs[family] = context(family, out_root, package5_root, reference_dir)
        d = p51.run(family, P, lam, item_root(out_root), None, ctx=ctxs[family])
        print(f'  {family} {d.name}', flush=True)
    save_provenance(item_root(out_root))


def timing_dir(out_root, family, P):
    return item_root(out_root) / 'timing' / f'{family}_P{P}'


def time_runs(out_root, reference_dir, families=None, sizes=None):
    from experiments import p5_3_lil as p53
    for family, P, lam in plan(_named_extension(sizes)):
        if lam != MAIN_WEIGHT or (families and family not in families) or (sizes and P not in sizes):
            continue
        d = timing_dir(out_root, family, P)
        if (d / 'run.json').exists():
            continue
        variant, case = p51.bl_parts(family)
        ref = own_reference_dir(out_root) if case == CASE else reference_dir
        prob = p53.Problem('bl', P, ref, lam=lam, bl_variant=variant, bl_case=case)
        rec = p53.run_lilq(prob, out_root, timing=True, run_dir=d)
        print(f"  {family} P = {P}: {rec['time_s']:.4g} s, matches {rec['timing_matches']}", flush=True)
    save_provenance(item_root(out_root) / 'timing')


# ---------------------------------------------------------------- the summary

def summarize(out_root, package5_root, reference_dir, expected=None):
    root = item_root(out_root)
    records = {CASE: reference_record(out_root)}
    rows, ctxs = [], {}
    for family, P, lam in plan(extension=True):                # only the runs present are summarized
        d = p51.run_dir_of(root, family, P, lam)
        if not (d / 'run.json').exists():
            continue
        if family not in ctxs:
            ctxs[family] = (context(family, out_root, package5_root, reference_dir), {})
            case = p51.bl_parts(family)[1]
            if case != CASE:
                records[case] = p51.bl_reference_record(case, p51.p_ref_of(package5_root, case), package5_root)
        ctx, deltas = ctxs[family]
        if P not in deltas:
            dL2, dX = ctx.deltas(P)
            deltas[P] = (dL2, dX, ctx.deltas(P, driver='gelsd')[1])
        dL2, dX, dX_gelsd = deltas[P]
        gate = records[p51.bl_parts(family)[1]]['h21_diff_neighbour']
        row = p51.terminal_row(d, dL2, dX, gate)
        row.update(delta_X_gelsd=dX_gelsd, gate_h21_fine_difference=gate)
        if row.get('eX') is not None:
            row['eX_over_delta_gelsd'] = row['eX'] / dX_gelsd if row['x_ratio_reported'] else None
        t = timing_dir(out_root, family, P) / 'run.json'
        if lam == MAIN_WEIGHT and t.exists():
            tj = json.loads(t.read_text())
            row.update(time_s=tj['time_s'], timing_matches=tj['timing_matches'],
                       timed_returned_iterate=tj['returned_iterate'])
        rows.append(row)
    write_csv(root / 'terminal.csv', rows)
    write_text_atomic(root / 'references.json', json.dumps(records, indent=2, default=str))
    if expected:
        write_csv(root / 'compare_expected.csv', compare_expected(rows, expected))
    return rows, records


def compare_expected(rows, path):
    """Our H^{2,1} errors at weight 10^4 beside ``expected_bl_gravity30.json`` (the advisor's errors are
    against his p = 48 sine solution: only the first two figures of the larger errors are meaningful)."""
    exp = json.loads(Path(path).read_text())
    out = []
    for r in rows:
        family = r['family']
        if not is_gravity(family) or r['lam'] != MAIN_WEIGHT:
            continue
        variant = p51.bl_parts(family)[0]
        e = next((x for x in exp.get(variant, []) if x['P'] == r['P']), None)
        if e is None:
            continue
        theirs = e.get('err_direct', e['err'])
        out.append({'family': family, 'P': r['P'], 'returned_iterate': r['returned_iterate'],
                    'solves_advisor': e.get('it_direct', e.get('it_loop')), 'eX': r['eX'], 'eX_advisor': theirs,
                    'rel_diff': abs(r['eX'] - theirs) / theirs if r['eX'] is not None else None})
    return out


def plot(out_root, n_x=PLOT_X):
    """The reference (the fine sine solution kept by ``choose``) at t = 0, T/2, T on ``n_x`` points, and on
    the 201 x 201 space-time grid; the finite-difference reference beside it."""
    root = item_root(out_root)
    p_ref = p51.p_ref_of(root, CASE, require_chosen=True)
    beta, _ = p51.load_bl_reference(CASE, p_ref, root)
    T = p32.case_info(CASE)['T']
    space = p32.TrialSpace('sine', p_ref, T)
    x = np.linspace(0.0, 1.0, n_x)
    times = np.array([0.0, T / 2, T])
    lines = p32.values_fn(space, (x, times))(beta).reshape(n_x, 3)
    (xg, tg), u_fd = p32.load_reference(own_reference_dir(out_root), CASE)
    grid = p32.values_fn(space, (xg, tg))(beta).reshape(len(xg), len(tg))
    np.savez_compressed(root / 'reference_plot.npz', x=x, times=times, lines=lines, x_grid=xg, t_grid=tg,
                        u_grid=grid, u_fd=u_fd, p_ref=p_ref,
                        meta=np.array(json.dumps({'lines': 'lines[i, j] at (x[i], times[j])',
                                                  'grids': 'u[i, j] at (x_grid[i], t_grid[j])',
                                                  'reference': f'lifted sine x Chebyshev, p = {p_ref}, weight 1e4',
                                                  'commit': current_commit()})))


def main(argv=None):
    ap = argparse.ArgumentParser(description='Package 6, item 2: gravity Buckley-Leverett, steepness 30.')
    ap.add_argument('stage', choices=('fd-reference', 'fine', 'choose', 'runs', 'time', 'summarize', 'plot'))
    ap.add_argument('--out', required=True)
    ap.add_argument('--p', type=int)
    ap.add_argument('--package5')
    ap.add_argument('--reference-dir')
    ap.add_argument('--family', nargs='+')
    ap.add_argument('--P', type=int, nargs='+')
    ap.add_argument('--expected')
    a = ap.parse_args(argv)
    if a.stage == 'fd-reference':
        print(fd_reference(a.out), flush=True)
    elif a.stage == 'fine':
        fine(a.out, a.p)
    elif a.stage == 'choose':
        print(json.dumps(choose(a.out), indent=2), flush=True)
    elif a.stage == 'runs':
        runs(a.out, a.package5, a.reference_dir, a.family, a.P)
    elif a.stage == 'time':
        time_runs(a.out, a.reference_dir, a.family, a.P)
    elif a.stage == 'summarize':
        summarize(a.out, a.package5, a.reference_dir, a.expected)
    else:
        plot(a.out)


if __name__ == '__main__':
    main()
