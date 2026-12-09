"""
Package 6: checks K1 and K2 (Section 9)
=======================================

**K1, the manufactured problem (LiL rows).** With u* and its exact derivatives in place of the trial
function, the Bratu-type interior residual (``p2_16_certified.bratu_residual``, the expression the rows
and their torch twin use) is at most ``K1_TOL`` relative to the source at the interior collocation
points, and u* on the boundary rows' points is zero (at most ``K1_BOUNDARY_TOL`` relative to max |u*|:
sin(pi) is 1.2e-16 in floating point, not 0). Checked at every size of item 1 and at the item 5 data.
**K1, the network half** (item 6, ``k1_networks``): u* in place of the network, on the Bratu-type
networks' own points at every size of item 6 (``p6_6_networks``). Two residuals are checked, the ones the
solvers use: Package 1's autograd residual (``problems.bratu``, L-BFGS and NiL-Q), with u* as a torch module,
and item 3's Taylor-mode residual (``p2_8_lm_networks``, Levenberg-Marquardt and ``trf``), with u*'s exact
sympy derivatives. Each, minus the source, is at most ``K1_TOL`` relative to the source; u* on the boundary
points is at most ``K1_BOUNDARY_TOL`` relative to max |u*|, as for the rows.

**K5, the gravity networks** (item 6, ``k5_gravity``): with ``ic_steepness`` = 100, the loss before the first
iteration equals that of the Package 1 gravity run at the same size and seed (``K5_GRAVITY_TOL`` relative),
read from Package 1's ``four_method_tables.csv`` (the first entry of ``loss_history_every_10``). One run:
P = 1,024, seed 0, on the CPU, as Package 1's CPU run.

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

**K3, the estimate** (``lilq.estimate``). Three rows of ``expected_estimate.json``, chosen before
running them: Bratu-type P = 169, Burgers P = 289 and Poisson-Boltzmann (Chebyshev, seed 0) P = 196,
each enriched by 4 modes per direction on its own point set (the file's enrichment). The error, the
estimate (relative to the reference's norm) and q agree to two figures (``K3_RTOL``, as item 1's
comparison). The linear half (elasticity: the enriched step equals the difference of the two solutions
to 1e-10) is ``k3_linear``.

Usage::

    python experiments/p6_checks.py k1 --out <root>
    python experiments/p6_checks.py k2 --out <root> --package5 <P5 results root> --package4 <P4 results root> --reference-dir <dir>
    python experiments/p6_checks.py k3 --out <root> --expected expected_estimate.json
    python experiments/p6_checks.py k1n --out <root>
    python experiments/p6_checks.py k5g --out <root> --package1-tables <Package 1 four_method_tables.csv>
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
K3_RTOL = 0.05
K3_ROWS = (('bratu_type', 13, 17), ('burgers', 17, 21), ('pb_cheb', 14, 18))   # (key, p, p + 4); P = p^2
K3_LINEAR_TOL = 1e-10
K5_GRAVITY_TOL = 1e-12
K5_GRAVITY_RUN = (1024, 0, 'cpu')    # (P, seed, device): Package 1's CPU gravity run
K3_COLUMNS = (('error_returned_relative', 'error'), ('estimate_relative', 'estimate'), ('q', 'q'))   # (ours, his)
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



class _Caught(Exception):
    pass


def _network_start(bench, P, seed, deep=False, steepness=None, pretrain=True, device='cpu'):
    """What item 6's runner hands its solver at the start of one run (the network after pretraining, the
    points, ``pde_fn``, ``bc_fn``, the weights), caught before any solver step. ``steepness``: the gravity
    step in place of item 2's; ``pretrain`` False skips the pretraining (the points do not depend on it)."""
    import contextlib
    import dataclasses
    from unittest import mock
    import torch
    from experiments import p6_6_networks as p66
    torch.set_default_dtype(torch.float64)
    mod, config, opt = p66.setup(bench, P, seed, deep)
    if steepness is not None:
        config = dataclasses.replace(config, ic_steepness=float(steepness))
    got = {}

    def catch(pde_fn, bc_fn, model, x_pde, y_pde, bc_data, lambda_pde=1.0, lambda_bc=10.0, lambda_ic=10.0, **_):
        got.update(pde_fn=pde_fn, bc_fn=bc_fn, model=model, x_pde=x_pde, y_pde=y_pde, bc_data=bc_data,
                   lambdas=(lambda_pde, lambda_bc, lambda_ic))
        raise _Caught

    with contextlib.ExitStack() as stack:
        stack.enter_context(mock.patch.object(mod, 'solve_nil_n', catch))
        if not pretrain:
            stack.enter_context(mock.patch.object(mod, 'pretrain_nn', lambda *a, **k: 0.0))
        try:
            mod.run_nil_n(config, opt, device=torch.device(device), verbose=False)
        except _Caught:
            pass
    got['config'] = config
    return got


def _u_star_module(problem):
    """u* as a torch module of the networks' input (n, 2) -> (n, 1), so that Package 1's autograd residual
    differentiates it exactly as it differentiates a network."""
    import torch

    class UStar(torch.nn.Module):
        def forward(self, xy):
            x, y = xy[:, 0:1], xy[:, 1:2]
            return (problem.amplitude * torch.sin(math.pi * x) * torch.sin(math.pi * y)
                    * (1 + torch.tanh(problem.steepness * (x + y - problem.center))))
    return UStar()


def k1_network_size(P, deep=False):
    """K1's network half at one size of item 6 (see the module docstring)."""
    import torch
    from experiments import p2_8_lm_networks as p28
    g = _network_start('bratu_type', P, 0, deep, pretrain=False)
    config, x_pde, y_pde = g['config'], g['x_pde'], g['y_pde']
    problem = config.manufactured
    X = torch.cat([x_pde.reshape(-1, 1), y_pde.reshape(-1, 1)], 1).detach()
    s = p28.interior_source('bratu_type', X, config)
    s_max = float(s.abs().max())
    autograd = g['pde_fn'](_u_star_module(problem), x_pde, y_pde).reshape(-1)       # minus s inside
    x, y = X[:, 0].numpy(), X[:, 1].numpy()
    c = problem.components(x, y)
    t = lambda k: torch.as_tensor(c[k])  # noqa: E731
    taylor = p28.pde_function('bratu_type', config)(t('u'), torch.stack([t('u_x'), t('u_y')], -1),
                                                    torch.stack([t('u_xx'), t('u_yy')], -1)) - s
    edge = max(float(np.max(np.abs(problem.components(Xb[:, 0].numpy(), Xb[:, 1].numpy())['u'])))
               for _, _, Xb, _ in p28.boundary_blocks('bratu_type', g['bc_data']))
    out = {'P': a3_deep_p() if deep else P, 'size': '8x20' if deep else str(P), 'n_interior': int(x.size),
           'n_boundary': int(sum(len(Xb) for _, _, Xb, _ in p28.boundary_blocks('bratu_type', g['bc_data']))),
           'autograd_interior_relative': float(autograd.detach().abs().max()) / s_max,
           'taylor_interior_relative': float(taylor.abs().max()) / s_max,
           'boundary_relative': edge / float(np.max(np.abs(c['u'])))}
    out['passed'] = bool(out['autograd_interior_relative'] <= K1_TOL and out['taylor_interior_relative'] <= K1_TOL
                         and out['boundary_relative'] <= K1_BOUNDARY_TOL)
    return out


def a3_deep_p():
    from experiments import a3_networks as a3n
    return a3n.DEEP_P


def k1_networks(out_root=None):
    from experiments import p6_6_networks as p66
    rows = [k1_network_size(P) for P in p66.SIZES['bratu_type']] + [k1_network_size(p66.SIZES['bratu_type'][0], deep=True)]
    out = {'check': 'K1 (networks)', 'tol_interior': K1_TOL, 'tol_boundary': K1_BOUNDARY_TOL,
           'problem': PAPER.describe(), 'rows': rows, 'passed': all(r['passed'] for r in rows)}
    if out_root is not None:
        d = Path(out_root) / ITEM
        d.mkdir(parents=True, exist_ok=True)
        (d / 'k1_networks.json').write_text(json.dumps(out, indent=2))
    return out


def package1_start_loss(tables_csv, P, seed, device, benchmark='bl_gravity', method='NiL-N'):
    """The loss before the first iteration of one Package 1 run: the first entry of its
    ``loss_history_every_10`` in ``four_method_tables.csv``."""
    for r in read_csv(tables_csv):
        if (r['benchmark'], r['P'], r['method'], r['seed'], r['device']) == (benchmark, str(P), method, str(seed), device):
            first = json.loads(r['loss_history_every_10'])[0]
            if int(first[0]) != 0:
                raise ValueError(f'the history of {benchmark} P = {P} seed {seed} does not start at iteration 0')
            return float(first[1])
    raise KeyError(f'no Package 1 run {benchmark} P = {P} {method} seed {seed} {device} in {tables_csv}')


def k5_gravity(out_root, package1_tables, run=K5_GRAVITY_RUN):
    """K5's gravity check (see the module docstring)."""
    from lilq.solvers import weighted_loss
    P, seed, device = run
    g = _network_start('bl_gravity30', P, seed, steepness=100.0, device=device)
    ours = float(weighted_loss(g['pde_fn'](g['model'], g['x_pde'], g['y_pde']), g['bc_fn'], g['model'],
                               g['bc_data'], *g['lambdas'])[0].detach())
    theirs = package1_start_loss(package1_tables, P, seed, device)
    out = {'check': 'K5 (gravity networks at steepness 100)', 'P': P, 'seed': seed, 'device': device,
           'loss_item6': ours, 'loss_package1': theirs, 'relative_difference': abs(ours - theirs) / abs(theirs),
           'tol': K5_GRAVITY_TOL}
    out['passed'] = bool(out['relative_difference'] <= K5_GRAVITY_TOL)
    if out_root is not None:
        d = Path(out_root) / ITEM
        d.mkdir(parents=True, exist_ok=True)
        (d / 'k5_gravity.json').write_text(json.dumps(out, indent=2))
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


# ---------------------------------------------------------------- K3

def k3_config(key):
    from experiments import p6_problems as pr
    return {'bratu_type': pr.BratuType, 'burgers': pr.Burgers,
            'pb_cheb': lambda: pr.PoissonBoltzmann('cheb', seed=0)}[key]()


def k3_rows(expected_path=None):
    """The three rows, ours beside the advisor's. Without ``expected_path`` (Grace: his files are not
    in the bundle) ours are recorded with ``advisor`` None and ``passed`` None; the comparison is then
    made at the assembly on the laptop (``k3_compare``), as Package 5's comparisons were."""
    from experiments.p4_common import iterate_to_rule
    from lilq import estimate as es
    exp = json.loads(Path(expected_path).read_text()) if expected_path else None
    out = []
    for key, p, p_plus in K3_ROWS:
        cfg = k3_config(key)
        c, k_s, _, _ = iterate_to_rule(cfg.system(p), cfg.start(p))
        o, _ = es.estimate(cfg, p, c, p_plus, 'own', repeats=0)
        cols = {theirs: {'ours': o[ours], 'advisor': None, 'relative_difference': None, 'within': None}
                for ours, theirs in K3_COLUMNS}
        out.append({'key': key, 'P': p * p, 'row': f'{key} P = {p * p}, + 4 own', 'rule_step': k_s,
                    'columns': cols, 'passed': None})
    return k3_compare(out, exp) if exp is not None else out


def k3_compare(rows, expected):
    """Fill in the advisor's values (``expected``: his expected_estimate.json, loaded) and the verdicts."""
    for r in rows:
        e = next(x for x in expected[r['key']] if x['P'] == r['P'])
        for theirs, col in r['columns'].items():
            rel = abs(col['ours'] - e[theirs]) / abs(e[theirs])
            col.update(advisor=e[theirs], relative_difference=rel, within=rel <= K3_RTOL)
        r['passed'] = all(c['within'] for c in r['columns'].values())
    return rows


def k3_linear(sizes=(5, 10, 15, 20), enrich=(2, 5), points='own'):
    """K3, linear half: on elasticity (P2-10's compatible solution, item 3's sizes and enrichments) the
    enriched step from the solution in V equals the solution in V+ minus the solution in V. Both solutions
    come from the delivered route, ``solve_elasticity``, independent of ``lilq.estimate``; the step from
    ``es.estimate`` on ``points`` (the check is on 'own', item 3's set for elasticity; 'same' is the
    tests' negative control). Cutoff: max |difference| / max |theta_{V+}| <= 1e-10."""
    from experiments.p6_problems import Elasticity
    from lilq import estimate as es
    from problems.elasticity import CompatibleManufacturedElasticityPhysics, ElasticityConfig, solve_elasticity
    cfg_of = Elasticity()

    def delivered(N):
        cfg = ElasticityConfig(N_x=N, N_y=N, k_ratio=cfg_of.k_ratio)
        r = solve_elasticity(cfg, verbose=False, physics=CompatibleManufacturedElasticityPhysics(cfg),
                             diagnostics=False)
        return np.concatenate([r['theta_u'], r['theta_v']])

    rows = []
    for N in sizes:
        theta = delivered(int(N))
        for k in enrich:
            theta_plus = delivered(int(N) + k)
            c0 = cfg_of.embed(theta, N, N + k)
            o, c_plus = es.estimate(cfg_of, N, theta, N + k, points=points, repeats=0)
            step, target = c_plus - c0, theta_plus - c0
            diff = float(np.max(np.abs(step - target)) / np.max(np.abs(theta_plus)))
            rows.append({'N': int(N), 'N_plus': int(N) + k, 'rel_max_diff': diff,
                         'estimate_over_error': o['estimate_over_error'], 'q': o['q'],
                         'passed': diff <= K3_LINEAR_TOL})
    return {'tol': K3_LINEAR_TOL, 'rows': rows, 'passed': all(r['passed'] for r in rows)}


def k3(out_root, expected_path=None):
    """Without ``expected_path`` the verdict is the linear half's; the rows wait for the assembly
    (``rows_compared`` False)."""
    rows = k3_rows(expected_path)
    lin = k3_linear()
    compared = expected_path is not None
    out = {'check': 'K3', 'rtol': K3_RTOL, 'rows': rows, 'rows_compared': compared, 'linear': lin,
           'passed': (all(r['passed'] for r in rows) if compared else True) and lin['passed']}
    d = Path(out_root) / ITEM
    d.mkdir(parents=True, exist_ok=True)
    (d / 'k3.json').write_text(json.dumps(out, indent=2))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description='Package 6: checks K1 (LiL rows), K2 and K3.')
    ap.add_argument('check', choices=('k1', 'k2', 'k3', 'k1n', 'k5g'))
    ap.add_argument('--expected', help='K3: expected_estimate.json (without it: the linear half, the rows recorded for the assembly)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--package5')
    ap.add_argument('--package4')
    ap.add_argument('--reference-dir')
    ap.add_argument('--package1-tables', help="K5: Package 1's four_method_tables.csv")
    a = ap.parse_args(argv)
    if a.check == 'k1':
        out = k1(a.out)
    elif a.check == 'k1n':
        out = k1_networks(a.out)
    elif a.check == 'k5g':
        out = k5_gravity(a.out, a.package1_tables)
    elif a.check == 'k2':
        out = k2(a.out, a.package5, a.package4, a.reference_dir)
    else:
        out = k3(a.out, a.expected)
    print(json.dumps({'check': out['check'], 'passed': out['passed']}), flush=True)
    if not out['passed']:
        print(f'CHECK {a.check.upper()} FAILED: STOP AND WRITE TO THE ADVISOR (Section 9)', flush=True)
        raise SystemExit(1)


if __name__ == '__main__':
    main()
