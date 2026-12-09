"""
Package 6, item 6: the network runs, every method stopped by its own test (Section 8)
=====================================================================================

Item 6 carries Addendum 3 (``experiments/a3_networks.py``, whose code "stands") with the changes of
Section 8. This module holds item 6's settings in one place and builds each run's ``(module, config,
opt)`` from Package 1's (``a3_networks._setup``), changed only where Section 8 says.

**Problems (8.1)** (``BENCHES``):
- ``bratu_type``: the Bratu networks of Package 1 with item 1's source (``problems.bratu_type.PAPER``:
  lambda = 6.2, u* = 0.5 sin(pi x) sin(pi y) (1 + tanh(4 (x + y - 1)))): interior residual
  u_xx + u_yy + lambda exp(u) - s, boundary value zero, the Bratu point counts and 85 % / 15 % split,
  the Bratu start (pretraining to zero);
- ``bl``: viscous Buckley-Leverett, Package 1's networks;
- ``bl_gravity30``: Package 1's gravity networks with item 2's initial step (``ic_steepness`` = 30,
  ``ic_center`` 0.4 unchanged); point counts, loss weights and start as the viscous networks (Package 1
  sets them the same way for both cases), NiL-Q's inner cap as the viscous case;
- ``pb``: Poisson-Boltzmann with inclusions, as built for Addendum 3 (3.3), 15 % of the points on the
  boundary.
Burgers is not run.

**Sizes (8.4)** (``SIZES``): two hidden layers of width matched to P, and the deep network, 8 hidden layers
of width 20, at the point counts of P = 3,025 (Addendum 3, 3.2: ``a3_networks.DEEP_P``).

**NiL-Q's inner cap (8.2)** (``inner_cap``): the published schedule where it exists, beyond it its value at
the largest published size. Buckley-Leverett (both cases): 100, 200, 300, 400 at P = 64, 256, 576, 1,024;
400 above. Poisson-Boltzmann: 400 at every size. Bratu-type: Bratu's 300, 400, 400 at P = 25, 100, 225;
400 above. The deep network takes the cap of its point counts' P (3,025).

**The two weights (8.5)** (``WEIGHTS``): every network run is made at the networks' usual boundary weight,
10 (``nominal``), and at LiL-Q's weight of the problem (``lil``): 10^4 on the Bratu-type problem and both
Buckley-Leverett cases (``lambda_bc``, and ``lambda_ic`` on Buckley-Leverett), 10^3 on Poisson-Boltzmann
(``lambda_bc``). Nothing else changes between the two.

**Methods and devices (8.2)** (``DEVICES``): L-BFGS, Adam then L-BFGS and NiL-Q on the CPU and the A100;
the Levenberg-Marquardt (``p2_8_lm_networks.lm`` with SciPy's three tests, ``lilq.damped_lm``, as the
advisor's reply to the first report specifies in its 1.1) on the A100; the ``trf`` cross-check on the CPU,
seed 0.

**A run** (:func:`run`): Addendum 3's ``a3_networks.run`` with item 6's setup and Levenberg-Marquardt, the 1,200 s safeguard and its
own folder, ``<out>/P6_6/networks/<bench>_P<size>_w<weight>/<method>_s<seed>_<device>/``, holding
``run.json`` (with ``weight`` and ``lambda_bc``), the exit network (``network.pt``) and its solution on the
problem's test grid (``solution.npz``): the grid of :mod:`experiments.a3_grid` (the Bratu-type problem: u* on
the 201 x 201 grid; the gravity case: item 2's finite-difference reference, ``P6_2_bl_gravity30/reference``
under the same results root). The time with setup and pretraining is ``time_s``, without them
``solver_s`` (the Adam steps are in it: 8.6). No error is computed during the run.
"""

import dataclasses
import functools
import os
import sys
from pathlib import Path

_proj = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _proj not in sys.path:
    sys.path.insert(0, _proj)

ITEM = 'P6_6'
BENCHES = ('bratu_type', 'bl', 'bl_gravity30', 'pb')
SIZES = {'bratu_type': (25, 100, 225, 400, 625, 2500),
         'bl': (64, 256, 576, 1024, 2500),
         'bl_gravity30': (64, 256, 576, 1024, 2500),
         'pb': (100, 225, 400, 625, 2500)}
SEEDS = (0, 1, 2, 3, 4)
SAFEGUARD_S = 1200.0                # 8.6: the reply's safeguard, every run
GRAVITY_STEEPNESS = 30.0            # item 2's initial step
WEIGHTS = ('nominal', 'lil')
NOMINAL_WEIGHT = 10.0
LIL_WEIGHT = {'bratu_type': 1e4, 'bl': 1e4, 'bl_gravity30': 1e4, 'pb': 1e3}
BL_CAPS = {8: 100, 16: 200, 24: 300, 32: 400}       # Package 1's viscous schedule (experiments.run_bl)
BRATU_CAPS = {5: 300, 10: 400, 15: 400}             # Package 1's Bratu schedule (experiments.run_bratu)
PB_CAP = 400
DEVICES = {'nil_n': ('cpu', 'cuda'), 'nil_n_adam': ('cpu', 'cuda'), 'nil_q': ('cpu', 'cuda'), 'lm': ('cuda',),
           'trf': ('cpu',)}
METHODS = tuple(DEVICES)
GRAVITY_REFERENCE = 'P6_2_bl_gravity30/reference'   # item 2's finite-difference reference, under the results root
P1_BENCH = {'bratu_type': 'bratu_type', 'bl': 'bl', 'bl_gravity30': 'bl_gravity', 'pb': 'pb'}   # a3/p2_8's


def inner_cap(bench, P):
    """NiL-Q's inner cap at P (8.2): the published schedule, beyond it the value at its largest size."""
    n = int(round(P ** 0.5))
    if bench == 'pb':
        return PB_CAP
    caps = BRATU_CAPS if bench == 'bratu_type' else BL_CAPS
    if n in caps:
        return caps[n]
    if n > max(caps):
        return caps[max(caps)]
    raise ValueError(f'no published inner cap for {bench} at P = {P}')


def weight_value(bench, weight):
    if weight not in WEIGHTS:
        raise ValueError(f'weight must be one of {WEIGHTS}')
    return NOMINAL_WEIGHT if weight == 'nominal' else LIL_WEIGHT[bench]


def setup(bench, P, seed, deep=False, weight='nominal'):
    """``(module, config, opt)`` of one item 6 run: Package 1's (``a3_networks._setup``: the network seed,
    the shipped Halton draw on Poisson-Boltzmann, the deep network), with item 6's changes: the gravity
    step, the inner cap and the boundary (and initial) weight."""
    from experiments import a3_networks as a3n
    if bench not in BENCHES:
        raise ValueError(f'bench must be one of {BENCHES}')
    mod, config, opt = a3n._setup(P1_BENCH[bench], P, seed, deep)
    if bench == 'bl_gravity30':
        config = dataclasses.replace(config, ic_steepness=GRAVITY_STEEPNESS)
    w = weight_value(bench, weight)
    changes = {'max_inner_iters_nn': inner_cap(bench, a3n.DEEP_P if deep else P), 'lambda_bc': w}
    if bench in ('bl', 'bl_gravity30'):
        changes['lambda_ic'] = w
    return mod, config, dataclasses.replace(opt, **changes)


def size_label(P, deep):
    from experiments import a3_networks as a3n
    return a3n.size_label(P, deep)


def run_dir_of(out_root, bench, P, method, seed, device, weight, deep=False):
    return (Path(out_root) / ITEM / 'networks' / f'{bench}_P{size_label(P, deep)}_w{weight}'
            / f'{method}_s{seed}_{device}')


def grid_reference_dir(bench, out_root, reference_dir):
    """The folder :class:`a3_grid.Grid` reads: item 2's reference for the gravity case, else the delivered
    reference folder (viscous Buckley-Leverett; unused by the Bratu-type problem and Poisson-Boltzmann)."""
    return Path(out_root) / GRAVITY_REFERENCE if bench == 'bl_gravity30' else reference_dir


def grid(bench, out_root, reference_dir):
    from experiments import a3_grid
    return a3_grid.Grid(bench, grid_reference_dir(bench, out_root, reference_dir))


def solver_args(bench, method, weight):
    """What ``a3_networks.solve`` and ``run`` take for an item 6 run: the setup at the weight, and the
    Levenberg-Marquardt for ``lm``."""
    if method not in METHODS:
        raise ValueError(f'method must be one of {METHODS}')
    return {'setup': functools.partial(setup, weight=weight), 'damped_lm': method == 'lm'}


def run(bench, P, method, seed, weight, out_root, reference_dir=None, device='cpu', deep=False,
        safeguard_s=SAFEGUARD_S, tag='', grid_=None):
    """One item 6 run into its folder (module docstring); returns its record. A run this commit already
    finished with the same safeguard is not run again."""
    from experiments import a3_networks as a3n
    if device not in DEVICES[method]:
        raise ValueError(f'{method} runs on {DEVICES[method]} (8.2)')
    if method == 'trf' and seed != 0:
        raise ValueError('the trf cross-check runs at seed 0 only (8.2)')
    if method == 'nil_q' and (deep or P > 1024):
        raise ValueError('NiL-Q is not run at P = 2,500 or on the deep network (8.4)')
    return a3n.run(bench, P, method, seed, out_root, device=device, deep=deep, safeguard_s=safeguard_s, tag=tag,
                   grid=grid_ or grid(bench, out_root, reference_dir),
                   run_dir=run_dir_of(out_root, bench, P, method, seed, device, weight, deep),
                   extra={'item': ITEM, 'weight': weight, 'lambda_bc': weight_value(bench, weight)},
                   **solver_args(bench, method, weight))


def warm_up(bench, device, weight='nominal', safeguard_s=2.0):
    """Every method of the device once, untimed, at the problem's smallest size and a short safeguard, before
    the process's first timed run (Addendum 3, Section 4). Returns the seconds per method."""
    import time
    from experiments import a3_networks as a3n
    out = {}
    for method in METHODS:
        if device not in DEVICES[method]:
            continue
        t = time.perf_counter()
        a3n.solve(bench, SIZES[bench][0], method, 0, device, safeguard_s=safeguard_s,
                  **solver_args(bench, method, weight))
        out[method] = time.perf_counter() - t
    return out
