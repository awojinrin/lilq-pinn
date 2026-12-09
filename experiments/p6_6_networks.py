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
"""

import dataclasses
import os
import sys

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
