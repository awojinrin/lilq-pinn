"""
Package 5, Addendum 3: the SU estimate of the whole addendum (Section 7, steps 2 and 3)
=====================================================================================

From the seed-0 runs of the estimate stage (Levenberg-Marquardt on the CPU, L-BFGS on
the CPU and the A100), the SUs of every network run of Section 3.2, five seeds each.

**Rules** (stated, not fitted):
- A run's cost is its ``time_s`` (setup, pretraining, solver) plus ``OVERHEAD_S`` (its
  solution on the test grid, saving, the process's share of start-up).
- Levenberg-Marquardt and L-BFGS: each seed costs what seed 0 cost.
- Adam then L-BFGS: L-BFGS's cost plus 10,000 Adam steps at L-BFGS's measured seconds
  per evaluation (an Adam step is one evaluation), at most the safeguard.
- NiL-Q: L-BFGS's cost. An assumption: on the laptop, NiL-Q under Algorithm 1's rule
  took about as long as L-BFGS (DECISIONS, the update of 19 November).
- A whole CPU node runs one run at a time (48 SU/h); a two-A100 node runs two (192 SU/h,
  so 96 SU per run-hour). Item 3's layout.
- A configuration whose seed-0 run is missing is costed at the safeguard (the worst case).

``estimate.json`` and ``estimate.md`` under ``<out>/A3``: per method and device, the
run-hours and SUs; the total; the part already spent (the seed-0 runs); the cap
(12,000 SU) and whether the estimate is within it; and the 25% line of Section 7.

Usage::

    python experiments/a3_estimate.py --out <root of the estimate stage>
"""

import argparse
import json
import os
import sys
from pathlib import Path

_proj = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _proj not in sys.path:
    sys.path.insert(0, _proj)

ITEM = 'A3'
CAP_SU = 12_000                    # Section 7
OVER_LINE = 1.25                   # Section 7: write if the cost passes the estimate by more than 25%
OVERHEAD_S = 60.0
SAFEGUARD_S = 3600.0
ADAM_STEPS = 10_000
SEEDS = 5
SU_PER_RUN_HOUR = {'cpu': 48.0, 'cuda': 96.0}
LBFGS_TYPE = ('nil_n', 'nil_n_adam', 'nil_q')


def configurations():
    """``(bench, size)`` of Section 3.2: the two-layer sizes and the deep network."""
    from experiments.a3_networks import SIZES
    return [(b, str(P)) for b, sizes in SIZES.items() for P in sizes] + [(b, '8x20') for b in SIZES]


def seed0(out_root):
    """``{(bench, size, method, device): run.json}`` of the seed-0 runs."""
    out = {}
    for rj in sorted((Path(out_root) / ITEM / 'networks').glob('*/*_s0_*/run.json')):
        rec = json.loads(rj.read_text())
        out[(rec['benchmark'], rec['size'], rec['method_key'], rec['device'])] = rec
    return out


def run_cost_s(rec):
    return (SAFEGUARD_S if rec is None else rec['time_s']) + OVERHEAD_S


def adam_cost_s(rec):
    """Adam then L-BFGS, from the L-BFGS run: plus 10,000 evaluations at its seconds per evaluation."""
    if rec is None or not rec.get('evaluations'):
        return SAFEGUARD_S + OVERHEAD_S
    per = rec['solver_s'] / rec['evaluations']
    return min(rec['time_s'] + ADAM_STEPS * per, SAFEGUARD_S) + OVERHEAD_S


def estimate(out_root):
    runs = seed0(out_root)
    rows, missing = [], []
    for bench, size in configurations():
        lm = runs.get((bench, size, 'lm', 'cpu'))
        if lm is None:
            missing.append(f'{bench} {size} lm cpu')
        rows.append({'bench': bench, 'size': size, 'method': 'lm', 'device': 'cpu', 'seed0_s': run_cost_s(lm),
                     'measured': lm is not None, 'per_seed_s': run_cost_s(lm), 'spent_s': run_cost_s(lm) if lm else 0.0})
        for device in ('cpu', 'cuda'):
            lb = runs.get((bench, size, 'nil_n', device))
            if lb is None:
                missing.append(f'{bench} {size} nil_n {device}')
            for method in LBFGS_TYPE:
                per = adam_cost_s(lb) if method == 'nil_n_adam' else run_cost_s(lb)
                rows.append({'bench': bench, 'size': size, 'method': method, 'device': device,
                             'measured': lb is not None, 'per_seed_s': per,
                             'spent_s': run_cost_s(lb) if (method == 'nil_n' and lb is not None) else 0.0})
    by = {}
    for r in rows:
        k = f"{r['method']} {r['device']}"
        b = by.setdefault(k, {'run_hours': 0.0, 'su': 0.0, 'spent_su': 0.0})
        h = SEEDS * r['per_seed_s'] / 3600
        b['run_hours'] += h
        b['su'] += h * SU_PER_RUN_HOUR[r['device']]
        b['spent_su'] += r['spent_s'] / 3600 * SU_PER_RUN_HOUR[r['device']]
    total = sum(b['su'] for b in by.values())
    spent = sum(b['spent_su'] for b in by.values())
    return {'by_method_device': by, 'network_su': total, 'spent_su_seed0': spent, 'remaining_su': total - spent,
            'cap_su': CAP_SU, 'within_cap': total <= CAP_SU, 'write_if_cost_passes_su': OVER_LINE * total,
            'missing_seed0': missing, 'rows': rows,
            'rules': {'overhead_s': OVERHEAD_S, 'safeguard_s': SAFEGUARD_S, 'adam_steps': ADAM_STEPS, 'seeds': SEEDS,
                      'su_per_run_hour': SU_PER_RUN_HOUR,
                      'nil_q': "costed as L-BFGS (an assumption)", 'missing': 'costed at the safeguard'}}


def markdown(e):
    lines = ['| Method | Device | Run-hours (5 seeds) | SU |', '|---|---|---|---|']
    for k, b in sorted(e['by_method_device'].items()):
        m, d = k.split()
        lines.append(f"| {m} | {d} | {b['run_hours']:.1f} | {b['su']:,.0f} |")
    lines += ['', f"Network runs: **{e['network_su']:,.0f} SU** (of which the seed-0 runs already spent "
              f"{e['spent_su_seed0']:,.0f}); the LiL runs and the checks are the estimate stage's own (sacct).",
              f"Cap: {e['cap_su']:,} SU. Within the cap: **{'yes' if e['within_cap'] else 'NO: send and wait'}** "
              f"(Section 7, step 3).",
              f"Section 7's line: write if the cost passes {e['write_if_cost_passes_su']:,.0f} SU.",
              f"Seed-0 runs missing (costed at the safeguard): {len(e['missing_seed0'])}."]
    return '\n'.join(lines) + '\n'


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    e = estimate(a.out)
    d = Path(a.out) / ITEM
    d.mkdir(parents=True, exist_ok=True)
    (d / 'estimate.json').write_text(json.dumps(e, indent=2))
    (d / 'estimate.md').write_text(markdown(e), encoding='utf-8')
    print(markdown(e), flush=True)


if __name__ == '__main__':
    main()
