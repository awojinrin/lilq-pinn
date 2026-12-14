"""
Package 6, item 6: the run lists and the command line of the Grace jobs
=======================================================================

Section 10's order for item 6 without the gravity case: the LiL runs; seed 0 of every network configuration
at both weights (8.5) with the ``trf`` cross-check; the remaining seeds; the one-hidden-layer set. This
module holds the run lists of those stages and the commands the jobs call. The runs themselves are
``p6_6_networks.run`` and ``p6_6_lil.run``.

**The seed-0 stage** (``seed0_runs``): for each problem, weight and device, the seed-0 runs of the table of
8.4:
- configurations up to 1,024 parameters (``SMALL``): L-BFGS, Adam then L-BFGS and NiL-Q on both devices; the
  Levenberg-Marquardt on the A100; ``trf`` on the CPU;
- P = 2,500 and the deep network (``LARGE``): L-BFGS on both devices; the Levenberg-Marquardt on the A100;
  ``trf`` on the CPU. Adam then L-BFGS runs "on the device chosen for L-BFGS", so its seed-0 run waits for
  both L-BFGS seed-0 runs (``adam_large_runs``).

**The device choice** (:func:`choose`): the advisor's reply to the first report, 1.3: the device whose seed-0
L-BFGS run has the shorter ``time_s`` (setup and pretraining included), chosen per weight (8.5). Written to
``<out>/P6_6/device_choice/<bench>_P<size>_w<weight>.json``. The rule is applied as written when both runs
reached the safeguard (their ``time_s`` then differ by setup and pretraining only), and the report says so.

**The remaining seeds** (``rest_runs``), from the table of 8.4, at both weights:
- configurations up to 1,024 parameters: seeds 1 to 4 of L-BFGS, Adam then L-BFGS and NiL-Q on both devices,
  and of the Levenberg-Marquardt on the A100;
- P = 2,500 and the deep network: seeds 1 and 2 of L-BFGS and of Adam then L-BFGS on the device chosen at
  seed 0, and of the Levenberg-Marquardt on the A100.
The choices are read from one committed file, ``CHOICES_FILE``, written from the seed-0 stage's results by
``freeze_choices``, so that the jobs on every account read the same input.

**S5, repeatability** (:func:`repeat_runs`): Addendum 3 repeats one configuration per method (Burgers, which
item 6 does not run). Item 6 repeats viscous Buckley-Leverett, P = 64, seed 0, at the nominal weight, each
method on its device (the Levenberg-Marquardt on the A100), and the LiL ``trf`` and LiL-N runs at P = 64,
into ``<out>/repeat``.

**The A100 pairs**: two runs side by side on a two-A100 node, one per GPU (Package 5 item 3's layout, the
user's decision of 16 November 2026), behind Addendum 3's solo check and pairing gate
(``a3_networks.solo``, ``gate``, ``pairing``: seconds per evaluation, within 5 %). The gate's configuration
is L-BFGS at P = 2,500, seed 0, at the job's weight (``GATE``).

Usage (the jobs; ``--require-openmp module`` on Grace)::

    python experiments/p6_6_jobs.py net   --bench B --weight W --device D --part i/n --out <root> --reference-dir <ref>
    python experiments/p6_6_jobs.py net   --stage rest --bench B --weight W --device D --part i/n --out <root> ...
    python experiments/p6_6_jobs.py freeze-choices --out <seed-0 root>   (writes CHOICES_FILE, laptop)
    python experiments/p6_6_jobs.py lil   --bench B [--sizes P ...] [--methods trf lbfgs] --out <root> --reference-dir <ref>
    python experiments/p6_6_jobs.py adam-large --bench B --weight W --device D --part i/n --out <root> --reference-dir <ref>
    python experiments/p6_6_jobs.py repeat --device D --out <root> --reference-dir <ref>
    python experiments/p6_6_jobs.py solo  --bench B --weight W [--gate G] --out <root>
    python experiments/p6_6_jobs.py gate  --bench B --weight W --gpu G --out <root>
    python experiments/p6_6_jobs.py pairing --out <root>
    python experiments/p6_6_jobs.py s3    --out <root>
    python experiments/p6_6_jobs.py list  [--stage seed0]          (the run counts, for the job generator)
    python experiments/p6_6_jobs.py list  --stage adam-large --device D --out <root>   (prints how many)
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

_proj = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _proj not in sys.path:
    sys.path.insert(0, _proj)

import lilq.blas_threads  # noqa: F401  (must import before numpy)
import numpy  # noqa: F401  (before torch: the GCC module's OpenMP library)

from experiments import p6_6_networks as p66

ITEM = p66.ITEM
STAGE_BENCHES = ('bratu_type', 'bl', 'pb')          # item 6 without the gravity case (Section 10)
DEEP_P = 3025                                       # a3_networks.DEEP_P (the deep network at P = 3,025's points)
SMALL = {b: tuple(P for P in p66.SIZES[b] if P <= 1024) for b in p66.BENCHES}
LARGE = ((2500, False), (DEEP_P, True))
SMALL_METHODS = {'cpu': ('nil_n', 'nil_n_adam', 'nil_q', 'trf'), 'cuda': ('nil_n', 'nil_n_adam', 'nil_q', 'lm')}
LARGE_METHODS = {'cpu': ('nil_n', 'trf'), 'cuda': ('nil_n', 'lm')}
GATE = (2500, False, 'nil_n')                       # the pairing gate's configuration (seed 0, the job's weight)
REPEAT = ('bl', 64, 0, 'nominal')                   # S5: bench, P, seed, weight
REPEAT_LIL = ('bl', 64)
ADAM_GATE_ITEM = f'{ITEM}/adam_large'               # the Adam-large A100 job's gate checks
ADAM_GATE = ('bl', 'nominal')                       # its gate's problem and weight (GATE's configuration)
REST_SEEDS = {'small': (1, 2, 3, 4), 'large': (1, 2)}     # 8.4: seeds 0 to 4; at the large sizes seeds 0 to 2
REST_SMALL_METHODS = {'cpu': ('nil_n', 'nil_n_adam', 'nil_q'), 'cuda': ('nil_n', 'nil_n_adam', 'nil_q', 'lm')}
CHOSEN_METHODS = ('nil_n', 'nil_n_adam')                  # on the device chosen at seed 0 (8.4, the reply's 1.3)
CHOICES_FILE = Path(_proj) / 'data' / 'package6' / 'item6_device_choice.json'
AFFINITY_ITEM = f'{ITEM}/affinity'                  # the CPU-affinity diagnostic's windows (stage p6a)
TIMES_FILE = Path(_proj) / 'data' / 'package6' / 'item6_seed0_times.json'   # the remaining seeds' job plan


def seed0_runs(bench, weight, device):
    """The seed-0 stage's runs of one problem, weight and device: ``[(P, deep, method, seed), ...]``, sizes in
    increasing order, then the deep network (Adam then L-BFGS at the large sizes apart: ``adam_large_runs``)."""
    if weight not in p66.WEIGHTS or device not in SMALL_METHODS:
        raise ValueError(f'weight in {p66.WEIGHTS}, device in {tuple(SMALL_METHODS)}')
    runs = [(P, False, m, 0) for P in SMALL[bench] for m in SMALL_METHODS[device]]
    return runs + [(P, deep, m, 0) for P, deep in LARGE for m in LARGE_METHODS[device]]


def choice_key(bench, P, deep, weight):
    return f'{bench}_P{size_name(P, deep)}_w{weight}'


def freeze_choices(out_root, benches=STAGE_BENCHES, path=CHOICES_FILE):
    """``CHOICES_FILE`` from a seed-0 stage's results: every large configuration of ``benches`` at both weights,
    recomputed from the seed-0 L-BFGS runs (:func:`choose`). Rows already in the file for other problems are
    kept (the gravity case is added after its own seed-0 stage); a row that would change raises. Raises if a
    configuration has no device chosen. Returns the file's rows."""
    path = Path(path)
    rows = json.loads(path.read_text()) if path.exists() else {}
    for bench in benches:
        for weight in p66.WEIGHTS:
            for P, deep in LARGE:
                row = choose(out_root, bench, P, deep, weight)
                key = choice_key(bench, P, deep, weight)
                if row['device'] is None:
                    raise ValueError(f'{key}: no device chosen ({row["reason"]})')
                if key in rows and rows[key]['device'] != row['device']:
                    raise ValueError(f'{key}: {rows[key]["device"]} in {path.name}, {row["device"]} now')
                rows[key] = row
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(sorted(rows.items())), indent=2) + '\n', encoding='utf-8', newline='\n')
    return rows


def time_key(bench, weight, P, deep, method, device):
    return f'{bench}|w{weight}|P{size_name(P, deep)}|{method}|{device}'


def freeze_times(out_root, path=TIMES_FILE):
    """``TIMES_FILE`` from a seed-0 stage's results: ``time_s`` of every seed-0 network run (its ``run.json``),
    keyed by ``time_key``. The job generator of the remaining seeds plans with it. Returns the rows."""
    rows = {}
    for rj in sorted((Path(out_root) / ITEM / 'networks').glob('*/*_s0_*/run.json')):
        rec = json.loads(rj.read_text())
        key = time_key(rec['benchmark'], rec['weight'], rec['P'], rec['deep'], rec['method_key'], rec['device'])
        rows[key] = rec['time_s']
    if not rows:
        raise ValueError(f'no seed-0 network run under {out_root}')
    Path(path).write_text(json.dumps(dict(sorted(rows.items())), indent=2) + '\n', encoding='utf-8', newline='\n')
    return rows


def chosen_device(bench, P, deep, weight, path=CHOICES_FILE):
    """The device chosen at seed 0 for one large configuration and weight, from ``CHOICES_FILE``."""
    rows = json.loads(Path(path).read_text())
    key = choice_key(bench, P, deep, weight)
    if key not in rows:
        raise KeyError(f'{key} is not in {Path(path).name}: run freeze-choices on the seed-0 results first')
    return rows[key]['device']


def rest_runs(bench, weight, device, path=CHOICES_FILE):
    """The remaining seeds of one problem, weight and device (module docstring): ``[(P, deep, method, seed),
    ...]``, sizes in increasing order, then the deep network."""
    if weight not in p66.WEIGHTS or device not in REST_SMALL_METHODS:
        raise ValueError(f'weight in {p66.WEIGHTS}, device in {tuple(REST_SMALL_METHODS)}')
    runs = [(P, False, m, s) for P in SMALL[bench] for s in REST_SEEDS['small'] for m in REST_SMALL_METHODS[device]]
    for P, deep in LARGE:
        chosen = chosen_device(bench, P, deep, weight, path) == device
        methods = (CHOSEN_METHODS if chosen else ()) + (('lm',) if device == 'cuda' else ())
        runs += [(P, deep, m, s) for s in REST_SEEDS['large'] for m in methods]
    return runs


def size_name(P, deep):
    return p66.size_label(P, deep)


def choice_path(out_root, bench, P, deep, weight):
    return Path(out_root) / ITEM / 'device_choice' / f'{bench}_P{size_name(P, deep)}_w{weight}.json'


def choose(out_root, bench, P, deep, weight):
    """The device of the reply's 1.3 for one large configuration and weight (module docstring); written to
    ``choice_path``. Returns the record; ``device`` is None while either seed-0 L-BFGS run is missing."""
    recs = {}
    for device in ('cpu', 'cuda'):
        rj = p66.run_dir_of(out_root, bench, P, 'nil_n', 0, device, weight, deep) / 'run.json'
        recs[device] = json.loads(rj.read_text()) if rj.exists() else None
    row = {'benchmark': bench, 'size': size_name(P, deep), 'weight': weight,
           'rule': "the reply to the first report, 1.3: the shorter time at the exit of the seed-0 L-BFGS run, "
                   "setup and pretraining included (time_s), per weight"}
    for device, rec in recs.items():
        row[device] = None if rec is None else {k: rec.get(k) for k in ('time_s', 'solver_s', 'exit', 'test')}
    if any(r is None for r in recs.values()):
        row.update(device=None, reason='a seed-0 L-BFGS run is missing')
    else:
        row['device'] = min(recs, key=lambda d: recs[d]['time_s'])
        row['both_budget'] = all(r['exit'] == 'budget' for r in recs.values())
    path = choice_path(out_root, bench, P, deep, weight)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'{path.name}.{os.getpid()}.tmp')   # atomic: the CPU and A100 Adam-large jobs write it at once
    tmp.write_text(json.dumps(row, indent=2))
    os.replace(tmp, path)
    return row


def adam_large_runs(out_root, bench, weight, device):
    """The large configurations whose chosen device is ``device`` (Adam then L-BFGS, seed 0)."""
    return [(P, deep, 'nil_n_adam', 0) for P, deep in LARGE
            if choose(out_root, bench, P, deep, weight)['device'] == device]


def unchosen(out_root, bench, weight):
    """The large configurations of ``bench`` at ``weight`` with no device chosen (a seed-0 L-BFGS run is
    missing: its network job failed or ran out of time). Prints one line for each, to ``stream``."""
    return [size_name(P, deep) for P, deep in LARGE if choose(out_root, bench, P, deep, weight)['device'] is None]


def warn_unchosen(sizes, bench, weight, stream=None):
    for s in sizes:
        print(f'NO DEVICE CHOSEN: {bench} P{s} w{weight}: a seed-0 L-BFGS run is missing; resubmit its network '
              f'job, then this one (its Adam then L-BFGS run is not made until then)', file=stream or sys.stdout,
              flush=True)


def repeat_runs(device):
    bench, P, seed, weight = REPEAT
    return [(P, False, m, seed) for m in SMALL_METHODS[device] if m in p66.DEVICES and device in p66.DEVICES[m]
            and (device == 'cuda') == (m == 'lm')]


from experiments.p4_common import part_of  # noqa: E402  (the round robin of the jobs' parts, Addendum 3's)


def stage_counts():
    """``{(bench, weight, device): runs}`` of the seed-0 stage, and the Adam-large runs (device open)."""
    out = {(b, w, d): len(seed0_runs(b, w, d)) for b in STAGE_BENCHES for w in p66.WEIGHTS for d in ('cpu', 'cuda')}
    out['adam_large'] = len(STAGE_BENCHES) * len(p66.WEIGHTS) * len(LARGE)
    return out


# ---------------------------------------------------------------- running a list

def run_list(bench, weight, device, todo, out_root, reference_dir, safeguard_s, tag, label, root=None):
    """The runs of ``todo`` one after another, after the process's warm-up (8.6). A run that fails is
    recorded (``error.json``) and the next one goes on. ``root``: where the runs go (``out_root``, or S5's
    ``repeat``). Returns the number that failed."""
    from experiments import a3_networks as a3n
    from experiments.p5_3_networks import finished
    from lilq.provenance import job_dir, save_provenance
    root = Path(root or out_root)
    left = [t for t in todo if finished(p66.run_dir_of(root, bench, t[0], t[2], t[3], device, weight, t[1]),
                                        safeguard_s=safeguard_s) is None]
    if len(left) < len(todo):
        print(f'{len(todo) - len(left)} of {len(todo)} runs already done here (run.json of this commit): not rerun',
              flush=True)
    if not left:
        return 0
    save_provenance(job_dir(Path(out_root) / ITEM / 'provenance' / label))
    grid = p66.grid(bench, out_root, reference_dir)
    w = p66.warm_up(bench, device, weight)
    d = Path(out_root) / ITEM / 'warmup'
    d.mkdir(parents=True, exist_ok=True)
    (d / f'{label}.json').write_text(json.dumps({'seconds': w, 'bench': bench, 'weight': weight}, indent=2))
    failed = 0
    for P, deep, method, seed in left:
        try:
            rec = p66.run(bench, P, method, seed, weight, root, reference_dir, device, deep, safeguard_s, tag, grid)
        except Exception as exc:                             # noqa: BLE001  (recorded; the next run goes on)
            a3n.record_error(p66.run_dir_of(root, bench, P, method, seed, device, weight, deep), exc)
            print(f'RUN FAILED: {bench} {size_name(P, deep)} w{weight} {method} s{seed} {device}: {exc!r}', flush=True)
            failed += 1
            continue
        print(json.dumps({k: rec.get(k) for k in ('benchmark', 'size', 'weight', 'method_key', 'seed', 'device',
                                                  'exit', 'test', 'iterations', 'time_s', 'exit_loss')}), flush=True)
    return failed


def lil_list(bench, sizes, methods, out_root, reference_dir, safeguard_s, tag, root=None):
    """LiL runs (``p6_6_lil.run``), after the process's warm-up. Returns the number that failed."""
    from experiments import a3_networks as a3n
    from experiments import p6_6_lil as L
    from lilq.provenance import job_dir, save_provenance
    root = Path(root or out_root)
    save_provenance(job_dir(Path(out_root) / ITEM / 'provenance' / f'lil_{bench}{"_" + tag if tag else ""}'))
    L.warm_up(bench, out_root, reference_dir)
    failed = 0
    for P in sizes:
        for method in methods:
            try:
                rec = L.run(bench, P, method, root, reference_dir, safeguard_s, tag=tag)
            except Exception as exc:                         # noqa: BLE001
                a3n.record_error(L.run_dir_of(root, bench, P, method), exc)
                print(f'RUN FAILED: lil {bench} P{P} {method}: {exc!r}', flush=True)
                failed += 1
                continue
            print(json.dumps({k: rec.get(k) for k in ('benchmark', 'P', 'method_key', 'exit', 'test', 'iterations',
                                                      'time_s')}), flush=True)
    return failed


# ---------------------------------------------------------------- the pairs

def gate_config(runs):
    """The pairing gate's configuration for a job of the remaining seeds, from the runs of its first part: the
    L-BFGS run of the largest size (the deep network counts as P = 3,025), the lowest seed first. The pairing
    check after the jobs compares it with that timed run, so it must be one of the job's runs."""
    lbfgs = [r for r in runs if r[2] == 'nil_n']
    if not lbfgs:
        raise ValueError('no L-BFGS run in the part: no gate configuration')
    return max(lbfgs, key=lambda r: (DEEP_P if r[1] else r[0], -r[3]))


def rest_check_item(bench, weight, part):
    """The check folder of one A100 job of the remaining seeds (its first part ``part``), under ``ITEM``."""
    return f'{ITEM}/rest/gpu_{bench}_w{weight}_{part.replace("/", "of")}'


def solo(bench, weight, out_root, gate=None, tag='', item=ITEM, config=None):
    """``item``: the folder of the check runs (``ITEM``; the Adam-large job's gate has its own,
    ``ADAM_GATE_ITEM``, and each A100 job of the remaining seeds its own, ``rest_check_item``, so that none
    overwrites another's). ``config``: ``(P, deep, method, seed)``, ``GATE`` at seed 0 if None."""
    from experiments import a3_networks as a3n
    P, deep, method, seed = config or GATE + (0,)
    return a3n.solo(bench, P, method, seed, out_root, 'cuda', deep, gate, tag, item=item, weight=weight,
                    solve_kw=p66.solver_args(bench, method, weight),
                    extra={'item': ITEM, 'weight': weight, 'lambda_bc': p66.weight_value(bench, weight)})


def gate(bench, weight, gpu, out_root, item=ITEM, config=None):
    from experiments import a3_networks as a3n
    P, deep, method, seed = config or GATE + (0,)
    return a3n.gate(out_root, bench, P, method, seed, 'cuda', gpu, deep, item=item, weight=weight)


def cpulist(text):
    """The CPUs of a Linux CPU list (``0-23,48-71``), sorted."""
    out = set()
    for part in str(text).strip().split(','):
        if part:
            a, _, b = part.partition('-')
            out.update(range(int(a), int(b or a) + 1))
    return sorted(out)


def affinity_check(cpus0, cpus1):
    """The two GPUs' local CPU lists (from their PCI records) can pin one process each: both non-empty and
    disjoint. Returns the record; ``passed`` False otherwise."""
    a, b = cpulist(cpus0), cpulist(cpus1)
    return {'cpus0': cpus0, 'cpus1': cpus1, 'n0': len(a), 'n1': len(b), 'overlap': len(set(a) & set(b)),
            'passed': bool(a and b and not set(a) & set(b))}


def window(bench, weight, out_root, label, tag=''):
    """One 60 s window of the gate's configuration (``GATE``, seed 0) into ``AFFINITY_ITEM/<label>``, with the
    process's CPU affinity and visible GPU in the record (the CPU-affinity diagnostic)."""
    from experiments import a3_networks as a3n
    P, deep, method = GATE
    aff = sorted(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else []
    extra = {'item': ITEM, 'weight': weight, 'lambda_bc': p66.weight_value(bench, weight), 'label': label,
             'cpu_affinity_n': len(aff), 'cpu_affinity_min': min(aff, default=None),
             'cpu_affinity_max': max(aff, default=None),
             'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES')}
    return a3n.solo(bench, P, method, 0, out_root, 'cuda', deep, None, tag, item=f'{AFFINITY_ITEM}/{label}',
                    weight=weight, solve_kw=p66.solver_args(bench, method, weight), extra=extra)


def affinity_table(out_root):
    """Every window's seconds per evaluation, by label; written to ``AFFINITY_ITEM/affinity.json``."""
    from experiments import a3_networks as a3n
    rows = []
    for rj in sorted((Path(out_root) / AFFINITY_ITEM).glob('*/networks_checks/solo_*/run.json')):
        rec = json.loads(rj.read_text())
        rows.append({k: rec.get(k) for k in ('label', 'evaluations', 'solver_s', 'cpu_affinity_n', 'cpu_affinity_min',
                                             'cpu_affinity_max', 'cuda_visible_devices', 'slurm_job_id')}
                    | {'s_per_evaluation': a3n.seconds_per_evaluation(rec)})
    out = Path(out_root) / AFFINITY_ITEM
    out.mkdir(parents=True, exist_ok=True)
    (out / 'affinity.json').write_text(json.dumps(rows, indent=2))
    return rows


def pairing(out_root, item=ITEM):
    from experiments import a3_networks as a3n
    return a3n.pairing(out_root, item=item, paired_dir=lambda root, s: p66.run_dir_of(
        root, s['benchmark'], s['P'], s['method_key'], s['seed'], s['device'], s['weight'], s['deep']))


# ---------------------------------------------------------------- the command line

def _common(p, weight=True, device=True):
    p.add_argument('--bench', required=True, choices=p66.BENCHES)
    if weight:
        p.add_argument('--weight', required=True, choices=p66.WEIGHTS)
    if device:
        p.add_argument('--device', required=True, choices=('cpu', 'cuda'))
    p.add_argument('--out', required=True)
    p.add_argument('--reference-dir')
    p.add_argument('--tag', default='')
    p.add_argument('--safeguard', type=float, default=p66.SAFEGUARD_S)


def main(argv=None):
    from lilq.provenance import OPENMP_KINDS, require_openmp
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--require-openmp', choices=OPENMP_KINDS,
                    help="stop before any run unless the process loaded this OpenMP library ('module' on Grace)")
    sub = ap.add_subparsers(dest='cmd', required=True)
    n = sub.add_parser('net', help="the network runs of one problem, weight and device: the seed-0 stage's, or "
                                   "the remaining seeds (--stage rest)")
    _common(n)
    n.add_argument('--part', default='0/1')
    n.add_argument('--stage', choices=('seed0', 'rest'), default='seed0')
    n.add_argument('--choices', default=str(CHOICES_FILE), help='the frozen device choices (--stage rest)')
    fc = sub.add_parser('freeze-choices', help="write CHOICES_FILE from a seed-0 stage's results (laptop)")
    fc.add_argument('--out', required=True)
    fc.add_argument('--bench', nargs='+', default=list(STAGE_BENCHES), choices=p66.BENCHES)
    ft = sub.add_parser('freeze-times', help="write TIMES_FILE from a seed-0 stage's results (laptop)")
    ft.add_argument('--out', required=True)
    a = sub.add_parser('adam-large', help='Adam then L-BFGS, seed 0, at the large sizes chosen for this device')
    _common(a)
    a.add_argument('--part', default='0/1')
    li = sub.add_parser('lil', help='the LiL trf and LiL-N runs of one problem (8.3)')
    _common(li, weight=False, device=False)
    li.add_argument('--sizes', type=int, nargs='+')
    li.add_argument('--methods', nargs='+', default=['trf', 'lbfgs'], choices=('trf', 'lbfgs'))
    r = sub.add_parser('repeat', help="S5: the repeated runs of this device, into <out>/repeat")
    r.add_argument('--device', required=True, choices=('cpu', 'cuda'))
    r.add_argument('--out', required=True)
    r.add_argument('--reference-dir')
    r.add_argument('--safeguard', type=float, default=p66.SAFEGUARD_S)
    so = sub.add_parser('solo', help="the solo check's run, or a gate run (--gate GPU)")
    _common(so, device=False)
    so.add_argument('--gate', type=int, choices=(0, 1))
    g = sub.add_parser('gate', help='the pairing gate: exit 1 unless it passed')
    g.add_argument('--bench', required=True, choices=p66.BENCHES)
    g.add_argument('--weight', required=True, choices=p66.WEIGHTS)
    g.add_argument('--gpu', type=int, required=True, choices=(0, 1))
    g.add_argument('--out', required=True)
    for q in (so, g):
        q.add_argument('--check-item', default=ITEM, help=f'{ITEM}, {ADAM_GATE_ITEM}, or the rest-part\'s own')
        q.add_argument('--rest-part', help="the remaining seeds: the job's first part i/n (its gate configuration "
                                          "and check folder)")
        q.add_argument('--choices', default=str(CHOICES_FILE))
    wi = sub.add_parser('window', help="the CPU-affinity diagnostic: one 60 s window of the gate's configuration")
    _common(wi, device=False)
    wi.add_argument('--label', required=True)
    ac = sub.add_parser('affinity-check', help="exit 1 unless the two GPUs' CPU lists are non-empty and disjoint")
    ac.add_argument('--cpus0', required=True)
    ac.add_argument('--cpus1', required=True)
    at = sub.add_parser('affinity', help="the diagnostic's table: seconds per evaluation of every window")
    at.add_argument('--out', required=True)
    pa = sub.add_parser('pairing', help='after the jobs: every solo run against its paired run')
    pa.add_argument('--out', required=True)
    pa.add_argument('--check-item', default=ITEM)
    s3 = sub.add_parser('s3', help="K5's S3 on one run per problem (seed 0, the smallest size), both weights")
    s3.add_argument('--out', required=True)
    ls_ = sub.add_parser('list', help="the seed-0 stage's run counts")
    ls_.add_argument('--stage', default='seed0', choices=('seed0', 'adam-large', 'rest'))
    ls_.add_argument('--choices', default=str(CHOICES_FILE), help='rest: the frozen device choices')
    ls_.add_argument('--device', choices=('cpu', 'cuda'), help='adam-large: the runs chosen for this device')
    ls_.add_argument('--out', help='adam-large: the results root')
    a = ap.parse_args(argv)
    if a.cmd in ('solo', 'gate') and a.rest_part:
        a.config = gate_config(part_of(rest_runs(a.bench, a.weight, 'cuda', a.choices), a.rest_part))
        a.check_item = rest_check_item(a.bench, a.weight, a.rest_part)
    elif a.cmd in ('solo', 'gate'):
        a.config = None
        if a.check_item not in (ITEM, ADAM_GATE_ITEM):
            raise SystemExit(f'--check-item: {ITEM} or {ADAM_GATE_ITEM} (the rest-part sets its own)')
    if a.cmd == 'freeze-choices':
        rows = freeze_choices(a.out, a.bench)
        print(json.dumps({k: r['device'] for k, r in rows.items()}, indent=2), flush=True)
        return
    if a.cmd == 'affinity-check':
        res = affinity_check(a.cpus0, a.cpus1)
        print(json.dumps(res), flush=True)
        if not res['passed']:
            raise SystemExit(1)
        return
    if a.cmd == 'affinity':
        for r in affinity_table(a.out):
            spe = r['s_per_evaluation']
            print(f"{r['label']:<22} {r['evaluations'] or 0:>6} evaluations  "
                  f"{(spe or 0) * 1e3:7.3f} ms each  cpus {r['cpu_affinity_n']} ({r['cpu_affinity_min']}-"
                  f"{r['cpu_affinity_max']})  gpu {r['cuda_visible_devices']}", flush=True)
        return
    if a.cmd == 'freeze-times':
        print(f'{len(freeze_times(a.out))} seed-0 times written to {TIMES_FILE}', flush=True)
        return
    if a.cmd == 'list':
        if a.stage == 'adam-large':            # prints the number of runs (the A100 job skips its gate at 0)
            for b in STAGE_BENCHES:            # the job reads stdout: the warnings go to stderr
                for w in p66.WEIGHTS:
                    warn_unchosen(unchosen(a.out, b, w), b, w, sys.stderr)
            print(sum(len(adam_large_runs(a.out, b, w, a.device)) for b in STAGE_BENCHES for w in p66.WEIGHTS))
            return
        if a.stage == 'rest':                  # the remaining seeds' counts: fails unless every choice is frozen
            counts = {f'{b} w{w} {d}': len(rest_runs(b, w, d, a.choices))
                      for b in STAGE_BENCHES for w in p66.WEIGHTS for d in ('cpu', 'cuda')}
            print(json.dumps(counts | {'total': sum(counts.values())}, indent=2))
            return
        print(json.dumps({str(k): v for k, v in stage_counts().items()}, indent=2))
        return
    if a.cmd == 'pairing':
        print(json.dumps(pairing(a.out, a.check_item), indent=2), flush=True)
        return
    if a.cmd == 'gate':
        res = gate(a.bench, a.weight, a.gpu, a.out, a.check_item, a.config)
        print(json.dumps(res, indent=2), flush=True)
        if res['passed'] is not True:
            raise SystemExit(1)
        return
    if a.require_openmp:
        require_openmp(a.require_openmp)                     # before any run or record
    if a.cmd == 's3':
        from experiments import a3_networks as a3n
        out = [a3n.s3_check(b, SMALL[b][0], 0, setup=p66.solver_args(b, 'nil_n', w)['setup']) | {'weight': w}
               for b in STAGE_BENCHES for w in p66.WEIGHTS]
        d = Path(a.out) / ITEM / 'checks'
        d.mkdir(parents=True, exist_ok=True)
        res = {'S3': out, 'passed': all(r['passed'] for r in out)}
        (d / 's3.json').write_text(json.dumps(res, indent=2, default=str))
        print(json.dumps({'S3 passed': res['passed']}), flush=True)
        if not res['passed']:
            raise SystemExit('S3 FAILED')
        return
    if a.cmd == 'window':
        p66.warm_up(a.bench, 'cuda', a.weight)
        rec = window(a.bench, a.weight, a.out, a.label, a.tag)
        print(json.dumps({k: rec.get(k) for k in ('label', 'evaluations', 'solver_s', 'cpu_affinity_n',
                                                  'cuda_visible_devices')}), flush=True)
        return
    if a.cmd == 'solo':
        p66.warm_up(a.bench, 'cuda', a.weight)
        rec = solo(a.bench, a.weight, a.out, a.gate, a.tag, a.check_item, a.config)
        print(json.dumps({k: rec.get(k) for k in ('benchmark', 'size', 'weight', 'method_key', 'evaluations',
                                                  'solver_s')}), flush=True)
        return
    if a.cmd == 'lil':
        from experiments import p6_6_lil as L
        failed = lil_list(a.bench, a.sizes or L.SIZES[a.bench], a.methods, a.out, a.reference_dir, a.safeguard, a.tag)
    elif a.cmd == 'repeat':
        bench, P, seed, weight = REPEAT
        root = Path(a.out) / 'repeat'
        failed = run_list(bench, weight, a.device, repeat_runs(a.device), a.out, a.reference_dir, a.safeguard,
                          'repeat', f'repeat_{a.device}', root=root)
        if a.device == 'cpu':
            failed += lil_list(REPEAT_LIL[0], [REPEAT_LIL[1]], ['trf', 'lbfgs'], a.out, a.reference_dir,
                               a.safeguard, 'repeat', root=root)
    else:
        if a.cmd == 'net':
            todo = (rest_runs(a.bench, a.weight, a.device, a.choices) if a.stage == 'rest'
                    else seed0_runs(a.bench, a.weight, a.device))
        else:
            todo = adam_large_runs(a.out, a.bench, a.weight, a.device)
        todo = part_of(todo, a.part)
        stage = '_rest' if a.cmd == 'net' and a.stage == 'rest' else ''
        label = f'{a.cmd}{stage}_{a.bench}_w{a.weight}_{a.device}_{a.part.replace("/", "of")}'
        missing = unchosen(a.out, a.bench, a.weight) if a.cmd == 'adam-large' else []
        warn_unchosen(missing, a.bench, a.weight)
        if not todo:
            print(f'{label}: no runs for this device', flush=True)
            if missing:
                raise SystemExit(f'{len(missing)} configuration(s) with no device chosen: see above')
            return
        t = time.perf_counter()
        failed = run_list(a.bench, a.weight, a.device, todo, a.out, a.reference_dir, a.safeguard, a.tag, label)
        print(f'{label}: {len(todo)} runs in {time.perf_counter() - t:.0f} s wall-clock', flush=True)
    if failed:
        raise SystemExit(f'{failed} run(s) failed: see error.json in their folders')
    if a.cmd == 'adam-large' and missing:
        raise SystemExit(f'{len(missing)} configuration(s) with no device chosen: see above')


if __name__ == '__main__':
    main()
