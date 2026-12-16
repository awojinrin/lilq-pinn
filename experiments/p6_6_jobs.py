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

**The one-hidden-layer set** (8.4; ``p6_6_rf``): Poisson-Boltzmann, m = 100 to 800, sigma 4, draws 0 to 2
(``rf_runs``): L-BFGS and Adam then L-BFGS on the CPU and the A100, the Levenberg-Marquardt on the A100, the
draw as the seed; and LiL-Q in the frozen space of each draw, re-timed (``p6_6_rf.time_lilq``). Its runs are
ordered method, width, draw, so that the round-robin parts of a job get the same number of each method. Its
A100 jobs are pinned pairs (the user's decision of 14 December 2026), each with its own check folder
(``rf_check_item``); the gate's configuration is the L-BFGS run of the largest width in the job's first
part, the lowest draw first (``rf_gate_config``), as for the remaining seeds.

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
    python experiments/p6_6_jobs.py rf       --device D --part i/n --out <root>         (the one-hidden-layer set)
    python experiments/p6_6_jobs.py rf-start --device D --out <root>                    (8.4's start check, all widths and draws)
    python experiments/p6_6_jobs.py rf-lilq  --out <root> --delivered-root <package 5 root>   (the 4b runs, re-timed)
    python experiments/p6_6_jobs.py rf-solo  --part i/n --check-item X [--gate G] --out <root>
    python experiments/p6_6_jobs.py rf-gate  --part i/n --check-item X --gpu G --out <root>
    python experiments/p6_6_jobs.py rf-pairing --check-item X --out <root>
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
# The advisor's rulings on a frozen choice: key -> (device, why). The rule's own device stays in the row
# (``rule_device``), with its ``both_budget`` flag.
OVERRIDES = {'bl_gravity30_P2500_wlil': (
    'cuda', "the advisor's reply to the gravity rows (15 December 2026), Section 1: both seed-0 L-BFGS runs "
            "reached the safeguard and the rule picked the CPU on 0.1 s of setup, a tie; seeds 1 and 2 run on the "
            "A100, whose seed-0 run ended at the lower loss (0.020 against 0.22)")}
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
                old = rows.get(key)
                if old and old.get('override'):                 # the advisor's ruling (OVERRIDES) stays
                    if old['rule_device'] != row['device']:
                        raise ValueError(f'{key}: the rule gave {old["rule_device"]}, {row["device"]} now')
                    continue
                if old and old['device'] != row['device']:
                    raise ValueError(f'{key}: {old["device"]} in {path.name}, {row["device"]} now')
                rows[key] = row
    for key, (device, why) in OVERRIDES.items():
        if key in rows and not rows[key].get('override'):
            rows[key] = {**rows[key], 'rule_device': rows[key]['device'], 'device': device, 'override': why}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(sorted(rows.items())), indent=2) + '\n', encoding='utf-8', newline='\n')
    return rows


def time_key(bench, weight, P, deep, method, device):
    return f'{bench}|w{weight}|P{size_name(P, deep)}|{method}|{device}'


def freeze_times(out_root, path=TIMES_FILE):
    """``TIMES_FILE`` from a seed-0 stage's results: ``time_s`` of every seed-0 network run (its ``run.json``),
    keyed by ``time_key``. The job generator of the remaining seeds plans with it. Rows already in the file
    are kept (the gravity case's are added after its own seed-0 stage); a row that would change raises.
    Returns the file's rows."""
    path = Path(path)
    rows = json.loads(path.read_text()) if path.exists() else {}
    new = {}
    for rj in sorted((Path(out_root) / ITEM / 'networks').glob('*/*_s0_*/run.json')):
        rec = json.loads(rj.read_text())
        key = time_key(rec['benchmark'], rec['weight'], rec['P'], rec['deep'], rec['method_key'], rec['device'])
        new[key] = rec['time_s']
    if not new:
        raise ValueError(f'no seed-0 network run under {out_root}')
    for key, t in new.items():
        if key in rows and rows[key] != t:
            raise ValueError(f'{key}: {rows[key]} in {path.name}, {t} now')
    rows.update(new)
    path.write_text(json.dumps(dict(sorted(rows.items())), indent=2) + '\n', encoding='utf-8', newline='\n')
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


def override_runs(bench, weight, device, path=CHOICES_FILE):
    """Adam then L-BFGS, seed 0, at the large configurations of ``bench`` and ``weight`` whose frozen choice an
    advisor's ruling (``OVERRIDES``) moved to ``device`` from the rule's device, where seed 0's Adam then
    L-BFGS ran (the seed-0 stage's ``adam_large_runs``). 8.4's table: Adam then L-BFGS at the large sizes runs
    "Seeds 0 to 2, on the device chosen for L-BFGS"; the ruling named seeds 1 and 2 (stage p6o, the user's
    decision of 16 December 2026). From ``CHOICES_FILE`` alone: the job needs no seed-0 results."""
    rows = json.loads(Path(path).read_text())
    out = []
    for P, deep in LARGE:
        row = rows.get(choice_key(bench, P, deep, weight))
        if row and row.get('override') and row['device'] == device and row['rule_device'] != device:
            out.append((P, deep, 'nil_n_adam', 0))
    return out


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


# ---------------------------------------------------------------- the one-hidden-layer set (8.4)

RF_BENCH = 'pb_rf'                                  # the set's name in its check folders


def rf_runs(device):
    """The one-hidden-layer set's runs on ``device``: ``[(m, draw, method), ...]``, ordered method, width, draw
    (module docstring)."""
    from experiments import p6_6_rf as rf
    return [(m, d, method) for method in rf.METHODS if device in rf.DEVICES[method] for m in rf.WIDTHS for d in rf.DRAWS]


def rf_list(device, part, out_root, safeguard_s, tag, label, points_dir=None):
    """The runs of ``part`` one after another, after the process's warm-up, as ``run_list``. Returns the number
    that failed."""
    from experiments import a3_networks as a3n
    from experiments import p6_6_rf as rf
    from experiments.p4_common import part_of
    from experiments.p5_3_networks import finished
    from lilq.provenance import job_dir, save_provenance
    todo = part_of(rf_runs(device), part)
    left = [t for t in todo if finished(rf.run_dir_of(out_root, *t, device), safeguard_s=safeguard_s) is None]
    if len(left) < len(todo):
        print(f'{len(todo) - len(left)} of {len(todo)} runs already done here (run.json of this commit): not rerun',
              flush=True)
    if not left:
        return 0
    save_provenance(job_dir(Path(out_root) / ITEM / 'provenance' / label))
    w = rf.warm_up(device, points_dir=points_dir)
    d = Path(out_root) / ITEM / 'warmup'
    d.mkdir(parents=True, exist_ok=True)
    (d / f'{label}.json').write_text(json.dumps({'seconds': w, 'set': 'rf'}, indent=2))
    failed = 0
    for m, draw, method in left:
        try:
            rec = rf.run(m, draw, method, out_root, device, safeguard_s, points_dir, tag)
        except Exception as exc:                             # noqa: BLE001  (recorded; the next run goes on)
            a3n.record_error(rf.run_dir_of(out_root, m, draw, method, device), exc)
            print(f'RUN FAILED: rf m{m} draw{draw} {method} {device}: {exc!r}', flush=True)
            failed += 1
            continue
        print(json.dumps({k: rec.get(k) for k in ('size', 'draw', 'method_key', 'device', 'exit', 'test',
                                                  'iterations', 'time_s', 'exit_loss')}), flush=True)
    return failed


def rf_check_item(part):
    """The check folder of one A100 job of the set (its first part ``part``), under ``ITEM``."""
    return f'{ITEM}/rf/gpu_{part.replace("/", "of")}'


def rf_gate_config(runs):
    """The gate's configuration of a job of the set, from its first part's runs: the L-BFGS run of the largest
    width, the lowest draw first. It is one of the job's own timed runs (the pairing check compares them)."""
    lbfgs = [r for r in runs if r[2] == 'nil_n']
    if not lbfgs:
        raise ValueError('no L-BFGS run in the part: no gate configuration')
    return max(lbfgs, key=lambda r: (r[0], -r[1]))


def _rf_check_args(part):
    from experiments.p4_common import part_of
    m, draw, method = rf_gate_config(part_of(rf_runs('cuda'), part))
    return m, draw, method


def rf_solo(part, out_root, item, gate=None, tag='', points_dir=None, attempt=None):
    """The solo check's window (``gate`` None) or a gate window on GPU ``gate``: the job's gate configuration
    for ``a3_networks.SOLO_S``, into ``a3_networks.check_dir_of`` (``RF_BENCH``, P = 4 m, the draw as the seed),
    where ``a3_networks.gate`` reads it."""
    from experiments import a3_networks as a3n
    from experiments import p6_6_rf as rf
    from lilq.source_lock import current_commit
    m, draw, method = _rf_check_args(part)
    d = a3n.check_dir_of(out_root, RF_BENCH, 4 * m, method, draw, 'cuda', gate=gate, item=item)
    _, record = rf.solve(m, draw, method, 'cuda', safeguard_s=a3n.SOLO_S, points_dir=points_dir)
    d.mkdir(parents=True, exist_ok=True)
    record.update(commit=current_commit(), tag=tag, slurm_job_id=os.environ.get('SLURM_JOB_ID'))
    if attempt is not None:
        record['gate_attempt'] = attempt
    (d / 'run.json').write_text(json.dumps(record, indent=2, default=str))
    return record


def rf_gate(part, gpu, out_root, item, attempt=None):
    from experiments import a3_networks as a3n
    m, draw, method = _rf_check_args(part)
    return a3n.gate(out_root, RF_BENCH, 4 * m, method, draw, 'cuda', gpu, item=item, attempt=attempt)


def rf_pairing(out_root, item):
    """After the jobs: the solo window against the job's timed run of the same configuration."""
    from experiments import a3_networks as a3n
    from experiments import p6_6_rf as rf
    return a3n.pairing(out_root, item=item,
                       paired_dir=lambda root, s: rf.run_dir_of(root, s['m'], s['draw'], s['method_key'], s['device']))


def rf_start(device, out_root, points_dir=None):
    """8.4's start check for every width and draw on ``device``; written to ``P6_6/rf_checks/start_<device>.json``.
    Returns the rows."""
    from experiments import p6_6_rf as rf
    rows = [{'m': m, 'draw': d, 'device': device, **rf.start_check(m, d, device, points_dir)}
            for m in rf.WIDTHS for d in rf.DRAWS]
    out = Path(out_root) / ITEM / 'rf_checks'
    out.mkdir(parents=True, exist_ok=True)
    (out / f'start_{device}.json').write_text(json.dumps(rows, indent=2, default=str))
    return rows


def rf_lilq(out_root, delivered_root, points_dir=None):
    """The 12 item 4b runs, re-timed (``p6_6_rf.time_lilq``), one after another. Returns the number that failed
    or did not return the delivered iterate."""
    from experiments import a3_networks as a3n
    from experiments import p6_6_rf as rf
    from lilq.provenance import job_dir, save_provenance
    save_provenance(job_dir(Path(out_root) / ITEM / 'provenance' / 'rf_lilq'))
    bad = 0
    for m in rf.WIDTHS:
        for d in rf.DRAWS:
            try:
                rec = rf.time_lilq(m, d, out_root, delivered_root, points_dir)
            except Exception as exc:                         # noqa: BLE001
                a3n.record_error(Path(out_root) / ITEM / 'rf_lilq' / f'm{m}_draw{d}', exc)
                print(f'RUN FAILED: rf_lilq m{m} draw{d}: {exc!r}', flush=True)
                bad += 1
                continue
            print(json.dumps({k: rec.get(k) for k in ('m', 'draw', 'rule_fired_within_k_max', 'rule_step',
                                                      'same_returned_iterate', 'median_s', 'eH2', 'delivered_eH2')},
                             default=str), flush=True)
            bad += not rec['same_returned_iterate']
    return bad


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


def solo(bench, weight, out_root, gate=None, tag='', item=ITEM, config=None, attempt=None):
    """``item``: the folder of the check runs (``ITEM``; the Adam-large job's gate has its own,
    ``ADAM_GATE_ITEM``, and each A100 job of the remaining seeds its own, ``rest_check_item``, so that none
    overwrites another's). ``config``: ``(P, deep, method, seed)``, ``GATE`` at seed 0 if None."""
    from experiments import a3_networks as a3n
    P, deep, method, seed = config or GATE + (0,)
    return a3n.solo(bench, P, method, seed, out_root, 'cuda', deep, gate, tag, item=item, weight=weight,
                    solve_kw=p66.solver_args(bench, method, weight),
                    extra={'item': ITEM, 'weight': weight, 'lambda_bc': p66.weight_value(bench, weight)}
                    | ({} if attempt is None else {'gate_attempt': attempt}))


def gate(bench, weight, gpu, out_root, item=ITEM, config=None, attempt=None):
    from experiments import a3_networks as a3n
    P, deep, method, seed = config or GATE + (0,)
    return a3n.gate(out_root, bench, P, method, seed, 'cuda', gpu, deep, item=item, weight=weight, attempt=attempt)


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
    a.add_argument('--from-overrides', action='store_true',
                   help="only the configurations an advisor's ruling moved to this device (override_runs)")
    a.add_argument('--choices', default=str(CHOICES_FILE), help='the frozen device choices (--from-overrides)')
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
        q.add_argument('--attempt', type=int, help='the solo check and gate attempt (1 to 3) of the job')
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
    s3.add_argument('--bench', nargs='+', default=list(STAGE_BENCHES), choices=p66.BENCHES,
                    help="the stage's problems (the gravity stage: bl_gravity30)")
    rfp = sub.add_parser('rf', help='the one-hidden-layer set: the runs of one part on one device')
    rfp.add_argument('--device', required=True, choices=('cpu', 'cuda'))
    rfp.add_argument('--part', default='0/1')
    rfs = sub.add_parser('rf-start', help="8.4's start check, every width and draw: exit 1 unless all pass")
    rfs.add_argument('--device', required=True, choices=('cpu', 'cuda'))
    rfl = sub.add_parser('rf-lilq', help='the 12 item 4b runs, re-timed: exit 1 unless each returns the delivered iterate')
    rfl.add_argument('--delivered-root', required=True, help="the root holding Package 5's P5_4_pb")
    rfo = sub.add_parser('rf-solo', help="the set's solo window, or a gate window (--gate GPU)")
    rfo.add_argument('--gate', type=int, choices=(0, 1))
    rfg = sub.add_parser('rf-gate', help="the set's pairing gate: exit 1 unless it passed")
    rfg.add_argument('--gpu', type=int, required=True, choices=(0, 1))
    rfa = sub.add_parser('rf-pairing', help="after the set's A100 jobs: the solo window against the timed run")
    for q in (rfo, rfg):
        q.add_argument('--attempt', type=int, help='the solo check and gate attempt (1 to 3) of the job')
        q.add_argument('--part', required=True, help="the job's first part i/n (its gate configuration)")
    for q in (rfo, rfg, rfa):
        q.add_argument('--check-item', required=True)
    for q in (rfp, rfs, rfl, rfo, rfg, rfa):
        q.add_argument('--out', required=True)
        q.add_argument('--tag', default='')
        q.add_argument('--safeguard', type=float, default=p66.SAFEGUARD_S)
    ls_ = sub.add_parser('list', help="the seed-0 stage's run counts")
    ls_.add_argument('--stage', default='seed0', choices=('seed0', 'adam-large', 'adam-override', 'rest'))
    ls_.add_argument('--choices', default=str(CHOICES_FILE), help='rest: the frozen device choices')
    ls_.add_argument('--device', choices=('cpu', 'cuda'), help='adam-large: the runs chosen for this device')
    ls_.add_argument('--out', help='adam-large: the results root')
    ls_.add_argument('--bench', nargs='+', default=list(STAGE_BENCHES), choices=p66.BENCHES,
                     help="adam-large and rest: the stage's problems (the gravity stages: bl_gravity30)")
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
        print(f'{len(freeze_times(a.out))} seed-0 times in {TIMES_FILE}', flush=True)
        return
    if a.cmd == 'list':
        if a.stage == 'adam-large':            # prints the number of runs (the A100 job skips its gate at 0)
            for b in a.bench:                  # the job reads stdout: the warnings go to stderr
                for w in p66.WEIGHTS:
                    warn_unchosen(unchosen(a.out, b, w), b, w, sys.stderr)
            print(sum(len(adam_large_runs(a.out, b, w, a.device)) for b in a.bench for w in p66.WEIGHTS))
            return
        if a.stage == 'adam-override':         # prints the number of runs (override_runs; the A100 job stops at 0)
            print(sum(len(override_runs(b, w, a.device, a.choices)) for b in a.bench for w in p66.WEIGHTS))
            return
        if a.stage == 'rest':                  # the remaining seeds' counts: fails unless every choice is frozen
            counts = {f'{b} w{w} {d}': len(rest_runs(b, w, d, a.choices))
                      for b in a.bench for w in p66.WEIGHTS for d in ('cpu', 'cuda')}
            print(json.dumps(counts | {'total': sum(counts.values())}, indent=2))
            return
        print(json.dumps({str(k): v for k, v in stage_counts().items()}, indent=2))
        return
    if a.cmd == 'pairing':
        print(json.dumps(pairing(a.out, a.check_item), indent=2), flush=True)
        return
    if a.cmd == 'rf-pairing':
        print(json.dumps(rf_pairing(a.out, a.check_item), indent=2), flush=True)
        return
    if a.cmd == 'rf-gate':
        res = rf_gate(a.part, a.gpu, a.out, a.check_item, a.attempt)
        print(json.dumps(res, indent=2), flush=True)
        if res['passed'] is not True:
            raise SystemExit(1)
        return
    if a.cmd == 'gate':
        res = gate(a.bench, a.weight, a.gpu, a.out, a.check_item, a.config, a.attempt)
        print(json.dumps(res, indent=2), flush=True)
        if res['passed'] is not True:
            raise SystemExit(1)
        return
    if a.require_openmp:
        require_openmp(a.require_openmp)                     # before any run or record
    if a.cmd == 's3':
        from experiments import a3_networks as a3n
        out = [a3n.s3_check(b, SMALL[b][0], 0, setup=p66.solver_args(b, 'nil_n', w)['setup']) | {'weight': w}
               for b in a.bench for w in p66.WEIGHTS]
        d = Path(a.out) / ITEM / 'checks'
        d.mkdir(parents=True, exist_ok=True)
        res = {'S3': out, 'passed': all(r['passed'] for r in out)}
        name = 's3.json' if list(a.bench) == list(STAGE_BENCHES) else f's3_{"_".join(a.bench)}.json'
        (d / name).write_text(json.dumps(res, indent=2, default=str))
        print(json.dumps({'S3 passed': res['passed']}), flush=True)
        if not res['passed']:
            raise SystemExit('S3 FAILED')
        return
    if a.cmd == 'rf-start':
        rows = rf_start(a.device, a.out)
        bad = [r for r in rows if not r['passed']]
        print(json.dumps({'start check': f'{len(rows) - len(bad)} of {len(rows)} passed', 'device': a.device,
                          'failed': [(r['m'], r['draw']) for r in bad]}), flush=True)
        if bad:
            raise SystemExit('THE START CHECK FAILED')
        return
    if a.cmd == 'rf-lilq':
        bad = rf_lilq(a.out, a.delivered_root)
        if bad:
            raise SystemExit(f'{bad} RE-TIMED LIL-Q RUNS FAILED OR DID NOT RETURN THE DELIVERED ITERATE')
        return
    if a.cmd == 'rf-solo':
        from experiments import p6_6_rf as rf
        rf.warm_up('cuda')
        rec = rf_solo(a.part, a.out, a.check_item, a.gate, a.tag, attempt=a.attempt)
        print(json.dumps({k: rec.get(k) for k in ('size', 'draw', 'method_key', 'evaluations', 'solver_s')}), flush=True)
        return
    if a.cmd == 'rf':
        failed = rf_list(a.device, a.part, a.out, a.safeguard, a.tag, f'rf_{a.device}_{a.part.replace("/", "of")}')
        if failed:
            raise SystemExit(f'{failed} RUN(S) FAILED (see above)')
        return
    if a.cmd == 'window':
        p66.warm_up(a.bench, 'cuda', a.weight)
        rec = window(a.bench, a.weight, a.out, a.label, a.tag)
        print(json.dumps({k: rec.get(k) for k in ('label', 'evaluations', 'solver_s', 'cpu_affinity_n',
                                                  'cuda_visible_devices')}), flush=True)
        return
    if a.cmd == 'solo':
        p66.warm_up(a.bench, 'cuda', a.weight)
        rec = solo(a.bench, a.weight, a.out, a.gate, a.tag, a.check_item, a.config, a.attempt)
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
        elif a.from_overrides:
            todo = override_runs(a.bench, a.weight, a.device, a.choices)
        else:
            todo = adam_large_runs(a.out, a.bench, a.weight, a.device)
        todo = part_of(todo, a.part)
        stage = ('_rest' if a.cmd == 'net' and a.stage == 'rest'
                 else '_override' if a.cmd == 'adam-large' and a.from_overrides else '')
        label = f'{a.cmd}{stage}_{a.bench}_w{a.weight}_{a.device}_{a.part.replace("/", "of")}'
        missing = unchosen(a.out, a.bench, a.weight) if a.cmd == 'adam-large' and not a.from_overrides else []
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
