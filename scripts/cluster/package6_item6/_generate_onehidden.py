"""Writes the job scripts of Package 6, item 6, the one-hidden-layer set (stage p6h,
results/package6_item6_onehidden; LF line endings).

The advisor's instructions of 7 December 2026, Section 10, step 4, the last part of item 6 without the gravity
case: "then the one-hidden-layer set" (8.4; ``p6_6_rf``, ``p6_6_jobs.rf_runs``). The stage:
- **The preflight** (cpu):
  - the inputs and their checksums;
  - the OpenMP library and the test suite;
  - 8.4's start check on the CPU, at every width and draw.
- **LiL-Q beside the set** (timed-cpu, one job): the 12 item 4b runs, re-timed by the usual protocol
  (``rf-lilq``). They read the delivered 4b runs from ``results/package5_delivered``, which the inputs
  tarball ``lilq-p6h-inputs.tar.gz`` holds, checked against ``data/package6/item6_rf_delivered.sha256``.
  The stage reads the same files on either account.
- **The CPU runs** (timed-cpu, one run at a time on a whole node, as seed 0): L-BFGS and Adam then L-BFGS,
  24 runs in ``CPU_PARTS`` jobs.
- **The A100 runs** (gpu-pair): L-BFGS, Adam then L-BFGS and the Levenberg-Marquardt, 36 runs, two at a time
  on a two-A100 node.
  - Each process is pinned to its GPU's CPUs (the user's decision of 14 December 2026: pinned pairs for
    this set and gravity's seed 0).
  - The jobs run behind the solo check and the pairing gate (``rf-solo``, ``rf-gate``) and 8.4's start check
    on the A100. Each job has its own check folder (``rf_check_item``).
- **The report** (cpu, afterany): the pairing check of each A100 job, sacct, su_per_job.csv and the tarball.

**Walltimes** are upper bounds: every run to the 1,200 s safeguard plus seed 0's per-run and warm-up
constants, times MARGIN. The advisor's projection for the set is about 600 SU; the report states the SUs
used against it.

Usage: python scripts/cluster/package6_item6/_generate_onehidden.py
"""
import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

_spec = importlib.util.spec_from_file_location('p6s_generate_jobs', HERE / '_generate_jobs.py')
g6 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(g6)

from experiments import p6_6_jobs as J          # noqa: E402  (the run lists)

STAGE = 'p6h'
RESULTS_DIR = 'package6_item6_onehidden'
DELIVERED = '"$RESULTS/package5_delivered"'     # the delivered 4b runs (lilq-p6h-inputs.tar.gz)
MANIFEST = 'data/package6/item6_rf_delivered.sha256'
CPU_PARTS, GPU_PARTS = 2, 4                     # the CPU runs in 2 jobs; the A100 runs in 4 parts, two per job
LILQ_S = 3600                                   # the 12 re-timed 4b runs: seconds each (largest m = 800)
OPENMP_CHECK = g6.g5.openmp_check(('p6_6_jobs', 'p6_6_rf'))
INPUTS = ['data/package5/halton_seed0.npz', MANIFEST, f'{DELIVERED}/P5_4_pb/terminal_4b.csv']


def preflight():
    body = f'''python -c "import numpy, scipy, torch; print('numpy', numpy.__version__, 'scipy', scipy.__version__, 'torch', torch.__version__)"
# Every input (fail now, not later): the delivered 4b runs must be the laptop's (sha256), then the OpenMP
# library, the test suite and 8.4's start check on the CPU. Every other job of the stage waits for this one.
''' + g6._inputs_check(INPUTS) + f'''( cd {DELIVERED} && sha256sum -c --quiet "$OLDPWD/{MANIFEST}" ) \\
    || {{ echo "THE DELIVERED 4B RUNS ARE NOT THE LAPTOP'S: STOPPING"; exit 1; }}
echo "the delivered 4b runs: checksums OK"
''' + OPENMP_CHECK + f'''python experiments/p4_checks.py provenance --out "$PKG" --name preflight
python -m pytest tests/ -q $(printf -- '--ignore=%s ' $LILQ_COMPONENT_A_TESTS)
python {g6.JOBS_PY} {g6.REQ} rf-start --device cpu --out "$PKG"
echo "PREFLIGHT OK"
'''
    return ('preflight', 'cpu', g6.walltime(g6.PREFLIGHT_S), g6.PREFLIGHT_S, 0, f'''# Package 6, item 6, the one-hidden-layer set: the preflight. The first job of stage {STAGE}: env.sh locks
# results/{RESULTS_DIR} to this commit here. Every other job of the stage waits for it.
''', body)


def lilq_job():
    n = 12
    return ('lilq', 'timed-cpu', g6.walltime(LILQ_S), LILQ_S, n, f'''# Package 6, item 6 (8.4): LiL-Q in the frozen space of each draw, the {n} item 4b runs re-timed by the usual
# protocol (warm-up, three timings, a median of five under 1 s), one at a time on a whole CPU node.
''', g6.body(f'until_end python {g6.JOBS_PY} {g6.REQ} rf-lilq --out "$PKG" --delivered-root {DELIVERED}\n',
             record='rf_lilq').replace(g6.OPENMP_CHECK, OPENMP_CHECK))


def cpu_job(k):
    part = f'{k}/{CPU_PARTS}'
    n = len(J.part_of(J.rf_runs('cpu'), part))
    e = g6.WARMUP_S + n * g6.RUN_S
    return (f'cpu-{k + 1}of{CPU_PARTS}', 'timed-cpu', g6.walltime(e), e, n, f'''# Package 6, item 6 (8.4), the one-hidden-layer set on the CPU: part {part} of its runs ({n} runs: L-BFGS and
# Adam then L-BFGS), one at a time on a whole CPU node (48 threads). Upper bound {e / 3600:.2f} h.
''', g6.body(f'until_end python {g6.JOBS_PY} {g6.REQ} rf --device cpu --part {part} --out "$PKG"\n',
             record=f'rf_cpu_{k}of{CPU_PARTS}').replace(g6.OPENMP_CHECK, OPENMP_CHECK))


def gpu_job(j):
    parts = [f'{2 * j + i}/{GPU_PARTS}' for i in (0, 1)]
    ns = [len(J.part_of(J.rf_runs('cuda'), p)) for p in parts]
    e = g6.SOLO_GATE_S + g6.GATE_RETRIES * g6.RETRY_S + g6.WARMUP_S + max(ns) * g6.RUN_S
    item = J.rf_check_item(parts[0])
    m, draw, _ = J.rf_gate_config(J.part_of(J.rf_runs('cuda'), parts[0]))
    run = f'python {g6.JOBS_PY} {g6.REQ} rf-solo --part {parts[0]} --check-item {item} --out "$PKG"'
    gate = f'python {g6.JOBS_PY} rf-gate --part {parts[0]} --check-item {item} --gpu 0 --out "$PKG"'
    procs = ''.join(f'( export CUDA_VISIBLE_DEVICES={g6.pin_cvd(i, True)}\n  until_end {g6.pin_prefix(i, True)}'
                    f'python {g6.JOBS_PY} {g6.REQ} rf --device cuda --part {p} --out "$PKG" ) & pids+=($!)\n'
                    for i, p in enumerate(parts))
    total = GPU_PARTS // 2
    lines = (f'# 8.4\'s start check on the A100 (every width and draw)\npython {g6.JOBS_PY} {g6.REQ} rf-start '
             f'--device cuda --out "$PKG"\n'
             + g6.pair_block(run, gate, f'L-BFGS at m = {m}, draw {draw} (p6_6_jobs.rf_gate_config)', pin=True,
                             retries=g6.GATE_RETRIES)
             + f'# The pair: process i on GPU i and its CPUs, part {parts[0]} and {parts[1]}\npids=()\n{procs}'
             + g6.WAIT_ALL.format(what=f'THE ONE-HIDDEN-LAYER PAIR {j + 1} OF {total}'))
    return (f'gpu-{j + 1}of{total}', 'gpu-pair', g6.walltime(e), e, sum(ns), f'''# Package 6, item 6 (8.4), the one-hidden-layer set on the A100: parts {parts[0]} and {parts[1]} of its runs ({ns[0]}
# and {ns[1]} runs: L-BFGS, Adam then L-BFGS, the Levenberg-Marquardt), two at a time on a whole two-A100 node,
# one per GPU, 24 threads each on that GPU's CPUs, after the solo check and the pairing gate. Upper bound
# {e / 3600:.2f} h.
''', g6.body(lines, g6.THREADS24, f'rf_gpu_{j + 1}of{total}').replace(g6.OPENMP_CHECK, OPENMP_CHECK))


def report():
    items = [J.rf_check_item(f'{2 * j}/{GPU_PARTS}') for j in range(GPU_PARTS // 2)]
    pair = ''.join(f'timeout 5m python {g6.JOBS_PY} rf-pairing --check-item {i} --out "$PKG" '
                   f'|| echo "PAIRING FAILED OR STOPPED (exit $?): {i}"\n' for i in items)
    body = f'''python experiments/p4_checks.py provenance --out "$PKG" --name report
# Each step under its own time limit, so that a stall cannot cost the tarball. The errors (L2, H2) and the
# measures of 8.6 are made at the assembly on the laptop, from the saved exit states.
{pair}timeout 15m python scripts/cluster/package2/stage_report.py --stage {STAGE} --results "$RESULTS" \\
    || echo "REPORT FAILED OR STOPPED (exit $?)"
'''
    return ('report', 'cpu', g6.walltime(g6.REPORT_S), g6.REPORT_S, 0, f'''# Package 6, item 6, the one-hidden-layer set: after the jobs (afterany). The pairing checks, then sacct,
# su_per_job.csv and results/{RESULTS_DIR}.tar.gz.
''', body)


def jobs():
    js = {f'{STAGE}_preflight.slurm': preflight(), f'{STAGE}_lilq.slurm': lilq_job()}
    for k in range(CPU_PARTS):
        js[f'{STAGE}_cpu_{k + 1}of{CPU_PARTS}.slurm'] = cpu_job(k)
    for j in range(GPU_PARTS // 2):
        js[f'{STAGE}_gpu_{j + 1}of{GPU_PARTS // 2}.slurm'] = gpu_job(j)
    js[f'{STAGE}_report.slurm'] = report()
    return js


def su_requested(js):
    return sum(g6.RATE[cls] * g6.hours(wall) for _, cls, wall, *_ in js.values())


def submit_script(js):
    req = su_requested(js)
    names = [n[:-6] for n in js]
    runs = [n for n in names if not n.endswith(('_preflight', '_report'))]
    return f'''#!/bin/bash
# Package 6 on Grace, item 6, the one-hidden-layer set (stage {STAGE}): GENERATED by _generate_onehidden.py,
# do not edit. Into results/{RESULTS_DIR}, locked to one commit, on the account in LILQ_ACCOUNT. Needs the
# inputs tarball lilq-p6h-inputs.tar.gz unpacked into the run folder (the delivered 4b runs).
#   {STAGE}_preflight (cpu: the inputs and their checksums, the OpenMP library, the test suite, the start check)
#   -> each waiting for the preflight (afterok): {', '.join(runs)}
#   -> {STAGE}_report (afterany): the pairing checks, sacct, su_per_job.csv and results/{RESULTS_DIR}.tar.gz.
# {len(js)} jobs: {req:,.0f} SU requested (walltime x rate; every run to the safeguard). The advisor's
# projection for the set: about 600 SU.
#   DRY_RUN=1 bash scripts/cluster/package6_item6/submit_{STAGE}.sh     (checks every job; submits nothing)
#   bash scripts/cluster/package6_item6/submit_{STAGE}.sh
LILQ_WAVE={STAGE}
source "$(dirname "$0")/../submit_lib.sh"
P=$S/package6_item6
{g6.home_guard(STAGE)}confirm_balance "{req:,.0f} SU requested ({len(js)} jobs; the advisor's projection about 600)"

submit pre $P/{STAGE}_preflight.slurm
runs=""
for job in {' '.join(runs)}; do
    submit j $P/$job.slurm --dependency=afterok:$pre      # not "id": submit() has a local of that name
    runs="$runs:$j"
done
submit rep $P/{STAGE}_report.slurm --dependency=afterany$runs
[[ "$DRY_RUN" == 1 ]] || echo "Item 6's one-hidden-layer set ({STAGE}) submitted. When the report has run (squeue -u \\$USER), download results/{RESULTS_DIR}.tar.gz."
'''


def main(out=HERE):
    js = jobs()
    for name in js:
        (Path(out) / name).write_bytes(g6.render(name, js, STAGE).encode())
    (Path(out) / f'submit_{STAGE}.sh').write_bytes(submit_script(js).encode())
    return js


if __name__ == '__main__':
    main()
