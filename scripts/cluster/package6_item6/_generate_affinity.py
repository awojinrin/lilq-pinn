"""Writes the job of Package 6, item 6, the CPU-affinity diagnostic (stage p6a, results/package6_item6_affinity;
LF line endings).

**Why.** In the seed-0 stage four of nine pairing gates failed (14 December 2026), at P = 2,500 on viscous
Buckley-Leverett and Poisson-Boltzmann: the run on GPU 0 slowed by 6 to 40 % when the other GPU ran too,
and the run on GPU 1 was as fast as the solo or faster, on four different nodes. At about 15 ms per
evaluation the run is bound by its host side (Python, kernel launches), so the CPUs its threads run on
matter. The seed-0 jobs do not pin: each process has 24 threads anywhere on the node's 48 cores. The user
asked on 14 December 2026 to look at pinning each process to its GPU's CPUs before the remaining seeds.

**What.** One two-A100 node, the gate's configuration (L-BFGS, P = 2,500, seed 0) on viscous Buckley-Leverett
at the LiL weight (the gate that failed twice), 60 s windows, twice over:
- unpinned, as the seed-0 jobs (``CUDA_VISIBLE_DEVICES`` by index): alone on GPU 0, alone on GPU 1, both at once;
- pinned: each process on its GPU (by UUID) and on that GPU's CPUs (``taskset``, the CPUs from the GPU's PCI
  record), alone on each, then both at once.
It records the node's topology and prints the table of seconds per evaluation at the end of its log. It
changes no result and no other stage.

Usage: python scripts/cluster/package6_item6/_generate_affinity.py
"""
import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location('p6s_generate_jobs', HERE / '_generate_jobs.py')
g6 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(g6)
J = g6.J

STAGE = 'p6a'
RESULTS_DIR = 'package6_item6_affinity'
BENCH, WEIGHT = 'bl', 'lil'
REPEATS = 2
WINDOW_S = 120                       # one window's process: import, warm-up, pretraining, the 60 s, saving
JOB_S = 300 + REPEATS * 2 * 3 * WINDOW_S   # checks and topology; per repeat and mode: two solos, then a pair


def body():
    w = f'python {g6.JOBS_PY} {g6.REQ} window --bench {BENCH} --weight {WEIGHT} {g6.NET}'
    lines = f'''gpus=$(nvidia-smi -L | grep -c '^GPU' || true)
[[ "$gpus" == 2 ]] || {{ echo "THIS JOB NEEDS BOTH A100S OF THE NODE, SEES $gpus: STOPPING"; exit 1; }}
{g6.GPU_BIND}gpu_bind 0 || {{ echo "STOPPING: GPU 0 NOT FOUND"; exit 1; }}
u0=$GPU_UUID; c0=$GPU_CPUS
gpu_bind 1 || {{ echo "STOPPING: GPU 1 NOT FOUND"; exit 1; }}
u1=$GPU_UUID; c1=$GPU_CPUS
mkdir -p "$PKG/{J.AFFINITY_ITEM}"
{{ echo "GPU 0: $u0, CPUs $c0"; echo "GPU 1: $u1, CPUs $c1"; nvidia-smi topo -m; lscpu; }} > "$PKG/{J.AFFINITY_ITEM}/topology.txt" 2>&1
cat "$PKG/{J.AFFINITY_ITEM}/topology.txt"
pin=1
python {g6.JOBS_PY} affinity-check --cpus0 "$c0" --cpus1 "$c1" || {{ pin=0; echo "THE GPUS' CPU LISTS CANNOT PIN ONE PROCESS EACH: THE PINNED WINDOWS ARE SKIPPED"; }}
for r in {' '.join(str(i + 1) for i in range(REPEATS))}; do
    # Unpinned, as the seed-0 jobs: alone on GPU 0, alone on GPU 1, then both at once
    ( export CUDA_VISIBLE_DEVICES=0; until_end {w} --label r${{r}}_free_solo_gpu0 )
    ( export CUDA_VISIBLE_DEVICES=1; until_end {w} --label r${{r}}_free_solo_gpu1 )
    pids=()
    ( export CUDA_VISIBLE_DEVICES=0; until_end {w} --label r${{r}}_free_pair_gpu0 ) & pids+=($!)
    ( export CUDA_VISIBLE_DEVICES=1; until_end {w} --label r${{r}}_free_pair_gpu1 ) & pids+=($!)
    for pid in "${{pids[@]}}"; do wait "$pid" || true; done
    [[ $pin == 1 ]] || continue
    # Pinned: each process on its GPU (by UUID) and that GPU's CPUs
    ( export CUDA_VISIBLE_DEVICES=$u0; until_end taskset -c "$c0" {w} --label r${{r}}_pinned_solo_gpu0 )
    ( export CUDA_VISIBLE_DEVICES=$u1; until_end taskset -c "$c1" {w} --label r${{r}}_pinned_solo_gpu1 )
    pids=()
    ( export CUDA_VISIBLE_DEVICES=$u0; until_end taskset -c "$c0" {w} --label r${{r}}_pinned_pair_gpu0 ) & pids+=($!)
    ( export CUDA_VISIBLE_DEVICES=$u1; until_end taskset -c "$c1" {w} --label r${{r}}_pinned_pair_gpu1 ) & pids+=($!)
    for pid in "${{pids[@]}}"; do wait "$pid" || true; done
done
echo "THE WINDOWS (seconds per evaluation):"
python {g6.JOBS_PY} affinity --out "$PKG"
timeout 15m python scripts/cluster/package2/stage_report.py --stage {STAGE} --results "$RESULTS" \\
    || echo "REPORT FAILED OR STOPPED (exit $?)"
echo "AFFINITY DIAGNOSTIC DONE"
'''
    return g6.body(lines, g6.THREADS24, 'affinity')


def jobs():
    return {f'{STAGE}_affinity.slurm': ('affinity', 'gpu-pair', g6.walltime(JOB_S), JOB_S, 0, f'''# Package 6, item 6: the CPU-affinity diagnostic (_generate_affinity.py's docstring). One whole two-A100
# node: the gate's configuration on {BENCH} at the {WEIGHT} weight in 60 s windows, unpinned and pinned,
# {REPEATS} times. Prints the table at the end of its log; packs results/{RESULTS_DIR}.tar.gz.
''', body())}


def submit_script(js):
    req = sum(g6.RATE[cls] * g6.hours(wall) for _, cls, wall, *_ in js.values())
    return f'''#!/bin/bash
# Package 6 on Grace, item 6: the CPU-affinity diagnostic (stage {STAGE}): GENERATED by _generate_affinity.py,
# do not edit. One job, results/{RESULTS_DIR}, about {req:,.0f} SU requested.
#   DRY_RUN=1 bash scripts/cluster/package6_item6/submit_{STAGE}.sh     (checks the job; submits nothing)
#   bash scripts/cluster/package6_item6/submit_{STAGE}.sh
LILQ_WAVE={STAGE}
source "$(dirname "$0")/../submit_lib.sh"
P=$S/package6_item6
confirm_balance "{req:,.0f} SU requested (1 job)"

submit job $P/{STAGE}_affinity.slurm
[[ "$DRY_RUN" == 1 ]] || echo "The affinity diagnostic submitted. When it has run, send the end of logs/lilq-{STAGE}-affinity.<jobid>.out."
'''


def main():
    js = jobs()
    for name in js:
        (HERE / name).write_bytes(g6.render(name, js, STAGE).encode())
    (HERE / f'submit_{STAGE}.sh').write_bytes(submit_script(js).encode())


if __name__ == '__main__':
    main()
