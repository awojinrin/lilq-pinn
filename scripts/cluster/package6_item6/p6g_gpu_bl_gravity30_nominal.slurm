#!/bin/bash
# Package 6, item 6 (8.4), seed 0: bl_gravity30 at the nominal weight on the A100 (20 runs: L-BFGS, Adam
# then L-BFGS, NiL-Q and the Levenberg-Marquardt up to 1,024 parameters, L-BFGS and the Levenberg-Marquardt
# at P = 2,500 and on the deep network), two at a time on a whole two-A100 node, one per GPU, 24 threads
# each on that GPU's CPUs (10 and 10 runs),
# after the solo check and the pairing gate. Upper bound 3.93 h.
# Submit: through scripts/cluster/package6_item6/submit_p6g.sh
# lilq-resources: gpu-pair   (applied by scripts/cluster/sbatch.sh from the cluster profile)
#SBATCH --job-name=lilq-p6g-gpu-bl-gravity30-nominal
#SBATCH --time=04:30:00
#SBATCH --output=logs/%x.%j.out

source scripts/cluster/env.sh
set -euo pipefail
LILQ_WALL_S=16200   # the walltime, in seconds
# until_end <command...>: the command, stopped 5 min before the walltime if still running. It
# keeps the runs that finished: a run writes its records when it ends, so the one in progress is
# lost (a resubmitted job runs it again and skips the finished ones). The job goes on.
# With no time left it skips the command and says so (timeout 0 would mean no limit).
until_end() { local left=$((LILQ_WALL_S - SECONDS - 300))
    (( left > 0 )) || { echo "NOT RUN, NO TIME LEFT: $*"; return 0; }
    timeout "${left}s" "$@" || echo "STOPPED OR FAILED (exit $?): $*"; }
export OMP_NUM_THREADS=24 OPENBLAS_NUM_THREADS=24 MKL_NUM_THREADS=24
# The OpenMP library each driver loads: the GCC module's, as Package 1's runs (DECISIONS.md, 17 November 2026)
for m in p6_6_jobs p6_6_networks p6_6_lil p6_checks; do
    python -c "import sys; sys.path.insert(0, '.'); import experiments.$m; from lilq.provenance import require_openmp; require_openmp('module')"
done
python experiments/p4_checks.py provenance --out "$PKG" --name gpu_bl_gravity30_nominal
gpus=$(nvidia-smi -L | grep -c '^GPU' || true)
[[ "$gpus" == 2 ]] || { echo "THIS JOB NEEDS BOTH A100S OF THE NODE, SEES $gpus: STOPPING"; exit 1; }
gpu_bind() {
    local line bus
    line=$(nvidia-smi --query-gpu=index,uuid,pci.bus_id --format=csv,noheader | awk -F', *' -v i="$1" '$1 == i')
    [[ -n "$line" ]] || { echo "NO GPU $1 IN nvidia-smi"; return 1; }
    GPU_UUID=$(awk -F', *' '{print $2}' <<<"$line")
    bus=$(awk -F', *' '{print $3}' <<<"$line" | tr 'A-F' 'a-f')
    bus=${bus#0000}                          # nvidia-smi: 00000000:07:00.0; sysfs: 0000:07:00.0
    GPU_CPUS=$(cat "${LILQ_SYSFS:-/sys}/bus/pci/devices/$bus/local_cpulist") || { echo "NO CPU LIST FOR GPU $1 ($bus)"; return 1; }
}
# Each process on its GPU (by UUID) and on that GPU's CPUs (its PCI record), as the CPU-affinity diagnostic
gpu_bind 0 || { echo "STOPPING: GPU 0 NOT FOUND"; exit 1; }
u0=$GPU_UUID; c0=$GPU_CPUS
gpu_bind 1 || { echo "STOPPING: GPU 1 NOT FOUND"; exit 1; }
u1=$GPU_UUID; c1=$GPU_CPUS
echo "GPU 0: $u0, CPUs $c0"; echo "GPU 1: $u1, CPUs $c1"
python experiments/p6_6_jobs.py affinity-check --cpus0 "$c0" --cpus1 "$c1" \
    || { echo "THE GPUS' CPU LISTS CANNOT PIN ONE PROCESS EACH: STOPPING BEFORE THE TIMED RUNS"; exit 1; }
# The solo check and the pairing gate, up to 3 attempts: L-BFGS, P = 2500, seed 0, bl_gravity30 at the nominal weight, alone on GPU 0 for 60 s, then the
# same run on both GPUs at once for 60 s. The job goes on at the first attempt whose run on GPU 0 is within
# 5% of that attempt's solo (seconds per evaluation), and stops before any timed run if none is
gate_ok=0
for attempt in $(seq 1 3); do
    ( export CUDA_VISIBLE_DEVICES=$u0
      until_end taskset -c "$c0" python experiments/p6_6_jobs.py --require-openmp module solo --bench bl_gravity30 --weight nominal --out "$PKG" --reference-dir "$RESULTS/package2_stage2/reference" --attempt $attempt )
    pids=()
    ( export CUDA_VISIBLE_DEVICES=$u0
      until_end taskset -c "$c0" python experiments/p6_6_jobs.py --require-openmp module solo --bench bl_gravity30 --weight nominal --out "$PKG" --reference-dir "$RESULTS/package2_stage2/reference" --gate 0 --attempt $attempt ) & pids+=($!)
    ( export CUDA_VISIBLE_DEVICES=$u1
      until_end taskset -c "$c1" python experiments/p6_6_jobs.py --require-openmp module solo --bench bl_gravity30 --weight nominal --out "$PKG" --reference-dir "$RESULTS/package2_stage2/reference" --gate 1 --attempt $attempt ) & pids+=($!)
    for pid in "${pids[@]}"; do wait "$pid" || true; done
    if timeout 5m python experiments/p6_6_jobs.py gate --bench bl_gravity30 --weight nominal --gpu 0 --out "$PKG" --attempt $attempt; then gate_ok=1; break; fi
    echo "PAIRING GATE ATTEMPT $attempt OF 3 DID NOT PASS"
done
[[ $gate_ok == 1 ]] \
    || { echo "THE PAIRING GATE DID NOT PASS (see above): STOPPING BEFORE THE TIMED RUNS"; exit 1; }
echo "PAIRING GATE PASSED AT ATTEMPT $attempt OF 3"
# The pair: process i on GPU i and its CPUs, part i/2 of the runs
pids=()
( export CUDA_VISIBLE_DEVICES=$u0
  until_end taskset -c "$c0" python experiments/p6_6_jobs.py --require-openmp module net --bench bl_gravity30 --weight nominal --device cuda --part 0/2 --out "$PKG" --reference-dir "$RESULTS/package2_stage2/reference" ) & pids+=($!)
( export CUDA_VISIBLE_DEVICES=$u1
  until_end taskset -c "$c1" python experiments/p6_6_jobs.py --require-openmp module net --bench bl_gravity30 --weight nominal --device cuda --part 1/2 --out "$PKG" --reference-dir "$RESULTS/package2_stage2/reference" ) & pids+=($!)
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
[[ $failed == 0 ]] || { echo "THE BL_GRAVITY30 NOMINAL PAIR: A PROCESS FAILED (see above)"; exit 1; }
echo "THE BL_GRAVITY30 NOMINAL PAIR DONE"
