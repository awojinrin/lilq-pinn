#!/bin/bash
# Package 6, item 6: the CPU-affinity diagnostic (_generate_affinity.py's docstring). One whole two-A100
# node: the gate's configuration on bl at the lil weight in 60 s windows, unpinned and pinned,
# 2 times. Prints the table at the end of its log; packs results/package6_item6_affinity.tar.gz.
# lilq-resources: gpu-pair   (applied by scripts/cluster/sbatch.sh from the cluster profile)
#SBATCH --job-name=lilq-p6a-affinity
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x.%j.out

source scripts/cluster/env.sh
set -euo pipefail
LILQ_WALL_S=2700   # the walltime, in seconds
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
python experiments/p4_checks.py provenance --out "$PKG" --name affinity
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
gpu_bind 0 || { echo "STOPPING: GPU 0 NOT FOUND"; exit 1; }
u0=$GPU_UUID; c0=$GPU_CPUS
gpu_bind 1 || { echo "STOPPING: GPU 1 NOT FOUND"; exit 1; }
u1=$GPU_UUID; c1=$GPU_CPUS
mkdir -p "$PKG/P6_6/affinity"
{ echo "GPU 0: $u0, CPUs $c0"; echo "GPU 1: $u1, CPUs $c1"; nvidia-smi topo -m; lscpu; } > "$PKG/P6_6/affinity/topology.txt" 2>&1
cat "$PKG/P6_6/affinity/topology.txt"
pin=1
python experiments/p6_6_jobs.py affinity-check --cpus0 "$c0" --cpus1 "$c1" || { pin=0; echo "THE GPUS' CPU LISTS CANNOT PIN ONE PROCESS EACH: THE PINNED WINDOWS ARE SKIPPED"; }
for r in 1 2; do
    # Unpinned, as the seed-0 jobs: alone on GPU 0, alone on GPU 1, then both at once
    ( export CUDA_VISIBLE_DEVICES=0; until_end python experiments/p6_6_jobs.py --require-openmp module window --bench bl --weight lil --out "$PKG" --reference-dir "$RESULTS/package2_stage2/reference" --label r${r}_free_solo_gpu0 )
    ( export CUDA_VISIBLE_DEVICES=1; until_end python experiments/p6_6_jobs.py --require-openmp module window --bench bl --weight lil --out "$PKG" --reference-dir "$RESULTS/package2_stage2/reference" --label r${r}_free_solo_gpu1 )
    pids=()
    ( export CUDA_VISIBLE_DEVICES=0; until_end python experiments/p6_6_jobs.py --require-openmp module window --bench bl --weight lil --out "$PKG" --reference-dir "$RESULTS/package2_stage2/reference" --label r${r}_free_pair_gpu0 ) & pids+=($!)
    ( export CUDA_VISIBLE_DEVICES=1; until_end python experiments/p6_6_jobs.py --require-openmp module window --bench bl --weight lil --out "$PKG" --reference-dir "$RESULTS/package2_stage2/reference" --label r${r}_free_pair_gpu1 ) & pids+=($!)
    for pid in "${pids[@]}"; do wait "$pid" || true; done
    [[ $pin == 1 ]] || continue
    # Pinned: each process on its GPU (by UUID) and that GPU's CPUs
    ( export CUDA_VISIBLE_DEVICES=$u0; until_end taskset -c "$c0" python experiments/p6_6_jobs.py --require-openmp module window --bench bl --weight lil --out "$PKG" --reference-dir "$RESULTS/package2_stage2/reference" --label r${r}_pinned_solo_gpu0 )
    ( export CUDA_VISIBLE_DEVICES=$u1; until_end taskset -c "$c1" python experiments/p6_6_jobs.py --require-openmp module window --bench bl --weight lil --out "$PKG" --reference-dir "$RESULTS/package2_stage2/reference" --label r${r}_pinned_solo_gpu1 )
    pids=()
    ( export CUDA_VISIBLE_DEVICES=$u0; until_end taskset -c "$c0" python experiments/p6_6_jobs.py --require-openmp module window --bench bl --weight lil --out "$PKG" --reference-dir "$RESULTS/package2_stage2/reference" --label r${r}_pinned_pair_gpu0 ) & pids+=($!)
    ( export CUDA_VISIBLE_DEVICES=$u1; until_end taskset -c "$c1" python experiments/p6_6_jobs.py --require-openmp module window --bench bl --weight lil --out "$PKG" --reference-dir "$RESULTS/package2_stage2/reference" --label r${r}_pinned_pair_gpu1 ) & pids+=($!)
    for pid in "${pids[@]}"; do wait "$pid" || true; done
done
echo "THE WINDOWS (seconds per evaluation):"
python experiments/p6_6_jobs.py affinity --out "$PKG"
timeout 15m python scripts/cluster/package2/stage_report.py --stage p6a --results "$RESULTS" \
    || echo "REPORT FAILED OR STOPPED (exit $?)"
echo "AFFINITY DIAGNOSTIC DONE"
