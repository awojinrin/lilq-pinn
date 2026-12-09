#!/bin/bash
# Package 6, item 6 (8.4), seed 0: bratu_type at the nominal weight on the A100 (24 runs: L-BFGS, Adam
# then L-BFGS, NiL-Q and the Levenberg-Marquardt up to 1,024 parameters, L-BFGS and the Levenberg-Marquardt
# at P = 2,500 and on the deep network), two at a time on a whole two-A100 node, one per GPU, 24 threads
# each (12 and 12 runs), after the solo check and the pairing gate. Upper bound 4.40 h.
# Submit: through scripts/cluster/package6_item6/submit_p6s.sh
# lilq-resources: gpu-pair   (applied by scripts/cluster/sbatch.sh from the cluster profile)
#SBATCH --job-name=lilq-p6s-gpu-bratu-type-nominal
#SBATCH --time=05:00:00
#SBATCH --output=logs/%x.%j.out

source scripts/cluster/env.sh
set -euo pipefail
LILQ_WALL_S=18000   # the walltime, in seconds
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
python experiments/p4_checks.py provenance --out "$PKG" --name gpu_bratu_type_nominal
gpus=$(nvidia-smi -L | grep -c '^GPU' || true)
[[ "$gpus" == 2 ]] || { echo "THIS JOB NEEDS BOTH A100S OF THE NODE, SEES $gpus: STOPPING"; exit 1; }
# The solo check: L-BFGS, P = 2500, seed 0, bratu_type at the nominal weight, alone on GPU 0 for 60 s
( export CUDA_VISIBLE_DEVICES=0
  until_end python experiments/p6_6_jobs.py --require-openmp module solo --bench bratu_type --weight nominal --out "$PKG" --reference-dir "$RESULTS/package2_stage2/reference" )
# The pairing gate: the same run on both GPUs at once for 60 s. The job stops here, before any timed run,
# unless the one on GPU 0 is within 5% of the solo (seconds per evaluation)
pids=()
( export CUDA_VISIBLE_DEVICES=0
  until_end python experiments/p6_6_jobs.py --require-openmp module solo --bench bratu_type --weight nominal --out "$PKG" --reference-dir "$RESULTS/package2_stage2/reference" --gate 0 ) & pids+=($!)
( export CUDA_VISIBLE_DEVICES=1
  until_end python experiments/p6_6_jobs.py --require-openmp module solo --bench bratu_type --weight nominal --out "$PKG" --reference-dir "$RESULTS/package2_stage2/reference" --gate 1 ) & pids+=($!)
for pid in "${pids[@]}"; do wait "$pid" || true; done
timeout 5m python experiments/p6_6_jobs.py gate --bench bratu_type --weight nominal --gpu 0 --out "$PKG" \
    || { echo "THE PAIRING GATE DID NOT PASS (see above): STOPPING BEFORE THE TIMED RUNS"; exit 1; }
# The pair: process i on GPU i, part i/2 of the runs
pids=()
( export CUDA_VISIBLE_DEVICES=0
  until_end python experiments/p6_6_jobs.py --require-openmp module net --bench bratu_type --weight nominal --device cuda --part 0/2 --out "$PKG" --reference-dir "$RESULTS/package2_stage2/reference" ) & pids+=($!)
( export CUDA_VISIBLE_DEVICES=1
  until_end python experiments/p6_6_jobs.py --require-openmp module net --bench bratu_type --weight nominal --device cuda --part 1/2 --out "$PKG" --reference-dir "$RESULTS/package2_stage2/reference" ) & pids+=($!)
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
[[ $failed == 0 ]] || { echo "THE BRATU_TYPE NOMINAL PAIR: A PROCESS FAILED (see above)"; exit 1; }
echo "THE BRATU_TYPE NOMINAL PAIR DONE"
