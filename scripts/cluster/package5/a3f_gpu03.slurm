#!/bin/bash
# Package 5, Addendum 3, the remaining runs (Section 7, step 4), on one whole two-A100 node (gpu-pair: both
# A100s, 48 cores, 192 SU/h): 38 runs, two processes side by side, one per GPU, 24 threads each,
# after the solo check and the pairing gate. Planned times: worst case (_generate_jobs.py, a3f_plan). Walltime: 20.09 h x 1.1.
# Submit: through scripts/cluster/package5/submit_a3_full.sh
# lilq-resources: gpu-pair   (applied by scripts/cluster/sbatch.sh from the cluster profile)
#SBATCH --job-name=lilq-a3f-gpu03
#SBATCH --time=22:15:00
#SBATCH --output=logs/%x.%j.out

source scripts/cluster/env.sh
set -euo pipefail
LILQ_WALL_S=80100   # the walltime, in seconds
# until_end <command...>: the command, stopped 5 min before the walltime if still running. It
# keeps the runs that finished: a run writes its records when it ends, so the one in progress is
# lost (a resubmitted job runs it again and skips the finished ones). The job goes on.
# With no time left it skips the command and says so (timeout 0 would mean no limit).
until_end() { local left=$((LILQ_WALL_S - SECONDS - 300))
    (( left > 0 )) || { echo "NOT RUN, NO TIME LEFT: $*"; return 0; }
    timeout "${left}s" "$@" || echo "STOPPED OR FAILED (exit $?): $*"; }
gpus=$(nvidia-smi -L | grep -c '^GPU' || true)
[[ "$gpus" == 2 ]] || { echo "THIS JOB NEEDS BOTH A100S OF THE NODE, SEES $gpus: STOPPING"; exit 1; }
export OMP_NUM_THREADS=24 OPENBLAS_NUM_THREADS=24 MKL_NUM_THREADS=24   # each process's share of the 48 cores (hardware.json records it)
# The OpenMP library each driver loads: the GCC module's, as Package 1's runs (DECISIONS.md, 17 November 2026)
for m in a3_networks a3_lil a3_checks; do
    python -c "import sys; sys.path.insert(0, '.'); import experiments.$m; from lilq.provenance import require_openmp; require_openmp('module')"
done
python experiments/p4_checks.py provenance --out "$PKG" --name gpu03
# The solo check: Adam then L-BFGS, P = 2500, seed 0, alone on GPU 0 (the one its paired run uses) for 60 s of
# solver time
( export CUDA_VISIBLE_DEVICES=0
  until_end python experiments/a3_networks.py solo --bench burgers --size 2500 --method nil_n_adam --seed 0 --device cuda --tag gpu03-solo --out "$PKG" --reference-dir "$RESULTS/package2_stage2/reference" --require-openmp module )
# The pairing gate: the same on both GPUs at once. The job stops here, before its runs, unless the one on
# GPU 0 is within 5% of the solo (seconds per evaluation)
pids=()
( export CUDA_VISIBLE_DEVICES=0
  until_end python experiments/a3_networks.py solo --bench burgers --size 2500 --method nil_n_adam --seed 0 --gate 0 --device cuda --tag gpu03-gate0 --out "$PKG" --reference-dir "$RESULTS/package2_stage2/reference" --require-openmp module ) & pids+=($!)
( export CUDA_VISIBLE_DEVICES=1
  until_end python experiments/a3_networks.py solo --bench burgers --size 2500 --method nil_n_adam --seed 0 --gate 1 --device cuda --tag gpu03-gate1 --out "$PKG" --reference-dir "$RESULTS/package2_stage2/reference" --require-openmp module ) & pids+=($!)
for pid in "${pids[@]}"; do wait "$pid" || true; done
timeout 5m python experiments/a3_networks.py gate --bench burgers --size 2500 --method nil_n_adam --seed 0 --gpu 0 --device cuda --out "$PKG" \
    || { echo "THE PAIRING GATE DID NOT PASS (see above): STOPPING BEFORE THE RUNS"; exit 1; }
# The pair: process i on GPU i, its runs one at a time, in order
pids=()
( export CUDA_VISIBLE_DEVICES=0
  until_end python experiments/a3_networks.py run --bench burgers --sizes 2500 --methods nil_n_adam --seeds 0 1 2 3 4 --device cuda --tag gpu03-0-01 --out "$PKG" --reference-dir "$RESULTS/package2_stage2/reference" --require-openmp module
  until_end python experiments/a3_networks.py run --bench burgers --sizes 4900 --methods nil_n --seeds 1 2 3 4 --device cuda --tag gpu03-0-02 --out "$PKG" --reference-dir "$RESULTS/package2_stage2/reference" --require-openmp module
  until_end python experiments/a3_networks.py run --bench burgers --sizes 4900 --methods nil_q --seeds 0 1 2 3 4 --device cuda --tag gpu03-0-03 --out "$PKG" --reference-dir "$RESULTS/package2_stage2/reference" --require-openmp module
  until_end python experiments/a3_networks.py run --bench burgers --sizes 8x20 --methods nil_n_adam --seeds 0 1 2 3 4 --device cuda --tag gpu03-0-04 --out "$PKG" --reference-dir "$RESULTS/package2_stage2/reference" --require-openmp module
) & pids+=($!)
( export CUDA_VISIBLE_DEVICES=1
  until_end python experiments/a3_networks.py run --bench burgers --sizes 2500 --methods nil_q --seeds 0 1 2 3 4 --device cuda --tag gpu03-1-01 --out "$PKG" --reference-dir "$RESULTS/package2_stage2/reference" --require-openmp module
  until_end python experiments/a3_networks.py run --bench burgers --sizes 4900 --methods nil_n_adam --seeds 0 1 2 3 4 --device cuda --tag gpu03-1-02 --out "$PKG" --reference-dir "$RESULTS/package2_stage2/reference" --require-openmp module
  until_end python experiments/a3_networks.py run --bench burgers --sizes 8x20 --methods nil_n --seeds 1 2 3 4 --device cuda --tag gpu03-1-03 --out "$PKG" --reference-dir "$RESULTS/package2_stage2/reference" --require-openmp module
  until_end python experiments/a3_networks.py run --bench burgers --sizes 8x20 --methods nil_q --seeds 0 1 2 3 4 --device cuda --tag gpu03-1-04 --out "$PKG" --reference-dir "$RESULTS/package2_stage2/reference" --require-openmp module
) & pids+=($!)
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
[[ $failed == 0 ]] || { echo "THE GPU03 PAIR: A PROCESS FAILED (see above)"; exit 1; }
echo "THE GPU03 PAIR DONE"
