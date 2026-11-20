#!/bin/bash
# Package 5, Addendum 3, the remaining runs (Section 7, step 4), on one whole CPU node (48 threads):
# 18 runs, one at a time. Planned times: worst case (_generate_jobs.py, a3f_plan). Walltime: 19.06 h x 1.1.
# Submit: through scripts/cluster/package5/submit_a3_full.sh
# lilq-resources: timed-cpu   (applied by scripts/cluster/sbatch.sh from the cluster profile)
#SBATCH --job-name=lilq-a3f-cpu06
#SBATCH --time=21:00:00
#SBATCH --output=logs/%x.%j.out

source scripts/cluster/env.sh
set -euo pipefail
LILQ_WALL_S=75600   # the walltime, in seconds
# until_end <command...>: the command, stopped 5 min before the walltime if still running. It
# keeps the runs that finished: a run writes its records when it ends, so the one in progress is
# lost (a resubmitted job runs it again and skips the finished ones). The job goes on.
# With no time left it skips the command and says so (timeout 0 would mean no limit).
until_end() { local left=$((LILQ_WALL_S - SECONDS - 300))
    (( left > 0 )) || { echo "NOT RUN, NO TIME LEFT: $*"; return 0; }
    timeout "${left}s" "$@" || echo "STOPPED OR FAILED (exit $?): $*"; }
# The OpenMP library each driver loads: the GCC module's, as Package 1's runs (DECISIONS.md, 17 November 2026)
for m in a3_networks a3_lil a3_checks; do
    python -c "import sys; sys.path.insert(0, '.'); import experiments.$m; from lilq.provenance import require_openmp; require_openmp('module')"
done
python experiments/p4_checks.py provenance --out "$PKG" --name cpu06
# One run at a time, in order (a resubmitted job skips the finished runs)
until_end python experiments/a3_networks.py run --bench burgers --sizes 2500 --methods nil_n --seeds 1 2 3 4 --device cpu --tag cpu06-01 --out "$PKG" --reference-dir "$RESULTS/package2_stage2/reference" --require-openmp module
until_end python experiments/a3_networks.py run --bench burgers --sizes 2500 --methods nil_n_adam --seeds 0 1 2 3 4 --device cpu --tag cpu06-02 --out "$PKG" --reference-dir "$RESULTS/package2_stage2/reference" --require-openmp module
until_end python experiments/a3_networks.py run --bench burgers --sizes 2500 --methods nil_q --seeds 0 1 2 3 4 --device cpu --tag cpu06-03 --out "$PKG" --reference-dir "$RESULTS/package2_stage2/reference" --require-openmp module
until_end python experiments/a3_networks.py run --bench burgers --sizes 2500 --methods lm --seeds 1 2 3 4 --device cpu --tag cpu06-04 --out "$PKG" --reference-dir "$RESULTS/package2_stage2/reference" --require-openmp module
