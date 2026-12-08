#!/bin/bash
# Package 6, items 1 to 5: after the jobs (afterany). The summaries, then sacct, su_per_job.csv and
# results/package6.tar.gz (scripts/cluster/package2/stage_report.py).
# Submit: through scripts/cluster/package6/submit_p6.sh
# lilq-resources: cpu   (applied by scripts/cluster/sbatch.sh from the cluster profile)
#SBATCH --job-name=lilq-p6-report
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x.%j.out

source scripts/cluster/env.sh
set -euo pipefail
python experiments/p4_checks.py provenance --out "$PKG" --name report
# Each summary under its own time limit (5 x 5 min + 15 min, inside the 45 min walltime), so that a
# stall cannot cost the tarball. The comparisons with the advisor's expected files run at the assembly
# on the laptop (his files are not in the bundle).
timeout 5m python experiments/p6_1_bratu_type.py summarize --out "$PKG" || echo "ITEM 1 SUMMARY FAILED OR STOPPED (exit $?)"
timeout 5m python experiments/p6_2_bl_gravity30.py summarize --out "$PKG" --package5 "$RESULTS/package5" --reference-dir "$RESULTS/package2_stage2/reference" || echo "ITEM 2 SUMMARY FAILED OR STOPPED (exit $?)"
timeout 5m python experiments/p6_3_estimate.py summarize --out "$PKG" || echo "ITEM 3 SUMMARY FAILED OR STOPPED (exit $?)"
timeout 5m python experiments/p6_4_ladders.py summarize --out "$PKG" || echo "ITEM 4 SUMMARY FAILED OR STOPPED (exit $?)"
timeout 5m python experiments/p6_5_reuse.py summarize --out "$PKG" || echo "ITEM 5 SUMMARY FAILED OR STOPPED (exit $?)"
timeout 15m python scripts/cluster/package2/stage_report.py --stage p6 --results "$RESULTS"     || echo "REPORT FAILED OR STOPPED (exit $?)"
