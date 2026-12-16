#!/bin/bash
# Package 6, item 6, seed 0 of Adam then L-BFGS on the device the advisor's ruling chose: after the A100 job
# (afterany). sacct, su_per_job.csv and results/package6_item6_override.tar.gz.
# Submit: through scripts/cluster/package6_item6/submit_p6o.sh
# lilq-resources: cpu   (applied by scripts/cluster/sbatch.sh from the cluster profile)
#SBATCH --job-name=lilq-p6o-report
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x.%j.out

source scripts/cluster/env.sh
set -euo pipefail
python experiments/p4_checks.py provenance --out "$PKG" --name report
# The measures, exits.csv and the tables are made at the assembly on the laptop. No pairing check: it compares
# the gate's solo window with the stage's own timed run of the gate's configuration, and this stage has none;
# its one run runs alone on GPU 0 (GPU 1's process has no run), the solo condition itself.
timeout 15m python scripts/cluster/package2/stage_report.py --stage p6o --results "$RESULTS" \
    || echo "REPORT FAILED OR STOPPED (exit $?)"
