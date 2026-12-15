#!/bin/bash
# Package 6, item 6, the remaining seeds on the FY2027 account: after the jobs (afterany). The pairing
# checks, then sacct, su_per_job.csv and results/package6_item6_rest1.tar.gz.
# lilq-resources: cpu   (applied by scripts/cluster/sbatch.sh from the cluster profile)
#SBATCH --job-name=lilq-p6r1-report
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x.%j.out

source scripts/cluster/env.sh
set -euo pipefail
python experiments/p4_checks.py provenance --out "$PKG" --name report
# Each step under its own time limit, so that a stall cannot cost the tarball. The measures and exits.csv
# are made at the assembly on the laptop. The pairing check of each A100 job's own check folder:
timeout 5m python experiments/p6_6_jobs.py pairing --check-item P6_6/rest/gpu_bratu_type_wnominal_0of2 --out "$PKG" || echo "PAIRING FAILED OR STOPPED (exit $?): P6_6/rest/gpu_bratu_type_wnominal_0of2"
timeout 5m python experiments/p6_6_jobs.py pairing --check-item P6_6/rest/gpu_bratu_type_wlil_0of2 --out "$PKG" || echo "PAIRING FAILED OR STOPPED (exit $?): P6_6/rest/gpu_bratu_type_wlil_0of2"
timeout 5m python experiments/p6_6_jobs.py pairing --check-item P6_6/rest/gpu_bl_wnominal_0of2 --out "$PKG" || echo "PAIRING FAILED OR STOPPED (exit $?): P6_6/rest/gpu_bl_wnominal_0of2"
timeout 5m python experiments/p6_6_jobs.py pairing --check-item P6_6/rest/gpu_bl_wlil_0of2 --out "$PKG" || echo "PAIRING FAILED OR STOPPED (exit $?): P6_6/rest/gpu_bl_wlil_0of2"
timeout 5m python experiments/p6_6_jobs.py pairing --check-item P6_6/rest/gpu_pb_wnominal_0of2 --out "$PKG" || echo "PAIRING FAILED OR STOPPED (exit $?): P6_6/rest/gpu_pb_wnominal_0of2"
timeout 15m python scripts/cluster/package2/stage_report.py --stage p6r1 --results "$RESULTS" \
    || echo "REPORT FAILED OR STOPPED (exit $?)"
