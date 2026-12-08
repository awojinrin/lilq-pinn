#!/bin/bash
# Package 6, item 2 (Section 4): the references of gravity Buckley-Leverett with steepness 30, at 24
# threads: finite differences, then p = 80 and p = 88 (about 38 GB) with Package 5's limits, the choice
# (with its fallback), the figures' fields. Package 5's same sizes: 0.55 to 0.62 h per case.
# Submit: through scripts/cluster/package6/submit_p6.sh
# lilq-resources: cpu-mem   (applied by scripts/cluster/sbatch.sh from the cluster profile)
#SBATCH --job-name=lilq-p6-ref-item2
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x.%j.out

source scripts/cluster/env.sh
set -euo pipefail
# Item 2 (Section 4): the finite-difference reference, then the fine references p = 80 (limit
# 40m) and p = 88 (limit 60m), then the choice (Package 5 item 1's: if either does not finish or
# does not stop by the rule, the fallback p = 64 with 56, run by `choose`), then the figures' fields.
# The OpenMP library each driver loads: the GCC module's, as Package 1's runs (DECISIONS.md, 17 November 2026)
for m in p6_checks p6_1_bratu_type p6_2_bl_gravity30 p6_3_estimate p6_4_ladders p6_5_reuse; do
    python -c "import sys; sys.path.insert(0, '.'); import experiments.$m; from lilq.provenance import require_openmp; require_openmp('module')"
done
python experiments/p4_checks.py provenance --out "$PKG" --name ref_item2
python experiments/p6_2_bl_gravity30.py fd-reference --out "$PKG"
fine() {   # fine <limit> <p>
    timeout "$1" python experiments/p6_2_bl_gravity30.py fine --p "$2" --out "$PKG" || echo "FINE REFERENCE p = $2: STOPPED OR FAILED (exit $?)"
}
fine 40m 80
if python experiments/p5_1_weights.py ref-ok --case gravity30 --p-ref 80 --out "$PKG/P6_2_bl_gravity30"; then
    fine 60m 88
fi
python experiments/p6_2_bl_gravity30.py choose --out "$PKG"
python experiments/p6_2_bl_gravity30.py plot --out "$PKG" || echo "ITEM 2 PLOT FAILED (exit $?)"
