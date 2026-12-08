#!/bin/bash
# Package 6, item 5 (Section 7): the references of the changed Buckley-Leverett cases at 24 threads.
# Laptop: 48 min; expected here 72 min.
# Submit: through scripts/cluster/package6/submit_p6.sh
# lilq-resources: cpu-mem   (applied by scripts/cluster/sbatch.sh from the cluster profile)
#SBATCH --job-name=lilq-p6-ref-item5
#SBATCH --time=01:45:00
#SBATCH --output=logs/%x.%j.out

source scripts/cluster/env.sh
set -euo pipefail
# Item 5 (Section 7): each changed Buckley-Leverett case, by item 2's procedure: the finite-difference
# reference, the fine references p = 64 and 56, the choice, their difference. One case after another
# (each fine solve holds several GB).
# The OpenMP library each driver loads: the GCC module's, as Package 1's runs (DECISIONS.md, 17 November 2026)
for m in p6_checks p6_1_bratu_type p6_2_bl_gravity30 p6_3_estimate p6_4_ladders p6_5_reuse; do
    python -c "import sys; sys.path.insert(0, '.'); import experiments.$m; from lilq.provenance import require_openmp; require_openmp('module')"
done
python experiments/p4_checks.py provenance --out "$PKG" --name ref_item5
python experiments/p6_5_reuse.py references --out "$PKG"
