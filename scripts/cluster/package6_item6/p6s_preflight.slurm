#!/bin/bash
# Package 6, item 6, the seed-0 stage: the preflight. The first job of stage p6s: env.sh locks
# results/package6_item6_seed0 to this commit here. The inputs, the OpenMP library, the test suite, K1 for
# the networks and S3. Every other job of the stage waits for it.
# Submit: through scripts/cluster/package6_item6/submit_p6s.sh
# lilq-resources: cpu   (applied by scripts/cluster/sbatch.sh from the cluster profile)
#SBATCH --job-name=lilq-p6s-preflight
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x.%j.out

source scripts/cluster/env.sh
set -euo pipefail
python -c "import numpy, scipy, torch; print('numpy', numpy.__version__, 'scipy', scipy.__version__, 'torch', torch.__version__)"
# Every input the jobs read (fail now, not later), the OpenMP library, the test suite, then K1 for the
# networks and K5's S3 (Section 9: before any job of item 6). Every other job waits for this one (afterok).
inputs=("$RESULTS/package2_stage2/reference"/bl_fd_ref_viscous_nu0.1.npz
        data/package6/bl_viscous_lilq_starts.npz
        data/addendum3/halton_seed42.npz
        data/package4/halton_seed0.npz)
for f in "${inputs[@]}"; do
    [[ -f "$f" ]] || { echo "MISSING INPUT: $f"; exit 1; }
done
echo "inputs OK (${#inputs[@]} files)"
# The OpenMP library each driver loads: the GCC module's, as Package 1's runs (DECISIONS.md, 17 November 2026)
for m in p6_6_jobs p6_6_networks p6_6_lil p6_checks; do
    python -c "import sys; sys.path.insert(0, '.'); import experiments.$m; from lilq.provenance import require_openmp; require_openmp('module')"
done
python experiments/p4_checks.py provenance --out "$PKG" --name preflight
python -m pytest tests/ -q $(printf -- '--ignore=%s ' $LILQ_COMPONENT_A_TESTS)
python experiments/p6_checks.py k1n --out "$PKG"
python experiments/p6_6_jobs.py s3 --out "$PKG"
echo "PREFLIGHT OK"
