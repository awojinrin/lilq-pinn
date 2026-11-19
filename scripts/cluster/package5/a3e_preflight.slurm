#!/bin/bash
# Package 5, Addendum 3, the estimate stage: the preflight. The first job of stage a3e: env.sh locks
# results/package5_a3_estimate to this commit here. The OpenMP library each driver loads, every input the
# jobs read, the test suite. Every other job of the stage waits for it.
# Submit: through scripts/cluster/package5/submit_a3_estimate.sh
# lilq-resources: cpu   (applied by scripts/cluster/sbatch.sh from the cluster profile)
#SBATCH --job-name=lilq-a3e-preflight
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x.%j.out

source scripts/cluster/env.sh
set -euo pipefail
python -c "import numpy, scipy, torch; print('numpy', numpy.__version__, 'scipy', scipy.__version__, 'torch', torch.__version__)"
# The OpenMP library each driver loads: the GCC module's, as Package 1's runs (DECISIONS.md, 17 November 2026)
for m in a3_networks a3_lil a3_checks; do
    python -c "import sys; sys.path.insert(0, '.'); import experiments.$m; from lilq.provenance import require_openmp; require_openmp('module')"
done
# Every input the jobs read (fail now, not later), then the test suite
inputs=("$RESULTS/package2_stage2/reference"/burgers_cole_hopf.npz
        "$RESULTS/package2_stage2/reference"/bl_fd_ref_viscous_nu0.1.npz
        data/addendum3/halton_seed42.npz
        data/package4/halton_seed0.npz)
for f in "${inputs[@]}"; do
    [[ -f "$f" ]] || { echo "MISSING INPUT: $f"; exit 1; }
done
echo "inputs OK (${#inputs[@]} files)"
python -m pytest tests/ -q $(printf -- '--ignore=%s ' $LILQ_COMPONENT_A_TESTS)
echo "PREFLIGHT OK"
