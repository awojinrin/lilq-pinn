#!/bin/bash
# Package 6, item 6, the remaining seeds on the second account: the preflight. The first job of stage
# p6r2: env.sh locks results/package6_item6_rest2 to this commit here. Every other job of the stage waits for it.
# lilq-resources: cpu   (applied by scripts/cluster/sbatch.sh from the cluster profile)
#SBATCH --job-name=lilq-p6r2-preflight
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x.%j.out

source scripts/cluster/env.sh
set -euo pipefail
python -c "import numpy, scipy, torch; print('numpy', numpy.__version__, 'scipy', scipy.__version__, 'torch', torch.__version__)"
# Every input the jobs read (fail now, not later): the viscous reference must be the laptop's (sha256), the
# frozen device choices must cover every large configuration; the OpenMP library, the test suite, then K1
# for the networks and K5's S3 on this account's setup. Every other job of the stage waits for this one.
inputs=("$RESULTS/package2_stage2/reference"/bl_fd_ref_viscous_nu0.1.npz
        data/addendum3/halton_seed42.npz
        data/package4/halton_seed0.npz
        data/package6/item6_device_choice.json)
for f in "${inputs[@]}"; do
    [[ -f "$f" ]] || { echo "MISSING INPUT: $f"; exit 1; }
done
echo "inputs OK (${#inputs[@]} files)"
echo "a1f411e782af4b86f3a23063b31da2563d1e844e3ec0f7d24107ef7ac7849466  $RESULTS/package2_stage2/reference/bl_fd_ref_viscous_nu0.1.npz" | sha256sum -c - \
    || { echo "THE VISCOUS REFERENCE IS NOT THE LAPTOP'S: STOPPING"; exit 1; }
python experiments/p6_6_jobs.py list --stage rest
# The OpenMP library each driver loads: the GCC module's, as Package 1's runs (DECISIONS.md, 17 November 2026)
for m in p6_6_jobs p6_6_networks p6_6_lil p6_checks; do
    python -c "import sys; sys.path.insert(0, '.'); import experiments.$m; from lilq.provenance import require_openmp; require_openmp('module')"
done
python experiments/p4_checks.py provenance --out "$PKG" --name preflight
python -m pytest tests/ -q $(printf -- '--ignore=%s ' $LILQ_COMPONENT_A_TESTS)
python experiments/p6_checks.py k1n --out "$PKG"
python experiments/p6_6_jobs.py s3 --out "$PKG"
echo "PREFLIGHT OK"
