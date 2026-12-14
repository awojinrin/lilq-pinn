#!/bin/bash
# Package 6, item 6, the gravity case's LiL runs and seed 0: the preflight. The first job of stage p6g:
# env.sh locks results/package6_item6_gravity_seed0 to this commit here. Every other job of the stage waits for it.
# Submit: through scripts/cluster/package6_item6/submit_p6g.sh
# lilq-resources: cpu   (applied by scripts/cluster/sbatch.sh from the cluster profile)
#SBATCH --job-name=lilq-p6g-preflight
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x.%j.out

source scripts/cluster/env.sh
set -euo pipefail
python -c "import numpy, scipy, torch; print('numpy', numpy.__version__, 'scipy', scipy.__version__, 'torch', torch.__version__)"
# Every input (fail now, not later): item 2's reference and Package 1's gravity table must be the laptop's
# (sha256). The reference goes into this stage's root, where the gravity grid reads it. Then the OpenMP
# library, the test suite, K5's gravity check and S3 on the gravity networks.
inputs=(data/package6/item6_gravity_inputs.sha256
        "$RESULTS/package6_delivered"/P6_2_bl_gravity30/reference/bl_fd_ref_gravity30_nu0.1.npz
        "$RESULTS/package6_delivered"/package1/bl_gravity_cpu/four_method_tables.csv)
for f in "${inputs[@]}"; do
    [[ -f "$f" ]] || { echo "MISSING INPUT: $f"; exit 1; }
done
echo "inputs OK (${#inputs[@]} files)"
( cd "$RESULTS/package6_delivered" && sha256sum -c --quiet "$OLDPWD/data/package6/item6_gravity_inputs.sha256" ) \
    || { echo "THE GRAVITY INPUTS ARE NOT THE LAPTOP'S: STOPPING"; exit 1; }
mkdir -p "$PKG/P6_2_bl_gravity30/reference" && cp "$RESULTS/package6_delivered"/P6_2_bl_gravity30/reference/bl_fd_ref_gravity30_nu0.1.npz "$PKG/P6_2_bl_gravity30/reference/"
echo "the gravity inputs: checksums OK; the reference in $PKG/P6_2_bl_gravity30/reference"
# The OpenMP library each driver loads: the GCC module's, as Package 1's runs (DECISIONS.md, 17 November 2026)
for m in p6_6_jobs p6_6_networks p6_6_lil p6_checks; do
    python -c "import sys; sys.path.insert(0, '.'); import experiments.$m; from lilq.provenance import require_openmp; require_openmp('module')"
done
python experiments/p4_checks.py provenance --out "$PKG" --name preflight
python -m pytest tests/ -q $(printf -- '--ignore=%s ' $LILQ_COMPONENT_A_TESTS)
python experiments/p6_checks.py k5g --out "$PKG" --package1-tables "$RESULTS/package6_delivered"/package1/bl_gravity_cpu/four_method_tables.csv
python experiments/p6_6_jobs.py s3 --bench bl_gravity30 --out "$PKG"
echo "PREFLIGHT OK"
