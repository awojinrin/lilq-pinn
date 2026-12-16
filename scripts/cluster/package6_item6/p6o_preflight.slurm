#!/bin/bash
# Package 6, item 6, seed 0 of Adam then L-BFGS on the device the advisor's ruling chose: the preflight. The
# first job of stage p6o: env.sh locks results/package6_item6_override to this commit here. The A100 job waits for it.
# Submit: through scripts/cluster/package6_item6/submit_p6o.sh
# lilq-resources: cpu   (applied by scripts/cluster/sbatch.sh from the cluster profile)
#SBATCH --job-name=lilq-p6o-preflight
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x.%j.out

source scripts/cluster/env.sh
set -euo pipefail
python -c "import numpy, scipy, torch; print('numpy', numpy.__version__, 'scipy', scipy.__version__, 'torch', torch.__version__)"
# Every input the job reads (fail now, not later): the gravity inputs must be the laptop's (sha256); the
# frozen device choices give the run (it stops unless there is one); the OpenMP library, the test suite, then
# K1 for the networks and K5's S3 on gravity. The A100 job waits for this one (afterok).
inputs=(data/package6/item6_gravity_inputs.sha256
        "$RESULTS/package6_delivered"/P6_2_bl_gravity30/reference/bl_fd_ref_gravity30_nu0.1.npz
        data/package6/item6_device_choice.json)
for f in "${inputs[@]}"; do
    [[ -f "$f" ]] || { echo "MISSING INPUT: $f"; exit 1; }
done
echo "inputs OK (${#inputs[@]} files)"
( cd "$RESULTS/package6_delivered" && sha256sum -c --quiet "$OLDPWD/data/package6/item6_gravity_inputs.sha256" ) \
    || { echo "THE GRAVITY INPUTS ARE NOT THE LAPTOP'S: STOPPING"; exit 1; }
mkdir -p "$PKG/P6_2_bl_gravity30/reference" && cp "$RESULTS/package6_delivered"/P6_2_bl_gravity30/reference/bl_fd_ref_gravity30_nu0.1.npz "$PKG/P6_2_bl_gravity30/reference/"
echo "the gravity inputs: checksums OK; the reference in $PKG/P6_2_bl_gravity30/reference"
n=$(python experiments/p6_6_jobs.py list --stage adam-override --device cuda --bench bl_gravity30)
echo "Adam then L-BFGS runs moved to the A100 by the advisor's ruling: $n"
[[ "$n" -gt 0 ]] || { echo "NO RUN TO MAKE: STOPPING"; exit 1; }
# The OpenMP library each driver loads: the GCC module's, as Package 1's runs (DECISIONS.md, 17 November 2026)
for m in p6_6_jobs p6_6_networks p6_6_lil p6_checks; do
    python -c "import sys; sys.path.insert(0, '.'); import experiments.$m; from lilq.provenance import require_openmp; require_openmp('module')"
done
python experiments/p4_checks.py provenance --out "$PKG" --name preflight
python -m pytest tests/ -q $(printf -- '--ignore=%s ' $LILQ_COMPONENT_A_TESTS)
python experiments/p6_checks.py k1n --out "$PKG"
python experiments/p6_6_jobs.py s3 --out "$PKG" --bench bl_gravity30
echo "PREFLIGHT OK"
