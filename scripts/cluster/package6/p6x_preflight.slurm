#!/bin/bash
# Package 6, LiL-Q at the larger gravity sizes: the preflight. The first job of stage p6x: env.sh locks
# results/package6_lilq_sizes to this commit here. The runs wait for it.
# Submit: through scripts/cluster/package6/submit_p6x.sh
# lilq-resources: cpu   (applied by scripts/cluster/sbatch.sh from the cluster profile)
#SBATCH --job-name=lilq-p6x-preflight
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x.%j.out

source scripts/cluster/env.sh
set -euo pipefail
python -c "import numpy, scipy; print('numpy', numpy.__version__, 'scipy', scipy.__version__)"
# Every input (fail now, not later): item 2's references must be the laptop's copy of the delivered ones
# (sha256). They go into this stage's root, where item 2's code reads them. Then the OpenMP library and the
# test suite. The runs wait for this job (afterok).
inputs=(data/package6/lilq_sizes_inputs.sha256
        "$RESULTS/package6_delivered"/P6_2_bl_gravity30/reference/bl_fd_ref_gravity30_nu0.1.npz
        "$RESULTS/package6_delivered"/P6_2_bl_gravity30/P5_1_weights/bl_reference/chosen_gravity30.json
        "$RESULTS/package6_delivered"/P6_2_bl_gravity30/P5_1_weights/bl_reference/gravity30_p88/run.json
        "$RESULTS/package6_delivered"/P6_2_bl_gravity30/P5_1_weights/bl_reference/gravity30_p88/beta_reference.npy
        "$RESULTS/package6_delivered"/P6_2_bl_gravity30/P5_1_weights/bl_reference/gravity30_p80/run.json
        "$RESULTS/package6_delivered"/P6_2_bl_gravity30/P5_1_weights/bl_reference/gravity30_p80/beta_reference.npy)
for f in "${inputs[@]}"; do
    [[ -f "$f" ]] || { echo "MISSING INPUT: $f"; exit 1; }
done
echo "inputs OK (${#inputs[@]} files)"
( cd "$RESULTS/package6_delivered" && sha256sum -c --quiet "$OLDPWD/data/package6/lilq_sizes_inputs.sha256" ) \
    || { echo "THE INPUTS ARE NOT THE LAPTOP'S: STOPPING"; exit 1; }
mkdir -p "$PKG/P6_2_bl_gravity30"
cp -r "$RESULTS/package6_delivered"/P6_2_bl_gravity30/reference "$RESULTS/package6_delivered"/P6_2_bl_gravity30/P5_1_weights "$PKG/P6_2_bl_gravity30/"
echo "the inputs: checksums OK; item 2's references in $PKG/P6_2_bl_gravity30"
# The OpenMP library each driver loads: the GCC module's, as Package 1's runs (DECISIONS.md, 17 November 2026)
for m in p6_2_bl_gravity30; do
    python -c "import sys; sys.path.insert(0, '.'); import experiments.$m; from lilq.provenance import require_openmp; require_openmp('module')"
done
python experiments/p4_checks.py provenance --out "$PKG" --name preflight
python -m pytest tests/ -q $(printf -- '--ignore=%s ' $LILQ_COMPONENT_A_TESTS)
echo "PREFLIGHT OK"
