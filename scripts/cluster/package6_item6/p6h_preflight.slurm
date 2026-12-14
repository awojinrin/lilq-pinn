#!/bin/bash
# Package 6, item 6, the one-hidden-layer set: the preflight. The first job of stage p6h: env.sh locks
# results/package6_item6_onehidden to this commit here. Every other job of the stage waits for it.
# lilq-resources: cpu   (applied by scripts/cluster/sbatch.sh from the cluster profile)
#SBATCH --job-name=lilq-p6h-preflight
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x.%j.out

source scripts/cluster/env.sh
set -euo pipefail
python -c "import numpy, scipy, torch; print('numpy', numpy.__version__, 'scipy', scipy.__version__, 'torch', torch.__version__)"
# Every input (fail now, not later): the delivered 4b runs must be the laptop's (sha256), then the OpenMP
# library, the test suite and 8.4's start check on the CPU. Every other job of the stage waits for this one.
inputs=(data/package5/halton_seed0.npz
        data/package6/item6_rf_delivered.sha256
        "$RESULTS/package5_delivered"/P5_4_pb/terminal_4b.csv)
for f in "${inputs[@]}"; do
    [[ -f "$f" ]] || { echo "MISSING INPUT: $f"; exit 1; }
done
echo "inputs OK (${#inputs[@]} files)"
( cd "$RESULTS/package5_delivered" && sha256sum -c --quiet "$OLDPWD/data/package6/item6_rf_delivered.sha256" ) \
    || { echo "THE DELIVERED 4B RUNS ARE NOT THE LAPTOP'S: STOPPING"; exit 1; }
echo "the delivered 4b runs: checksums OK"
# The OpenMP library each driver loads: the GCC module's, as Package 1's runs (DECISIONS.md, 17 November 2026)
for m in p6_6_jobs p6_6_rf; do
    python -c "import sys; sys.path.insert(0, '.'); import experiments.$m; from lilq.provenance import require_openmp; require_openmp('module')"
done
python experiments/p4_checks.py provenance --out "$PKG" --name preflight
python -m pytest tests/ -q $(printf -- '--ignore=%s ' $LILQ_COMPONENT_A_TESTS)
python experiments/p6_6_jobs.py --require-openmp module rf-start --device cpu --out "$PKG"
echo "PREFLIGHT OK"
