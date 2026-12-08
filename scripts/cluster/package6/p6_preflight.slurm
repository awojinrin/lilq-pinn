#!/bin/bash
# Package 6 (the advisor's instructions of 7 December 2026), items 1 to 5: the preflight. The first
# job of stage p6: env.sh locks results/package6 to this commit here. sympy's version, the billing of
# the cpu-mem class, every input the jobs read, the test suite, then checks K1 to K3 (Section 9).
# Every other job waits for it (afterok): a failed check stops the stage.
# Submit: through scripts/cluster/package6/submit_p6.sh
# lilq-resources: cpu-mem   (applied by scripts/cluster/sbatch.sh from the cluster profile)
#SBATCH --job-name=lilq-p6-preflight
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x.%j.out

source scripts/cluster/env.sh
set -euo pipefail
python -c "import numpy, scipy, sympy; print('numpy', numpy.__version__, 'scipy', scipy.__version__, 'sympy', sympy.__version__)"
# The Bratu-type problem is built by sympy, as the advisor's ref_bratu_type.py (the user's decision,
# 7 December 2026): the version installed in the venv must be the one checked on the laptop.
python -c "import sympy, sys; sys.exit(sympy.__version__ != '1.14.0')"     || { echo "SYMPY IS NOT 1.14.0: pip install sympy==1.14.0 in the venv (see the steps)"; exit 1; }
# This job is cpu-mem (24 cores, 96 GB): the plan assumes Grace bills it as 24 cores. Stop
# everything (the other jobs wait for this one) if it is billed higher.
billing=$(scontrol show job "$SLURM_JOB_ID" 2>/dev/null | grep -o 'billing=[0-9]*' | head -1 | cut -d= -f2 || true)
echo "cpu-mem billing: ${billing:-unknown} per hour (expected 24)"
[[ -n "$billing" ]] || echo "WARNING: the billing could not be read; check sacct's AllocTRES of this job"
[[ "${billing:-0}" -le 24 ]] || { echo "CPU-MEM IS BILLED AT $billing, NOT 24: STOPPING (nothing else runs)"; exit 1; }
# Every input the jobs read (fail now, not later): the delivered finite-difference references,
# Package 5 item 1's fine viscous references and its record, the two Beltrami runs item 3 starts from,
# Package 4's Poisson-Boltzmann row (K2), the shipped Halton points (Package 4's for K2, Package 5's for
# items 3 to 5)
inputs=("$RESULTS/package2_stage2/reference"/bl_fd_ref_viscous_nu0.1.npz
        "$RESULTS/package2_stage2/reference"/bl_fd_ref_gravity_nu0.1.npz
        "$RESULTS/package5"/P5_1_weights/terminal.csv
        "$RESULTS/package5"/P5_1_weights/bl_reference/chosen_viscous.json
        "$RESULTS/package5"/P5_1_weights/bl_reference/viscous_p88/beta_reference.npy
        "$RESULTS/package5"/P5_1_weights/bl_reference/viscous_p80/beta_reference.npy
        "$RESULTS/package5"/P3_1_beltrami_certified/B1_L1_lam1e4/iterations.csv
        "$RESULTS/package5"/P3_1_beltrami_certified/B1_L1_lam1e4/coefficients/beta_1.npy
        "$RESULTS/package5"/P3_1_beltrami_certified/B2_L1_lam1e4/iterations.csv
        "$RESULTS/package5"/P3_1_beltrami_certified/B2_L1_lam1e4/coefficients/beta_1.npy
        "$RESULTS/package4"/P4_2_pb_inclusions/lilq/terminal.csv
        data/package4/halton_seed0.npz
        data/package4/halton_seed1.npz
        data/package4/halton_seed2.npz
        data/package5/halton_seed0.npz
        data/package5/halton_seed1.npz
        data/package5/halton_seed2.npz)
for f in "${inputs[@]}"; do
    [[ -f "$f" ]] || { echo "MISSING INPUT: $f"; exit 1; }
done
echo "inputs OK (${#inputs[@]} files)"
# The OpenMP library each driver loads: the GCC module's, as Package 1's runs (DECISIONS.md, 17 November 2026)
for m in p6_checks p6_1_bratu_type p6_2_bl_gravity30 p6_3_estimate p6_4_ladders p6_5_reuse; do
    python -c "import sys; sys.path.insert(0, '.'); import experiments.$m; from lilq.provenance import require_openmp; require_openmp('module')"
done
python experiments/p4_checks.py provenance --out "$PKG" --name preflight
python -m pytest tests/ -q $(printf -- '--ignore=%s ' $LILQ_COMPONENT_A_TESTS)
# Section 9: K1 to K3 before anything else. A failure stops the stage (every other job waits for
# this one, afterok) and is written to the advisor. K3's three rows are recorded here and compared
# with expected_estimate.json at the assembly (his files are not in the bundle); its linear half is
# decided here. All three passed on the laptop (DECISIONS.md, Package 6, batches 1 and 4a).
python experiments/p6_checks.py k1 --out "$PKG"
python experiments/p6_checks.py k2 --out "$PKG" --package5 "$RESULTS/package5" --package4 "$RESULTS/package4" --reference-dir "$RESULTS/package2_stage2/reference"
python experiments/p6_checks.py k3 --out "$PKG"
echo "PREFLIGHT OK"
