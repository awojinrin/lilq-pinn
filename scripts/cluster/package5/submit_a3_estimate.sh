#!/bin/bash
# Package 5, Addendum 3 (the updated text of 19 November 2026), the estimate stage: Section 7, steps 1
# and 2. Into results/package5_a3_estimate, locked to one commit:
#   a3e_preflight (cpu: the OpenMP library each driver loads, the inputs, the test suite)
#   -> a3e_checks (afterok; one whole CPU node): checks S3 and S4, then the LiL runs of 3.1. A failed
#      S3 or S4 stops it, and then nothing below runs (Section 7: a check that fails stops the work)
#   -> each waiting for the checks (afterok):
#        a3e_<problem>_lm_cpu, a3e_<problem>_nil_n_cpu: one whole CPU node each (48 SU/h), seed 0 of
#          every configuration, one run at a time
#        a3e_<problem>_nil_n_gpu: one whole two-A100 node each (gpu-pair, 192 SU/h): the solo check,
#          the pairing gate (5%), then two processes side by side, one per A100
#   -> a3e_report (afterany): the pairing check, exits.csv, the SU estimate of the whole addendum
#      (A3/estimate.md; Section 7, step 3), sacct, su_per_job.csv, results/package5_a3_estimate.tar.gz.
# 12 jobs: 5,544 SU requested (walltime x rate, every run to the 3,600 s safeguard); Grace charges
# the time used.
# Run from a login node:
#   DRY_RUN=1 bash scripts/cluster/package5/submit_a3_estimate.sh     (checks every job; submits nothing)
#   bash scripts/cluster/package5/submit_a3_estimate.sh
LILQ_WAVE=a3e
source "$(dirname "$0")/../submit_lib.sh"
P=$S/package5
confirm_balance "5,544 SU requested at most (12 jobs; every run to the safeguard)"

submit pre $P/a3e_preflight.slurm
submit chk $P/a3e_checks.slurm --dependency=afterok:$pre
after="--dependency=afterok:$chk"
runs=""
for bench in burgers bl pb; do
    for job in lm_cpu nil_n_cpu nil_n_gpu; do
        submit j $P/a3e_${bench}_${job}.slurm $after
        runs="$runs:$j"
    done
done
submit rep $P/a3e_report.slurm --dependency=afterany:$chk$runs
[[ "$DRY_RUN" == 1 ]] || echo "Addendum 3, the estimate stage, submitted. When the report has run (squeue -u \$USER), download results/package5_a3_estimate.tar.gz."
