"""Writes the job scripts of Package 6, item 6, the gravity case's LiL runs and seed 0 (stage p6g,
results/package6_item6_gravity_seed0; LF line endings).

The advisor's instructions of 7 December 2026, Section 10, step 6: "The gravity case of item 6: its LiL runs
and seed 0 of its network configurations at both weights. Send these rows and wait for our reply before the
remaining gravity seeds." The stage has the seed-0 stage's layout (``_generate_jobs.py``), for the one problem
``bl_gravity30`` (8.4: the gravity networks of Package 1 with item 2's step, ``ic_steepness`` = 30):
- **The preflight** (cpu):
  - the inputs and their checksums;
  - item 2's reference copied into the stage's root, where the gravity grid reads it
    (``p6_6_networks.GRAVITY_REFERENCE``);
  - the OpenMP library and the test suite;
  - K5's gravity check (``p6_checks.py k5g``) and S3 on the gravity networks.
- **The LiL trf and LiL-N runs** (8.3, gravity p = 8 to 48; timed-cpu).
- **Seed 0 of every network configuration at both weights:**
  - on the CPU, with the ``trf`` cross-check (timed-cpu);
  - on the A100, in pairs behind the solo check and the pairing gate.
- **Adam then L-BFGS at the large sizes**, on the device chosen for L-BFGS (afterany: every network job).
- **The report.**

There is no S5 repeat: S5 was made in the seed-0 stage. The A100 processes are pinned to their GPUs' CPUs
(the user's decision of 14 December 2026: pinned pairs for gravity's seed 0 and the one-hidden-layer set).

**The inputs on either account** (``lilq-p6g-inputs.tar.gz`` into ``results/package6_delivered``, checked
against ``data/package6/item6_gravity_inputs.sha256``):
- item 2's finite-difference reference ``bl_fd_ref_gravity30_nu0.1.npz``;
- Package 1's ``bl_gravity_cpu/four_method_tables.csv`` (K5's gravity check).

The advisor's projection: the gravity case about 6,000 SU, of which its seed-0 stage about 2,000 SU.

Usage: python scripts/cluster/package6_item6/_generate_gravity.py
"""
import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

_spec = importlib.util.spec_from_file_location('p6s_generate_jobs', HERE / '_generate_jobs.py')
g6 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(g6)

from experiments import p6_6_networks as p66    # noqa: E402

STAGE = 'p6g'
RESULTS_DIR = 'package6_item6_gravity_seed0'
BENCH = 'bl_gravity30'
GROUPS = [(BENCH, w) for w in p66.WEIGHTS]
DELIVERED = '"$RESULTS/package6_delivered"'
MANIFEST = 'data/package6/item6_gravity_inputs.sha256'
REFERENCE = f'{p66.GRAVITY_REFERENCE}/bl_fd_ref_gravity30_nu0.1.npz'
P1_TABLES = 'package1/bl_gravity_cpu/four_method_tables.csv'
INPUTS = [MANIFEST, f'{DELIVERED}/{REFERENCE}', f'{DELIVERED}/{P1_TABLES}']


def preflight():
    body = f'''python -c "import numpy, scipy, torch; print('numpy', numpy.__version__, 'scipy', scipy.__version__, 'torch', torch.__version__)"
# Every input (fail now, not later): item 2's reference and Package 1's gravity table must be the laptop's
# (sha256). The reference goes into this stage's root, where the gravity grid reads it. Then the OpenMP
# library, the test suite, K5's gravity check and S3 on the gravity networks.
''' + g6._inputs_check(INPUTS) + f'''( cd {DELIVERED} && sha256sum -c --quiet "$OLDPWD/{MANIFEST}" ) \\
    || {{ echo "THE GRAVITY INPUTS ARE NOT THE LAPTOP'S: STOPPING"; exit 1; }}
mkdir -p "$PKG/{p66.GRAVITY_REFERENCE}" && cp {DELIVERED}/{REFERENCE} "$PKG/{p66.GRAVITY_REFERENCE}/"
echo "the gravity inputs: checksums OK; the reference in $PKG/{p66.GRAVITY_REFERENCE}"
''' + g6.OPENMP_CHECK + f'''python experiments/p4_checks.py provenance --out "$PKG" --name preflight
python -m pytest tests/ -q $(printf -- '--ignore=%s ' $LILQ_COMPONENT_A_TESTS)
python experiments/p6_checks.py k5g --out "$PKG" --package1-tables {DELIVERED}/{P1_TABLES}
python {g6.JOBS_PY} s3 --bench {BENCH} --out "$PKG"
echo "PREFLIGHT OK"
'''
    return ('preflight', 'cpu', g6.walltime(g6.PREFLIGHT_S), g6.PREFLIGHT_S, 0, f'''# Package 6, item 6, the gravity case's LiL runs and seed 0: the preflight. The first job of stage {STAGE}:
# env.sh locks results/{RESULTS_DIR} to this commit here. Every other job of the stage waits for it.
# Submit: through scripts/cluster/package6_item6/submit_{STAGE}.sh
''', body)


def report():
    body = f'''python experiments/p4_checks.py provenance --out "$PKG" --name report
# Each step under its own time limit, so that a stall cannot cost the tarball. The measures of 8.6, exits.csv
# and the tables are made at the assembly on the laptop, from the saved exit states.
timeout 5m python {g6.JOBS_PY} pairing --out "$PKG" || echo "PAIRING FAILED OR STOPPED (exit $?)"
timeout 5m python {g6.JOBS_PY} pairing --out "$PKG" --check-item {g6.J.ADAM_GATE_ITEM} \\
    || echo "ADAM-LARGE PAIRING FAILED OR STOPPED (exit $?)"
timeout 15m python scripts/cluster/package2/stage_report.py --stage {STAGE} --results "$RESULTS" \\
    || echo "REPORT FAILED OR STOPPED (exit $?)"
'''
    return ('report', 'cpu', g6.walltime(g6.REPORT_S), g6.REPORT_S, 0, f'''# Package 6, item 6, the gravity case's LiL runs and seed 0: after the jobs (afterany). The pairing check, then
# sacct, su_per_job.csv and results/{RESULTS_DIR}.tar.gz.
# Submit: through scripts/cluster/package6_item6/submit_{STAGE}.sh
''', body)


def jobs():
    js = {f'{STAGE}_preflight.slurm': preflight(), f'{STAGE}_lil_{BENCH}.slurm': g6.lil_job(BENCH, STAGE)}
    for _, w in GROUPS:
        js[f'{STAGE}_cpu_{BENCH}_{w}.slurm'] = g6.cpu_job(BENCH, w, STAGE)
    for _, w in GROUPS:
        js[f'{STAGE}_gpu_{BENCH}_{w}.slurm'] = g6.gpu_job(BENCH, w, STAGE, pin=True, retries=g6.GATE_RETRIES)
    js[f'{STAGE}_adam_cpu.slurm'] = g6.adam_cpu_job(GROUPS, STAGE)
    js[f'{STAGE}_adam_gpu.slurm'] = g6.adam_gpu_job(GROUPS, STAGE, gate=(BENCH, 'nominal'), repeat=False, pin=True,
                                                    retries=g6.GATE_RETRIES)
    js[f'{STAGE}_report.slurm'] = report()
    return js


def su_upper(js):
    """Every run to the safeguard; the two Adam-large jobs hold the same runs, counted once on the dearer A100."""
    return sum(g6.RATE[cls] * e / 3600 for short, cls, _, e, *_ in js.values() if short != 'adam-cpu')


def submit_script(js):
    req, up = g6.su_requested(js), su_upper(js)
    names = [n[:-6] for n in js]
    nets = [n for n in names if n.startswith((f'{STAGE}_lil_', f'{STAGE}_cpu_', f'{STAGE}_gpu_'))]
    return f'''#!/bin/bash
# Package 6 on Grace, item 6, the gravity case's LiL runs and seed 0 (Section 10, step 6; stage {STAGE}):
# GENERATED by _generate_gravity.py, do not edit. Into results/{RESULTS_DIR}, locked to one commit, on the
# account in LILQ_ACCOUNT. Needs the inputs tarball lilq-p6g-inputs.tar.gz unpacked into the run folder.
#   {STAGE}_preflight (cpu: the inputs and their checksums, the OpenMP library, the test suite, K5's gravity check, S3)
#   -> each waiting for the preflight (afterok): {', '.join(nets)}
#      -> {STAGE}_adam_cpu, {STAGE}_adam_gpu (afterany: every network job): Adam then L-BFGS at the large sizes on
#         the device chosen for L-BFGS
#   -> {STAGE}_report (afterany): the pairing check, sacct, su_per_job.csv and results/{RESULTS_DIR}.tar.gz.
# {len(js)} jobs: {req:,.0f} SU requested (walltime x rate); {up:,.0f} SU if every run reaches the 1,200 s
# safeguard. The advisor's projection for this stage: about 2,000 SU.
#   DRY_RUN=1 bash scripts/cluster/package6_item6/submit_{STAGE}.sh     (checks every job; submits nothing)
#   bash scripts/cluster/package6_item6/submit_{STAGE}.sh
LILQ_WAVE={STAGE}
source "$(dirname "$0")/../submit_lib.sh"
P=$S/package6_item6
{g6.home_guard(STAGE)}confirm_balance "{req:,.0f} SU requested, at most {up:,.0f} expected ({len(js)} jobs; the advisor's projection about 2,000)"

submit pre $P/{STAGE}_preflight.slurm
nets=""
for job in {' '.join(nets)}; do
    submit j $P/$job.slurm --dependency=afterok:$pre      # not "id": submit() has a local of that name
    nets="$nets:$j"
done
after="--dependency=afterok:$pre,afterany$nets"
submit acpu $P/{STAGE}_adam_cpu.slurm $after
submit agpu $P/{STAGE}_adam_gpu.slurm $after
submit rep  $P/{STAGE}_report.slurm --dependency=afterany$nets:$acpu:$agpu
[[ "$DRY_RUN" == 1 ]] || echo "Item 6's gravity seed-0 stage ({STAGE}) submitted. When the report has run (squeue -u \\$USER), download results/{RESULTS_DIR}.tar.gz."
'''


def main(out=HERE):
    js = jobs()
    for name in js:
        (Path(out) / name).write_bytes(g6.render(name, js, STAGE).encode())
    (Path(out) / f'submit_{STAGE}.sh').write_bytes(submit_script(js).encode())
    return js


if __name__ == '__main__':
    main()
