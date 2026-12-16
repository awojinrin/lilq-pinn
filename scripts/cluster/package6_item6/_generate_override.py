"""Writes the job scripts of Package 6, item 6: seed 0 of Adam then L-BFGS on the device an advisor's ruling
chose (stage p6o, results/package6_item6_override; LF line endings).

8.4's table: at P = 2,500 and on the deep network, Adam then L-BFGS runs "Seeds 0 to 2, on the device chosen
for L-BFGS". The advisor's reply to the gravity rows (15 December 2026), Section 1, moved gravity's P = 2,500
at the LiL weight to the A100 (a tie at seed 0) and named seeds 1 and 2; seed 0's Adam then L-BFGS had run on
the CPU, the rule's device then. Stage p6o runs it on the A100, so that all three seeds are on the chosen
device (the user's decision of 16 December 2026). The run list is ``p6_6_jobs.override_runs``: the frozen
choices' overrides whose device differs from the rule's, one run today.

The seed-0 stage's A100 Adam job (``_generate_jobs.adam_gpu_job``, as in stage p6g: a whole two-A100 node,
each process pinned to its GPU's CPUs, the solo check and the pairing gate with up to three attempts, the
gate's configuration L-BFGS at P = 2,500 on gravity at the network weight), with its run list from the
overrides:
- **The preflight** (cpu): the gravity inputs and their checksums (p6q's), the reference into the stage's
  root, the run count (it stops unless there is a run), the OpenMP library, the test suite, K1 for the
  networks and S3 on gravity.
- **The A100 job** (gpu-pair, afterok).
- **The report** (afterany): sacct, su_per_job.csv and the tarball. No pairing check after the run: it
  compares the gate's solo window with the stage's own timed run of the gate's configuration (p6g had one),
  and this stage has none. Its one run runs alone on GPU 0, the solo condition itself; the gate still checks
  the node before it.

It runs from ``$SCRATCH/lilq-run``: every earlier stage there has finished, and this stage's results folder
is its own (env.sh locks each results folder to the commit of its first job).

Usage: python scripts/cluster/package6_item6/_generate_override.py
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
_spec_r = importlib.util.spec_from_file_location('p6r_generate_rest', HERE / '_generate_rest.py')
gr = importlib.util.module_from_spec(_spec_r)
_spec_r.loader.exec_module(gr)                     # the gravity inputs (p6q's)

from experiments import p6_6_jobs as J          # noqa: E402
from experiments import p6_6_networks as p66    # noqa: E402

STAGE = 'p6o'
RESULTS_DIR = 'package6_item6_override'
BENCH = 'bl_gravity30'
GROUPS = [(b, w) for b in (BENCH,) for w in p66.WEIGHTS if J.override_runs(b, w, 'cuda')]


def preflight():
    d, r = gr.GRAVITY_DELIVERED, p66.GRAVITY_REFERENCE
    body = f'''python -c "import numpy, scipy, torch; print('numpy', numpy.__version__, 'scipy', scipy.__version__, 'torch', torch.__version__)"
# Every input the job reads (fail now, not later): the gravity inputs must be the laptop's (sha256); the
# frozen device choices give the run (it stops unless there is one); the OpenMP library, the test suite, then
# K1 for the networks and K5's S3 on gravity. The A100 job waits for this one (afterok).
''' + g6._inputs_check(gr.GRAVITY_INPUTS) + f'''( cd {d} && sha256sum -c --quiet "$OLDPWD/{gr.GRAVITY_MANIFEST}" ) \\
    || {{ echo "THE GRAVITY INPUTS ARE NOT THE LAPTOP'S: STOPPING"; exit 1; }}
mkdir -p "$PKG/{r}" && cp {d}/{gr.GRAVITY_REFERENCE} "$PKG/{r}/"
echo "the gravity inputs: checksums OK; the reference in $PKG/{r}"
n=$(python {g6.JOBS_PY} list --stage adam-override --device cuda --bench {BENCH})
echo "Adam then L-BFGS runs moved to the A100 by the advisor's ruling: $n"
[[ "$n" -gt 0 ]] || {{ echo "NO RUN TO MAKE: STOPPING"; exit 1; }}
''' + g6.OPENMP_CHECK + f'''python experiments/p4_checks.py provenance --out "$PKG" --name preflight
python -m pytest tests/ -q $(printf -- '--ignore=%s ' $LILQ_COMPONENT_A_TESTS)
python experiments/p6_checks.py k1n --out "$PKG"
python {g6.JOBS_PY} s3 --out "$PKG" --bench {BENCH}
echo "PREFLIGHT OK"
'''
    return ('preflight', 'cpu', g6.walltime(g6.PREFLIGHT_S), g6.PREFLIGHT_S, 0, f'''# Package 6, item 6, seed 0 of Adam then L-BFGS on the device the advisor's ruling chose: the preflight. The
# first job of stage {STAGE}: env.sh locks results/{RESULTS_DIR} to this commit here. The A100 job waits for it.
# Submit: through scripts/cluster/package6_item6/submit_{STAGE}.sh
''', body)


def report():
    body = f'''python experiments/p4_checks.py provenance --out "$PKG" --name report
# The measures, exits.csv and the tables are made at the assembly on the laptop. No pairing check: it compares
# the gate's solo window with the stage's own timed run of the gate's configuration, and this stage has none;
# its one run runs alone on GPU 0 (GPU 1's process has no run), the solo condition itself.
timeout 15m python scripts/cluster/package2/stage_report.py --stage {STAGE} --results "$RESULTS" \\
    || echo "REPORT FAILED OR STOPPED (exit $?)"
'''
    return ('report', 'cpu', g6.walltime(g6.REPORT_S), g6.REPORT_S, 0, f'''# Package 6, item 6, seed 0 of Adam then L-BFGS on the device the advisor's ruling chose: after the A100 job
# (afterany). sacct, su_per_job.csv and results/{RESULTS_DIR}.tar.gz.
# Submit: through scripts/cluster/package6_item6/submit_{STAGE}.sh
''', body)


def jobs():
    return {f'{STAGE}_preflight.slurm': preflight(),
            f'{STAGE}_adam_gpu.slurm': g6.adam_gpu_job(GROUPS, STAGE, gate=(BENCH, 'nominal'), repeat=False, pin=True,
                                                       retries=g6.GATE_RETRIES, overrides=True),
            f'{STAGE}_report.slurm': report()}


def su_expected(js):
    """The preflight and report at their expected use; the A100 job with its gate passing at the first attempt
    (the retries' time out) and every run to the 1,200 s safeguard."""
    out = 0.0
    for short, cls, _, e, *_ in js.values():
        if short == 'adam-gpu':
            e -= g6.GATE_RETRIES * g6.RETRY_S
        out += g6.RATE[cls] * e / 3600
    return out


def submit_script(js):
    req, exp = g6.su_requested(js), su_expected(js)
    runs = sum(len(J.override_runs(b, w, 'cuda')) for b, w in GROUPS)
    return f'''#!/bin/bash
# Package 6 on Grace, item 6: seed 0 of Adam then L-BFGS on the device the advisor's ruling chose (8.4's
# "Seeds 0 to 2, on the device chosen for L-BFGS"; stage {STAGE}): GENERATED by _generate_override.py, do not
# edit. Into results/{RESULTS_DIR}, locked to one commit, on the account in LILQ_ACCOUNT. Reads the gravity
# inputs already in the run folder (results/package6_delivered, from stage p6g).
#   {STAGE}_preflight (cpu: the inputs and their checksums, the run count, the OpenMP library, the test suite, K1, S3)
#   -> {STAGE}_adam_gpu (gpu-pair, afterok): the solo check and the pairing gate, then {runs} run(s)
#   -> {STAGE}_report (afterany): sacct, su_per_job.csv and results/{RESULTS_DIR}.tar.gz.
# {len(js)} jobs: {req:,.0f} SU requested (walltime x rate); at most about {exp:,.0f} SU if the gate passes at
# its first attempt.
#   DRY_RUN=1 bash scripts/cluster/package6_item6/submit_{STAGE}.sh     (checks every job; submits nothing)
#   bash scripts/cluster/package6_item6/submit_{STAGE}.sh
LILQ_WAVE={STAGE}
source "$(dirname "$0")/../submit_lib.sh"
P=$S/package6_item6
{g6.home_guard(STAGE)}confirm_balance "{req:,.0f} SU requested, at most about {exp:,.0f} expected ({len(js)} jobs)"

submit pre $P/{STAGE}_preflight.slurm
submit gpu $P/{STAGE}_adam_gpu.slurm --dependency=afterok:$pre
submit rep $P/{STAGE}_report.slurm --dependency=afterany:$gpu
[[ "$DRY_RUN" == 1 ]] || echo "Item 6's seed 0 on the chosen device ({STAGE}) submitted. When the report has run (squeue -u \\$USER), download results/{RESULTS_DIR}.tar.gz."
'''


def main(out=HERE):
    if not GROUPS:
        raise SystemExit('no run: no override moved a configuration to the A100')
    js = jobs()
    for name in js:
        (Path(out) / name).write_bytes(g6.render(name, js, STAGE).encode())
    (Path(out) / f'submit_{STAGE}.sh').write_bytes(submit_script(js).encode())
    return js


if __name__ == '__main__':
    js = main()
    print(f'{STAGE}: {len(js)} jobs, {g6.su_requested(js):,.0f} SU requested, at most about {su_expected(js):,.0f} '
          f'expected; groups {GROUPS}')
