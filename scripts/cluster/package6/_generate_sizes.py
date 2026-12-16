"""Writes the job scripts of LiL-Q at the larger gravity sizes (stage p6x, results/package6_lilq_sizes; LF line
endings).

The advisor's reply to the gravity rows (15 December 2026), Section 2: "Gravity BL (step 30), lifted sine x
Chebyshev, 10^4, p = 56, 64, as item 2. ... LiL-Q only: Algorithm 1, the usual settings and timing protocol,
with setup_s recorded. No trf, no LiL-N, no network runs." The Poisson-Boltzmann sizes of the same section
(p = 34, 38, 42, seed 0) were delivered by Package 5's item 4a and are reused at the assembly, as the reply
says for a delivered size; nothing runs for them here.

Item 2's code (``experiments/p6_2_bl_gravity30.py``) with ``--P 3136 4096`` (``EXTENSION_SIZES``), into this
stage's own root, where item 2's layout is rebuilt from the delivered references:
- **The preflight** (cpu): the inputs and their checksums; item 2's finite-difference reference and its fine
  references (p = 88 and 80, with the choice) copied into ``$PKG/P6_2_bl_gravity30``; the OpenMP library;
  the test suite.
- **The runs** (timed-cpu, the whole node, 48 threads, one step at a time): the logged runs (K_max = 60,
  every iterate's measures, as item 2), then the clean timings (warm-up, median of three, to the iterate the
  rule returns, ``setup_s`` recorded), then the summary (the rule step, the rank, delta_P, the errors and the
  factor-of-three test of item 2).
- **The report.**

**The inputs** (``lilq-p6x-inputs.tar.gz`` into ``results/package6_delivered``, checked against
``data/package6/lilq_sizes_inputs.sha256``): item 2's ``reference/bl_fd_ref_gravity30_nu0.1.npz`` and
``P5_1_weights/bl_reference/`` (``chosen_gravity30.json``, ``gravity30_p88/``, ``gravity30_p80/``), as
delivered from Grace.

**The walltime** is LAPTOP_S (the laptop rehearsal of the same steps, 24 threads) times Package 6's
GRACE_OVER_LAPTOP and MARGIN (``package6/_generate_jobs.py``), rounded up to 15 min.

Usage: python scripts/cluster/package6/_generate_sizes.py
"""
import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

_spec = importlib.util.spec_from_file_location('p6_generate_jobs', HERE / '_generate_jobs.py')
g6 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(g6)

_spec6 = importlib.util.spec_from_file_location('p6s_generate_jobs', HERE.parent / 'package6_item6' / '_generate_jobs.py')
g66 = importlib.util.module_from_spec(_spec6)
_spec6.loader.exec_module(g66)                     # home_guard: the run folder and the environment

from experiments import p6_2_bl_gravity30 as i2    # noqa: E402

STAGE = 'p6x'
RESULTS_DIR = 'package6_lilq_sizes'
I2 = 'experiments/p6_2_bl_gravity30.py'
FAMILY = f'bl_sine_{i2.CASE}'
SIZES = ' '.join(str(P) for P in i2.EXTENSION_SIZES)
DELIVERED = '"$RESULTS/package6_delivered"'
MANIFEST = 'data/package6/lilq_sizes_inputs.sha256'
ITEM_INPUTS = [f'reference/bl_fd_ref_{i2.CASE}_nu0.1.npz', f'P5_1_weights/bl_reference/chosen_{i2.CASE}.json',
               f'P5_1_weights/bl_reference/{i2.CASE}_p{i2.P_FINE}/run.json',
               f'P5_1_weights/bl_reference/{i2.CASE}_p{i2.P_FINE}/beta_reference.npy',
               f'P5_1_weights/bl_reference/{i2.CASE}_p{i2.P_FINE_NEIGHBOUR}/run.json',
               f'P5_1_weights/bl_reference/{i2.CASE}_p{i2.P_FINE_NEIGHBOUR}/beta_reference.npy']
INPUTS = [MANIFEST] + [f'{DELIVERED}/{i2.ITEM}/{f}' for f in ITEM_INPUTS]
OPENMP_CHECK = g6.g5.openmp_check(('p6_2_bl_gravity30',))

# The laptop rehearsal of the runs job (seconds, 24 threads, one step at a time): see DECISIONS.md
LAPTOP_S = {'runs': 4658, 'time': 1481, 'summarize': 441}     # 15 December 2026, beside the test suite (conservative)
PREFLIGHT_WALL, REPORT_WALL = '01:00:00', '00:30:00'
PREFLIGHT_S, REPORT_S = 0.25 * 3600, 0.1 * 3600          # their expected use (Package 6's preflight and report)


def runs_s():
    return g6.GRACE_OVER_LAPTOP * sum(LAPTOP_S.values())


def preflight():
    body = f'''python -c "import numpy, scipy; print('numpy', numpy.__version__, 'scipy', scipy.__version__)"
# Every input (fail now, not later): item 2's references must be the laptop's copy of the delivered ones
# (sha256). They go into this stage's root, where item 2's code reads them. Then the OpenMP library and the
# test suite. The runs wait for this job (afterok).
''' + g6._inputs_check(INPUTS) + f'''( cd {DELIVERED} && sha256sum -c --quiet "$OLDPWD/{MANIFEST}" ) \\
    || {{ echo "THE INPUTS ARE NOT THE LAPTOP'S: STOPPING"; exit 1; }}
mkdir -p "$PKG/{i2.ITEM}"
cp -r {DELIVERED}/{i2.ITEM}/reference {DELIVERED}/{i2.ITEM}/P5_1_weights "$PKG/{i2.ITEM}/"
echo "the inputs: checksums OK; item 2's references in $PKG/{i2.ITEM}"
''' + OPENMP_CHECK + f'''python experiments/p4_checks.py provenance --out "$PKG" --name preflight
python -m pytest tests/ -q $(printf -- '--ignore=%s ' $LILQ_COMPONENT_A_TESTS)
echo "PREFLIGHT OK"
'''
    return ('preflight', 'cpu', PREFLIGHT_WALL, PREFLIGHT_S, f'''# Package 6, LiL-Q at the larger gravity sizes: the preflight. The first job of stage {STAGE}: env.sh locks
# results/{RESULTS_DIR} to this commit here. The runs wait for it.
# Submit: through scripts/cluster/package6/submit_{STAGE}.sh
''', body)


def runs():
    e = runs_s()
    body = (f'LILQ_WALL_S=__WALL_S__   # the walltime, in seconds\n{g6.UNTIL_END3}'
            f'{OPENMP_CHECK}python experiments/p4_checks.py provenance --out "$PKG" --name runs\n'
            f'''# One step at a time on the whole node (48 threads). A step stopped at the walltime keeps what it wrote; a
# resubmitted job skips the finished runs.
until_end python {I2} runs --out "$PKG" --family {FAMILY} --P {SIZES}
until_end python {I2} time --out "$PKG" --family {FAMILY} --P {SIZES}
until_end python {I2} summarize --out "$PKG"
''')
    return ('runs', 'timed-cpu', g6.walltime(e), e, f'''# Package 6, LiL-Q at the larger gravity sizes (the reply to the gravity rows, 15 December 2026, Section 2):
# item 2's protocol at p = 56 and 64 ({FAMILY}, weight 10^4) on one whole CPU node (48 threads): the logged
# runs (K_max = 60), the clean timings (setup_s recorded), the summary. Expected {e / 3600:.2f} h.
# Submit: through scripts/cluster/package6/submit_{STAGE}.sh
''', body)


def report():
    body = '''python experiments/p4_checks.py provenance --out "$PKG" --name report
timeout 15m python scripts/cluster/package2/stage_report.py --stage ''' + STAGE + ''' --results "$RESULTS" \\
    || echo "REPORT FAILED OR STOPPED (exit $?)"
'''
    return ('report', 'cpu', REPORT_WALL, REPORT_S, f'''# Package 6, LiL-Q at the larger gravity sizes: after the runs (afterany). sacct, su_per_job.csv and
# results/{RESULTS_DIR}.tar.gz.
# Submit: through scripts/cluster/package6/submit_{STAGE}.sh
''', body)


def jobs():
    return {f'{STAGE}_preflight.slurm': preflight(), f'{STAGE}_runs.slurm': runs(), f'{STAGE}_report.slurm': report()}


def su_requested(js):
    return sum(g6.RATE[cls] * g6.hours(wall) for _, cls, wall, _, _, _ in js.values())


def su_expected(js):
    return sum(g6.RATE[cls] * e / 3600 for _, cls, _, e, _, _ in js.values())


def render(name, js):
    short, cls, wall, _, header, body = js[name]
    body = body.replace('__WALL_S__', str(int(g6.hours(wall) * 3600)))
    return (g6.HEAD + header + f'# lilq-resources: {cls}   (applied by scripts/cluster/sbatch.sh from the cluster profile)\n'
            f'#SBATCH --job-name=lilq-{STAGE}-{short}\n#SBATCH --time={wall}\n' + g6.TAIL + body)


def submit_script(js):
    req, exp = su_requested(js), su_expected(js)
    return f'''#!/bin/bash
# Package 6 on Grace, LiL-Q at the larger gravity sizes (the reply to the gravity rows, 15 December 2026,
# Section 2; stage {STAGE}): GENERATED by _generate_sizes.py, do not edit. Into results/{RESULTS_DIR}, locked to
# one commit, on the account in LILQ_ACCOUNT. Needs the inputs tarball lilq-p6x-inputs.tar.gz unpacked into
# the run folder.
#   {STAGE}_preflight (cpu: the inputs and their checksums, the OpenMP library, the test suite)
#   -> {STAGE}_runs (timed-cpu, afterok): p = 56 and 64, logged, timed, summarized
#   -> {STAGE}_report (afterany): sacct, su_per_job.csv and results/{RESULTS_DIR}.tar.gz.
# {len(js)} jobs: {req:,.0f} SU requested (walltime x rate), about {exp:,.0f} expected.
#   DRY_RUN=1 bash scripts/cluster/package6/submit_{STAGE}.sh     (checks every job; submits nothing)
#   bash scripts/cluster/package6/submit_{STAGE}.sh
LILQ_WAVE={STAGE}
source "$(dirname "$0")/../submit_lib.sh"
P=$S/package6
{g66.home_guard(STAGE)}confirm_balance "{req:,.0f} SU requested, about {exp:,.0f} expected ({len(js)} jobs; the advisor: a few SU)"

submit pre $P/{STAGE}_preflight.slurm
submit run $P/{STAGE}_runs.slurm --dependency=afterok:$pre
submit rep $P/{STAGE}_report.slurm --dependency=afterany:$run
[[ "$DRY_RUN" == 1 ]] || echo "LiL-Q at the larger gravity sizes ({STAGE}) submitted. When the report has run (squeue -u \\$USER), download results/{RESULTS_DIR}.tar.gz."
'''


def main(out=HERE):
    js = jobs()
    for name in js:
        (Path(out) / name).write_bytes(render(name, js).encode())
    (Path(out) / f'submit_{STAGE}.sh').write_bytes(submit_script(js).encode())
    return js


if __name__ == '__main__':
    js = main()
    print(f'{STAGE}: {len(js)} jobs, {su_requested(js):,.0f} SU requested, {su_expected(js):,.0f} expected')
