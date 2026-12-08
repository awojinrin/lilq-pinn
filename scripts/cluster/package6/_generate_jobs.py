"""Writes Package 6's job scripts for items 1 to 5 (stage p6, results/package6; LF line endings). Kept
beside them, so the job scripts can be regenerated and reviewed from one place.

The advisor's instructions of 7 December 2026: Section 10's order (K1 to K3 and items 1 and 2, then items
3 to 5, then the first report), Section 2's timing rule (dedicated CPU node, warm-up, median of three,
logging off) and Section 11's projection (items 1 to 5 about 300 SU, cap 500). Package 5's layout: the
untimed work on 24 cores (`cpu-mem`, billed as 24, which the preflight checks), the timed work on whole
nodes (`timed-cpu`, 48 cores). DECISIONS.md, Package 6, the Grace jobs.

The walltimes come from the laptop rehearsal of every job (LAPTOP_S: the measured wall-clock of each
step, 7 December 2026), times GRACE_OVER_LAPTOP, times MARGIN, rounded up to 15 min. Steps that could
not run on the laptop carry their Grace measurement from Package 5 (named where used).

Usage: python scripts/cluster/package6/_generate_jobs.py
"""
import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _package5_generator():
    spec = importlib.util.spec_from_file_location('p5_generate_jobs', HERE.parent / 'package5' / '_generate_jobs.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


g5 = _package5_generator()
UNTIL_END, UNTIL_END3, WAIT_ALL, THREADS4 = g5.UNTIL_END, g5.UNTIL_END3, g5.WAIT_ALL, g5.THREADS4
HEAD, TAIL, _inputs_check = g5.HEAD, g5.TAIL, g5._inputs_check
# Package 6's drivers. Every job first imports each one as its runs do and stops unless it loaded the GCC
# module's OpenMP library (Package 5's check; DECISIONS.md, 17 November 2026: the library decides the
# arithmetic and the speed), then records its node, threads and libraries (Section 1: "for every job").
DRIVERS = ('p6_checks', 'p6_1_bratu_type', 'p6_2_bl_gravity30', 'p6_3_estimate', 'p6_4_ladders', 'p6_5_reuse')
OPENMP_CHECK = g5.openmp_check(DRIVERS)


def job_record(name):
    """The OpenMP check, then the job's hardware.json and environment.txt (results/package6/provenance/<name>)."""
    return OPENMP_CHECK + f'python experiments/p4_checks.py provenance --out "$PKG" --name {name}\n'


STAGE = 'p6'
REF2 = '"$RESULTS/package2_stage2/reference"'      # the delivered finite-difference references (Package 2, stage 2)
P5 = '"$RESULTS/package5"'                          # Package 5 on Grace: item 1's fine references, the Beltrami runs
P4 = '"$RESULTS/package4"'                          # Package 4 on Grace: K2's Poisson-Boltzmann run
I1 = 'experiments/p6_1_bratu_type.py'
I2 = 'experiments/p6_2_bl_gravity30.py'
I3 = 'experiments/p6_3_estimate.py'
I4 = 'experiments/p6_4_ladders.py'
I5 = 'experiments/p6_5_reuse.py'
CHK = 'experiments/p6_checks.py'
W5 = 'experiments/p5_1_weights.py'
SYMPY = '1.14.0'                                   # the version the advisor's ref_bratu_type.py was checked with here
P_FINE, P_NEIGHBOUR = 88, 80                       # item 2's fine references (Section 4)
LIMIT_NEIGHBOUR, LIMIT_FINE = '40m', '60m'         # Package 5's limits for the same sizes (both sizes together took 0.62 h viscous, 0.55 h gravity: su_per_job.csv)

ITEM3_TIMED = ('bratu_type', 'burgers', 'pb_cheb', 'pb_rf', 'darcy', 'elasticity', 'kovasznay', 'bl_viscous',
               'bl_gravity30')                     # beltrami: its own job (B3 holds about 80 GB)
ITEM4 = ('bratu_type', 'burgers', 'pb_cheb', 'pb_rf', 'kovasznay', 'bl_viscous', 'bl_gravity30')

INPUTS = ([f'{REF2}/{f}' for f in ('bl_fd_ref_viscous_nu0.1.npz', 'bl_fd_ref_gravity_nu0.1.npz')]
          + [f'{P5}/P5_1_weights/{f}' for f in ('terminal.csv', 'bl_reference/chosen_viscous.json',
                                                 'bl_reference/viscous_p88/beta_reference.npy',
                                                 'bl_reference/viscous_p80/beta_reference.npy')]
          + [f'{P5}/P3_1_beltrami_certified/{s}_L1_lam1e4/{f}' for s in ('B1', 'B2')
             for f in ('iterations.csv', 'coefficients/beta_1.npy')]
          + [f'{P4}/P4_2_pb_inclusions/lilq/terminal.csv']
          + [f'data/package{k}/halton_seed{s}.npz' for k in (4, 5) for s in (0, 1, 2)])

# ---------------------------------------------------------------- the measured times
# Laptop wall-clock of each step (seconds), the rehearsal of 7 December 2026 (24 threads, one step at a
# time). Filled from the rehearsal's timings.csv; see DECISIONS.md.
WARMUP = 4 / 3                     # item 3's first four groups ran before the warm-up solve was added (one more of three)
LAPTOP_S = {
    # item 1
    'item1_runs': 1263, 'item1_time': 65, 'item1_constants': 226,
    # Addendum 1 (8 December 2026): square collocation at item 1's sizes, measured 8 December (38 s)
    'item1_square': 38,
    # item 2: one family's logged runs. Measured: P = 1,600 and 2,304 (Chebyshev, gravity30) 16 and 28 min;
    # the smaller sizes (16 runs at most) about 0.5 min each, Package 5 item 1's rate (96 runs, 49 min)
    'item2_family': 16 * 60 + 28 * 60 + 16 * 30, 'item2_time': 1142,
    # item 3 (Beltrami apart)
    'item3_bratu_type': 68 * WARMUP, 'item3_burgers': 39 * WARMUP, 'item3_pb_cheb': 253 * WARMUP,
    'item3_pb_rf': 139 * WARMUP, 'item3_darcy': 1110, 'item3_elasticity': 22, 'item3_kovasznay': 45,
    'item3_bl_viscous': 503, 'item3_bl_gravity30': 474,
    # item 4 (bl_gravity30: its rerun after the K4 measure was made safe for a direct error of 0)
    'item4_bratu_type': 64, 'item4_burgers': 58, 'item4_pb_cheb': 209, 'item4_pb_rf': 641, 'item4_kovasznay': 173,
    'item4_bl_viscous': 948, 'item4_bl_gravity30': 872,
    # item 5
    'item5_pb': 97, 'item5_bratu_type': 21, 'item5_bl': 26,
    'item5_bl_references': 2864,      # five changed cases: finite differences, p = 64 and 56 (about 9.5 min each)
}
GRACE_OVER_LAPTOP = 1.5            # Grace's whole node over the laptop: Package 5's timed job, about 25 min on the laptop, took 35 min (1.4)
THREAD_FACTOR = 1.2              # a lane of side-by-side processes (3 or 4 threads each) over the same work alone
                                 # on the laptop's 24 threads; with GRACE_OVER_LAPTOP, 1.8: Package 5 item 1's six
                                 # lanes took 14 min on Grace for about 8 min of laptop time each (49 min / 6)
MARGIN = 1.35                      # walltime over the expected time: the largest that keeps the SUs requested under
                                   # the advisor's cap of 500 (an unfinished step is resumed by a resubmission)
RATE = {'cpu': 24, 'cpu-mem': 24, 'timed-cpu': 48}   # SU per hour on Grace (cpu-mem: checked by the preflight)


def expected_s(steps):
    return GRACE_OVER_LAPTOP * sum(LAPTOP_S[s] for s in steps)


def walltime(seconds):
    """hh:mm:00: the seconds times MARGIN, rounded up to 15 min (at least 15 min)."""
    m = max(15, -(-int(seconds * MARGIN) // 900) * 15)
    return f'{m // 60:02d}:{m % 60:02d}:00'


# ---------------------------------------------------------------- the job bodies

PREFLIGHT_BODY = f'''python -c "import numpy, scipy, sympy; print('numpy', numpy.__version__, 'scipy', scipy.__version__, 'sympy', sympy.__version__)"
# The Bratu-type problem is built by sympy, as the advisor's ref_bratu_type.py (the user's decision,
# 7 December 2026): the version installed in the venv must be the one checked on the laptop.
python -c "import sympy, sys; sys.exit(sympy.__version__ != '{SYMPY}')" \
    || {{ echo "SYMPY IS NOT {SYMPY}: pip install sympy=={SYMPY} in the venv (see the steps)"; exit 1; }}
# This job is cpu-mem (24 cores, 96 GB): the plan assumes Grace bills it as 24 cores. Stop
# everything (the other jobs wait for this one) if it is billed higher.
billing=$(scontrol show job "$SLURM_JOB_ID" 2>/dev/null | grep -o 'billing=[0-9]*' | head -1 | cut -d= -f2 || true)
echo "cpu-mem billing: ${{billing:-unknown}} per hour (expected 24)"
[[ -n "$billing" ]] || echo "WARNING: the billing could not be read; check sacct's AllocTRES of this job"
[[ "${{billing:-0}}" -le 24 ]] || {{ echo "CPU-MEM IS BILLED AT $billing, NOT 24: STOPPING (nothing else runs)"; exit 1; }}
# Every input the jobs read (fail now, not later): the delivered finite-difference references,
# Package 5 item 1's fine viscous references and its record, the two Beltrami runs item 3 starts from,
# Package 4's Poisson-Boltzmann row (K2), the shipped Halton points (Package 4's for K2, Package 5's for
# items 3 to 5)
''' + _inputs_check(INPUTS) + job_record('preflight') + f'''python -m pytest tests/ -q $(printf -- '--ignore=%s ' $LILQ_COMPONENT_A_TESTS)
# Section 9: K1 to K3 before anything else. A failure stops the stage (every other job waits for
# this one, afterok) and is written to the advisor. K3's three rows are recorded here and compared
# with expected_estimate.json at the assembly (his files are not in the bundle); its linear half is
# decided here. All three passed on the laptop (DECISIONS.md, Package 6, batches 1 and 4a).
python {CHK} k1 --out "$PKG"
python {CHK} k2 --out "$PKG" --package5 {P5} --package4 {P4} --reference-dir {REF2}
python {CHK} k3 --out "$PKG"
echo "PREFLIGHT OK"
'''

REF_ITEM2_BODY = f'''# Item 2 (Section 4): the finite-difference reference, then the fine references p = {P_NEIGHBOUR} (limit
# {LIMIT_NEIGHBOUR}) and p = {P_FINE} (limit {LIMIT_FINE}), then the choice (Package 5 item 1's: if either does not finish or
# does not stop by the rule, the fallback p = 64 with 56, run by `choose`), then the figures' fields.
''' + job_record('ref_item2') + f'''python {I2} fd-reference --out "$PKG"
fine() {{   # fine <limit> <p>
    timeout "$1" python {I2} fine --p "$2" --out "$PKG" || echo "FINE REFERENCE p = $2: STOPPED OR FAILED (exit $?)"
}}
fine {LIMIT_NEIGHBOUR} {P_NEIGHBOUR}
if python {W5} ref-ok --case gravity30 --p-ref {P_NEIGHBOUR} --out "$PKG/P6_2_bl_gravity30"; then
    fine {LIMIT_FINE} {P_FINE}
fi
python {I2} choose --out "$PKG"
python {I2} plot --out "$PKG" || echo "ITEM 2 PLOT FAILED (exit $?)"
'''

REF_ITEM5_BODY = f'''# Item 5 (Section 7): each changed Buckley-Leverett case, by item 2's procedure: the finite-difference
# reference, the fine references p = 64 and 56, the choice, their difference. One case after another
# (each fine solve holds several GB).
''' + job_record('ref_item5') + f'''python {I5} references --out "$PKG"
'''

THREADS3 = 'export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3'
ITEM2_FAMILIES = ('bl_sine_gravity30', 'bl_cheb_gravity30', 'bl_sine_viscous', 'bl_cheb_viscous')
UNTIMED_BODY = f'''LILQ_WALL_S=__WALL_S__   # the walltime, in seconds
{UNTIL_END}{THREADS3}
''' + job_record('untimed') + f'''# Eight processes side by side, 3 threads each (24 in all): item 1's logged runs (two processes), item
# 2's runs (one process per family: P = 1,600 and 2,304 are the longest runs), item 5's three problems
# (two). Then item 1's constants (they read the runs of both item 1 processes) and the figure's field,
# at 24 threads.
pids=()
until_end python {I1} runs --out "$PKG" --ratios 10 & pids+=($!)
until_end python {I1} runs --out "$PKG" --ratios 5 20 & pids+=($!)
for family in {' '.join(ITEM2_FAMILIES)}; do
    until_end python {I2} runs --out "$PKG" --package5 {P5} --reference-dir {REF2} --family "$family" & pids+=($!)
done
( until_end python {I5} run --problem pb --out "$PKG"; until_end python {I5} run --problem bratu_type --out "$PKG" ) & pids+=($!)
until_end python {I5} run --problem bl --out "$PKG" & pids+=($!)
failed=0
for pid in "${{pids[@]}}"; do wait "$pid" || failed=1; done
[[ $failed == 0 ]] && echo "UNTIMED RUNS DONE" || echo "UNTIMED RUNS: A PROCESS FAILED (see above); the constants go on"
export OMP_NUM_THREADS=24 OPENBLAS_NUM_THREADS=24 MKL_NUM_THREADS=24
until_end python {I1} constants --out "$PKG"
until_end python {I1} plot --out "$PKG"
'''


def timed_body(steps):
    lines = []
    for s in steps:
        item, what = s.split('_', 1)
        if s == 'item1_time':
            lines.append(f'until_end python {I1} time --out "$PKG"')
        elif s == 'item1_square':           # Addendum 1: timed in the same job as item 1's LiL-Q runs
            lines.append(f'until_end python {I1} square --out "$PKG"')
        elif s == 'item2_time':
            lines.append(f'until_end python {I2} time --out "$PKG" --package5 {P5} --reference-dir {REF2}')
        elif item == 'item3':
            lines.append(f'until_end python {I3} run --group {what} --out "$PKG" --package5 {P5} --reference-dir {REF2}')
        elif item == 'item4':
            lines.append(f'until_end python {I4} run --group {what} --out "$PKG" --package5 {P5} --reference-dir {REF2}')
        else:
            raise ValueError(s)
    return (f'LILQ_WALL_S=__WALL_S__   # the walltime, in seconds\n{UNTIL_END3}'
            + job_record('__NAME__') +
            '# One step at a time on the whole node (48 threads): every clean time by the protocol (warm-up,\n'
            '# median of three, logging off). A step stopped at the walltime keeps what it wrote; a resubmitted\n'
            '# job skips the finished ones.\n' + '\n'.join(lines) + '\n')


REPORT_BODY = f'''python experiments/p4_checks.py provenance --out "$PKG" --name report
# Each summary under its own time limit (5 x 5 min + 15 min, inside the 45 min walltime), so that a
# stall cannot cost the tarball. The comparisons with the advisor's expected files run at the assembly
# on the laptop (his files are not in the bundle).
timeout 5m python {I1} summarize --out "$PKG" || echo "ITEM 1 SUMMARY FAILED OR STOPPED (exit $?)"
timeout 5m python {I2} summarize --out "$PKG" --package5 {P5} --reference-dir {REF2} || echo "ITEM 2 SUMMARY FAILED OR STOPPED (exit $?)"
timeout 5m python {I3} summarize --out "$PKG" || echo "ITEM 3 SUMMARY FAILED OR STOPPED (exit $?)"
timeout 5m python {I4} summarize --out "$PKG" || echo "ITEM 4 SUMMARY FAILED OR STOPPED (exit $?)"
timeout 5m python {I5} summarize --out "$PKG" || echo "ITEM 5 SUMMARY FAILED OR STOPPED (exit $?)"
timeout 15m python scripts/cluster/package2/stage_report.py --stage {STAGE} --results "$RESULTS" \
    || echo "REPORT FAILED OR STOPPED (exit $?)"
'''


# ---------------------------------------------------------------- the jobs

TIMED_A = ('item1_time', 'item1_square', 'item2_time') + tuple(f'item3_{g}' for g in ITEM3_TIMED)
TIMED_B = tuple(f'item4_{g}' for g in ITEM4)
UNTIMED = ('item1_runs', 'item1_constants', 'item2_runs', 'item5_pb', 'item5_bratu_type', 'item5_bl')
# Beltrami B2 -> B3 (item 3): Package 5's Grace run of B3 took 1,133 s per iteration on a whole node; the
# estimate's steps 2 and 3 are one assembly and one solve, timed three times after a warm-up, so about
# four of them, plus B1 -> B2 (a few minutes). Not run on the laptop (B3 peaks at about 80 GB).
BELTRAMI_S = 4 * 1133 + 600


def untimed_s():
    """Eight processes side by side, then item 1's constants: the longest lane, its laptop time (24 threads)
    times THREAD_FACTOR for the 3 threads each process has here. item1_runs is all of item 1 (both of its
    processes together: an upper bound for either); item2_family is one Buckley-Leverett family."""
    lanes = (('item1_runs',), ('item2_family',), ('item5_pb', 'item5_bratu_type'), ('item5_bl',))
    return THREAD_FACTOR * max(expected_s(lane) for lane in lanes) + expected_s(('item1_constants',))


def jobs():
    return {
        'p6_preflight.slurm': ('preflight', 'cpu-mem', '01:00:00', '''# Package 6 (the advisor's instructions of 7 December 2026), items 1 to 5: the preflight. The first
# job of stage p6: env.sh locks results/package6 to this commit here. sympy's version, the billing of
# the cpu-mem class, every input the jobs read, the test suite, then checks K1 to K3 (Section 9).
# Every other job waits for it (afterok): a failed check stops the stage.
# Submit: through scripts/cluster/package6/submit_p6.sh
''', PREFLIGHT_BODY),
        'p6_ref_item2.slurm': ('ref-item2', 'cpu-mem', '02:00:00', f'''# Package 6, item 2 (Section 4): the references of gravity Buckley-Leverett with steepness 30, at 24
# threads: finite differences, then p = {P_NEIGHBOUR} and p = {P_FINE} (about 38 GB) with Package 5's limits, the choice
# (with its fallback), the figures' fields. Package 5's same sizes: 0.55 to 0.62 h per case.
# Submit: through scripts/cluster/package6/submit_p6.sh
''', REF_ITEM2_BODY),
        'p6_ref_item5.slurm': ('ref-item5', 'cpu-mem', walltime(expected_s(('item5_bl_references',))), f'''# Package 6, item 5 (Section 7): the references of the changed Buckley-Leverett cases at 24 threads.
# Laptop: {LAPTOP_S.get('item5_bl_references', 0) / 60:.0f} min; expected here {expected_s(('item5_bl_references',)) / 60:.0f} min.
# Submit: through scripts/cluster/package6/submit_p6.sh
''', REF_ITEM5_BODY),
        'p6_untimed.slurm': ('untimed', 'cpu-mem', walltime(untimed_s()), f'''# Package 6, items 1, 2 and 5: the logged (untimed) runs, eight processes at 3 threads each, after the
# references (afterany). Expected {untimed_s() / 3600:.2f} h (the longest process).
# Submit: through scripts/cluster/package6/submit_p6.sh
''', UNTIMED_BODY),
        'p6_timed_a.slurm': ('timed-a', 'timed-cpu', walltime(expected_s(TIMED_A)), f'''# Package 6 on one whole node (48 threads): the clean timings of items 1 and 2 (weight 10^4) with
# Addendum 1's square collocation after item 1's, then
# item 3's estimates (every group but Beltrami). Expected {expected_s(TIMED_A) / 3600:.2f} h.
# Submit: through scripts/cluster/package6/submit_p6.sh
''', timed_body(TIMED_A).replace('__NAME__', 'timed_a')),
        'p6_timed_b.slurm': ('timed-b', 'timed-cpu', walltime(expected_s(TIMED_B)), f'''# Package 6 on one whole node (48 threads): item 4's ladders, each run to its last level, every
# level and every direct solve timed clean. Expected {expected_s(TIMED_B) / 3600:.2f} h.
# Submit: through scripts/cluster/package6/submit_p6.sh
''', timed_body(TIMED_B).replace('__NAME__', 'timed_b')),
        'p6_beltrami.slurm': ('beltrami', 'timed-cpu', walltime(BELTRAMI_S), f'''# Package 6, item 3: Beltrami B1 -> B2 and B2 -> B3 on one whole node (48 threads, 360 GB; B3 peaks at
# about 80 GB), from Package 5 item 1's stored coefficients. Expected {BELTRAMI_S / 3600:.2f} h.
# Submit: through scripts/cluster/package6/submit_p6.sh
''', f'''LILQ_WALL_S=__WALL_S__   # the walltime, in seconds
{UNTIL_END3}''' + job_record('beltrami') + f'''until_end python {I3} run --group beltrami --out "$PKG" --package5 {P5}
'''),
        'p6_report.slurm': ('report', 'cpu', '00:45:00', '''# Package 6, items 1 to 5: after the jobs (afterany). The summaries, then sacct, su_per_job.csv and
# results/package6.tar.gz (scripts/cluster/package2/stage_report.py).
# Submit: through scripts/cluster/package6/submit_p6.sh
''', REPORT_BODY),
    }


def hours(wall):
    h, m, s = map(int, wall.split(':'))
    return h + m / 60 + s / 3600


def su_requested(js):
    return sum(RATE[cls] * hours(wall) for _, cls, wall, _, _ in js.values())


def su_expected(js):
    """The SUs the jobs should use: the expected times (the preflight, the item 2 references and the report
    at their Package 5 counterparts' use)."""
    e = {'preflight': 0.25 * 24, 'ref-item2': 0.62 * 24, 'report': 0.1 * 24,
         'ref-item5': expected_s(('item5_bl_references',)) / 3600 * 24,
         'untimed': untimed_s() / 3600 * 24, 'timed-a': expected_s(TIMED_A) / 3600 * 48,
         'timed-b': expected_s(TIMED_B) / 3600 * 48, 'beltrami': BELTRAMI_S / 3600 * 48}
    return sum(e[short] for short, *_ in js.values())


def render(name, js):
    short, cls, wall, header, body = js[name]
    body = body.replace('__WALL_S__', str(int(hours(wall) * 3600)))
    return (HEAD + header + f'# lilq-resources: {cls}   (applied by scripts/cluster/sbatch.sh from the cluster profile)\n'
            f'#SBATCH --job-name=lilq-{STAGE}-{short}\n#SBATCH --time={wall}\n' + TAIL + body)


def submit_script(js):
    req, exp = su_requested(js), su_expected(js)
    return f'''#!/bin/bash
# Package 6 on Grace, items 1 to 5 (the advisor's instructions of 7 December 2026, Section 10 steps 1
# and 2): GENERATED by _generate_jobs.py, do not edit. Into results/package6, locked to one commit:
#   p6_preflight (cpu-mem: sympy, the billing, the inputs, the test suite, K1 to K3)
#   -> each waiting for the preflight (afterok):
#        p6_ref_item2, p6_ref_item5 (cpu-mem): the Buckley-Leverett references
#          -> p6_untimed (cpu-mem): items 1, 2 and 5's logged runs, after both references
#          -> p6_timed_a (timed-cpu): items 1 and 2 timed, item 3 (after item 2's references)
#          -> p6_timed_b (timed-cpu): item 4's ladders (after item 2's references)
#        p6_beltrami (timed-cpu): item 3, Beltrami
#   -> p6_report (afterany): the summaries, sacct, su_per_job.csv and results/package6.tar.gz.
# {len(js)} jobs: {req:,.0f} SU requested (walltime x rate), about {exp:,.0f} expected. The advisor's projection
# for items 1 to 5: about 300 SU, cap 500.
# Run from a login node:
#   DRY_RUN=1 bash scripts/cluster/package6/submit_p6.sh     (checks every job; submits nothing)
#   bash scripts/cluster/package6/submit_p6.sh
LILQ_WAVE={STAGE}
source "$(dirname "$0")/../submit_lib.sh"
P=$S/package6
confirm_balance "{req:,.0f} SU requested, about {exp:,.0f} expected ({len(js)} jobs; the advisor's projection about 300, cap 500)"

submit pre  $P/p6_preflight.slurm
after="--dependency=afterok:$pre"
submit r2   $P/p6_ref_item2.slurm     $after
submit r5   $P/p6_ref_item5.slurm     $after
submit unt  $P/p6_untimed.slurm       --dependency=afterok:$pre,afterany:$r2:$r5
submit ta   $P/p6_timed_a.slurm       --dependency=afterok:$pre,afterany:$r2
submit tb   $P/p6_timed_b.slurm       --dependency=afterok:$pre,afterany:$r2
submit bel  $P/p6_beltrami.slurm      $after
submit rep  $P/p6_report.slurm        --dependency=afterany:$r2:$r5:$unt:$ta:$tb:$bel
[[ "$DRY_RUN" == 1 ]] || echo "Package 6 submitted. When the report has run (squeue -u \\$USER), download results/package6.tar.gz."
'''


def main():
    js = jobs()
    for name in js:
        (HERE / name).write_bytes(render(name, js).encode())
    (HERE / 'submit_p6.sh').write_bytes(submit_script(js).encode())
    print(f'{len(js)} job scripts and submit_p6.sh written in {HERE}: {su_requested(js):,.0f} SU requested, '
          f'about {su_expected(js):,.0f} expected')


if __name__ == '__main__':
    main()
