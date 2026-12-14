"""Writes the job scripts of Package 6, item 6, the remaining seeds (LF line endings): stage p6r1 on the FY2027
account and stage p6r2 on the second account (results/package6_item6_rest1 and _rest2). Run on the laptop
after the seed-0 stage is assembled, when data/package6/item6_device_choice.json (``freeze-choices``) and
data/package6/item6_seed0_times.json (``freeze-times``) are committed.

The advisor's instructions of 7 December 2026, Section 10, step 4: after seed 0, the remaining seeds at both
weights (8.4; ``p6_6_jobs.rest_runs``, 800 runs). Seed 0's layout (``_generate_jobs.py``, Package 5 item 3's):
CPU runs one at a time on a whole CPU node, A100 runs two at a time on a two-A100 node behind the solo check
and the pairing gate. Each problem, weight and device is cut into parts so that no job's estimate passes
JOB_MAX_S; an A100 job holds two parts, one per GPU. The gate's configuration of an A100 job is a run of its
first part (``p6_6_jobs.gate_config``), and its check folder is its own (``rest_check_item``).

**The run estimates** (``--basis``):
- ``memo``: the rules of the memo that the advisor's projection used (Section 10): the small L-BFGS-type runs
  (L-BFGS, Adam then L-BFGS, NiL-Q up to 1,024 parameters) at the seed-0 run's ``time_s`` on the same device,
  the Levenberg-Marquardt and every large run to the 1,200 s safeguard;
- ``upper``: every run to the safeguard.
Each run adds RUN_FIXED_S and each process its warm-up (seed 0's constants); walltimes are the estimate times
MARGIN, rounded up to 15 min. A run that takes longer than its estimate is stopped by the job's walltime
guard and is made by a resubmission of that job (finished runs are skipped).

**The accounts** (``--first-account-su``): jobs go to the FY2027 account (p6r1), each in turn while the
stage's requested SUs (walltime x rate, its preflight and report included) stay within the given balance;
the rest go to the second account (p6r2), which has its own preflight and report. The user's instruction of
14 December 2026 (DECISIONS.md, Package 6, item 6, batch 8).

Usage: python scripts/cluster/package6_item6/_generate_rest.py --basis memo --first-account-su N
"""
import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

_spec = importlib.util.spec_from_file_location('p6s_generate_jobs', HERE / '_generate_jobs.py')
g6 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(g6)

from experiments import p6_6_jobs as J          # noqa: E402  (the run lists)
from experiments import p6_6_networks as p66    # noqa: E402

STAGES = ('p6r1', 'p6r2')
RESULTS_DIR = {'p6r1': 'package6_item6_rest1', 'p6r2': 'package6_item6_rest2'}
ACCOUNT_WORDS = {'p6r1': 'the FY2027 account', 'p6r2': 'the second account'}
JOB_MAX_S = 12 * 3600               # no job's estimate above this (before MARGIN): shorter jobs queue sooner
BASES = ('memo', 'upper')
REFERENCE = 'bl_fd_ref_viscous_nu0.1.npz'
REFERENCE_SHA256 = 'a1f411e782af4b86f3a23063b31da2563d1e844e3ec0f7d24107ef7ac7849466'   # the laptop's copy
INPUTS = g6.INPUTS[:1] + g6.INPUTS[2:] + [str(J.CHOICES_FILE.relative_to(REPO)).replace('\\', '/')]


def run_s(bench, weight, run, device, times, basis):
    """One run's estimate in seconds (module docstring)."""
    P, deep, method, seed = run
    small = not deep and P <= 1024
    if basis == 'upper' or method == 'lm' or not small:
        return g6.RUN_S
    t = times.get(J.time_key(bench, weight, P, deep, method, device))   # None: no finished seed-0 run there
    return g6.RUN_S if t is None else min(t, g6.SAFEGUARD_S) + g6.RUN_FIXED_S


def process_s(bench, weight, runs, device, times, basis):
    return g6.WARMUP_S + sum(run_s(bench, weight, r, device, times, basis) for r in runs)


def cut(bench, weight, device, times, basis, choices=J.CHOICES_FILE):
    """The parts of one problem, weight and device: the fewest jobs whose estimates stay within JOB_MAX_S.
    Returns ``[(parts, estimate_s), ...]``, one per job: CPU jobs one part, A100 jobs two."""
    runs = J.rest_runs(bench, weight, device, choices)
    per_job = 1 if device == 'cpu' else 2
    for k in range(1, len(runs) + 1):
        n = k * per_job
        jobs = []
        for j in range(k):
            parts = [f'{j * per_job + i}/{n}' for i in range(per_job)]
            e = max(process_s(bench, weight, J.part_of(runs, p), device, times, basis) for p in parts)
            jobs.append((parts, e + (g6.SOLO_GATE_S if device == 'cuda' else 0)))
        if max(e for _, e in jobs) <= JOB_MAX_S:
            return jobs
    raise ValueError(f'{bench} {weight} {device}: a single run is above JOB_MAX_S')


def cpu_job(bench, weight, part, e, n):
    k, total = part.split('/')
    return (f'cpu-{bench.replace("_", "-")}-{weight}-{int(k) + 1}of{total}', 'timed-cpu', g6.walltime(e), e, n,
            f'''# Package 6, item 6 (8.4), the remaining seeds: {bench} at the {weight} weight on the CPU, part {part} of
# the runs ({n} runs), one at a time on a whole CPU node (48 threads). Estimate {e / 3600:.2f} h.
''', g6.body(f'until_end python {g6.JOBS_PY} {g6.REQ} net --stage rest --bench {bench} --weight {weight} --device cpu '
             f'--part {part} {g6.NET}\n', record=f'rest_cpu_{bench}_{weight}_{part.replace("/", "of")}'))


def gpu_job(bench, weight, parts, e, ns):
    first = parts[0]
    j = int(first.split('/')[0]) // 2 + 1
    total = int(first.split('/')[1]) // 2
    procs = ''.join(f'( export CUDA_VISIBLE_DEVICES={g6.pin_cvd(i, True)}\n  until_end {g6.pin_prefix(i, True)}'
                    f'python {g6.JOBS_PY} {g6.REQ} net --stage rest '
                    f'--bench {bench} --weight {weight} --device cuda --part {p} {g6.NET} ) & pids+=($!)\n'
                    for i, p in enumerate(parts))
    what = f'the L-BFGS run of the largest size in part {first} (p6_6_jobs.gate_config)'
    return (f'gpu-{bench.replace("_", "-")}-{weight}-{j}of{total}', 'gpu-pair', g6.walltime(e), e, sum(ns),
            f'''# Package 6, item 6 (8.4), the remaining seeds: {bench} at the {weight} weight on the A100, parts
# {parts[0]} and {parts[1]} of the runs ({ns[0]} and {ns[1]} runs), two at a time on a whole two-A100 node, one per GPU,
# 24 threads each on that GPU's CPUs, after the solo check and the pairing gate. Estimate {e / 3600:.2f} h.
''', g6.body(g6.pair_lines(bench, weight, extra=f' --rest-part {first}', what=what, pin=True)
             + f'# The pair: process i on GPU i and its CPUs, part {parts[0]} and {parts[1]}\npids=()\n{procs}'
             + g6.WAIT_ALL.format(what=f'THE {bench.upper()} {weight.upper()} PAIR {j} OF {total}'),
             g6.THREADS24, f'rest_gpu_{bench}_{weight}_{first.replace("/", "of")}'))


def net_jobs(times, basis, choices=J.CHOICES_FILE):
    """Every job of the remaining seeds, in Section 10's order (problem, weight; CPU then A100): name ->
    ``(short, class, walltime, estimate_s, runs, header, text, gpu_first_part)``."""
    js = {}
    for bench in J.STAGE_BENCHES:
        for weight in p66.WEIGHTS:
            for device in ('cpu', 'cuda'):
                runs = J.rest_runs(bench, weight, device, choices)
                for parts, e in cut(bench, weight, device, times, basis, choices):
                    ns = [len(J.part_of(runs, p)) for p in parts]
                    job = (cpu_job(bench, weight, parts[0], e, ns[0]) if device == 'cpu'
                           else gpu_job(bench, weight, parts, e, ns))
                    js[job[0]] = job + ((bench, weight, parts[0]) if device == 'cuda' else None,)
    return js


def preflight(stage):
    body = f'''python -c "import numpy, scipy, torch; print('numpy', numpy.__version__, 'scipy', scipy.__version__, 'torch', torch.__version__)"
# Every input the jobs read (fail now, not later): the viscous reference must be the laptop's (sha256), the
# frozen device choices must cover every large configuration; the OpenMP library, the test suite, then K1
# for the networks and K5's S3 on this account's setup. Every other job of the stage waits for this one.
''' + g6._inputs_check(INPUTS) + f'''echo "{REFERENCE_SHA256}  {g6.REF2.strip('"')}/{REFERENCE}" | sha256sum -c - \\
    || {{ echo "THE VISCOUS REFERENCE IS NOT THE LAPTOP'S: STOPPING"; exit 1; }}
python {g6.JOBS_PY} list --stage rest
''' + g6.OPENMP_CHECK + '''python experiments/p4_checks.py provenance --out "$PKG" --name preflight
python -m pytest tests/ -q $(printf -- '--ignore=%s ' $LILQ_COMPONENT_A_TESTS)
python experiments/p6_checks.py k1n --out "$PKG"
python experiments/p6_6_jobs.py s3 --out "$PKG"
echo "PREFLIGHT OK"
'''
    return ('preflight', 'cpu', g6.walltime(g6.PREFLIGHT_S), g6.PREFLIGHT_S, 0, f'''# Package 6, item 6, the remaining seeds on {ACCOUNT_WORDS[stage]}: the preflight. The first job of stage
# {stage}: env.sh locks results/{RESULTS_DIR[stage]} to this commit here. Every other job of the stage waits for it.
''', body, None)


def report(stage, js):
    items = [J.rest_check_item(b, w, p) for *_, g in js.values() if g for b, w, p in [g]]
    pair = ''.join(f'timeout 5m python {g6.JOBS_PY} pairing --check-item {i} --out "$PKG" '
                   f'|| echo "PAIRING FAILED OR STOPPED (exit $?): {i}"\n' for i in items)
    body = f'''python experiments/p4_checks.py provenance --out "$PKG" --name report
# Each step under its own time limit, so that a stall cannot cost the tarball. The measures and exits.csv
# are made at the assembly on the laptop. The pairing check of each A100 job's own check folder:
{pair}timeout 15m python scripts/cluster/package2/stage_report.py --stage {stage} --results "$RESULTS" \\
    || echo "REPORT FAILED OR STOPPED (exit $?)"
'''
    return ('report', 'cpu', g6.walltime(g6.REPORT_S), g6.REPORT_S, 0, f'''# Package 6, item 6, the remaining seeds on {ACCOUNT_WORDS[stage]}: after the jobs (afterany). The pairing
# checks, then sacct, su_per_job.csv and results/{RESULTS_DIR[stage]}.tar.gz.
''', body, None)


def su_requested(js):
    return sum(g6.RATE[cls] * g6.hours(wall) for _, cls, wall, *_ in js.values())


def su_estimate(js):
    return sum(g6.RATE[cls] * e / 3600 for _, cls, _, e, *_ in js.values())


def assign(nets, first_su):
    """``{stage: {name: job}}``: each job in turn on the FY2027 account while its stage's requested SUs, the
    preflight and the report included, stay within ``first_su``; the others on the second account."""
    out = {s: {} for s in STAGES}
    fixed = su_requested({'p': preflight('p6r1'), 'r': report('p6r1', {})})
    used = fixed
    for name, job in nets.items():
        cost = su_requested({name: job})
        stage = 'p6r1' if used + cost <= first_su else 'p6r2'
        used += cost if stage == 'p6r1' else 0
        out[stage][name] = job
    return out


def stage_jobs(stage, nets):
    """The stage's job files: preflight, its network jobs, report (name -> job)."""
    js = {f'{stage}_preflight.slurm': preflight(stage)}
    for name, job in nets.items():
        js[f'{stage}_{name.split("-", 1)[0]}_{name.split("-", 1)[1].replace("-", "_")}.slurm'] = job
    js[f'{stage}_report.slurm'] = report(stage, nets)
    return js


def home_guard(stage):
    """Bash run before anything is submitted: this shell's run folder and environment, which the jobs inherit
    (sbatch.sh: --export=ALL). The script must sit in ``$LILQ_HOME/lilq-pinn`` and ``$LILQ_HOME/venv`` must be
    the active venv, with no conda environment active. On the second account LILQ_HOME must be set (its
    holder keeps this work in a folder of its own) and the holder's ``~/.local`` packages are kept out
    (PYTHONNOUSERSITE=1). LILQ_HOME_CHECK=0 skips the check (tests of the job chain only)."""
    checks = []
    if stage == 'p6r2':
        checks.append('[[ -n "${LILQ_HOME:-}" ]] || { echo "STOPPING: set LILQ_HOME to this work\'s own folder first '
                      '(export LILQ_HOME=\\$SCRATCH/<folder>)" >&2; exit 1; }')
    checks += ['home="${LILQ_HOME:-${SCRATCH:-}/lilq-run}"',
               '[[ "$(realpath "$PWD")" == "$(realpath -m "$home/lilq-pinn")" ]] \\\n'
               '    || { echo "STOPPING: this script is in $PWD, not in $home/lilq-pinn (LILQ_HOME=${LILQ_HOME:-unset})" >&2; exit 1; }',
               '[[ -n "${VIRTUAL_ENV:-}" && "$(realpath "$VIRTUAL_ENV")" == "$(realpath -m "$home/venv")" ]] \\\n'
               '    || { echo "STOPPING: the active venv is \'${VIRTUAL_ENV:-none}\', not $home/venv: run the environment step first" >&2; exit 1; }',
               '[[ -z "${CONDA_PREFIX:-}" ]] \\\n'
               '    || { echo "STOPPING: a conda environment is active ($CONDA_PREFIX): run \'conda deactivate\' until none is" >&2; exit 1; }']
    body = ''.join('    ' + c.replace('\n', '\n    ') + '\n' for c in checks)
    nouser = ('export PYTHONNOUSERSITE=1   # the account holder\'s own ~/.local packages stay out of the jobs\n'
              if stage == 'p6r2' else '')
    return ('# The run folder and the environment of this shell: the jobs inherit them (--export=ALL)\n'
            'if [[ "${LILQ_HOME_CHECK:-1}" != 0 ]]; then\n' + body + 'fi\n' + nouser +
            f'echo "Account $ACCOUNT, run folder ${{LILQ_HOME:-${{SCRATCH:-}}/lilq-run}}, stage {stage}."\n')


def submit_script(stage, js, basis):
    req, est = su_requested(js), su_estimate(js)
    names = [n[:-6] for n in js]
    nets = [n for n in names if not n.endswith(('_preflight', '_report'))]
    return f'''#!/bin/bash
# Package 6 on Grace, item 6, the remaining seeds (8.4), the jobs on {ACCOUNT_WORDS[stage]} (stage {stage}):
# GENERATED by _generate_rest.py, do not edit. Into results/{RESULTS_DIR[stage]}, locked to one commit.
#   {stage}_preflight (cpu: the inputs, the frozen device choices, the OpenMP library, the test suite, K1, S3)
#   -> each waiting for the preflight (afterok): {len(nets)} network jobs
#   -> {stage}_report (afterany): the pairing checks, sacct, su_per_job.csv and results/{RESULTS_DIR[stage]}.tar.gz.
# {len(js)} jobs: {req:,.0f} SU requested (walltime x rate); {est:,.0f} SU estimated ({basis} basis).
# Run from a login node, with LILQ_ACCOUNT set to {ACCOUNT_WORDS[stage]}:
#   DRY_RUN=1 bash scripts/cluster/package6_item6/submit_{stage}.sh     (checks every job; submits nothing)
#   bash scripts/cluster/package6_item6/submit_{stage}.sh
LILQ_WAVE={stage}
source "$(dirname "$0")/../submit_lib.sh"
P=$S/package6_item6
{home_guard(stage)}confirm_balance "{req:,.0f} SU requested, {est:,.0f} estimated ({len(js)} jobs)"

submit pre $P/{stage}_preflight.slurm
nets=""
for job in {' '.join(nets)}; do
    submit j $P/$job.slurm --dependency=afterok:$pre      # not "id": submit() has a local of that name
    nets="$nets:$j"
done
submit rep $P/{stage}_report.slurm --dependency=afterany$nets
[[ "$DRY_RUN" == 1 ]] || echo "Item 6's remaining seeds ({stage}) submitted. When the report has run (squeue -u \\$USER), download results/{RESULTS_DIR[stage]}.tar.gz."
'''


def generate(times, basis, first_su, out=HERE, choices=J.CHOICES_FILE):
    """Writes every stage's job scripts and submit script into ``out`` (the old p6r files removed first).
    Returns ``{stage: {name: job}}``."""
    for old in list(out.glob('p6r[12]_*.slurm')) + list(out.glob('submit_p6r[12].sh')):
        old.unlink()
    by_stage = assign(net_jobs(times, basis, choices), first_su)
    written = {}
    for stage, nets in by_stage.items():
        if not nets:
            continue
        js = stage_jobs(stage, nets)
        for name in js:
            (out / name).write_bytes(g6.render(name, {k: v[:7] for k, v in js.items()}, stage).encode())
        (out / f'submit_{stage}.sh').write_bytes(submit_script(stage, js, basis).encode())
        written[stage] = js
    return written


def check_reference(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest() == REFERENCE_SHA256


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--basis', choices=BASES, required=True)
    ap.add_argument('--first-account-su', type=float, required=True,
                    help="the FY2027 account's balance to fill (SU requested by stage p6r1 stay within it)")
    ap.add_argument('--times', default=str(J.TIMES_FILE))
    a = ap.parse_args(argv)
    times = json.loads(Path(a.times).read_text())
    written = generate(times, a.basis, a.first_account_su)
    for stage, js in written.items():
        print(f'{stage}: {len(js)} jobs, {su_requested(js):,.0f} SU requested, {su_estimate(js):,.0f} estimated')


if __name__ == '__main__':
    main()
