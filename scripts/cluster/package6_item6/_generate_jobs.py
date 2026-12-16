"""Writes the job scripts of Package 6, item 6, the seed-0 stage (stage p6s, results/package6_item6_seed0;
LF line endings). Kept beside them, so the job scripts can be regenerated and reviewed from one place.

The advisor's instructions of 7 December 2026, Section 10, step 4, first half: item 6 without the gravity
case, the LiL runs, then seed 0 of every network configuration at both weights (8.5) with the trf
cross-check. The run lists are ``experiments/p6_6_jobs.py``'s. Package 5 item 3's layout (the user's
decision of 16 November 2026): every timed CPU run alone on a whole CPU node (timed-cpu, 48 threads, one run
at a time), the A100 runs two at a time on a whole two-A100 node, one per GPU (gpu-pair), behind the solo
check and the pairing gate. DECISIONS.md, Package 6, item 6, batch 6.

**The walltimes** are the upper bound: every run to the 1,200 s safeguard, plus RUN_FIXED_S for the parts
of a run off its clock (the start of the process's run, the exit evaluation, saving the network and its
solution on the test grid), plus each process's warm-up; times MARGIN, rounded up to 15 min. There is no
measured basis yet for how early these runs end by their tests (Package 5 item 3's network runs nearly all
reached their 600 s budget); the stage's SUs are that basis for the rest of item 6 (Section 10).

Usage: python scripts/cluster/package6_item6/_generate_jobs.py
"""
import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def _generator(package):
    spec = importlib.util.spec_from_file_location(f'{package}_generate_jobs', HERE.parent / package / '_generate_jobs.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


g5 = _generator('package5')
UNTIL_END3, WAIT_ALL, HEAD, TAIL, _inputs_check = g5.UNTIL_END3, g5.WAIT_ALL, g5.HEAD, g5.TAIL, g5._inputs_check

from experiments import p6_6_jobs as J          # noqa: E402  (the run lists)
from experiments import p6_6_lil as L           # noqa: E402
from experiments import p6_6_networks as p66    # noqa: E402

STAGE = 'p6s'
JOBS_PY = 'experiments/p6_6_jobs.py'
DRIVERS = ('p6_6_jobs', 'p6_6_networks', 'p6_6_lil', 'p6_checks')
OPENMP_CHECK = g5.openmp_check(DRIVERS)
REQ = '--require-openmp module'
REF2 = '"$RESULTS/package2_stage2/reference"'      # the delivered finite-difference references (viscous Buckley-Leverett)
INPUTS = ([f'{REF2}/bl_fd_ref_viscous_nu0.1.npz', 'data/package6/bl_viscous_lilq_starts.npz',
           'data/addendum3/halton_seed42.npz', 'data/package4/halton_seed0.npz'])
THREADS48 = 'export OMP_NUM_THREADS=48 OPENBLAS_NUM_THREADS=48 MKL_NUM_THREADS=48'
THREADS24 = 'export OMP_NUM_THREADS=24 OPENBLAS_NUM_THREADS=24 MKL_NUM_THREADS=24'

SAFEGUARD_S = p66.SAFEGUARD_S
RUN_FIXED_S = 60                    # a run's wall-clock off its clock (module docstring)
WARMUP_S = 120                      # a process's warm-up: every method once at the smallest size, 2 s each, with setup
GATE_RETRIES = 2                    # a failed gate is tried again, twice, in the same job (the user, 14 December 2026)
RETRY_S = 420                       # one more attempt: the longest seed-0 job that stopped at its gate ran 6:50
SOLO_GATE_S = 600                   # the solo check and the pairing gate: two 60 s windows, their warm-ups and setup
MARGIN = 1.10
RATE = {'cpu': 24, 'timed-cpu': 48, 'gpu-pair': 192}   # SU per hour on Grace (sbatch.sh)
RUN_S = SAFEGUARD_S + RUN_FIXED_S


# gpu_bind i: GPU_UUID and GPU_CPUS of the node's GPU i (nvidia-smi's order), the CPUs from the GPU's own PCI
# record (sysfs local_cpulist; LILQ_SYSFS overrides /sys in the tests). The CPU-affinity diagnostic (stage p6a).
GPU_BIND = '''gpu_bind() {
    local line bus
    line=$(nvidia-smi --query-gpu=index,uuid,pci.bus_id --format=csv,noheader | awk -F', *' -v i="$1" '$1 == i')
    [[ -n "$line" ]] || { echo "NO GPU $1 IN nvidia-smi"; return 1; }
    GPU_UUID=$(awk -F', *' '{print $2}' <<<"$line")
    bus=$(awk -F', *' '{print $3}' <<<"$line" | tr 'A-F' 'a-f')
    bus=${bus#0000}                          # nvidia-smi: 00000000:07:00.0; sysfs: 0000:07:00.0
    GPU_CPUS=$(cat "${LILQ_SYSFS:-/sys}/bus/pci/devices/$bus/local_cpulist") || { echo "NO CPU LIST FOR GPU $1 ($bus)"; return 1; }
}
'''


def home_guard(stage, second=False):
    """Bash run before anything is submitted: this shell's run folder and environment, which the jobs inherit
    (sbatch.sh: --export=ALL). The script must sit in ``$LILQ_HOME/lilq-pinn`` and ``$LILQ_HOME/venv`` must be
    the active venv, with no conda environment active. On the second account LILQ_HOME must be set (its
    holder keeps this work in a folder of its own) and the holder's ``~/.local`` packages are kept out
    (PYTHONNOUSERSITE=1). LILQ_HOME_CHECK=0 skips the check (tests of the job chain only). ``second``: the
    stage is on the second account (the remaining seeds' p6r2)."""
    checks = []
    if second:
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
              if second else '')
    return ('# The run folder and the environment of this shell: the jobs inherit them (--export=ALL)\n'
            'if [[ "${LILQ_HOME_CHECK:-1}" != 0 ]]; then\n' + body + 'fi\n' + nouser +
            f'echo "Account $ACCOUNT, run folder ${{LILQ_HOME:-${{SCRATCH:-}}/lilq-run}}, stage {stage}."\n')


def walltime(seconds):
    m = max(15, -(-int(seconds * MARGIN) // 900) * 15)
    return f'{m // 60:02d}:{m % 60:02d}:00'


def hours(wall):
    h, m, s = map(int, wall.split(':'))
    return h + m / 60 + s / 3600


def process_s(n_runs):
    return WARMUP_S + n_runs * RUN_S


def wall_s(text):
    """The walltime in seconds, for the job's until_end guard."""
    return int(hours(text) * 3600)


def body(lines, threads=THREADS48, record=None):
    return (f'LILQ_WALL_S=__WALL_S__   # the walltime, in seconds\n{UNTIL_END3}{threads}\n{OPENMP_CHECK}'
            f'python experiments/p4_checks.py provenance --out "$PKG" --name {record}\n' + lines)


NET = f'--out "$PKG" --reference-dir {REF2}'


def lil_job(bench, stage=STAGE):
    n = len(L.SIZES[bench]) * 2
    e = process_s(n)
    return (f'lil-{bench.replace("_", "-")}', 'timed-cpu', walltime(e), e, n, f'''# Package 6, item 6 (8.3): the LiL trf and LiL-N runs of {bench} ({n} runs), one at a time on a whole CPU
# node (48 threads), each to its test or the 1,200 s safeguard. Upper bound {e / 3600:.2f} h.
# Submit: through scripts/cluster/package6_item6/submit_{stage}.sh
''', body(f'until_end python {JOBS_PY} {REQ} lil --bench {bench} {NET}\n', record=f'lil_{bench}'))


def cpu_job(bench, weight, stage=STAGE):
    n = len(J.seed0_runs(bench, weight, 'cpu'))
    e = process_s(n)
    return (f'cpu-{bench.replace("_", "-")}-{weight}', 'timed-cpu', walltime(e), e, n, f'''# Package 6, item 6 (8.4), seed 0: {bench} at the {weight} weight on the CPU ({n} runs: L-BFGS, Adam then
# L-BFGS and NiL-Q up to 1,024 parameters, L-BFGS at P = 2,500 and on the deep network, the trf cross-check
# at every size), one at a time on a whole CPU node (48 threads). Upper bound {e / 3600:.2f} h.
# Submit: through scripts/cluster/package6_item6/submit_{stage}.sh
''', body(f'until_end python {JOBS_PY} {REQ} net --bench {bench} --weight {weight} --device cpu {NET}\n',
          record=f'cpu_{bench}_{weight}'))


def pair_lines(bench, weight, item=J.ITEM, extra='', what=None, pin=False, retries=0):
    """The solo check and the pairing gate (Package 5 item 3's): GATE's configuration alone on GPU 0, then
    on both GPUs at once; the job stops unless the run on GPU 0 is within 5 % of the solo. ``extra``: options
    added to the solo and gate commands (the remaining seeds' ``--rest-part``); ``what``: the configuration's
    words in the comment. ``pin`` (the remaining seeds; the user's decision, 14 December 2026, after the
    CPU-affinity diagnostic): each process on its GPU by UUID and on that GPU's CPUs (``gpu_bind``; ``taskset``),
    and the job stops unless the two GPUs' CPU lists can pin one process each; ``pin_prefix(i)`` then starts
    process i. ``retries``: see :func:`pair_block`."""
    ci = f' --check-item {item}' if item != J.ITEM else ''
    run = f'python {JOBS_PY} {REQ} solo --bench {bench} --weight {weight}{ci}{extra} {NET}'
    gate = f'python {JOBS_PY} gate --bench {bench} --weight {weight} --gpu 0{ci}{extra} --out "$PKG"'
    return pair_block(run, gate, f'{what or f"L-BFGS, P = {J.GATE[0]}, seed 0"}, {bench} at the {weight} weight',
                      pin, retries)


def pair_block(run, gate, what, pin=False, retries=0):
    """The solo check and the pairing gate of any A100 job (``pair_lines``): ``run`` makes the solo window
    (``--gate G`` added for a gate window), ``gate`` compares them (exit 1 unless passed); ``what`` names the
    configuration in the comment. ``retries`` (the stages after seed 0; the user's decision of 14 December
    2026): a failed gate makes the job repeat the solo check and the gate, up to ``retries`` more times, before
    it stops. Each attempt's records carry ``--attempt k``; the gate reads only the current attempt's."""
    head = f'''gpus=$(nvidia-smi -L | grep -c '^GPU' || true)
[[ "$gpus" == 2 ]] || {{ echo "THIS JOB NEEDS BOTH A100S OF THE NODE, SEES $gpus: STOPPING"; exit 1; }}
'''
    if pin:
        head += GPU_BIND + f'''# Each process on its GPU (by UUID) and on that GPU's CPUs (its PCI record), as the CPU-affinity diagnostic
gpu_bind 0 || {{ echo "STOPPING: GPU 0 NOT FOUND"; exit 1; }}
u0=$GPU_UUID; c0=$GPU_CPUS
gpu_bind 1 || {{ echo "STOPPING: GPU 1 NOT FOUND"; exit 1; }}
u1=$GPU_UUID; c1=$GPU_CPUS
echo "GPU 0: $u0, CPUs $c0"; echo "GPU 1: $u1, CPUs $c1"
python {JOBS_PY} affinity-check --cpus0 "$c0" --cpus1 "$c1" \\
    || {{ echo "THE GPUS' CPU LISTS CANNOT PIN ONE PROCESS EACH: STOPPING BEFORE THE TIMED RUNS"; exit 1; }}
'''
    if retries:
        n = retries + 1
        att = ' --attempt $attempt'
        return head + f'''# The solo check and the pairing gate, up to {n} attempts: {what}, alone on GPU 0 for 60 s, then the
# same run on both GPUs at once for 60 s. The job goes on at the first attempt whose run on GPU 0 is within
# 5% of that attempt's solo (seconds per evaluation), and stops before any timed run if none is
gate_ok=0
for attempt in $(seq 1 {n}); do
    ( export CUDA_VISIBLE_DEVICES={pin_cvd(0, pin)}
      until_end {pin_prefix(0, pin)}{run}{att} )
    pids=()
    ( export CUDA_VISIBLE_DEVICES={pin_cvd(0, pin)}
      until_end {pin_prefix(0, pin)}{run} --gate 0{att} ) & pids+=($!)
    ( export CUDA_VISIBLE_DEVICES={pin_cvd(1, pin)}
      until_end {pin_prefix(1, pin)}{run} --gate 1{att} ) & pids+=($!)
    for pid in "${{pids[@]}}"; do wait "$pid" || true; done
    if timeout 5m {gate}{att}; then gate_ok=1; break; fi
    echo "PAIRING GATE ATTEMPT $attempt OF {n} DID NOT PASS"
done
[[ $gate_ok == 1 ]] \\
    || {{ echo "THE PAIRING GATE DID NOT PASS (see above): STOPPING BEFORE THE TIMED RUNS"; exit 1; }}
echo "PAIRING GATE PASSED AT ATTEMPT $attempt OF {n}"
'''
    return head + f'''# The solo check: {what}, alone on GPU 0 for 60 s
( export CUDA_VISIBLE_DEVICES={pin_cvd(0, pin)}
  until_end {pin_prefix(0, pin)}{run} )
# The pairing gate: the same run on both GPUs at once for 60 s. The job stops here, before any timed run,
# unless the one on GPU 0 is within 5% of the solo (seconds per evaluation)
pids=()
( export CUDA_VISIBLE_DEVICES={pin_cvd(0, pin)}
  until_end {pin_prefix(0, pin)}{run} --gate 0 ) & pids+=($!)
( export CUDA_VISIBLE_DEVICES={pin_cvd(1, pin)}
  until_end {pin_prefix(1, pin)}{run} --gate 1 ) & pids+=($!)
for pid in "${{pids[@]}}"; do wait "$pid" || true; done
timeout 5m {gate} \\
    || {{ echo "THE PAIRING GATE DID NOT PASS (see above): STOPPING BEFORE THE TIMED RUNS"; exit 1; }}
'''


def pin_cvd(i, pin):
    """CUDA_VISIBLE_DEVICES of process i: the GPU's index, or its UUID when pinned (``pair_lines``)."""
    return f'$u{i}' if pin else str(i)


def pin_prefix(i, pin):
    """What starts process i: nothing, or ``taskset`` on GPU i's CPUs when pinned (``pair_lines``)."""
    return f'taskset -c "$c{i}" ' if pin else ''


def gpu_job(bench, weight, stage=STAGE, pin=False, retries=0):
    """``pin``: each process on its GPU's CPUs (the gravity stage; the user's decision of 14 December 2026)."""
    runs = J.seed0_runs(bench, weight, 'cuda')
    per = [len(J.part_of(runs, f'{i}/2')) for i in (0, 1)]
    e = SOLO_GATE_S + retries * RETRY_S + process_s(max(per))
    procs = ''.join(f'( export CUDA_VISIBLE_DEVICES={pin_cvd(i, pin)}\n  until_end {pin_prefix(i, pin)}python {JOBS_PY} '
                    f'{REQ} net --bench {bench} --weight {weight} --device cuda --part {i}/2 {NET} ) & pids+=($!)\n'
                    for i in (0, 1))
    each = "24 threads\n# each on that GPU's CPUs" if pin else '24 threads\n# each'
    tail = '\n# after the solo check' if pin else ' after the solo check'
    return (f'gpu-{bench.replace("_", "-")}-{weight}', 'gpu-pair', walltime(e), e, len(runs), f'''# Package 6, item 6 (8.4), seed 0: {bench} at the {weight} weight on the A100 ({len(runs)} runs: L-BFGS, Adam
# then L-BFGS, NiL-Q and the Levenberg-Marquardt up to 1,024 parameters, L-BFGS and the Levenberg-Marquardt
# at P = 2,500 and on the deep network), two at a time on a whole two-A100 node, one per GPU, {each} ({per[0]} and {per[1]} runs),{tail} and the pairing gate. Upper bound {e / 3600:.2f} h.
# Submit: through scripts/cluster/package6_item6/submit_{stage}.sh
''', body(pair_lines(bench, weight, pin=pin, retries=retries) + f'# The pair: process i on GPU i{" and its CPUs" if pin else ""}, part i/2 of the runs\npids=()\n{procs}'
          + WAIT_ALL.format(what=f'THE {bench.upper()} {weight.upper()} PAIR'), THREADS24, f'gpu_{bench}_{weight}'))


GROUPS = [(b, w) for b in J.STAGE_BENCHES for w in p66.WEIGHTS]
ADAM_MAX = len(GROUPS) * len(J.LARGE)               # every large configuration on one device: the upper bound


def adam_cpu_job(groups=None, stage=STAGE):
    """``groups``: the stage's (problem, weight) pairs (``GROUPS``; the gravity stage's own)."""
    groups = groups or GROUPS
    adam_max = len(groups) * len(J.LARGE)
    e = process_s(adam_max) + len(groups) * WARMUP_S
    lines = ''.join(f'until_end python {JOBS_PY} {REQ} adam-large --bench {b} --weight {w} --device cpu {NET}\n'
                    for b, w in groups)
    return ('adam-cpu', 'timed-cpu', walltime(e), e, adam_max, f'''# Package 6, item 6 (8.4), seed 0: Adam then L-BFGS at P = 2,500 and on the deep network, "on the device
# chosen for L-BFGS" (the reply to the first report, 1.3: the shorter time_s of the seed-0 L-BFGS runs,
# per weight), the configurations chosen for the CPU; after every network job (afterany). One at a time on
# a whole CPU node. Upper bound (all {adam_max} on the CPU) {e / 3600:.2f} h.
# Submit: through scripts/cluster/package6_item6/submit_{stage}.sh
''', body(lines, record='adam_cpu'))


def adam_gpu_job(groups=None, stage=STAGE, gate=None, repeat=True, pin=False, retries=0, overrides=False):
    """Both processes go through every problem and weight, process i taking part i/2 of each; process 1 then
    runs S5's Levenberg-Marquardt repeat (``repeat``; the seed-0 stage only). ``groups``, ``gate`` (the gate's
    problem and weight, ``J.ADAM_GATE``) and ``pin``: the gravity stage's own. ``overrides``: only the runs an
    advisor's ruling moved to the A100 (``J.override_runs``, from the frozen choices; stage p6o), and the
    walltime for those."""
    groups, gate = groups or GROUPS, gate or J.ADAM_GATE
    adam_max = (sum(len(J.override_runs(b, w, 'cuda')) for b, w in groups) if overrides
                else len(groups) * len(J.LARGE))
    sel = ' --from-overrides' if overrides else ''
    per = -(-adam_max // 2)
    e = SOLO_GATE_S + retries * RETRY_S + process_s(per + int(repeat)) + len(groups) * WARMUP_S
    procs = ''
    for i in (0, 1):
        loop = ''.join(f'  until_end {pin_prefix(i, pin)}python {JOBS_PY} {REQ} adam-large --bench {b} --weight {w} '
                       f'--device cuda --part {i}/2{sel} {NET}\n' for b, w in groups)
        if i == 1 and repeat:
            loop += f'  until_end {pin_prefix(i, pin)}python {JOBS_PY} {REQ} repeat --device cuda {NET}\n'
        procs += f'( export CUDA_VISIBLE_DEVICES={pin_cvd(i, pin)}\n{loop}) & pids+=($!)\n'
    b, w = gate
    benches = sorted({g[0] for g in groups})
    bench_opt = '' if groups == GROUPS else f' --bench {" ".join(benches)}'
    if repeat:
        alone = f'''    ( export CUDA_VISIBLE_DEVICES=0
      until_end python {JOBS_PY} {REQ} repeat --device cuda {NET} )
    echo "ADAM-GPU DONE (no run chosen for the A100; the repeat only)"
'''
    else:
        alone = '    echo "ADAM-GPU DONE (no run chosen for the A100)"\n'
    then = "; then S5's repeat of the Levenberg-Marquardt" if repeat else ''
    only = 'it runs only the repeat, alone' if repeat else 'it stops'
    count = (f'list --stage adam-override --device cuda{bench_opt or " --bench " + " ".join(benches)}' if overrides
             else f'list --stage adam-large --device cuda --out "$PKG"{bench_opt}')
    head = (f'''# Package 6, item 6 (8.4), seed 0: Adam then L-BFGS at the large configurations an advisor's ruling moved
# to the A100 after seed 0 had run on the rule's device (the frozen device choices' overrides; 8.4: "Seeds 0
# to 2, on the device chosen for L-BFGS"), on a whole two-A100 node behind its own pairing gate, the runs
# split over its two pinned processes. With no such run it stops. Upper bound ({adam_max} run(s)) {e / 3600:.2f} h.
''' if overrides else f'''# Package 6, item 6 (8.4), seed 0: Adam then L-BFGS at P = 2,500 and on the deep network, the
# configurations chosen for the A100 (see adam-cpu), two at a time on a whole two-A100 node behind its own
# pairing gate{then}. After every network job (afterany). With no
# configuration chosen for the A100 {only}. Upper bound (all {adam_max} here) {e / 3600:.2f} h.
''')
    return ('adam-gpu', 'gpu-pair', walltime(e), e, adam_max + int(repeat), head + f'''# Submit: through scripts/cluster/package6_item6/submit_{stage}.sh
''', body(f'''n=$(python {JOBS_PY} {count})
echo "Adam then L-BFGS runs chosen for the A100: $n"
if [[ "$n" == 0 ]]; then
{alone}    exit 0
fi
''' + pair_lines(b, w, J.ADAM_GATE_ITEM, pin=pin, retries=retries) + f'pids=()\n{procs}' + WAIT_ALL.format(what='THE ADAM-LARGE PAIR'),
        THREADS24, 'adam_gpu'))


def repeat_cpu_job():
    n = len(J.repeat_runs('cpu')) + 2
    e = process_s(n) + WARMUP_S
    return ('repeat-cpu', 'timed-cpu', walltime(e), e, n, f'''# Package 6, item 6, check K5's S5 (repeatability): viscous Buckley-Leverett, P = 64, seed 0, nominal weight,
# each CPU method a second time, and the LiL trf and LiL-N runs at P = 64, into results/.../repeat. After
# the jobs that make the first runs (afterany). Upper bound {e / 3600:.2f} h.
# Submit: through scripts/cluster/package6_item6/submit_p6s.sh
''', body(f'until_end python {JOBS_PY} {REQ} repeat --device cpu {NET}\n', record='repeat_cpu'))


PREFLIGHT_BODY = f'''python -c "import numpy, scipy, torch; print('numpy', numpy.__version__, 'scipy', scipy.__version__, 'torch', torch.__version__)"
# Every input the jobs read (fail now, not later), the OpenMP library, the test suite, then K1 for the
# networks and K5's S3 (Section 9: before any job of item 6). Every other job waits for this one (afterok).
''' + _inputs_check(INPUTS) + OPENMP_CHECK + '''python experiments/p4_checks.py provenance --out "$PKG" --name preflight
python -m pytest tests/ -q $(printf -- '--ignore=%s ' $LILQ_COMPONENT_A_TESTS)
python experiments/p6_checks.py k1n --out "$PKG"
python experiments/p6_6_jobs.py s3 --out "$PKG"
echo "PREFLIGHT OK"
'''

REPORT_BODY = f'''python experiments/p4_checks.py provenance --out "$PKG" --name report
# Each step under its own time limit, so that a stall cannot cost the tarball. The measures of 8.6 (the
# error in the norm of X, the validation residual), exits.csv and the tables are made at the assembly on
# the laptop, from the saved exit states.
timeout 5m python {JOBS_PY} pairing --out "$PKG" || echo "PAIRING FAILED OR STOPPED (exit $?)"
timeout 15m python scripts/cluster/package2/stage_report.py --stage {STAGE} --results "$RESULTS" \\
    || echo "REPORT FAILED OR STOPPED (exit $?)"
'''

PREFLIGHT_S, REPORT_S = 2700, 1800


def jobs():
    js = {'p6s_preflight.slurm': ('preflight', 'cpu', walltime(PREFLIGHT_S), PREFLIGHT_S, 0, '''# Package 6, item 6, the seed-0 stage: the preflight. The first job of stage p6s: env.sh locks
# results/package6_item6_seed0 to this commit here. The inputs, the OpenMP library, the test suite, K1 for
# the networks and S3. Every other job of the stage waits for it.
# Submit: through scripts/cluster/package6_item6/submit_p6s.sh
''', PREFLIGHT_BODY)}
    for bench in J.STAGE_BENCHES:
        js[f'p6s_lil_{bench}.slurm'] = lil_job(bench)
    for bench, weight in GROUPS:
        js[f'p6s_cpu_{bench}_{weight}.slurm'] = cpu_job(bench, weight)
    for bench, weight in GROUPS:
        js[f'p6s_gpu_{bench}_{weight}.slurm'] = gpu_job(bench, weight)
    js['p6s_repeat_cpu.slurm'] = repeat_cpu_job()
    js['p6s_adam_cpu.slurm'] = adam_cpu_job()
    js['p6s_adam_gpu.slurm'] = adam_gpu_job()
    js['p6s_report.slurm'] = ('report', 'cpu', walltime(REPORT_S), REPORT_S, 0, '''# Package 6, item 6, the seed-0 stage: after the jobs (afterany). The pairing check, then sacct,
# su_per_job.csv and results/package6_item6_seed0.tar.gz (scripts/cluster/package2/stage_report.py).
# Submit: through scripts/cluster/package6_item6/submit_p6s.sh
''', REPORT_BODY)
    return js


def su_requested(js):
    return sum(RATE[cls] * hours(wall) for _, cls, wall, *_ in js.values())


def su_upper(js):
    """Every run to the safeguard. The two Adam-large jobs together hold ADAM_MAX runs: the larger of the
    two (all on the A100) plus the other's start."""
    total = 0.0
    for name, (short, cls, wall, e, *_) in js.items():
        if short == 'adam-cpu':
            continue                                   # counted inside adam-gpu's (the dearer device)
        total += RATE[cls] * e / 3600
    return total


def render(name, js, stage=STAGE):
    short, cls, wall, _, _, header, text = js[name]
    text = text.replace('__WALL_S__', str(wall_s(wall)))
    return (HEAD + header + f'# lilq-resources: {cls}   (applied by scripts/cluster/sbatch.sh from the cluster profile)\n'
            f'#SBATCH --job-name=lilq-{stage}-{short}\n#SBATCH --time={wall}\n' + TAIL + text)


def submit_script(js):
    req, up = su_requested(js), su_upper(js)
    names = [n[:-6] for n in js]
    lil = [n for n in names if n.startswith('p6s_lil_')]
    nets = [n for n in names if n.startswith(('p6s_cpu_', 'p6s_gpu_'))]
    return f'''#!/bin/bash
# Package 6 on Grace, item 6, the seed-0 stage (the advisor's instructions of 7 December 2026, Section 10,
# step 4: the LiL runs, then seed 0 of every network configuration at both weights with the trf
# cross-check; the gravity case apart): GENERATED by _generate_jobs.py, do not edit. Into
# results/package6_item6_seed0, locked to one commit; the FY2027 account (the advisor's reply to the first
# report, Section 2):
#   p6s_preflight (cpu: the inputs, the OpenMP library, the test suite, K1 for the networks, S3)
#   -> each waiting for the preflight (afterok): {', '.join(lil + nets)}
#      -> p6s_repeat_cpu, p6s_adam_cpu, p6s_adam_gpu (afterany: every network job): S5's repeats, Adam then
#         L-BFGS at the large sizes on the device chosen for L-BFGS
#   -> p6s_report (afterany): the pairing check, sacct, su_per_job.csv and results/package6_item6_seed0.tar.gz.
# {len(js)} jobs: {req:,.0f} SU requested (walltime x rate); {up:,.0f} SU if every run reaches the 1,200 s
# safeguard. The advisor's projection for the seed-0 stage: at most about 6,000 SU.
# Run from a login node:
#   DRY_RUN=1 bash scripts/cluster/package6_item6/submit_p6s.sh     (checks every job; submits nothing)
#   bash scripts/cluster/package6_item6/submit_p6s.sh
LILQ_WAVE={STAGE}
source "$(dirname "$0")/../submit_lib.sh"
P=$S/package6_item6
confirm_balance "{req:,.0f} SU requested, at most {up:,.0f} expected ({len(js)} jobs; the advisor's projection at most about 6,000)"

submit pre $P/p6s_preflight.slurm
nets=""
for job in {' '.join(lil + nets)}; do
    submit j $P/$job.slurm --dependency=afterok:$pre      # not "id": submit() has a local of that name
    nets="$nets:$j"
done
after="--dependency=afterok:$pre,afterany$nets"
submit rcpu $P/p6s_repeat_cpu.slurm $after
submit acpu $P/p6s_adam_cpu.slurm $after
submit agpu $P/p6s_adam_gpu.slurm $after
submit rep  $P/p6s_report.slurm --dependency=afterany$nets:$rcpu:$acpu:$agpu
[[ "$DRY_RUN" == 1 ]] || echo "Item 6's seed-0 stage submitted. When the report has run (squeue -u \\$USER), download results/package6_item6_seed0.tar.gz."
'''


RESUBMIT_STAGES = ('p6r1', 'p6r2', 'p6h', 'p6q1', 'p6q2')
SECOND_ACCOUNT_STAGES = ('p6r2', 'p6q2')


def resubmit_script():
    """``resubmit_job.sh <job>``: one network job of the remaining seeds or the one-hidden-layer set again (one
    that stopped, e.g. at its pairing gate after every attempt), then a new report of its stage after it
    (afterany). The same shell checks as the stage's submit script; the second account's for p6r2 and p6q2. A
    resubmitted job skips the runs that finished. The gravity stage is not covered: its Adam-large jobs
    depend on its network jobs."""
    stages = '|'.join(RESUBMIT_STAGES)
    indent = lambda t: ''.join('    ' + l + '\n' if l else '\n' for l in t.splitlines())
    return f'''#!/bin/bash
# Package 6 on Grace, item 6: resubmit ONE network job of stage {", ".join(RESUBMIT_STAGES)} (one that stopped,
# e.g. at its pairing gate after every attempt), then a new report of its stage after it (afterany).
# GENERATED by _generate_jobs.py, do not edit. The job skips the runs that finished. From the stage's run
# folder, in the shell of the stage's environment step, with LILQ_ACCOUNT set:
#   DRY_RUN=1 bash scripts/cluster/package6_item6/resubmit_job.sh <job>.slurm   (checks; submits nothing)
#   bash scripts/cluster/package6_item6/resubmit_job.sh <job>.slurm
job=$(basename "${{1:-}}")
[[ "$job" =~ ^({stages})_(cpu|gpu|lilq)(_.*)?\\.slurm$ && -f "$(dirname "$0")/$job" ]] \\
    || {{ echo "STOPPING: give one network job of stage {", ".join(RESUBMIT_STAGES)} (e.g. p6r2_gpu_pb_lil_1of1.slurm), not '${{1:-}}'" >&2; exit 1; }}
stage=${{BASH_REMATCH[1]}}
LILQ_WAVE=$stage
source "$(dirname "$0")/../submit_lib.sh"
P=$S/package6_item6
if [[ " {' '.join(SECOND_ACCOUNT_STAGES)} " == *" $stage "* ]]; then
{indent(home_guard('$stage', second=True))}else
{indent(home_guard('$stage'))}fi
confirm_balance "the job $job again, then a new report of stage $stage"
submit j $P/$job
submit rep $P/${{stage}}_report.slurm --dependency=afterany:$j
[[ "$DRY_RUN" == 1 ]] || echo "$job resubmitted, with a new report after it. When the report has run, download results/<stage folder>.tar.gz as before."
'''


def main():
    js = jobs()
    for name in js:
        (HERE / name).write_bytes(render(name, js).encode())
    (HERE / 'submit_p6s.sh').write_bytes(submit_script(js).encode())
    (HERE / 'resubmit_job.sh').write_bytes(resubmit_script().encode())


if __name__ == '__main__':
    main()
