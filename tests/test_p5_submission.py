"""Package 5's submission (items 1, 2 and 4): the job scripts (as generated, LF), their classes and
the SU plan, the inputs the preflight checks, the p5 stage in the cluster scripts and the report,
and the submission script (bash): every job once, in order, with its dependencies, and the dry run."""

import importlib.util
import os
import re
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
P5 = REPO / 'scripts' / 'cluster' / 'package5'
SUBMIT = P5 / 'submit_p5.sh'
RETIME = P5 / 'submit_p5_retime.sh'
A2 = P5 / 'submit_p5_a2.sh'
CLASS = {'p5_preflight': ('cpu-mem', '00:30:00'), 'p5_ref_viscous': ('cpu-mem', '02:00:00'),
         'p5_ref_gravity': ('cpu-mem', '02:00:00'), 'p5_item1': ('cpu-mem', '01:15:00'),
         'p5_beltrami': ('cpu-mem', '03:00:00'), 'p5_timed': ('timed-cpu', '01:00:00'),
         'p5_item4': ('cpu-mem', '02:30:00'), 'p5_report': ('cpu', '00:30:00')}
AFTER_PREFLIGHT = {'p5_ref_viscous', 'p5_ref_gravity', 'p5_beltrami', 'p5_timed', 'p5_item4'}
RATE = {'cpu': 24, 'cpu-mem': 24, 'timed-cpu': 48}        # SU per hour on Grace (cpu-mem: checked by the preflight)
REQUESTED = 330


def _module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _hours(wall):
    h, m, s = map(int, wall.split(':'))
    return h + m / 60 + s / 3600


def _text(name):
    return (P5 / f'{name}.slurm').read_text()


def test_job_scripts_their_classes_and_the_su_plan():
    assert {p.stem for p in P5.glob('p5_*.slurm')} == set(CLASS) | {'p5_retime', 'p5_a2'}
    for name, (cls, wall) in CLASS.items():
        t = _text(name)
        assert re.search(rf'^# lilq-resources: {cls} ', t, re.M), name
        assert f'#SBATCH --time={wall}\n' in t, name
        assert re.search(r'#SBATCH --job-name=lilq-p5-[a-z0-9-]+\n', t), name     # the report finds the logs by it
        assert 'source scripts/cluster/env.sh\nset -euo pipefail\n' in t, name
    requested = sum(RATE[c] * _hours(w) for c, w in CLASS.values())
    assert requested == pytest.approx(REQUESTED)
    assert f'{REQUESTED} SU requested' in SUBMIT.read_text()


def test_job_scripts_are_as_generated_and_lf(tmp_path):
    gen = _module('p5_generate_jobs', P5 / '_generate_jobs.py')
    gen.HERE = tmp_path
    gen.main()
    for p in tmp_path.glob('*.slurm'):
        assert p.read_bytes() == (P5 / p.name).read_bytes(), p.name
    for p in P5.iterdir():
        assert not p.is_file() or b'\r' not in p.read_bytes(), p.name                              # bash on the cluster


def test_every_run_is_in_a_job_and_every_input_is_checked():
    text = {name: _text(name) for name in CLASS}
    everything = ''.join(text.values())
    # item 1: both references with the advisor's sizes and the fallback choice, the six families, Beltrami
    for case in ('viscous', 'gravity'):
        t = text[f'p5_ref_{case}']
        assert 'ref 40m 80\n' in t and 'ref 60m 88\n' in t
        assert f'ref-ok --case {case} --p-ref 80 ' in t and f'choose --case {case} --p-ref 88 ' in t
    assert 'for family in bratu burgers bl_cheb_viscous bl_cheb_gravity bl_sine_viscous bl_sine_gravity; do' in \
        text['p5_item1'] and 'p5_1_weights.py runs --only "$family"' in text['p5_item1']
    assert 'for size in B1 B2; do\n    for lam in 1e3 1e4 1e6; do' in text['p5_beltrami']
    assert '--lambda-bc "$lam" --lambda-ic "$lam"' in text['p5_beltrami'] and '--tag "_lam$lam"' in text['p5_beltrami']
    assert '--level 1 ' in text['p5_beltrami'] and '--pin-scale' not in text['p5_beltrami']      # pin_scale 1
    # item 2 and the 4a timings on the whole node
    assert 'p5_2_nlls.py run --out "$PKG" --reference-dir "$RESULTS/package2_stage1/reference" --points data/package4' in \
        text['p5_timed']
    assert 'p5_4_pb.py time --out "$PKG" --points data/package5' in text['p5_timed']
    assert 'p4_checks.py provenance --out "$PKG" --name timed' in text['p5_timed']
    # item 4: each seed's 4a and 2c, 4b up to 800 and at 1,600 by sigma, delta_P of every space
    t = text['p5_item4']
    for seed in (0, 1, 2):
        assert f'lilq --seeds {seed} ' in t and f'under --seeds {seed} ' in t
    assert 'rf --P 100 200 400 800 ' in t and 'for sigma in 2 4 8; do' in t and 'rf --P 1600 --sigma "$sigma"' in t
    assert 'delta --which p4 4a ' in t and 'delta --which 4b ' in t
    assert t.count('& pids+=($!)') == 4 and 'export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4' in t
    # the report: every summary, then the tarball
    rep = text['p5_report']
    for driver in ('p5_1_weights.py', 'p3_1_beltrami_certified.py', 'p5_2_nlls.py', 'p5_4_pb.py'):
        assert f'{driver} summarize ' in rep
    assert 'stage_report.py --stage p5' in rep
    # every input a job reads is checked by the preflight, and is in the bundle where shipped
    pre = text['p5_preflight']
    assert 'MISSING INPUT' in pre and 'pytest' in pre and 'compare-points' in pre
    for job, tt in text.items():
        for path in re.findall(r'"\$RESULTS/([^"]+)"', tt):
            assert path in pre, (job, path)
    for k in (4, 5):
        for seed in (0, 1, 2):
            assert f'data/package{k}/halton_seed{seed}.npz' in pre
            assert (REPO / 'data' / f'package{k}' / f'halton_seed{seed}.npz').exists()
    assert everything.count('python scripts/cluster/package2/stage_report.py') == 1


def test_p5_is_a_stage_of_the_cluster_scripts():
    cluster = REPO / 'scripts' / 'cluster'
    assert 'p5)   export PKG="$RESULTS/package5"' in (cluster / 'env.sh').read_text()
    sb = (cluster / 'sbatch.sh').read_text()
    assert '|p3|p4|p5|p5t|p5a|p5c|p5g|p5o|p5r|p5k|p5e|a3e|a3f|p6|p6s|p6r1|p6r2|p6a|p6h|p6g|p6q1|p6q2|p6x|p6o)$' in sb
    assert 'cpu-mem)' in sb and '--cpus-per-task=24 --mem=96G' in sb
    assert 'LILQ_WAVE" == p5' in (cluster / 'submit_lib.sh').read_text()
    assert _module('stage_report', cluster / 'package2' / 'stage_report.py').STAGES['p5'] == 'package5'


def test_stage_report_packs_package5(tmp_path, monkeypatch):
    sr = _module('stage_report', REPO / 'scripts' / 'cluster' / 'package2' / 'stage_report.py')
    pkg = tmp_path / 'results' / 'package5' / 'P5_1_weights'
    pkg.mkdir(parents=True)
    (pkg / 'terminal.csv').write_text('family\n')
    logs = tmp_path / 'logs'
    logs.mkdir()
    for name in ('lilq-p5-timed.501.out', 'lilq-p5-report.599.out', 'lilq-p4-item1.401.out'):
        (logs / name).write_text('log\n')
    monkeypatch.setenv('SLURM_JOB_ID', '599')
    monkeypatch.delenv('CLUSTER', raising=False)
    tar_path = sr.report('p5', tmp_path / 'results', logs_dir=logs, sacct=False)
    assert tar_path.name == 'package5.tar.gz'
    with tarfile.open(tar_path) as tar:
        names = set(tar.getnames())
    assert {'package5/P5_1_weights/terminal.csv', 'package5/slurm_logs/lilq-p5-timed.501.out'} <= names
    assert not any('report.599' in n or 'p4' in n for n in names)


# ---------------------------------------------------------------- the submission script (bash)

def _fake_cluster(tmp_path, dry):
    """sbatch (as Package 4's tests) and a `python` that is this one."""
    bin_ = tmp_path / 'bin'
    bin_.mkdir()
    if dry:
        (bin_ / 'sbatch').write_text('#!/bin/bash\nfor a in "$@"; do [[ "$a" == --test-only ]] && { echo "$*" >> '
                                     '"$(dirname "$0")/log"; echo "sbatch: Job 1 to start at soon" >&2; exit 0; }; done\nexit 1\n')
    else:
        (bin_ / 'sbatch').write_text('#!/bin/bash\nn=$(cat "$(dirname "$0")/n" 2>/dev/null || echo 100); '
                                     'echo $((n+1)) > "$(dirname "$0")/n"\necho "$*" >> "$(dirname "$0")/log"; echo $((n+1))\n')
    (bin_ / 'python').write_text(f'#!/bin/bash\nexec "{sys.executable}" "$@"\n')
    for p in bin_.iterdir():
        p.chmod(0o755)
    env = dict(os.environ, PATH=f"{bin_}:{os.environ['PATH']}", LILQ_ACCOUNT='000000000000', YES='1',
               LILQ_RESULTS=str(tmp_path / 'results'), **({'DRY_RUN': '1'} if dry else {}))
    env.pop('CLUSTER', None)
    return env, bin_ / 'log'


def _job(line):
    return re.search(r'(p5[a-z]?_[A-Za-z0-9_]+)\.slurm', line).group(1)


@pytest.mark.skipif(os.name == 'nt', reason='runs the bash submission script')
def test_dry_run_checks_all_8_jobs_and_submits_nothing(tmp_path):
    env, log = _fake_cluster(tmp_path, True)
    out = subprocess.run(['bash', str(SUBMIT)], env=env, capture_output=True, text=True)
    assert out.returncode == 0 and 'DRY RUN OK' in out.stdout, out.stdout + out.stderr
    assert 'Package 5, items 1, 2 and 4 (results/package5)' in out.stdout and f'{REQUESTED} SU requested' in out.stdout
    lines = log.read_text().splitlines()
    assert len(lines) == 8 and all('--account=000000000000' in l and '--test-only' in l for l in lines)
    assert not any('--dependency' in l for l in lines)
    for l in lines:
        cls = CLASS[_job(l)][0]
        assert ('--exclusive' in l) == (cls == 'timed-cpu'), l
        assert ('--mem=96G' in l) == (cls == 'cpu-mem'), l


@pytest.mark.skipif(os.name == 'nt', reason='runs the bash submission script')
def test_submission_chains_the_jobs(tmp_path):
    env, log = _fake_cluster(tmp_path, False)
    out = subprocess.run(['bash', str(SUBMIT)], env=env, capture_output=True, text=True)
    assert out.returncode == 0, out.stdout + out.stderr
    lines = log.read_text().splitlines()
    assert len(lines) == 8
    ids = {_job(l): 101 + i for i, l in enumerate(lines)}
    assert set(ids) == set(CLASS)
    by_job = {_job(l): l for l in lines}
    assert '--dependency' not in lines[0] and _job(lines[0]) == 'p5_preflight'
    for job in AFTER_PREFLIGHT:
        assert f"--dependency=afterok:{ids['p5_preflight']} " in by_job[job], job
    assert (f"--dependency=afterok:{ids['p5_preflight']},afterany:{ids['p5_ref_viscous']}:{ids['p5_ref_gravity']} "
            in by_job['p5_item1'])
    rep = by_job['p5_report']
    assert _job(lines[-1]) == 'p5_report' and 'afterany' in rep
    assert all(f':{ids[j]}' in rep for j in AFTER_PREFLIGHT | {'p5_item1'})
    assert f":{ids['p5_preflight']}" not in rep


@pytest.mark.skipif(os.name == 'nt', reason='runs the bash job script')
def test_the_reference_falls_back_when_p88_hits_its_limit(tmp_path):
    """p5_ref_viscous with a stand-in `python`: p = 80 stops by the rule, p = 88 is stopped at its
    limit (timeout's exit 124), so `choose` runs (and decides) and the job goes on."""
    t = _text('p5_ref_viscous')
    body = t.split('set -euo pipefail\n', 1)[1]
    bin_ = tmp_path / 'bin'
    bin_.mkdir()
    (bin_ / 'python').write_text('#!/bin/bash\necho "python $*" >> "$LOG"\n'
                                 'case "$*" in *"reference --case viscous --p-ref 88"*) exit 124;; esac\nexit 0\n')
    (bin_ / 'python').chmod(0o755)
    env = dict(os.environ, PATH=f"{bin_}:{os.environ['PATH']}", LOG=str(tmp_path / 'log'), PKG='pkg', RESULTS='res')
    out = subprocess.run(['bash', '-c', 'set -euo pipefail\n' + body], env=env, capture_output=True, text=True,
                         timeout=30)
    assert out.returncode == 0, out.stdout + out.stderr
    assert 'REFERENCE viscous p = 88: STOPPED OR FAILED (exit 124)' in out.stdout
    calls = (tmp_path / 'log').read_text().splitlines()
    assert [c.split()[2] for c in calls] == ['reference', 'ref-ok', 'reference', 'choose']


@pytest.mark.skipif(os.name == 'nt', reason='runs the bash job script')
def test_the_preflight_stops_if_cpu_mem_is_billed_above_24(tmp_path):
    t = _text('p5_preflight')
    lines = t.split('set -euo pipefail\n', 1)[1].splitlines()
    guard = '\n'.join(l for l in lines if 'billing' in l)
    bin_ = tmp_path / 'bin'
    bin_.mkdir()
    for billing, ok in (('24', True), ('30', False)):
        (bin_ / 'scontrol').write_text(f'#!/bin/bash\necho "TRES=cpu=24,mem=96G,node=1,billing={billing}"\n')
        (bin_ / 'scontrol').chmod(0o755)
        env = dict(os.environ, PATH=f"{bin_}:{os.environ['PATH']}", SLURM_JOB_ID='1')
        out = subprocess.run(['bash', '-c', 'set -euo pipefail\n' + guard + '\necho PASSED'], env=env,
                             capture_output=True, text=True, timeout=30)
        assert ('PASSED' in out.stdout) == ok, out.stdout + out.stderr
        assert ok or 'NOT 24: STOPPING' in out.stdout


# ---------------------------------------------------------------- the re-time (stage p5t)

def test_the_retime_job_runs_the_one_run_on_a_whole_node():
    t = _text('p5_retime')
    assert re.search(r'^# lilq-resources: timed-cpu ', t, re.M) and '#SBATCH --time=00:15:00\n' in t
    assert '#SBATCH --job-name=lilq-p5t-retime\n' in t
    body = t.split('source scripts/cluster/env.sh\nset -euo pipefail\n', 1)[1]
    runs = [l for l in body.splitlines() if l.startswith('python ')]
    assert runs == ['python experiments/p4_checks.py provenance --out "$PKG" --name timed',
                    'python experiments/p5_2_nlls.py run --out "$PKG" --reference-dir '
                    '"$RESULTS/package2_stage1/reference" --points data/package4 --problem burgers --p 10 '
                    '--solver lbfgs',
                    'python scripts/cluster/package2/stage_report.py --stage p5t --results "$RESULTS"']
    assert 48 * _hours('00:15:00') == 12 and '12 SU requested' in RETIME.read_text()
    cluster = REPO / 'scripts' / 'cluster'
    assert 'p5t)  export PKG="$RESULTS/package5_retime"' in (cluster / 'env.sh').read_text()
    assert _module('stage_report', cluster / 'package2' / 'stage_report.py').STAGES['p5t'] == 'package5_retime'


@pytest.mark.skipif(os.name == 'nt', reason='runs the bash submission script')
def test_the_retime_dry_run_checks_its_one_job(tmp_path):
    env, log = _fake_cluster(tmp_path, True)
    out = subprocess.run(['bash', str(RETIME)], env=env, capture_output=True, text=True)
    assert out.returncode == 0 and 'DRY RUN OK' in out.stdout, out.stdout + out.stderr
    assert 'results/package5_retime' in out.stdout and '12 SU requested' in out.stdout
    lines = log.read_text().splitlines()
    assert len(lines) == 1 and _job(lines[0]) == 'p5_retime'
    assert '--exclusive' in lines[0] and '--test-only' in lines[0] and '--dependency' not in lines[0]


@pytest.mark.skipif(os.name == 'nt', reason='runs the bash submission script')
def test_the_retime_submits_its_one_job(tmp_path):
    env, log = _fake_cluster(tmp_path, False)
    out = subprocess.run(['bash', str(RETIME)], env=env, capture_output=True, text=True)
    assert out.returncode == 0, out.stdout + out.stderr
    lines = log.read_text().splitlines()
    assert len(lines) == 1 and _job(lines[0]) == 'p5_retime' and '--account=000000000000' in lines[0]


# ---------------------------------------------------------------- Addendum 2 (stage p5a)

def test_the_a2_job_runs_parts_a_to_c_at_4_threads_and_d_at_24():
    t = _text('p5_a2')
    assert re.search(r'^# lilq-resources: cpu-mem ', t, re.M) and '#SBATCH --time=01:00:00\n' in t
    assert '#SBATCH --job-name=lilq-p5a-a2\n' in t
    body = t.split('source scripts/cluster/env.sh\nset -euo pipefail\n', 1)[1]
    four, d = body.index('export OMP_NUM_THREADS=4 '), body.index('export OMP_NUM_THREADS=24 ')
    a2 = 'python experiments/p5_a2_plateau.py '
    before = [l for l in body[four:d].splitlines() if a2 in l]
    assert len(before) == 6 and all(l.endswith('& pids+=($!)') for l in before)
    parts = [re.search(r'run --part ([A-D])(?: --space (\w+))?', l) for l in before[:5]]
    assert [(m.group(1), m.group(2)) for m in parts] == [('A', 'cheb'), ('A', 'sine'), ('B', 'cheb'), ('B', 'sine'), ('C', None)]
    assert a2 + 'k1 ' in before[5]
    after = [l for l in body[d:].splitlines() if l.startswith(('until_end python', 'python'))]
    assert after[0] == 'until_end ' + a2 + 'run --part D "${A2[@]}"'
    assert after[1].startswith(a2 + 'summarize ') and 'P2_9_bases/bl_gravity_paper_P1024_ic' in after[1]
    assert after[2] == 'python scripts/cluster/package2/stage_report.py --stage p5a --results "$RESULTS"'
    # every input is checked before anything runs
    for f in ('bl_fd_ref_gravity_nu0.05.npz', 'bl_fd_ref_gravity_nu0.02.npz', 'chosen_gravity.json',
              'gravity_p88/beta_reference.npy', 'bl_sine_gravity/P1024_lam10000/errors_by_iterate.csv'):
        assert f in body[:four], f
    assert 24 * _hours('01:00:00') == 24 and '24 SU requested' in A2.read_text()
    cluster = REPO / 'scripts' / 'cluster'
    assert 'p5a)  export PKG="$RESULTS/package5_a2"' in (cluster / 'env.sh').read_text()
    assert _module('stage_report', cluster / 'package2' / 'stage_report.py').STAGES['p5a'] == 'package5_a2'
    assert 'LILQ_WAVE" == p5a' in (cluster / 'submit_lib.sh').read_text()


def test_the_a2_job_covers_the_18_runs():
    import experiments.p5_a2_plateau as a2
    groups = [('A', 'cheb'), ('A', 'sine'), ('B', 'cheb'), ('B', 'sine'), ('C', None), ('D', None)]
    covered = [a2.run_name(*r) for r in a2.runs() for p, s in groups if r[0] == p and (s is None or r[1] == s)]
    assert sorted(covered) == sorted(a2.run_name(*r) for r in a2.runs())


@pytest.mark.skipif(os.name == 'nt', reason='runs the bash submission script')
def test_the_a2_dry_run_checks_its_one_job(tmp_path):
    env, log = _fake_cluster(tmp_path, True)
    out = subprocess.run(['bash', str(A2)], env=env, capture_output=True, text=True)
    assert out.returncode == 0 and 'DRY RUN OK' in out.stdout, out.stdout + out.stderr
    assert 'results/package5_a2' in out.stdout and '24 SU requested' in out.stdout
    lines = log.read_text().splitlines()
    assert len(lines) == 1 and _job(lines[0]) == 'p5_a2'
    assert '--cpus-per-task=24 --mem=96G' in lines[0] and '--test-only' in lines[0]


@pytest.mark.skipif(os.name == 'nt', reason='runs the bash submission script')
def test_the_a2_submits_its_one_job(tmp_path):
    env, log = _fake_cluster(tmp_path, False)
    out = subprocess.run(['bash', str(A2)], env=env, capture_output=True, text=True)
    assert out.returncode == 0, out.stdout + out.stderr
    lines = log.read_text().splitlines()
    assert len(lines) == 1 and _job(lines[0]) == 'p5_a2' and '--account=000000000000' in lines[0]


# ---------------------------------------------------------------- item 3 (stages p5c and p5g)

CPU3 = P5 / 'submit_p5_item3_cpu.sh'
GPU3 = P5 / 'submit_p5_item3_gpu.sh'
CPU3_JOBS = {'p5c_preflight', 'p5c_protocol', 'p5c_bratu', 'p5c_burgers_a', 'p5c_burgers_b', 'p5c_bl_a', 'p5c_bl_b',
             'p5c_report'}
GPU3_JOBS = {'p5g_preflight', 'p5g_bratu', 'p5g_burgers', 'p5g_bl', 'p5g_report'}
RERUN3 = P5 / 'submit_p5_item3_rerun.sh'
RERUN3_JOBS = {'p5r_preflight', 'p5r_checks', 'p5r_bratu', 'p5r_burgers_a', 'p5r_burgers_b', 'p5r_bl_a', 'p5r_bl_b',
               'p5r_report'}
STAGE3 = {'p5c': (CPU3, CPU3_JOBS), 'p5g': (GPU3, GPU3_JOBS), 'p5r': (RERUN3, RERUN3_JOBS)}
RATE3 = {'cpu': 24, 'timed-cpu': 48, 'shared-gpu': 80, 'gpu-pair': 192}    # SU per hour on Grace


def _gen():
    return _module('p5_generate_jobs', P5 / '_generate_jobs.py')


def _body(name):
    return _text(name).split('source scripts/cluster/env.sh\nset -euo pipefail\n', 1)[1]


def _calls(name, driver):
    """(the driver's arguments, the CUDA device or None) of each call of a driver in a job."""
    out, device = [], None
    for line in _body(name).replace('\\\n', ' ').splitlines():
        m = re.search(r'CUDA_VISIBLE_DEVICES=(\d)', line)
        if m:
            device = int(m.group(1))
        if f'python {driver} ' in line:
            out.append((line.split(f'python {driver} ', 1)[1], device))
    return out


def _arg(args, flag):
    """The values after ``flag`` (up to the next option or quoted word)."""
    words = args.split()
    if flag not in words:
        return []
    out = []
    for w in words[words.index(flag) + 1:]:
        if w.startswith(('-', '"${')):
            break
        out.append(w)
    return out


def test_the_generator_has_the_drivers_sizes_methods_and_seeds():
    import experiments.p5_3_lil as lil
    import experiments.p5_3_networks as net
    gen = _gen()
    for bench in gen.BENCHES:
        assert tuple(net.sizes(bench)) == gen.NET_SIZES[bench]
        assert tuple(lil.SIZES[bench]) == gen.LIL_SIZES[bench]
        runs = [(P, m, s) for P in net.sizes(bench) for m in net.METHODS for s in net.SEEDS]
        assert gen.net_runs(bench) == runs
        for i, n in ((0, 1), (0, 2), (1, 2)):
            assert gen.part(runs, i, n) == net.part_of(runs, f'{i}/{n}')
    assert gen.NET_METHODS == net.METHODS and gen.NET_SEEDS == net.SEEDS


@pytest.mark.parametrize('stage', ['p5c', 'p5g', 'p5r'])
def test_every_budget_run_is_in_one_job_and_every_process_has_its_own_records(stage):
    import experiments.p5_3_networks as net
    gen = _gen()
    jobs = sorted(p.stem for p in P5.glob(f'{stage}_*.slurm'))
    assert set(jobs) == STAGE3[stage][1]
    device = 'cuda' if stage == 'p5g' else 'cpu'
    nets, lils = {b: [] for b in gen.BENCHES}, {b: [] for b in gen.BENCHES}
    records = {'networks': [], 'lil': []}        # (bench, tag): one warm-up and provenance record each
    for job in jobs:
        loop = re.search(r'^for bench in ([a-z ]+); do$', _body(job), re.M)     # what "$bench" runs over
        over = tuple(loop.group(1).split()) if loop else ()
        for args, _ in _calls(job, 'experiments/p5_3_networks.py'):
            if args.startswith(('pairing ', 'gate ')):
                continue                                  # the comparisons: write checks/*.json only
            bench = _arg(args, '--bench')[0]
            assert f'--device {device}' in args or '"${NET[@]}"' in args
            records['networks'].append((over if bench == '"$bench"' else (bench,), _arg(args, '--tag')[0]))
            if args.startswith('run '):
                nets[bench] += net.part_of(gen.net_runs(bench), _arg(args, '--part')[0])
        for args, _ in _calls(job, 'experiments/p5_3_lil.py'):
            bench = _arg(args, '--bench')[0]
            records['lil'].append((over if bench == '"$bench"' else (bench,), _arg(args, '--tag')[0]))
            if _arg(args, '--methods') == ['lbfgs']:
                lils[bench] += [int(p) for p in _arg(args, '--P')]
            else:
                assert stage == 'p5c' and _arg(args, '--methods') == ['lilq', 'trf', 'square']
    for bench in gen.BENCHES:
        assert sorted(nets[bench]) == sorted(gen.net_runs(bench)), bench          # each run once
        # p5r reruns the network runs only: the CPU set's LiL runs loaded the module's OpenMP library
        assert sorted(lils[bench]) == ([] if stage == 'p5r' else sorted(gen.LIL_SIZES[bench])), bench
    # the protocol and checks loops call each driver once per problem ("$bench", over the job's loop)
    for driver, rec in records.items():
        expanded = [(b2, t) for bs, t in rec for b2 in bs]
        assert all(bs for bs, _ in rec) and len(expanded) == len(set(expanded)), (driver, expanded)
    checked = {b for bs, t in records['networks'] if t == 'cpu-checks' for b in bs}
    assert checked == (set(gen.BENCHES) if stage != 'p5g' else set()), checked     # C2/C4 on every problem
    names = [re.search(r'provenance --out "\$PKG" --name (\S+)', _text(j)) for j in jobs]
    names = [m.group(1) for m in names if m]
    assert len(names) == len(set(names))


def test_the_protocol_job_runs_the_lil_methods_and_c2_c4_on_the_three_problems():
    lil = _calls('p5c_protocol', 'experiments/p5_3_lil.py')
    assert len(lil) == 1 and '"$bench"' in lil[0][0] and '--device cpu' in lil[0][0]
    checks = _calls('p5c_protocol', 'experiments/p5_3_networks.py')
    assert len(checks) == 1 and checks[0][0].startswith('checks ') and '--device cpu' in checks[0][0]
    assert _body('p5c_protocol').count('for bench in bratu burgers bl; do') == 2


def test_the_rerun_checks_job_runs_c2_c4_for_the_networks_only():
    assert _calls('p5r_checks', 'experiments/p5_3_lil.py') == []
    checks = _calls('p5r_checks', 'experiments/p5_3_networks.py')
    assert len(checks) == 2 and all(a.startswith('checks ') and '--device cpu' in a for a, _ in checks)
    body = _body('p5r_checks')
    assert body.count('for bench in bratu burgers; do') == 1
    # Buckley-Leverett NiL-N's pair three times (the advisor's reply of 17 November 2026), and only there
    assert '--bench bl ' in checks[1][0] and _arg(checks[1][0], '--c4-repeats') == ['nil_n=3']
    assert '--c4-repeats' not in checks[0][0] and body.count('--c4-repeats') == 1


@pytest.mark.parametrize('stage', ['p5g', 'p5r'])
def test_every_job_checks_the_openmp_library_before_it_runs_anything(stage):
    """Each driver, imported as its runs import it, must have the GCC module's OpenMP library (as Package 1);
    every driver call stops before its first run otherwise (DECISIONS.md, 17 November 2026)."""
    gen = _gen()
    check = gen.OPENMP_CHECK
    assert "require_openmp('module')" in check and 'for m in p5_3_networks p5_3_lil; do' in check
    for job in sorted(STAGE3[stage][1] - {f'{stage}_report'}):
        body = _body(job)
        assert check in body, job
        first_python = min(i for i in (body.find('python experiments/'), body.find('python -m pytest')) if i >= 0)
        assert body.index(check) < first_python or job.endswith('preflight'), job
        for driver in ('experiments/p5_3_networks.py', 'experiments/p5_3_lil.py'):
            for args, _ in _calls(job, driver):
                if args.startswith(('pairing ', 'gate ')):
                    continue
                assert '--require-openmp module' in args or '"${NET[@]}"' in args, (job, args)
    if stage == 'p5g':
        assert all('--require-openmp module)' in _body(f'p5g_{b}') for b in gen.BENCHES)   # in NET=(...)


def test_the_cpu_set_scripts_stay_as_they_ran():
    """p5c ran at 0f74bdf; its scripts are its record and get no library check."""
    for job in CPU3_JOBS:
        assert 'require_openmp' not in _text(job) and '--require-openmp' not in _text(job), job


def test_the_pair_runs_one_process_per_gpu_and_the_solo_check_on_its_runs_gpu():
    import experiments.p5_3_networks as net
    gen = _gen()
    for bench in gen.BENCHES:
        name = f'p5g_{bench}'
        body = _body(name)
        assert 'export OMP_NUM_THREADS=24 OPENBLAS_NUM_THREADS=24 MKL_NUM_THREADS=24' in body
        assert '[[ "$gpus" == 2 ]]' in body
        calls = _calls(name, 'experiments/p5_3_networks.py')
        solo = [(a, d) for a, d in calls if a.startswith('solo ') and '--gate' not in a]
        gates = [(a, d) for a, d in calls if a.startswith('solo ') and '--gate' in a]
        decide = [a for a, _ in calls if a.startswith('gate ')]
        runs = [(a, d) for a, d in calls if a.startswith('run ')]
        assert len(solo) == 1 and len(runs) == 2 and len(gates) == 2 and len(decide) == 1
        assert body.index('solo --bench') < body.index('pids=()')                    # alone, before the pair
        args, gpu = solo[0]
        key = (int(_arg(args, '--P')[0]), _arg(args, '--method')[0], int(_arg(args, '--seed')[0]))
        assert key == (gen.NET_SIZES[bench][-1], 'nil_n', 0)
        # the pairing gate: the solo's run on both GPUs at once, judged on the solo's GPU, before the pair
        for a, d in gates:
            assert (int(_arg(a, '--P')[0]), _arg(a, '--method')[0], int(_arg(a, '--seed')[0])) == key
            assert _arg(a, '--gate') == [str(d)] and _arg(a, '--tag') == [f'gpu-{bench}-gate{d}']
        assert sorted(d for _, d in gates) == [0, 1]
        g = decide[0]
        assert (int(_arg(g, '--P')[0]), _arg(g, '--method')[0], int(_arg(g, '--seed')[0])) == key
        assert _arg(g, '--gpu') == [str(gpu)] and '--device cuda' in g
        lines = body.splitlines()
        stop = next(i for i, l in enumerate(lines) if 'STOPPING BEFORE THE BUDGET RUNS' in l)
        assert lines[stop].lstrip().startswith('|| {') and 'exit 1' in lines[stop]
        assert body.index('--gate 1') < body.index(' gate --bench') < body.index('run --bench')
        paired = [d for a, d in runs if key in net.part_of(gen.net_runs(bench), _arg(a, '--part')[0])]
        assert paired == [gpu]
        assert {d for _, d in runs} == {0, 1} and all(_arg(a, '--part')[0] == f'{d}/2' for a, d in runs)
        for a, d in _calls(name, 'experiments/p5_3_lil.py'):
            assert _arg(a, '--tag')[0] == f'gpu-{bench}-{d}'


def test_item3_classes_walltimes_and_the_su_requested():
    gen = _gen()
    for jobs, stage, script in ((gen.cpu_jobs(), 'p5c', CPU3), (gen.gpu_jobs(), 'p5g', GPU3),
                                (gen.rerun_jobs(), 'p5r', RERUN3)):
        requested = 0
        for name, (short, cls, wall, _, _) in jobs.items():
            t = (P5 / name).read_text()
            assert re.search(rf'^# lilq-resources: {cls} ', t, re.M) and f'#SBATCH --time={wall}\n' in t, name
            assert f'#SBATCH --job-name=lilq-{stage}-{short}\n' in t
            requested += RATE3[cls] * _hours(wall)
        assert f'{round(requested):,} SU requested' in script.read_text(), (stage, requested)
    # the budget jobs' walltimes cover their runs: each run's 600 s, its error log and a fixed part
    assert gen.run_wall_s('bratu', 'lm') == 600 * 1.22 + gen.FIXED_S
    assert gen.run_wall_s('bl', 'nil_n') == gen.run_wall_s('bl', 'lbfgs') == 600 * 1.02 + gen.FIXED_S
    for job in gen.CPU_SPLIT:
        wall = gen.cpu_jobs()[f'p5c_{job.replace("-", "_")}.slurm'][2]
        nets, lil = gen.cpu_runs(job)
        floor = sum(gen.run_wall_s(gen.CPU_SPLIT[job][0], m) for _, m, _ in nets) + len(lil) * (600 * 1.02 + gen.FIXED_S)
        assert _hours(wall) * 3600 >= floor * gen.MARGIN
    for job in gen.CPU_SPLIT:
        wall = gen.rerun_jobs()[f'p5r_{job.replace("-", "_")}.slurm'][2]
        nets, _ = gen.cpu_runs(job)
        assert _hours(wall) * 3600 >= sum(gen.run_wall_s(gen.CPU_SPLIT[job][0], m) for _, m, _ in nets) * gen.MARGIN
    for bench in gen.BENCHES:
        wall = gen.gpu_jobs()[f'p5g_{bench}.slurm'][2]
        n = max(gen.gpu_slots(bench, 0), gen.gpu_slots(bench, 1))
        assert _hours(wall) * 3600 >= (n * (600 * 1.02 + gen.FIXED_S) + gen.SOLO_EXTRA_S + gen.GATE_EXTRA_S) * gen.MARGIN


def test_item3_reports_guard_each_step_and_pack_the_stage():
    for stage in ('p5c', 'p5g', 'p5r'):
        body = _body(f'{stage}_report')
        steps = [l for l in body.splitlines() if 'python ' in l]
        assert steps and all(l.startswith('timeout ') for l in steps), steps
        assert 'experiments/p5_3_table.py --out "$PKG"' in body
        assert f'stage_report.py --stage {stage} --results "$RESULTS"' in body
        assert ('p5_3_networks.py pairing' in body) == (stage == 'p5g')
    cluster = REPO / 'scripts' / 'cluster'
    env = (cluster / 'env.sh').read_text()
    assert 'p5c)  export PKG="$RESULTS/package5_item3_cpu"' in env and 'p5g)  export PKG="$RESULTS/package5_item3_gpu"' in env
    stages = _module('stage_report', cluster / 'package2' / 'stage_report.py').STAGES
    assert stages['p5c'] == 'package5_item3_cpu' and stages['p5g'] == 'package5_item3_gpu'
    assert 'p5r)  export PKG="$RESULTS/package5_item3_cpu_rerun"' in env and stages['p5r'] == 'package5_item3_cpu_rerun'
    lib = (cluster / 'submit_lib.sh').read_text()
    assert 'LILQ_WAVE" == p5c' in lib and 'LILQ_WAVE" == p5g' in lib and 'LILQ_WAVE" == p5r' in lib
    assert 'GPU_PAIR_GRES=gpu:a100:2' in (cluster / 'profiles' / 'grace.sh').read_text()


@pytest.mark.skipif(os.name == 'nt', reason='runs the bash submission script')
@pytest.mark.parametrize('which', ['p5c', 'p5g', 'p5r'])
def test_item3_dry_run_checks_every_job_with_its_resources(tmp_path, which):
    script, jobs = STAGE3[which]
    env, log = _fake_cluster(tmp_path, True)
    out = subprocess.run(['bash', str(script)], env=env, capture_output=True, text=True)
    assert out.returncode == 0 and 'DRY RUN OK' in out.stdout, out.stdout + out.stderr
    lines = log.read_text().splitlines()
    assert sorted(_job(l) for l in lines) == sorted(jobs) and not any('--dependency' in l for l in lines)
    gen = _gen()
    classes = {Path(n).stem: c for n, (_, c, _, _, _) in {**gen.cpu_jobs(), **gen.gpu_jobs(), **gen.rerun_jobs()}.items()}
    for l in lines:
        cls = classes[_job(l)]
        assert ('--exclusive' in l) == (cls == 'timed-cpu'), l
        assert ('--gres=gpu:a100:2' in l) == (cls == 'gpu-pair'), l
        assert ('--gres=gpu:a100:1' in l) == (cls == 'shared-gpu'), l
        if cls == 'gpu-pair':
            assert '--cpus-per-task=48 --mem=360G' in l


@pytest.mark.skipif(os.name == 'nt', reason='runs the bash submission script')
@pytest.mark.parametrize('which', ['p5c', 'p5g', 'p5r'])
def test_item3_submission_chains_the_jobs(tmp_path, which):
    script, jobs = STAGE3[which]
    env, log = _fake_cluster(tmp_path, False)
    out = subprocess.run(['bash', str(script)], env=env, capture_output=True, text=True)
    assert out.returncode == 0, out.stdout + out.stderr
    lines = log.read_text().splitlines()
    ids = {_job(l): 101 + i for i, l in enumerate(lines)}
    assert set(ids) == jobs
    stage = _job(lines[0]).split('_')[0]
    pre, rep = f'{stage}_preflight', f'{stage}_report'
    assert _job(lines[0]) == pre and '--dependency' not in lines[0] and _job(lines[-1]) == rep
    for l in lines[1:-1]:
        assert f'--dependency=afterok:{ids[pre]} ' in l, l
    middle = sorted(jobs - {pre, rep}, key=ids.get)
    assert f"--dependency=afterany:{':'.join(str(ids[j]) for j in middle)} " in lines[-1]


# ---------------------------------------------------------------- the OpenMP library diagnostic (stage p5o)

OPENMP = P5 / 'submit_p5_item3_openmp.sh'


def test_the_openmp_job_alternates_the_two_orders_on_a_whole_node():
    t = _text('p5o_openmp')
    assert re.search(r'^# lilq-resources: timed-cpu ', t, re.M) and '#SBATCH --time=00:30:00\n' in t
    assert '#SBATCH --job-name=lilq-p5o-openmp\n' in t
    runs = [(a, d) for a, d in _calls('p5o_openmp', 'experiments/p5_3_openmp.py')]
    order = [(int(_arg(a, '--round')[0]), _arg(a, '--first')[0]) for a, _ in runs]
    assert order == [(0, 'numpy'), (0, 'torch'), (1, 'torch'), (1, 'numpy'), (2, 'numpy'), (2, 'torch')]
    assert all('--require-library' in a and a.startswith('--first') for a, _ in runs)
    body = _body('p5o_openmp')
    assert all(l.startswith('until_end python experiments/p5_3_openmp.py') for l in body.splitlines()
               if 'p5_3_openmp.py' in l and not l.startswith('#'))
    assert 'stage_report.py --stage p5o --results "$RESULTS"' in body
    assert 48 * _hours('00:30:00') == 24 and '24 SU requested' in OPENMP.read_text()
    cluster = REPO / 'scripts' / 'cluster'
    assert 'p5o)  export PKG="$RESULTS/package5_item3_openmp"' in (cluster / 'env.sh').read_text()
    assert _module('stage_report', cluster / 'package2' / 'stage_report.py').STAGES['p5o'] == 'package5_item3_openmp'
    assert 'LILQ_WAVE" == p5o' in (cluster / 'submit_lib.sh').read_text()


@pytest.mark.skipif(os.name == 'nt', reason='runs the bash submission script')
def test_the_openmp_dry_run_checks_its_one_job(tmp_path):
    env, log = _fake_cluster(tmp_path, True)
    out = subprocess.run(['bash', str(OPENMP)], env=env, capture_output=True, text=True)
    assert out.returncode == 0 and 'DRY RUN OK' in out.stdout, out.stdout + out.stderr
    assert 'results/package5_item3_openmp' in out.stdout and '24 SU requested' in out.stdout
    lines = log.read_text().splitlines()
    assert len(lines) == 1 and _job(lines[0]) == 'p5o_openmp'
    assert '--exclusive' in lines[0] and '--test-only' in lines[0] and '--dependency' not in lines[0]


@pytest.mark.skipif(os.name == 'nt', reason='runs the bash submission script')
def test_the_openmp_diagnostic_submits_its_one_job(tmp_path):
    env, log = _fake_cluster(tmp_path, False)
    out = subprocess.run(['bash', str(OPENMP)], env=env, capture_output=True, text=True)
    assert out.returncode == 0, out.stdout + out.stderr
    lines = log.read_text().splitlines()
    assert len(lines) == 1 and _job(lines[0]) == 'p5o_openmp' and '--account=000000000000' in lines[0]


# ---------------------------------------------- the OpenMP library of Component A's baselines (stage p5k)

OPENMP_K = P5 / 'submit_p5_item3_openmp_kovasznay.sh'


def test_the_component_a_job_alternates_the_two_orders_on_a_whole_node():
    t = _text('p5k_openmp_kovasznay')
    assert re.search(r'^# lilq-resources: timed-cpu ', t, re.M) and '#SBATCH --time=00:40:00\n' in t
    assert '#SBATCH --job-name=lilq-p5k-openmp-kovasznay\n' in t
    runs = [(a, d) for a, d in _calls('p5k_openmp_kovasznay', 'experiments/p5_3_openmp_kovasznay.py')]
    order = [(int(_arg(a, '--round')[0]), _arg(a, '--first')[0]) for a, _ in runs]
    assert order == [(0, 'numpy'), (0, 'torch'), (1, 'torch'), (1, 'numpy'), (2, 'numpy'), (2, 'torch')]
    assert all('--require-library' in a and a.startswith('run --first') for a, _ in runs)
    body = _body('p5k_openmp_kovasznay')
    assert all(l.startswith('until_end python experiments/p5_3_openmp_kovasznay.py run ') for l in body.splitlines()
               if 'p5_3_openmp_kovasznay.py' in l and not l.startswith('#'))
    assert 'stage_report.py --stage p5k --results "$RESULTS"' in body
    assert 48 * _hours('00:40:00') == 32 and '32 SU requested' in OPENMP_K.read_text()
    cluster = REPO / 'scripts' / 'cluster'
    assert 'p5k)  export PKG="$RESULTS/package5_item3_openmp_kovasznay"' in (cluster / 'env.sh').read_text()
    assert (_module('stage_report', cluster / 'package2' / 'stage_report.py').STAGES['p5k']
            == 'package5_item3_openmp_kovasznay')
    assert 'LILQ_WAVE" == p5k' in (cluster / 'submit_lib.sh').read_text()


@pytest.mark.skipif(os.name == 'nt', reason='runs the bash submission script')
def test_the_component_a_dry_run_checks_its_one_job(tmp_path):
    env, log = _fake_cluster(tmp_path, True)
    out = subprocess.run(['bash', str(OPENMP_K)], env=env, capture_output=True, text=True)
    assert out.returncode == 0 and 'DRY RUN OK' in out.stdout, out.stdout + out.stderr
    assert 'results/package5_item3_openmp_kovasznay' in out.stdout and '32 SU requested' in out.stdout
    lines = log.read_text().splitlines()
    assert len(lines) == 1 and _job(lines[0]) == 'p5k_openmp_kovasznay'
    assert '--exclusive' in lines[0] and '--test-only' in lines[0] and '--dependency' not in lines[0]


@pytest.mark.skipif(os.name == 'nt', reason='runs the bash submission script')
def test_the_component_a_diagnostic_submits_its_one_job(tmp_path):
    env, log = _fake_cluster(tmp_path, False)
    out = subprocess.run(['bash', str(OPENMP_K)], env=env, capture_output=True, text=True)
    assert out.returncode == 0, out.stdout + out.stderr
    lines = log.read_text().splitlines()
    assert len(lines) == 1 and _job(lines[0]) == 'p5k_openmp_kovasznay' and '--account=000000000000' in lines[0]


# ---------------------------------------------- the C4 diagnostic, Buckley-Leverett LM (stage p5e)

C4D = P5 / 'submit_p5_item3_c4_diagnostic.sh'


def test_the_c4_diagnostic_cpu_job_runs_each_kind_once_in_each_position():
    t = _text('p5e_cpu')
    assert re.search(r'^# lilq-resources: timed-cpu ', t, re.M) and '#SBATCH --time=01:00:00\n' in t
    assert '#SBATCH --job-name=lilq-p5e-c4-cpu\n' in t
    runs = [a for a, _ in _calls('p5e_cpu', 'experiments/p5_3_c4_diagnostic.py')]
    order = [(int(_arg(a, '--round')[0]), _arg(a, '--kind')[0]) for a in runs]
    assert order == [(0, 'numpy'), (0, 'torch'), (0, 'active'), (1, 'torch'), (1, 'active'), (1, 'numpy'),
                     (2, 'active'), (2, 'numpy'), (2, 'torch')]
    for k in ('numpy', 'torch', 'active'):                   # a Latin square: each kind once in each position
        assert sorted(i % 3 for i, (_, kind) in enumerate(order) if kind == k) == [0, 1, 2]
    assert all(_arg(a, '--device') == ['cpu'] and '--require-library' in a for a in runs)
    body = _body('p5e_cpu')
    lines = [l for l in body.splitlines() if 'p5_3_c4_diagnostic.py' in l and not l.startswith('#')]
    assert all(l.startswith('until_end env OMP_WAIT_POLICY=ACTIVE python ') == ('--kind active' in l) for l in lines)
    assert all(l.startswith('until_end ') for l in lines)
    assert body.index('unset OMP_WAIT_POLICY\n') < body.index(lines[0])


def test_the_c4_diagnostic_gpu_job_runs_two_processes_side_by_side_as_the_a100_set():
    t = _text('p5e_gpu')
    assert re.search(r'^# lilq-resources: gpu-pair ', t, re.M) and '#SBATCH --time=00:20:00\n' in t
    calls = _calls('p5e_gpu', 'experiments/p5_3_c4_diagnostic.py')
    assert [(int(_arg(a, '--round')[0]), d) for a, d in calls] == [(0, 0), (1, 1)]
    assert all(_arg(a, '--kind') == ['numpy'] and _arg(a, '--device') == ['cuda'] and '--require-library' in a
               for a, _ in calls)
    body = _body('p5e_gpu')
    assert 'export OMP_NUM_THREADS=24 OPENBLAS_NUM_THREADS=24 MKL_NUM_THREADS=24' in body
    assert "[[ \"$gpus\" == 2 ]]" in body and body.count(') & pids+=($!)') == 2 and 'unset OMP_WAIT_POLICY\n' in body
    g = _body('p5g_bl')
    assert 'export OMP_NUM_THREADS=24 OPENBLAS_NUM_THREADS=24 MKL_NUM_THREADS=24' in g   # the A100 set's threads


def test_the_c4_diagnostic_report_wiring_and_su():
    body = _body('p5e_report')
    assert body.index('p5_3_c4_diagnostic.py summary --out "$PKG"') < body.index('stage_report.py --stage p5e')
    assert re.search(r'^# lilq-resources: cpu ', _text('p5e_report'), re.M)
    su = 48 * _hours('01:00:00') + 192 * _hours('00:20:00') + 24 * _hours('00:15:00')
    assert su == 118 and '118 SU requested' in C4D.read_text()
    cluster = REPO / 'scripts' / 'cluster'
    assert 'p5e)  export PKG="$RESULTS/package5_item3_c4_diagnostic"' in (cluster / 'env.sh').read_text()
    assert (_module('stage_report', cluster / 'package2' / 'stage_report.py').STAGES['p5e']
            == 'package5_item3_c4_diagnostic')
    assert 'LILQ_WAVE" == p5e' in (cluster / 'submit_lib.sh').read_text()


@pytest.mark.skipif(os.name == 'nt', reason='runs the bash submission script')
def test_the_c4_diagnostic_dry_run_checks_its_three_jobs(tmp_path):
    env, log = _fake_cluster(tmp_path, True)
    out = subprocess.run(['bash', str(C4D)], env=env, capture_output=True, text=True)
    assert out.returncode == 0 and 'DRY RUN OK' in out.stdout, out.stdout + out.stderr
    assert 'results/package5_item3_c4_diagnostic' in out.stdout and '118 SU requested' in out.stdout
    lines = log.read_text().splitlines()
    assert [_job(l) for l in lines] == ['p5e_cpu', 'p5e_gpu', 'p5e_report']
    assert '--exclusive' in lines[0] and all('--test-only' in l and '--dependency' not in l for l in lines)


@pytest.mark.skipif(os.name == 'nt', reason='runs the bash submission script')
def test_the_c4_diagnostic_report_waits_for_both_jobs(tmp_path):
    env, log = _fake_cluster(tmp_path, False)
    out = subprocess.run(['bash', str(C4D)], env=env, capture_output=True, text=True)
    assert out.returncode == 0, out.stdout + out.stderr
    lines = log.read_text().splitlines()
    assert [_job(l) for l in lines] == ['p5e_cpu', 'p5e_gpu', 'p5e_report']
    assert '--dependency' not in lines[0] and '--dependency' not in lines[1]
    assert '--dependency=afterany:101:102' in lines[2] and all('--account=000000000000' in l for l in lines)


# ---------------------------------------------- Addendum 3, the estimate stage (stage a3e)

A3E = P5 / 'submit_a3_estimate.sh'
A3E_RUNS = [f'a3e_{b}_{j}' for b in ('burgers', 'bl', 'pb') for j in ('lm_cpu', 'nil_n_cpu', 'nil_n_gpu')]
A3E_JOBS = ['a3e_preflight', 'a3e_checks'] + A3E_RUNS + ['a3e_report']


def _a3e_job(line):
    return re.search(r'(a3e_[A-Za-z0-9_]+)\.slurm', line).group(1)


def test_a3e_jobs_their_classes_and_the_su_plan():
    gen = _gen()
    jobs = gen.a3_estimate_jobs()
    assert sorted(p.stem for p in P5.glob('a3e_*.slurm')) == sorted(A3E_JOBS) == sorted(n[:-6] for n in jobs)
    rate = {'cpu': 24, 'timed-cpu': 48, 'gpu-pair': 192}
    su = 0.0
    for name in A3E_JOBS:
        t = _text(name)
        cls = re.search(r'^# lilq-resources: ([a-z-]+) ', t, re.M).group(1)
        assert cls == {'a3e_preflight': 'cpu', 'a3e_report': 'cpu', 'a3e_checks': 'timed-cpu'}.get(
            name, 'gpu-pair' if name.endswith('_gpu') else 'timed-cpu'), name
        wall = re.search(r'#SBATCH --time=(\d+:\d\d:\d\d)\n', t).group(1)
        assert _hours(wall) <= 24, name                       # the medium partition's limit
        assert '#SBATCH --job-name=lilq-a3e-' in t and 'source scripts/cluster/env.sh\nset -euo pipefail\n' in t
        su += rate[cls] * _hours(wall)
    assert su == pytest.approx(gen.a3_su_requested(jobs)) and round(su) == 5544
    assert '5,544 SU requested' in A3E.read_text()


def test_a3e_runs_seed_0_of_every_configuration_once():
    from experiments import a3_networks as a3n
    gen = _gen()
    assert gen.A3_SIZES == a3n.SIZES and gen.A3_DEEP == '8x20'
    seen = []
    for bench in ('burgers', 'bl', 'pb'):
        sizes = [str(P) for P in a3n.SIZES[bench]] + ['8x20']
        for method in ('lm', 'nil_n'):
            calls = [a for a, _ in _calls(f'a3e_{bench}_{method}_cpu', 'experiments/a3_networks.py')]
            assert len(calls) == 1 and calls[0].startswith('run ')
            assert _arg(calls[0], '--methods') == [method] and _arg(calls[0], '--seeds') == ['0']
            assert _arg(calls[0], '--device') == ['cpu'] and _arg(calls[0], '--sizes') == []   # every size
            seen += [(bench, z, method, 'cpu') for z in sizes]
        runs = [(a, d) for a, d in _calls(f'a3e_{bench}_nil_n_gpu', 'experiments/a3_networks.py') if a.startswith('run ')]
        assert [d for _, d in runs] == [0, 1]
        for a, d in runs:
            assert _arg(a, '--part') == [f'{d}/2'] and _arg(a, '--sizes') == sizes and _arg(a, '--seeds') == ['0']
            seen += [(bench, z, 'nil_n', 'cuda') for z in a3n.part_of(sizes, f'{d}/2')]
    want = {(b, z, m, dev) for b in a3n.SIZES for z in [str(P) for P in a3n.SIZES[b]] + ['8x20']
            for m, dev in (('lm', 'cpu'), ('nil_n', 'cpu'), ('nil_n', 'cuda'))}
    assert len(seen) == len(set(seen)) and set(seen) == want


def test_a3e_every_job_checks_its_openmp_library_and_passes_it_on():
    for name in ['a3e_checks'] + A3E_RUNS:
        body = _body(name)
        assert 'for m in a3_networks a3_lil a3_checks; do' in body, name
        assert "require_openmp('module')" in body, name
        for driver in ('experiments/a3_networks.py', 'experiments/a3_lil.py', 'experiments/a3_checks.py'):
            for a, _ in _calls(name, driver):
                if a.split()[0] in ('run', 'solo', 's3s4'):
                    assert '--require-openmp module' in a, (name, a)


def test_a3e_gpu_jobs_solo_gate_then_the_pair_with_the_solo_on_its_gpu():
    from experiments import a3_networks as a3n
    gen = _gen()
    for bench in ('burgers', 'bl', 'pb'):
        name = f'a3e_{bench}_nil_n_gpu'
        body = _body(name)
        calls = _calls(name, 'experiments/a3_networks.py')
        assert [a.split()[0] for a, _ in calls] == ['solo', 'solo', 'solo', 'gate', 'run', 'run']
        g = gen.a3_solo_gpu(bench)
        solo, gate = calls[0], calls[3]
        assert solo[1] == g and _arg(solo[0], '--size') == ['4900'] and '--gate' not in solo[0]
        assert [(_arg(a, '--gate'), d) for a, d in calls[1:3]] == [(['0'], 0), (['1'], 1)]
        assert _arg(gate[0], '--gpu') == [str(g)]
        sizes = [str(P) for P in gen.A3_SIZES[bench]] + ['8x20']
        assert '4900' in a3n.part_of(sizes, f'{g}/2')            # the solo's configuration runs on that GPU
        assert body.index('gate --bench') < body.index('run --bench')
        assert 'STOPPING BEFORE THE RUNS"; exit 1; }' in body
        assert 'export OMP_NUM_THREADS=24 OPENBLAS_NUM_THREADS=24 MKL_NUM_THREADS=24' in body


def test_a3e_checks_stop_the_stage_if_s3_or_s4_fails():
    body = _body('a3e_checks')
    s3s4 = body.index('a3_checks.py s3s4')
    assert 'timeout 30m python experiments/a3_checks.py s3s4' in body
    assert 'until_end python experiments/a3_checks.py' not in body
    assert body.index('exit 1; }', s3s4) < body.index('a3_lil.py run')
    lil = [a for a, _ in _calls('a3e_checks', 'experiments/a3_lil.py')]
    assert lil and all('--tag cpu-lil' in a for a in lil)


def test_a3e_report_wiring_and_the_stage_in_the_cluster_scripts():
    body = _body('a3e_report')
    order = [body.index(s) for s in ('a3_networks.py pairing', 'a3_errors.py --out', 'a3_estimate.py --out',
                                     'stage_report.py --stage a3e')]
    assert order == sorted(order)
    cluster = REPO / 'scripts' / 'cluster'
    env = (cluster / 'env.sh').read_text()
    assert 'a3e)  export PKG="$RESULTS/package5_a3_estimate"' in env
    assert 'a3f)  export PKG="$RESULTS/package5_a3_full"' in env
    stages = _module('stage_report', cluster / 'package2' / 'stage_report.py').STAGES
    assert stages['a3e'] == 'package5_a3_estimate' and stages['a3f'] == 'package5_a3_full'
    lib = (cluster / 'submit_lib.sh').read_text()
    assert 'LILQ_WAVE" == a3e' in lib and 'LILQ_WAVE" == a3f' in lib
    pre = _body('a3e_preflight')
    for f in _gen().A3_INPUTS:
        assert f in pre, f
    assert 'python -m pytest tests/' in pre


@pytest.mark.skipif(os.name == 'nt', reason='runs the bash submission script')
def test_a3e_dry_run_checks_its_twelve_jobs(tmp_path):
    env, log = _fake_cluster(tmp_path, True)
    out = subprocess.run(['bash', str(A3E)], env=env, capture_output=True, text=True)
    assert out.returncode == 0 and 'DRY RUN OK' in out.stdout, out.stdout + out.stderr
    assert 'results/package5_a3_estimate' in out.stdout and '5,544 SU requested' in out.stdout
    lines = log.read_text().splitlines()
    assert [_a3e_job(l) for l in lines] == A3E_JOBS
    assert all('--test-only' in l and '--dependency' not in l for l in lines)


@pytest.mark.skipif(os.name == 'nt', reason='runs the bash submission script')
def test_a3e_submission_chains_preflight_checks_runs_report(tmp_path):
    env, log = _fake_cluster(tmp_path, False)
    out = subprocess.run(['bash', str(A3E)], env=env, capture_output=True, text=True)
    assert out.returncode == 0, out.stdout + out.stderr
    lines = log.read_text().splitlines()
    assert [_a3e_job(l) for l in lines] == A3E_JOBS
    assert '--dependency' not in lines[0]                                      # 101: the preflight
    assert '--dependency=afterok:101' in lines[1]                              # 102: the checks
    assert all('--dependency=afterok:102' in l for l in lines[2:11])           # 103..111: the runs
    assert '--dependency=afterany:102:' + ':'.join(str(i) for i in range(103, 112)) in lines[11]
    assert all('--account=000000000000' in l for l in lines)


# ---------------------------------------------- Addendum 3, the remaining runs (stage a3f)

A3F = P5 / 'submit_a3_full.sh'


def _a3f_names():
    return sorted(p.stem for p in P5.glob('a3f_*.slurm'))


def _a3_runs(name):
    """``(bench, size, method, seed, device)`` of every network run a job's ``run`` lines do."""
    from experiments import a3_networks as a3n
    out = []
    for a, _ in _calls(name, 'experiments/a3_networks.py'):
        if not a.startswith('run '):
            continue
        bench, = _arg(a, '--bench')
        sizes = _arg(a, '--sizes') or [str(P) for P in a3n.SIZES[bench]] + ['8x20']
        items = [(z, m, int(s)) for z in sizes for m in _arg(a, '--methods') for s in _arg(a, '--seeds')]
        if _arg(a, '--part'):
            items = a3n.part_of(items, _arg(a, '--part')[0])
        out += [(bench, z, m, s, _arg(a, '--device')[0]) for z, m, s in items]
    return out


def test_a3f_constants_are_the_drivers():
    from experiments import a3_checks as ac
    from experiments import a3_networks as a3n
    gen = _gen()
    assert gen.A3_SEEDS == a3n.SEEDS and gen.A3_METHODS == a3n.METHODS
    bench, P, seed = ac.S5_NETWORK
    assert gen.A3F_REPEAT == (bench, str(P), ('trf', 'lbfgs')) and seed == 0
    first = {(m, d) for name in A3E_RUNS for _, _, m, _, d in _a3_runs(name)}
    assert first == gen.A3_IN_A3E


def test_a3e_and_a3f_together_run_every_network_run_once():
    from experiments import a3_checks as ac
    from experiments import a3_networks as a3n
    runs = [r for name in A3E_RUNS + _a3f_names() for r in _a3_runs(name)]
    want = {(b, z, m, s, d) for b in a3n.SIZES for z in [str(P) for P in a3n.SIZES[b]] + ['8x20']
            for m in a3n.METHODS for d in (('cpu',) if m == 'lm' else ('cpu', 'cuda')) for s in a3n.SEEDS}
    assert len(runs) == len(set(runs)) and set(runs) == want
    assert len(want) == sum(k == 'networks' for k, _ in ac.expected_runs()) == 770


def test_a3f_jobs_their_classes_lanes_and_tags():
    gen = _gen()
    jobs, source = gen.a3_full_jobs()
    assert source == 'worst case' and not gen.A3F_ESTIMATE.exists()       # until the first stage has run
    assert _a3f_names() == sorted(n[:-6] for n in jobs)
    tags = []
    for name in _a3f_names():
        t = _text(name)
        cls = re.search(r'^# lilq-resources: ([a-z-]+) ', t, re.M).group(1)
        assert cls == ('cpu' if name in ('a3f_preflight', 'a3f_report') else
                       'gpu-pair' if name.startswith('a3f_gpu') else 'timed-cpu'), name
        assert _hours(re.search(r'#SBATCH --time=(\d+:\d\d:\d\d)\n', t).group(1)) <= 24, name
        tags += re.findall(r'--tag (\S+)', _body(name))
        if name.startswith('a3f_cpu'):
            assert all(d is None for _, d in _calls(name, 'experiments/a3_networks.py'))
            assert 'for m in a3_networks a3_lil a3_checks; do' in _body(name)
        if name.startswith('a3f_gpu'):
            calls = _calls(name, 'experiments/a3_networks.py')
            kinds = [a.split()[0] for a, _ in calls]
            assert kinds[:4] == ['solo', 'solo', 'solo', 'gate'] and set(kinds[4:]) == {'run'}
            assert {d for a, d in calls[4:]} == {0, 1}                        # both processes have runs
            (solo, g), gate = calls[0], calls[3][0]
            key = (_arg(solo, '--bench'), [_arg(solo, '--size')[0]], [_arg(solo, '--method')[0]])
            mine = [a for a, d in calls[4:] if d == g and (_arg(a, '--bench'), _arg(a, '--sizes'), _arg(a, '--methods')) == key]
            assert mine and _arg(solo, '--seed')[0] in _arg(mine[0], '--seeds'), name   # the solo's run is paired on its GPU
            assert _arg(gate, '--gpu') == [str(g)]
            assert 'export OMP_NUM_THREADS=24 OPENBLAS_NUM_THREADS=24 MKL_NUM_THREADS=24' in _body(name)
    assert len(tags) == len(set(tags))                                          # a tag per driver call


def test_a3f_repeat_and_report_jobs():
    calls = _calls('a3f_repeat', 'experiments/a3_checks.py')
    assert [a.split()[0] for a, _ in calls] == ['repeat']
    assert '--require-openmp module' in calls[0][0] and '--reference-dir' in calls[0][0]
    body = _body('a3f_report')
    order = [body.index(s) for s in ('a3_networks.py pairing', 'a3_errors.py --out', 'stage_report.py --stage a3f')]
    assert order == sorted(order) and 'a3_estimate.py' not in body


def test_a3f_submit_script_is_as_generated_and_guarded():
    gen = _gen()
    jobs, source = gen.a3_full_jobs()
    text = A3F.read_text()
    assert text == gen.a3f_submit_script(jobs, source) and '\r' not in text
    assert 'A3F_WORST_CASE' in text and text.index('A3F_WORST_CASE') < text.index('confirm_balance')


def test_a3f_measured_plan_packs_from_the_estimate(tmp_path, monkeypatch):
    gen = _gen()
    worst_jobs, _ = gen.a3_full_jobs()
    rows = [{'bench': b, 'size': z, 'method': m, 'device': d, 'per_seed_s': 100.0, 'measured': True}
            for b, z, m, d, _ in gen.a3f_groups()]
    rows[0]['per_seed_s'] = 1e6                                                 # capped at the worst case
    est = tmp_path / 'a3e_estimate.json'
    est.write_text(__import__('json').dumps({'rows': rows}))
    monkeypatch.setattr(gen, 'A3F_ESTIMATE', est)
    source, plan = gen.a3f_plan()
    b, z, m, d, _ = gen.a3f_groups()[0]
    assert source == 'measured' and gen.a3f_run_s(plan, b, z, m, d) == gen.a3_run_worst_s(m, z)
    assert gen.a3f_run_s(plan, *gen.a3f_groups()[1][:4]) == 200.0               # twice the estimate
    jobs, source = gen.a3_full_jobs()
    assert source == 'measured' and len(jobs) < len(worst_jobs)
    assert gen.a3_su_requested(jobs) < gen.a3_su_requested(worst_jobs)
    assert 'A3F_WORST_CASE' not in gen.a3f_submit_script(jobs, source)


@pytest.mark.skipif(os.name == 'nt', reason='runs the bash submission script')
def test_a3f_worst_case_plan_is_not_submitted(tmp_path):
    env, log = _fake_cluster(tmp_path, False)
    out = subprocess.run(['bash', str(A3F)], env=env, capture_output=True, text=True)
    assert out.returncode == 1 and 'Nothing submitted' in out.stdout, out.stdout + out.stderr
    assert not log.exists()


@pytest.mark.skipif(os.name == 'nt', reason='runs the bash submission script')
def test_a3f_dry_run_checks_every_job(tmp_path):
    env, log = _fake_cluster(tmp_path, True)
    env['A3F_WORST_CASE'] = '1'
    out = subprocess.run(['bash', str(A3F)], env=env, capture_output=True, text=True)
    assert out.returncode == 0 and 'DRY RUN OK' in out.stdout, out.stdout + out.stderr
    assert 'results/package5_a3_full' in out.stdout
    lines = log.read_text().splitlines()
    jobs = [re.search(r'(a3f_[A-Za-z0-9_]+)\.slurm', l).group(1) for l in lines]
    assert jobs[0] == 'a3f_preflight' and jobs[-1] == 'a3f_report' and sorted(jobs) == _a3f_names()


@pytest.mark.skipif(os.name == 'nt', reason='runs the bash submission script')
def test_a3f_submission_chains_preflight_runs_report(tmp_path):
    env, log = _fake_cluster(tmp_path, False)
    env['A3F_WORST_CASE'] = '1'
    out = subprocess.run(['bash', str(A3F)], env=env, capture_output=True, text=True)
    assert out.returncode == 0, out.stdout + out.stderr
    lines = log.read_text().splitlines()
    n = len(_a3f_names())
    assert len(lines) == n and '--dependency' not in lines[0]
    assert all('--dependency=afterok:101' in l for l in lines[1:-1])
    assert '--dependency=afterany:' + ':'.join(str(i) for i in range(102, 100 + n)) in lines[-1]
