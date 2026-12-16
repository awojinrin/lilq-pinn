"""Package 6, item 6, the remaining seeds: the job generator (scripts/cluster/package6_item6/_generate_rest.py),
its two stages (p6r1 on the FY2027 account, p6r2 on the second account) and their submission scripts. The
job scripts are made after the seed-0 stage, so these tests generate them from made-up seed-0 results into a
copy of scripts/cluster."""
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
CLUSTER = REPO / 'scripts' / 'cluster'


def _module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


GR = _module('p6r_generate_rest', CLUSTER / 'package6_item6' / '_generate_rest.py')
from experiments import p6_6_jobs as J          # noqa: E402
from experiments import p6_6_networks as p66    # noqa: E402

SMALL_S = 300.0                                  # every small seed-0 run: 300 s (made up)


def _seed0(root, benches=J.STAGE_BENCHES):
    """Made-up seed-0 results: the L-BFGS runs at the large sizes (the CPU chosen at the nominal weight, the
    A100 at the LiL weight) and a time for every seed-0 run."""
    for bench in benches:
        for weight, (cpu_s, cuda_s) in (('nominal', (1201.0, 1202.0)), ('lil', (1203.0, 1201.5))):
            for P, deep in J.LARGE:
                for device, t in (('cpu', cpu_s), ('cuda', cuda_s)):
                    d = p66.run_dir_of(root, bench, P, 'nil_n', 0, device, weight, deep)
                    d.mkdir(parents=True)
                    (d / 'run.json').write_text(json.dumps({'time_s': t, 'solver_s': t - 1, 'exit': 'budget',
                                                            'test': None}))
    choices = root / 'choices.json'
    J.freeze_choices(root, benches, path=choices)
    times = {J.time_key(b, w, P, False, m, d): SMALL_S for b in benches for w in p66.WEIGHTS
             for P in J.SMALL[b] for d in ('cpu', 'cuda') for m in J.REST_SMALL_METHODS[d]}
    return choices, times


def _make(tmp_path, repo='repo'):
    """A copy of scripts/cluster with the remaining seeds' jobs generated into it (memo basis; 6,500 SU on the
    FY2027 account), in ``tmp_path/<repo>/scripts/cluster``. Returns (folder, written, choices, times)."""
    choices, times = _seed0(tmp_path / 'seed0')
    copy = tmp_path / repo / 'scripts' / 'cluster'
    shutil.copytree(CLUSTER, copy, ignore=shutil.ignore_patterns('__pycache__', 'p6r[12]_*', 'submit_p6r*'))
    written = GR.generate(times, 'memo', 6500, out=copy / 'package6_item6', choices=choices)
    return copy / 'package6_item6', written, choices, times


@pytest.fixture
def made(tmp_path):
    return _make(tmp_path)


def _nets(js):
    return {n: j for n, j in js.items() if not n.endswith(('_preflight.slurm', '_report.slurm'))}


def test_every_remaining_run_is_in_one_job_once(made):
    """The parts in the jobs of each problem, weight and device cover rest_runs exactly once, over both
    stages."""
    folder, written, choices, _ = made
    seen = {}
    for stage, js in written.items():
        for name in _nets(js):
            text = (folder / name).read_text()
            for b, w, d, part in re.findall(r' net --stage rest --bench (\S+) --weight (\S+) --device (\S+) --part (\S+) ', text):
                seen.setdefault((b, w, d), []).append(part)
    assert len(seen) == len(J.STAGE_BENCHES) * len(p66.WEIGHTS) * 2
    total = 0
    for (b, w, d), parts in seen.items():
        runs = J.rest_runs(b, w, d, choices)
        n = int(parts[0].split('/')[1])
        assert sorted(parts) == sorted(f'{i}/{n}' for i in range(n)), (b, w, d)
        got = [r for p in parts for r in J.part_of(runs, p)]
        assert sorted(got) == sorted(runs) and len(got) == len(set(got))
        total += len(got)
    assert total == 800


def test_estimates_walltimes_and_the_account_split(made):
    folder, written, choices, times = made
    assert set(written) == {'p6r1', 'p6r2'}
    assert GR.su_requested(written['p6r1']) <= 6500
    for js in written.values():
        for name, (short, cls, wall, e, *_) in _nets(js).items():
            assert e <= GR.JOB_MAX_S and GR.g6.hours(wall) * 3600 >= e * GR.g6.MARGIN, name
            assert f'#SBATCH --time={wall}' in (folder / name).read_text()
    every = GR.generate(times, 'memo', 10 ** 9, out=folder, choices=choices)
    assert set(every) == {'p6r1'} and not list(folder.glob('p6r2_*'))
    none = GR.generate(times, 'memo', 0, out=folder, choices=choices)
    assert set(none) == {'p6r2'} and not list(folder.glob('p6r1_*')) and not (folder / 'submit_p6r1.sh').exists()


def test_the_memo_basis_is_the_projections_rules():
    """The small L-BFGS-type runs at the seed-0 time, the LM and every large run to the safeguard; a missing
    seed-0 time to the safeguard; the upper basis every run to the safeguard."""
    times = {J.time_key('pb', 'lil', 100, False, 'nil_q', 'cuda'): 50.0}
    fixed = GR.g6.RUN_FIXED_S
    assert GR.run_s('pb', 'lil', (100, False, 'nil_q', 3), 'cuda', times, 'memo') == 50.0 + fixed
    assert GR.run_s('pb', 'lil', (100, False, 'nil_q', 3), 'cuda', times, 'upper') == GR.g6.RUN_S
    assert GR.run_s('pb', 'lil', (100, False, 'nil_n', 3), 'cuda', times, 'memo') == GR.g6.RUN_S     # no time
    assert GR.run_s('pb', 'lil', (100, False, 'lm', 3), 'cuda', {}, 'memo') == GR.g6.RUN_S
    assert GR.run_s('pb', 'lil', (2500, False, 'nil_n', 1), 'cpu', {}, 'memo') == GR.g6.RUN_S
    big = {J.time_key('pb', 'lil', 100, False, 'nil_q', 'cuda'): 5000.0}
    assert GR.run_s('pb', 'lil', (100, False, 'nil_q', 3), 'cuda', big, 'memo') == GR.g6.RUN_S       # capped


def test_each_a100_job_gates_on_a_run_of_its_own_first_part_and_is_paired_after(made):
    folder, written, choices, _ = made
    for stage, js in written.items():
        report = (folder / f'{stage}_report.slurm').read_text()
        for name in _nets(js):
            text = (folder / name).read_text()
            if '_gpu_' not in name:
                assert 'solo' not in text and '--require-openmp module net --stage rest' in text
                continue
            b, w, first = re.search(r'net --stage rest --bench (\S+) --weight (\S+) --device cuda --part (\S+) ', text).groups()
            assert len(re.findall(rf' solo --bench {b} --weight {w} --rest-part {first} ', text)) == 3
            assert f' gate --bench {b} --weight {w} --gpu 0 --rest-part {first} ' in text
            assert text.index('PAIRING GATE DID NOT PASS') < text.index(' net --stage rest ')
            config = J.gate_config(J.part_of(J.rest_runs(b, w, 'cuda', choices), first))
            assert config in J.part_of(J.rest_runs(b, w, 'cuda', choices), first) and config[2] == 'nil_n'
            assert f'pairing --check-item {J.rest_check_item(b, w, first)} ' in report


def test_gate_config_is_the_largest_lbfgs_run_lowest_seed_first():
    runs = [(100, False, 'nil_n', 2), (400, False, 'lm', 1), (400, False, 'nil_n', 3), (400, False, 'nil_n', 1),
            (225, False, 'nil_q', 1)]
    assert J.gate_config(runs) == (400, False, 'nil_n', 1)
    assert J.gate_config(runs + [(J.DEEP_P, True, 'nil_n', 2), (2500, False, 'nil_n', 1)]) == (J.DEEP_P, True, 'nil_n', 2)
    with pytest.raises(ValueError):
        J.gate_config([(100, False, 'lm', 1)])


def test_the_preflights_check_the_inputs_the_reference_and_the_choices(made):
    folder, written, *_ = made
    for stage in written:
        pre = (folder / f'{stage}_preflight.slurm').read_text()
        for f in GR.INPUTS:
            assert f in pre, f
        assert 'data/package6/item6_device_choice.json' in GR.INPUTS
        assert f'echo "{GR.REFERENCE_SHA256}  $RESULTS/package2_stage2/reference/{GR.REFERENCE}" | sha256sum -c -' in pre
        assert pre.index('sha256sum') < pre.index('list --stage rest') < pre.index('pytest') < pre.index('k1n')
    ref = REPO.parent / 'results' / 'package2_results' / 'reference' / GR.REFERENCE
    if ref.exists():
        assert GR.check_reference(ref)


def test_every_job_checks_the_openmp_library_first_and_is_lf(made):
    folder, written, *_ = made
    for stage, js in written.items():
        for name in js:
            raw = (folder / name).read_bytes()
            assert b'\r' not in raw and f'--job-name=lilq-{stage}-' in raw.decode()
            body = raw.decode()
            record = body.index('p4_checks.py provenance --out "$PKG" --name ')
            if name.endswith('_report.slurm'):
                continue
            assert "require_openmp('module')" in body[:record]
            for line in re.findall(r'python experiments/p6_6_jobs\.py [^\n]*', body):
                if re.search(r' (net|solo) ', line):
                    assert '--require-openmp module' in line, (name, line)
        assert b'\r' not in (folder / f'submit_{stage}.sh').read_bytes()


def test_p6r_stages_and_the_run_folder_setting():
    assert 'p6r1) export PKG="$RESULTS/package6_item6_rest1"' in (CLUSTER / 'env.sh').read_text()
    assert 'p6r2) export PKG="$RESULTS/package6_item6_rest2"' in (CLUSTER / 'env.sh').read_text()
    env = (CLUSTER / 'env.sh').read_text()
    assert 'LILQ_HOME="${LILQ_HOME:-$SCRATCH/lilq-run}"' in env
    code = '\n'.join(l for l in env.splitlines() if not l.lstrip().startswith('#'))
    assert code.count('$SCRATCH/lilq-run') == 1                 # the default only
    assert '|p6s|p6r1|p6r2|p6a|p6h|p6g|p6q1|p6q2|p6x|p6o)$' in (CLUSTER / 'sbatch.sh').read_text()
    assert 'LILQ_WAVE" == p6r1 || "$LILQ_WAVE" == p6r2' in (CLUSTER / 'submit_lib.sh').read_text()
    st = _module('stage_report', CLUSTER / 'package2' / 'stage_report.py').STAGES
    assert st['p6r1'] == 'package6_item6_rest1' and st['p6r2'] == 'package6_item6_rest2'


# ---------------------------------------------------------------- the submission scripts (bash)

def _fake_cluster(tmp_path, dry):
    bin_ = tmp_path / 'bin'
    bin_.mkdir(parents=True)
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
               LILQ_RESULTS=str(tmp_path / 'results'), LILQ_HOME_CHECK='0', **({'DRY_RUN': '1'} if dry else {}))
    for k in ('CLUSTER', 'LILQ_HOME', 'VIRTUAL_ENV', 'CONDA_PREFIX', 'PYTHONNOUSERSITE'):
        env.pop(k, None)
    return env, bin_ / 'log'


def _job(line):
    return re.search(r'(p6r[12]_[a-z0-9_]+)\.slurm', line).group(1)


@pytest.mark.skipif(os.name == 'nt', reason='runs the bash submission scripts')
def test_dry_runs_check_every_job_and_submit_nothing(tmp_path):
    folder, written, *_ = _make(tmp_path / 'made')
    for stage, js in written.items():
        env, log = _fake_cluster(tmp_path / stage, True)
        out = subprocess.run(['bash', str(folder / f'submit_{stage}.sh')], env=env, capture_output=True, text=True)
        assert out.returncode == 0 and 'DRY RUN OK' in out.stdout, out.stdout + out.stderr
        assert f'the remaining seeds, part {stage[-1]} (results/package6_item6_rest{stage[-1]})' in out.stdout
        lines = log.read_text().splitlines()
        assert sorted(_job(l) for l in lines) == sorted(n[:-6] for n in js)
        assert all('--test-only' in l and '--dependency' not in l for l in lines)
        for l in lines:
            cls = js[f'{_job(l)}.slurm'][1]
            assert ('--exclusive' in l) == (cls == 'timed-cpu') and ('gpu:a100:2' in l) == (cls == 'gpu-pair'), l


@pytest.mark.skipif(os.name == 'nt', reason='runs the bash submission scripts')
def test_each_stage_chains_its_jobs(tmp_path):
    folder, written, *_ = _make(tmp_path / 'made')
    for stage, js in written.items():
        env, log = _fake_cluster(tmp_path / stage, False)
        out = subprocess.run(['bash', str(folder / f'submit_{stage}.sh')], env=env, capture_output=True, text=True)
        assert out.returncode == 0, out.stdout + out.stderr
        lines = log.read_text().splitlines()
        order = [_job(l) for l in lines]
        assert order[0] == f'{stage}_preflight' and order[-1] == f'{stage}_report' and len(order) == len(js)
        ids = {_job(l): 101 + i for i, l in enumerate(lines)}
        by = {_job(l): l for l in lines}
        pre = ids[f'{stage}_preflight']
        nets = order[1:-1]
        assert '--dependency' not in by[f'{stage}_preflight']
        for job in nets:
            assert f'--dependency=afterok:{pre} ' in by[job], job
        dep = re.search(r'--dependency=(\S+)', by[f'{stage}_report']).group(1)
        assert dep == 'afterany:' + ':'.join(str(ids[j]) for j in nets)


# ---------------------------------------------------------------- the run folder and environment guard (bash)

def _guarded(tmp_path, repo):
    """The stages generated into ``tmp_path/<repo>`` (``<home>/lilq-pinn``), a venv folder beside it, and a dry-run
    cluster whose sbatch also logs PYTHONNOUSERSITE. Returns (folder, home, env, log)."""
    folder, *_ = _make(tmp_path, repo)
    home = (tmp_path / repo).parent
    (home / 'venv').mkdir()
    env, log = _fake_cluster(tmp_path / 'cluster', True)
    (log.parent / 'sbatch').write_text('#!/bin/bash\necho "NOUSERSITE=${PYTHONNOUSERSITE:-} $*" >> "$(dirname "$0")/log"; '
                                       'echo "sbatch: Job 1 to start at soon" >&2\n')
    env.pop('LILQ_HOME_CHECK')
    env.update(VIRTUAL_ENV=str(home / 'venv'))
    return folder, home, env, log


def _submit(folder, stage, env):
    return subprocess.run(['bash', str(folder / f'submit_{stage}.sh')], env=env, capture_output=True, text=True)


@pytest.mark.skipif(os.name == 'nt', reason='runs the bash submission scripts')
def test_the_second_account_submits_only_from_its_own_folder_and_venv(tmp_path):
    folder, home, env, log = _guarded(tmp_path, 'work/lilq-pinn')
    bad = {'no LILQ_HOME': ({}, 'set LILQ_HOME'),
           'another folder': ({'LILQ_HOME': str(tmp_path / 'elsewhere')}, 'not in'),
           'another venv': ({'LILQ_HOME': str(home), 'VIRTUAL_ENV': str(tmp_path / 'other')}, 'the active venv'),
           'no venv': ({'LILQ_HOME': str(home), 'VIRTUAL_ENV': ''}, 'the active venv'),
           'conda': ({'LILQ_HOME': str(home), 'CONDA_PREFIX': '/opt/conda'}, 'conda environment is active')}
    for what, (extra, words) in bad.items():
        out = _submit(folder, 'p6r2', dict(env, **extra))
        assert out.returncode != 0 and 'STOPPING' in out.stderr and words in out.stderr, (what, out.stderr)
        assert not log.exists(), what                                   # nothing reached sbatch
    out = _submit(folder, 'p6r2', dict(env, LILQ_HOME=str(home)))
    assert out.returncode == 0 and 'DRY RUN OK' in out.stdout, out.stdout + out.stderr
    assert f'Account 000000000000, run folder {home}, stage p6r2.' in out.stdout
    lines = log.read_text().splitlines()
    assert lines and all(l.startswith('NOUSERSITE=1 ') for l in lines)


@pytest.mark.skipif(os.name == 'nt', reason='runs the bash submission scripts')
def test_the_first_account_uses_the_default_run_folder_and_keeps_its_python_setting(tmp_path):
    folder, home, env, log = _guarded(tmp_path, 'scratch/lilq-run/lilq-pinn')
    env.update(SCRATCH=str(tmp_path / 'scratch'))
    out = _submit(folder, 'p6r1', env)
    assert out.returncode == 0 and 'DRY RUN OK' in out.stdout, out.stdout + out.stderr
    assert f"run folder {tmp_path / 'scratch' / 'lilq-run'}, stage p6r1." in out.stdout
    assert all(l.startswith('NOUSERSITE= ') for l in log.read_text().splitlines())
    log.unlink()
    out = _submit(folder, 'p6r1', dict(env, VIRTUAL_ENV=str(tmp_path / 'other')))
    assert out.returncode != 0 and 'the active venv' in out.stderr and not log.exists()


def test_the_venv_pins_are_the_runs_torch_and_sympy_and_nothing_from_the_modules():
    lines = (CLUSTER / 'grace_venv_requirements.txt').read_text().splitlines()
    pins = dict(l.split('==') for l in lines)
    assert all(l and '==' in l and not l.startswith('#') for l in lines)       # pip freeze's own format: diff-able
    from lilq.provenance import REQUIRED_TORCH_VERSION
    assert pins['torch'] == f'{REQUIRED_TORCH_VERSION}+cu126' and pins['sympy'] == '1.14.0'
    assert not {'numpy', 'scipy', 'pytest', 'threadpoolctl'} & set(pins)       # the modules' own



# ---------------------------------------------------------------- pinning (the user's decision, 14 December 2026)

def test_every_a100_process_of_the_remaining_seeds_is_pinned_and_seed0_is_not(made):
    folder, written, *_ = made
    n = 0
    for stage, js in written.items():
        for name in _nets(js):
            if '_gpu_' not in name:
                continue
            text = (folder / name).read_text()
            body = text.split('set -euo pipefail\n', 1)[1]
            starts = re.findall(r'export CUDA_VISIBLE_DEVICES=(\S+)\n +until_end (.*)', body)
            assert len(starts) == 5                                     # solo, two gate runs, two parts
            for cvd, cmd in starts:
                i = cvd[-1]
                assert cvd == f'$u{i}' and cmd.startswith(f'taskset -c "$c{i}" python '), (name, cvd, cmd)
            assert body.index('affinity-check') < body.index(' solo --bench ')
            n += 1
    assert n
    for f in (CLUSTER / 'package6_item6').glob('p6s_gpu_*.slurm'):
        assert 'taskset' not in f.read_text() and 'gpu_bind' not in f.read_text()


@pytest.mark.skipif(os.name == 'nt', reason='runs the bash job script')
def test_a_pinned_a100_job_runs_every_process_on_its_gpus_cpus(tmp_path):
    folder, written, *_ = _make(tmp_path / 'made')
    name = next(n for js in written.values() for n in _nets(js) if '_gpu_' in n)
    body = (folder / name).read_text().split('set -euo pipefail\n', 1)[1]
    bin_ = tmp_path / 'bin'
    bin_.mkdir()
    scripts = {
        'nvidia-smi': 'case "$*" in *--query-gpu*) echo "0, GPU-aaa, 00000000:07:00.0"; echo "1, GPU-bbb, 00000000:B7:00.0";; '
                      '-L) echo "GPU 0: A100"; echo "GPU 1: A100";; esac\n',
        'taskset': 'echo "taskset $2 for: ${*:3:5}" >> "$LOG"; shift 2; exec "$@"\n',
        'python': 'echo "python $* CVD=${CUDA_VISIBLE_DEVICES:-}" >> "$LOG"\nexit 0\n'}
    for k, v in scripts.items():
        (bin_ / k).write_text('#!/bin/bash\n' + v)
        (bin_ / k).chmod(0o755)
    for bus, cpus in (('0000:07:00.0', '0-46:2'), ('0000:b7:00.0', '1-47:2')):
        d = tmp_path / 'sys' / 'bus' / 'pci' / 'devices' / bus
        d.mkdir(parents=True)
        (d / 'local_cpulist').write_text(cpus + '\n')
    env = dict(os.environ, PATH=f"{bin_}:{os.environ['PATH']}", LOG=str(tmp_path / 'log'), PKG='pkg', RESULTS='res',
               LILQ_SYSFS=str(tmp_path / 'sys'))
    out = subprocess.run(['bash', '-c', 'set -euo pipefail\n' + body], env=env, capture_output=True, text=True, timeout=60)
    assert out.returncode == 0 and 'PAIR' in out.stdout and 'DONE' in out.stdout, out.stdout + out.stderr
    assert 'GPU 0: GPU-aaa, CPUs 0-46:2' in out.stdout and 'GPU 1: GPU-bbb, CPUs 1-47:2' in out.stdout
    log = (tmp_path / 'log').read_text().splitlines()
    runs = [l for l in log if l.startswith('python ') and (' solo ' in l or ' net ' in l)]
    assert len(runs) == 5
    for l in runs:
        gpu = '1' if ('--gate 1' in l or re.search(r'--part (\d+)/', l) and int(re.search(r'--part (\d+)/', l).group(1)) % 2) else '0'
        assert l.endswith('CVD=GPU-aaa' if gpu == '0' else 'CVD=GPU-bbb'), l
    pins = [l for l in log if l.startswith('taskset ')]
    assert sum('0-46:2' in l for l in pins) == 3 and sum('1-47:2' in l for l in pins) == 2


@pytest.mark.skipif(os.name == 'nt', reason='runs the bash job script')
def test_a_pinned_a100_job_stops_before_its_runs_when_the_cpu_lists_overlap(tmp_path):
    folder, written, *_ = _make(tmp_path / 'made')
    name = next(n for js in written.values() for n in _nets(js) if '_gpu_' in n)
    body = (folder / name).read_text().split('set -euo pipefail\n', 1)[1]
    bin_ = tmp_path / 'bin'
    bin_.mkdir()
    scripts = {
        'nvidia-smi': 'case "$*" in *--query-gpu*) echo "0, GPU-aaa, 00000000:07:00.0"; echo "1, GPU-bbb, 00000000:B7:00.0";; '
                      '-L) echo "GPU 0: A100"; echo "GPU 1: A100";; esac\n',
        'taskset': 'echo "taskset $*" >> "$LOG"\n',
        'python': 'echo "python $*" >> "$LOG"\ncase "$*" in *affinity-check*) exit 1;; esac\nexit 0\n'}
    for k, v in scripts.items():
        (bin_ / k).write_text('#!/bin/bash\n' + v)
        (bin_ / k).chmod(0o755)
    for bus in ('0000:07:00.0', '0000:b7:00.0'):
        d = tmp_path / 'sys' / 'bus' / 'pci' / 'devices' / bus
        d.mkdir(parents=True)
        (d / 'local_cpulist').write_text('0-47\n')
    env = dict(os.environ, PATH=f"{bin_}:{os.environ['PATH']}", LOG=str(tmp_path / 'log'), PKG='pkg', RESULTS='res',
               LILQ_SYSFS=str(tmp_path / 'sys'))
    out = subprocess.run(['bash', '-c', 'set -euo pipefail\n' + body], env=env, capture_output=True, text=True,
                         timeout=60)
    assert out.returncode != 0 and 'CANNOT PIN ONE PROCESS EACH: STOPPING' in out.stdout, out.stdout + out.stderr
    log = (tmp_path / 'log').read_text()
    assert 'taskset' not in log and ' solo ' not in log and ' net ' not in log


# ---------------------------------------------------------------- gate retries (the user's decision, 14 December 2026)

def _gate_sim(tmp_path, gate_passes_at):
    """Runs one generated A100 job of the remaining seeds with fake tools; the gate passes at attempt
    ``gate_passes_at`` (None: never). Returns (completed process, log lines)."""
    folder, written, *_ = _make(tmp_path / 'made')
    name = next(n for js in written.values() for n in _nets(js) if '_gpu_' in n)
    body = (folder / name).read_text().split('set -euo pipefail\n', 1)[1]
    bin_ = tmp_path / 'bin'
    bin_.mkdir()
    ok = f'*" gate "*"--attempt {gate_passes_at}"*) exit 0;; ' if gate_passes_at else ''
    scripts = {
        'nvidia-smi': 'case "$*" in *--query-gpu*) echo "0, GPU-aaa, 00000000:07:00.0"; echo "1, GPU-bbb, 00000000:B7:00.0";; '
                      '-L) echo "GPU 0: A100"; echo "GPU 1: A100";; esac\n',
        'taskset': 'shift 2; exec "$@"\n',
        'python': f'echo "python $*" >> "$LOG"\ncase "$*" in {ok}*" gate "*) exit 1;; esac\nexit 0\n'}
    for k, v in scripts.items():
        (bin_ / k).write_text('#!/bin/bash\n' + v)
        (bin_ / k).chmod(0o755)
    for bus, cpus in (('0000:07:00.0', '0-46:2'), ('0000:b7:00.0', '1-47:2')):
        d = tmp_path / 'sys' / 'bus' / 'pci' / 'devices' / bus
        d.mkdir(parents=True)
        (d / 'local_cpulist').write_text(cpus + '\n')
    env = dict(os.environ, PATH=f"{bin_}:{os.environ['PATH']}", LOG=str(tmp_path / 'log'), PKG='pkg', RESULTS='res',
               LILQ_SYSFS=str(tmp_path / 'sys'))
    out = subprocess.run(['bash', '-c', 'set -euo pipefail\n' + body], env=env, capture_output=True, text=True, timeout=60)
    return out, (tmp_path / 'log').read_text().splitlines()


@pytest.mark.skipif(os.name == 'nt', reason='runs the bash job script')
def test_a_failed_gate_is_tried_again_and_the_job_goes_on_at_the_attempt_that_passes(tmp_path):
    out, log = _gate_sim(tmp_path, 3)
    assert out.returncode == 0, out.stdout + out.stderr
    assert 'PAIRING GATE ATTEMPT 1 OF 3 DID NOT PASS' in out.stdout and 'ATTEMPT 2 OF 3 DID NOT PASS' in out.stdout
    assert 'PAIRING GATE PASSED AT ATTEMPT 3 OF 3' in out.stdout and 'STOPPING' not in out.stdout
    gates = [l for l in log if ' gate --' in l]
    assert [re.search(r'--attempt (\d)', l).group(1) for l in gates] == ['1', '2', '3']
    for k in ('1', '2', '3'):                                  # each attempt: the solo and two gate windows
        assert sum(' solo ' in l and l.endswith(f'--attempt {k}') for l in log) == 3
    assert sum(' net ' in l for l in log) == 2                  # then the two timed parts


@pytest.mark.skipif(os.name == 'nt', reason='runs the bash job script')
def test_a_gate_that_fails_three_times_stops_the_job_before_its_runs(tmp_path):
    out, log = _gate_sim(tmp_path, None)
    assert out.returncode == 1 and 'THE PAIRING GATE DID NOT PASS (see above): STOPPING BEFORE THE TIMED RUNS' in out.stdout
    assert sum(' gate --' in l for l in log) == 3 and not any(' net ' in l for l in log)


def test_the_gate_reads_only_the_current_attempts_records(tmp_path, monkeypatch):
    from experiments import a3_networks as a3n
    monkeypatch.setenv('SLURM_JOB_ID', '77')
    cfg = ('bl', 2500, 'nil_n', 1, 'cuda')
    for gate, spe in ((None, 0.0140), (0, 0.0141), (1, 0.0139)):
        d = a3n.check_dir_of(tmp_path, *cfg, gate=gate, weight='lil')
        d.mkdir(parents=True)
        (d / 'run.json').write_text(json.dumps({'evaluations': 1000, 'solver_s': spe * 1000, 'slurm_job_id': '77',
                                                'gate_attempt': 2}))
    stale = a3n.gate(tmp_path, *cfg, 0, weight='lil', attempt=3)       # records of attempt 2: not this attempt's
    assert stale['passed'] is None and 'attempt' in stale['reason']
    row = a3n.gate(tmp_path, *cfg, 0, weight='lil', attempt=2)
    assert row['passed'] is True and row['attempt'] == 2
    files = sorted(p.name for p in (tmp_path / a3n.ITEM / 'networks_checks').glob('gate_*.json'))
    assert files == ['gate_bl_P2500_wlil_nil_n_s1_cuda.json', 'gate_bl_P2500_wlil_nil_n_s1_cuda_attempt2.json',
                     'gate_bl_P2500_wlil_nil_n_s1_cuda_attempt3.json']


def test_the_resubmit_helper_is_as_generated():
    g6 = _module('p6s_gen_for_resubmit', CLUSTER / 'package6_item6' / '_generate_jobs.py')
    path = CLUSTER / 'package6_item6' / 'resubmit_job.sh'
    assert path.read_bytes() == g6.resubmit_script().encode() and b'\r' not in path.read_bytes()


@pytest.mark.skipif(os.name == 'nt', reason='runs the bash resubmit script')
def test_the_resubmit_helper_sends_one_job_and_a_new_report_after_it(tmp_path):
    bin_ = tmp_path / 'bin'
    bin_.mkdir()
    for k, v in {'sbatch': 'n=$(cat "$(dirname "$0")/n" 2>/dev/null || echo 500); echo $((n+1)) > "$(dirname "$0")/n"\n'
                           'echo "$*" >> "$(dirname "$0")/log"; echo $((n+1))\n',
                 'python': f'exec "{sys.executable}" "$@"\n'}.items():
        (bin_ / k).write_text('#!/bin/bash\n' + v)
        (bin_ / k).chmod(0o755)
    env = dict(os.environ, PATH=f"{bin_}:{os.environ['PATH']}", LILQ_ACCOUNT='000000000000', YES='1',
               LILQ_RESULTS=str(tmp_path / 'results'))
    for k in ('CLUSTER', 'LILQ_HOME', 'VIRTUAL_ENV', 'CONDA_PREFIX'):
        env.pop(k, None)
    script = str(CLUSTER / 'package6_item6' / 'resubmit_job.sh')
    run = lambda job, **kw: subprocess.run(['bash', script, job], env=dict(env, **kw), capture_output=True, text=True,
                                           cwd=REPO)
    for bad in ('p6r2_report.slurm', 'p6r2_preflight.slurm', 'p6s_gpu_bl_lil.slurm', 'p6r2_gpu_nothing.slurm', ''):
        out = run(bad, LILQ_HOME_CHECK='0')
        assert out.returncode != 0 and 'STOPPING' in out.stderr, bad
    job = next(p.name for p in (CLUSTER / 'package6_item6').glob('p6r2_gpu_*.slurm'))
    out = run(job)                                       # the second account's checks: LILQ_HOME unset
    assert out.returncode != 0 and 'set LILQ_HOME' in out.stderr and not (bin_ / 'log').exists()
    out = run(job, LILQ_HOME_CHECK='0')
    assert out.returncode == 0, out.stdout + out.stderr
    lines = (bin_ / 'log').read_text().splitlines()
    assert len(lines) == 2 and lines[0].endswith(job) and '--account=000000000000' in lines[0]
    assert '--dependency=afterany:501' in lines[1] and lines[1].endswith('p6r2_report.slurm')


def test_freeze_times_adds_a_stages_rows_keeps_the_others_and_refuses_a_change(tmp_path):
    path = tmp_path / 'times.json'
    path.write_text(json.dumps({'bl|wnominal|P64|nil_n|cpu': 25.0}))
    d = p66.run_dir_of(tmp_path, 'bl_gravity30', 64, 'nil_n', 0, 'cpu', 'nominal', False)
    d.mkdir(parents=True)
    rec = {'benchmark': 'bl_gravity30', 'weight': 'nominal', 'P': 64, 'deep': False, 'method_key': 'nil_n',
           'device': 'cpu', 'time_s': 30.0}
    (d / 'run.json').write_text(json.dumps(rec))
    rows = J.freeze_times(tmp_path, path)
    assert rows == {'bl|wnominal|P64|nil_n|cpu': 25.0, 'bl_gravity30|wnominal|P64|nil_n|cpu': 30.0}
    assert J.freeze_times(tmp_path, path) == rows                           # the same stage again: no change
    (d / 'run.json').write_text(json.dumps({**rec, 'time_s': 31.0}))
    with pytest.raises(ValueError):
        J.freeze_times(tmp_path, path)


# ---------------------------------------------------------------- the gravity case (stages p6q1 and p6q2)

GRAVITY = ('bl_gravity30',)


def _make_gravity(tmp_path, first_su=2000):
    choices, times = _seed0(tmp_path / 'seed0', GRAVITY)
    copy = tmp_path / 'repo' / 'scripts' / 'cluster'
    shutil.copytree(CLUSTER, copy, ignore=shutil.ignore_patterns('__pycache__', 'p6q[12]_*', 'submit_p6q*'))
    written = GR.generate(times, 'memo', first_su, out=copy / 'package6_item6', choices=choices, case='gravity')
    return copy / 'package6_item6', written, choices, times


@pytest.fixture
def gravity(tmp_path):
    return _make_gravity(tmp_path)


def test_gravity_every_remaining_run_is_in_one_job_once_and_viscous_files_are_untouched(gravity):
    folder, written, choices, _ = gravity
    assert set(written) == {'p6q1', 'p6q2'}
    assert sorted(p.name for p in folder.glob('p6r[12]_*.slurm')) == sorted(p.name for p in CLUSTER.glob('package6_item6/p6r[12]_*.slurm'))
    seen = {}
    for stage, js in written.items():
        for name in _nets(js):
            assert name.startswith(f'{stage}_') and 'bl_gravity30' in name
            for b, w, d, part in re.findall(r' net --stage rest --bench (\S+) --weight (\S+) --device (\S+) --part (\S+) ',
                                            (folder / name).read_text()):
                seen.setdefault((b, w, d), []).append(part)
    assert set(seen) == {('bl_gravity30', w, d) for w in p66.WEIGHTS for d in ('cpu', 'cuda')}
    for (b, w, d), parts in seen.items():
        runs = J.rest_runs(b, w, d, choices)
        got = [r for p in parts for r in J.part_of(runs, p)]
        assert sorted(got) == sorted(runs) and len(got) == len(set(got))
    assert GR.su_requested(written['p6q1']) <= 2000


def test_gravity_preflights_check_p6gs_inputs_copy_the_reference_and_run_s3_on_gravity(gravity):
    folder, written, *_ = gravity
    for stage in written:
        pre = (folder / f'{stage}_preflight.slurm').read_text()
        for f in GR.GRAVITY_INPUTS:
            assert f in pre, f
        assert 'data/package6/item6_device_choice.json' in GR.GRAVITY_INPUTS
        assert f'sha256sum -c --quiet "$OLDPWD/{GR.GRAVITY_MANIFEST}"' in pre
        assert f'cp "$RESULTS/package6_delivered"/{GR.GRAVITY_REFERENCE} "$PKG/{p66.GRAVITY_REFERENCE}/"' in pre
        assert GR.REFERENCE not in pre                                   # not the viscous reference
        assert 'list --stage rest --bench bl_gravity30' in pre and 's3 --out "$PKG" --bench bl_gravity30' in pre
        assert pre.index('sha256sum') < pre.index('cp "$RESULTS') < pre.index('pytest') < pre.index('k1n') < pre.index(' s3 ')
        assert f'results/{GR.RESULTS_DIR[stage]}' in pre
        rep = (folder / f'{stage}_report.slurm').read_text()
        assert f'stage_report.py --stage {stage} ' in rep and 'pairing --check-item P6_6/rest/gpu_bl_gravity30_' in rep \
            or not [n for n in written[stage] if '_gpu_' in n]


def test_gravity_stages_and_their_run_folders():
    env = (CLUSTER / 'env.sh').read_text()
    assert 'p6q1) export PKG="$RESULTS/package6_item6_gravity_rest1"' in env
    assert 'p6q2) export PKG="$RESULTS/package6_item6_gravity_rest2"' in env
    assert '|p6h|p6g|p6q1|p6q2|p6x|p6o)$' in (CLUSTER / 'sbatch.sh').read_text()
    assert 'LILQ_WAVE" == p6q1 || "$LILQ_WAVE" == p6q2' in (CLUSTER / 'submit_lib.sh').read_text()
    st = _module('stage_report', CLUSTER / 'package2' / 'stage_report.py').STAGES
    assert st['p6q1'] == 'package6_item6_gravity_rest1' and st['p6q2'] == 'package6_item6_gravity_rest2'
    helper = (CLUSTER / 'package6_item6' / 'resubmit_job.sh').read_text()
    assert '^(p6r1|p6r2|p6h|p6q1|p6q2)_' in helper and '" p6r2 p6q2 " == *" $stage "*' in helper


def test_the_frozen_gravity_choices_and_times_cover_its_remaining_runs():
    """The committed CHOICES_FILE and TIMES_FILE hold the gravity case's seed 0 (stage p6g)."""
    for w in p66.WEIGHTS:
        for d in ('cpu', 'cuda'):
            assert J.rest_runs('bl_gravity30', w, d)
    times = json.loads(J.TIMES_FILE.read_text())
    assert sum(k.startswith('bl_gravity30|') for k in times) == 84


@pytest.mark.skipif(os.name == 'nt', reason='runs the bash submission scripts')
def test_gravity_dry_runs_check_every_job_and_chain_them(tmp_path):
    folder, written, *_ = _make_gravity(tmp_path / 'made')
    for stage, js in written.items():
        env, log = _fake_cluster(tmp_path / f'{stage}_dry', True)
        out = subprocess.run(['bash', str(folder / f'submit_{stage}.sh')], env=env, capture_output=True, text=True)
        assert out.returncode == 0 and 'DRY RUN OK' in out.stdout, out.stdout + out.stderr
        assert f"the gravity case's remaining seeds, part {stage[-1]} (results/package6_item6_gravity_rest{stage[-1]})" in out.stdout
        names = sorted(re.search(r'(p6q[12]_[a-z0-9_]+)\.slurm', l).group(1) for l in log.read_text().splitlines())
        assert names == sorted(n[:-6] for n in js)
        env, log = _fake_cluster(tmp_path / f'{stage}_run', False)
        out = subprocess.run(['bash', str(folder / f'submit_{stage}.sh')], env=env, capture_output=True, text=True)
        assert out.returncode == 0, out.stdout + out.stderr
        lines = log.read_text().splitlines()
        assert '--dependency' not in lines[0] and all('--dependency=afterok:101 ' in l for l in lines[1:-1])
        assert re.search(r'--dependency=afterany:(\S+)', lines[-1]).group(1) == ':'.join(str(102 + i) for i in range(len(lines) - 2))


def test_an_advisors_override_replaces_the_rules_device_and_survives_a_refreeze(tmp_path, monkeypatch):
    choices, _ = _seed0(tmp_path / 'seed0', GRAVITY)          # made up: the CPU at the nominal weight
    key = J.choice_key('bl_gravity30', 2500, False, 'nominal')
    assert json.loads(choices.read_text())[key]['device'] == 'cpu'
    monkeypatch.setattr(J, 'OVERRIDES', {key: ('cuda', 'a ruling')})
    rows = J.freeze_choices(tmp_path / 'seed0', GRAVITY, path=choices)
    assert (rows[key]['device'], rows[key]['rule_device'], rows[key]['override']) == ('cuda', 'cpu', 'a ruling')
    assert J.chosen_device('bl_gravity30', 2500, False, 'nominal', choices) == 'cuda'
    assert J.freeze_choices(tmp_path / 'seed0', GRAVITY, path=choices) == rows
    d = p66.run_dir_of(tmp_path / 'seed0', 'bl_gravity30', 2500, 'nil_n', 0, 'cuda', 'nominal', False)
    (d / 'run.json').write_text(json.dumps({'time_s': 1100.0, 'solver_s': 1099.0, 'exit': 'test', 'test': 'change'}))
    with pytest.raises(ValueError):                             # the rule's device changed under the ruling
        J.freeze_choices(tmp_path / 'seed0', GRAVITY, path=choices)


def test_the_gravity_tie_at_p2500_the_lil_weight_runs_on_the_a100():
    """The advisor's reply to the gravity rows, Section 1."""
    assert J.chosen_device('bl_gravity30', 2500, False, 'lil') == 'cuda'
    row = json.loads(J.CHOICES_FILE.read_text())['bl_gravity30_P2500_wlil']
    assert row['rule_device'] == 'cpu' and row['both_budget'] is True and 'tie' in row['override']
