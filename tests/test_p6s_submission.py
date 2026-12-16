"""Package 6, item 6, the seed-0 stage (stage p6s): the job scripts (as generated, LF), their classes and
the SU plan, every run of the stage in a job, the OpenMP check and record before any run, the inputs, the
p6s stage in the cluster scripts and the report, and the submission script (bash): every job once, in order,
with its dependencies, and the dry run; the A100 jobs' gate and the Adam-large job's skip (bash)."""

import importlib.util
import os
import re
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
P6S = REPO / 'scripts' / 'cluster' / 'package6_item6'
SUBMIT = P6S / 'submit_p6s.sh'


def _module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


GEN = _module('p6s_generate_jobs', P6S / '_generate_jobs.py')
from experiments import p6_6_jobs as J          # noqa: E402
from experiments import p6_6_lil as L           # noqa: E402
from experiments import p6_6_networks as p66    # noqa: E402

JOBS = tuple(n[:-6] for n in GEN.jobs())


def _text(name):
    return (P6S / f'{name}.slurm').read_text()


def _body(name):
    return _text(name).split('set -euo pipefail\n', 1)[1]


def test_job_scripts_their_classes_and_the_su_plan():
    js = GEN.jobs()
    assert {p.stem for p in P6S.glob('p6s_*.slurm')} == set(JOBS)
    assert len(JOBS) == 20
    for name in JOBS:
        short, cls = js[f'{name}.slurm'][:2]
        t = _text(name)
        assert re.search(rf'^# lilq-resources: {cls} ', t, re.M), name
        assert f'#SBATCH --job-name=lilq-p6s-{short}\n' in t, name       # the report finds the logs by it
        assert 'source scripts/cluster/env.sh\nset -euo pipefail\n' in t, name
        expected = {'p6s_preflight': 'cpu', 'p6s_report': 'cpu'}.get(name, 'gpu-pair' if '_gpu' in name else 'timed-cpu')
        assert cls == expected, name
    text = SUBMIT.read_text()
    assert f'{GEN.su_requested(js):,.0f} SU requested' in text and f'{GEN.su_upper(js):,.0f} SU if every run' in text
    assert GEN.su_upper(js) <= GEN.su_requested(js) < 15000          # under the FY2027 account's balance at the start
    # every walltime covers its upper bound (each run to the safeguard) times MARGIN
    for short, cls, wall, e, *_ in js.values():
        assert GEN.hours(wall) * 3600 >= e * GEN.MARGIN, short
    # the report's step limits fit its walltime
    limits = [int(m) for m in re.findall(r'timeout (\d+)m ', _text('p6s_report'))]
    assert sum(limits) < GEN.hours(js['p6s_report.slurm'][2]) * 60


def test_job_scripts_are_as_generated_and_lf(tmp_path, monkeypatch):
    monkeypatch.setattr(GEN, 'HERE', tmp_path)
    GEN.main()
    for p in tmp_path.iterdir():
        assert p.read_bytes() == (P6S / p.name).read_bytes(), p.name
        assert b'\r\n' not in p.read_bytes(), p.name


def test_every_run_of_the_stage_is_in_a_job():
    """The LiL runs of 8.3 (each problem's job), and the seed-0 network runs of each problem, weight and
    device (one job each; the A100 jobs in two parts that cover the list), Adam then L-BFGS at the large sizes
    on both devices' jobs for every problem and weight, and S5's repeats."""
    for bench in J.STAGE_BENCHES:
        assert re.search(rf'p6_6_jobs.py --require-openmp module lil --bench {bench} ', _body(f'p6s_lil_{bench}'))
        assert L.SIZES[bench]
        for weight in p66.WEIGHTS:
            cpu = _body(f'p6s_cpu_{bench}_{weight}')
            assert f'net --bench {bench} --weight {weight} --device cpu ' in cpu and '--part' not in cpu
            gpu = _body(f'p6s_gpu_{bench}_{weight}')
            parts = re.findall(rf'net --bench {bench} --weight {weight} --device cuda --part (\d)/2 ', gpu)
            assert parts == ['0', '1']
            runs = J.seed0_runs(bench, weight, 'cuda')
            assert sorted(J.part_of(runs, '0/2') + J.part_of(runs, '1/2')) == sorted(runs)
            for device in ('cpu', 'cuda'):
                adam = _body(f'p6s_adam_{"cpu" if device == "cpu" else "gpu"}')
                assert f'adam-large --bench {bench} --weight {weight} --device {device} ' in adam
    assert 'repeat --device cpu' in _body('p6s_repeat_cpu') and 'repeat --device cuda' in _body('p6s_adam_gpu')
    counts = J.stage_counts()
    assert sum(v for k, v in counts.items() if k != 'adam_large') == 256 and counts['adam_large'] == 12


def test_the_run_lists_are_8_4s():
    for bench in J.STAGE_BENCHES:
        for weight in p66.WEIGHTS:
            cpu, gpu = J.seed0_runs(bench, weight, 'cpu'), J.seed0_runs(bench, weight, 'cuda')
            small = [P for P in p66.SIZES[bench] if P <= 1024]
            assert {s for *_, s in cpu + gpu} == {0}
            assert {(P, m) for P, d, m, _ in cpu if P <= 1024} == {(P, m) for P in small
                                                                    for m in ('nil_n', 'nil_n_adam', 'nil_q', 'trf')}
            assert {(P, m) for P, d, m, _ in gpu if P <= 1024} == {(P, m) for P in small
                                                                    for m in ('nil_n', 'nil_n_adam', 'nil_q', 'lm')}
            large = {(P, d) for P, d in J.LARGE}
            assert {(P, d, m) for P, d, m, _ in cpu if (P, d) in large} == {(P, d, m) for P, d in large
                                                                            for m in ('nil_n', 'trf')}
            assert {(P, d, m) for P, d, m, _ in gpu if (P, d) in large} == {(P, d, m) for P, d in large
                                                                            for m in ('nil_n', 'lm')}
            for P, deep, method, _ in cpu + gpu:
                assert not (method == 'nil_q' and (deep or P > 1024))
    assert J.repeat_runs('cpu') == [(64, False, m, 0) for m in ('nil_n', 'nil_n_adam', 'nil_q', 'trf')]
    assert J.repeat_runs('cuda') == [(64, False, 'lm', 0)]


def test_device_choice_is_the_replys_rule(tmp_path):
    """1.3: the shorter time_s at the exit of the seed-0 L-BFGS run, per weight; None while one is missing."""
    import json
    def put(device, time_s, exit_='budget', weight='lil'):
        d = p66.run_dir_of(tmp_path, 'pb', 2500, 'nil_n', 0, device, weight)
        d.mkdir(parents=True)
        (d / 'run.json').write_text(json.dumps({'time_s': time_s, 'solver_s': time_s - 1, 'exit': exit_, 'test': None}))
    put('cpu', 1201.5)
    assert J.choose(tmp_path, 'pb', 2500, False, 'lil')['device'] is None
    put('cuda', 1200.9)
    row = J.choose(tmp_path, 'pb', 2500, False, 'lil')
    assert row['device'] == 'cuda' and row['both_budget'] is True
    assert J.choice_path(tmp_path, 'pb', 2500, False, 'lil').exists()
    assert J.adam_large_runs(tmp_path, 'pb', 'lil', 'cuda') == [(2500, False, 'nil_n_adam', 0)]
    assert J.adam_large_runs(tmp_path, 'pb', 'lil', 'cpu') == []
    put('cpu', 300.0, 'test', 'nominal')
    put('cuda', 400.0, 'test', 'nominal')
    assert J.choose(tmp_path, 'pb', 2500, False, 'nominal')['device'] == 'cpu'      # chosen per weight


def test_a_configuration_with_no_device_chosen_is_reported_and_fails_the_adam_job(tmp_path, capsys):
    """A seed-0 L-BFGS run missing (its network job failed or ran out of time): the Adam then L-BFGS jobs say
    so, by name, and end in failure; ``list`` keeps stdout to the count the A100 job reads."""
    import json
    for device in ('cpu', 'cuda'):                     # P = 2,500 chosen; the deep network's runs missing
        d = p66.run_dir_of(tmp_path, 'pb', 2500, 'nil_n', 0, device, 'lil')
        d.mkdir(parents=True)
        (d / 'run.json').write_text(json.dumps({'time_s': 9.0 if device == 'cpu' else 5.0, 'solver_s': 1.0,
                                                'exit': 'test', 'test': 'gtol'}))
    assert J.unchosen(tmp_path, 'pb', 'lil') == [J.size_name(J.DEEP_P, True)]
    with pytest.raises(SystemExit, match='no device chosen'):
        J.main(['adam-large', '--bench', 'pb', '--weight', 'lil', '--device', 'cpu', '--out', str(tmp_path)])
    out = capsys.readouterr().out
    assert 'NO DEVICE CHOSEN: pb P8x20 wlil' in out and 'no runs for this device' in out
    J.main(['list', '--stage', 'adam-large', '--device', 'cuda', '--out', str(tmp_path)])
    got = capsys.readouterr()
    assert got.out.strip() == '1' and 'NO DEVICE CHOSEN: pb P8x20 wlil' in got.err


def _seed0_lbfgs(root, bench, weight, cpu_s, cuda_s):
    """Seed-0 L-BFGS run.json files at both large sizes: the CPU faster when cpu_s < cuda_s."""
    import json
    for P, deep in J.LARGE:
        for device, t in (('cpu', cpu_s), ('cuda', cuda_s)):
            d = p66.run_dir_of(root, bench, P, 'nil_n', 0, device, weight, deep)
            d.mkdir(parents=True)
            (d / 'run.json').write_text(json.dumps({'time_s': t, 'solver_s': t - 1, 'exit': 'budget', 'test': None}))


def _frozen(tmp_path):
    """A choices file: the CPU chosen at the nominal weight, the A100 at the LiL weight, every problem."""
    for bench in J.STAGE_BENCHES:
        _seed0_lbfgs(tmp_path, bench, 'nominal', 1201.0, 1202.0)
        _seed0_lbfgs(tmp_path, bench, 'lil', 1203.0, 1201.5)
    path = tmp_path / 'choices.json'
    J.freeze_choices(tmp_path, path=path)
    return path


def test_the_remaining_seeds_are_8_4s(tmp_path):
    """Seeds 1 to 4 up to 1,024 parameters (L-BFGS, Adam then L-BFGS, NiL-Q on both devices; the LM on the
    A100); seeds 1 and 2 at the large sizes, L-BFGS and Adam then L-BFGS on the chosen device and the LM on
    the A100; no trf, no seed 0. 800 runs: 728 small and 72 large."""
    path = _frozen(tmp_path)
    total = {'small': 0, 'large': 0}
    for bench in J.STAGE_BENCHES:
        small = [P for P in p66.SIZES[bench] if P <= 1024]
        for weight in p66.WEIGHTS:
            chosen = 'cpu' if weight == 'nominal' else 'cuda'
            for device in ('cpu', 'cuda'):
                runs = J.rest_runs(bench, weight, device, path)
                assert len(set(runs)) == len(runs) and all(m != 'trf' and s != 0 for _, _, m, s in runs)
                methods = ('nil_n', 'nil_n_adam', 'nil_q') + (('lm',) if device == 'cuda' else ())
                assert {(P, m, s) for P, d, m, s in runs if not d and P <= 1024} == {
                    (P, m, s) for P in small for m in methods for s in (1, 2, 3, 4)}
                large = {(P, d, m, s) for P, d, m, s in runs if d or P > 1024}
                want = {(P, d, m, s) for P, d in J.LARGE for s in (1, 2)
                        for m in (('nil_n', 'nil_n_adam') if device == chosen else ()) + (('lm',) if device == 'cuda' else ())}
                assert large == want
                total['small'] += len(runs) - len(large)
                total['large'] += len(large)
    assert total == {'small': 728, 'large': 72}


def test_frozen_choices_refuse_a_missing_or_changed_device(tmp_path):
    path = _frozen(tmp_path)
    rows = __import__('json').loads(path.read_text())
    assert len(rows) == 12 and rows['pb_P8x20_wlil']['device'] == 'cuda' and path.read_bytes().endswith(b'}\n')
    assert J.chosen_device('bl', 2500, False, 'nominal', path) == 'cpu'
    with pytest.raises(KeyError, match='freeze-choices'):
        J.chosen_device('bl_gravity30', 2500, False, 'nominal', path)
    import shutil
    shutil.rmtree(p66.run_dir_of(tmp_path, 'bl', 2500, 'nil_n', 0, 'cuda', 'lil'))
    with pytest.raises(ValueError, match='no device chosen'):
        J.freeze_choices(tmp_path, path=path)
    other = tmp_path / 'other'
    _seed0_lbfgs(other, 'bl', 'nominal', 1205.0, 1201.0)              # the A100 now: a changed choice
    _seed0_lbfgs(other, 'bl', 'lil', 1205.0, 1201.0)
    with pytest.raises(ValueError, match='cpu in choices.json, cuda now'):
        J.freeze_choices(other, benches=('bl',), path=path)


def test_every_job_checks_the_openmp_library_and_records_itself_before_any_run():
    import importlib.util as iu
    for d in GEN.DRIVERS:
        assert iu.find_spec(f'experiments.{d}') is not None, d
    for job in JOBS:
        body = _body(job)
        record = body.index('p4_checks.py provenance --out "$PKG" --name ')
        runs = [m.start() for m in re.finditer(r'python experiments/p6_(6_jobs|checks)\.py', body)]
        if job == 'p6s_report':
            assert 'require_openmp' not in body and record < runs[0]
            continue
        check = body.index(f"for m in {' '.join(GEN.DRIVERS)}; do")
        assert "require_openmp('module')" in body[check:record]
        assert check < record < min(runs), job
        if job != 'p6s_preflight':                 # every run carries the check too
            for line in re.findall(r'python experiments/p6_6_jobs\.py [^\n]*', body):
                cmd = re.match(r'python experiments/p6_6_jobs\.py (?:--require-openmp module )?(\S+)', line).group(1)
                if cmd in ('net', 'lil', 'adam-large', 'repeat', 'solo'):   # the commands that run something
                    assert '--require-openmp module' in line, (job, line)
    for job in JOBS:
        threads = 'OMP_NUM_THREADS=24' if ('_gpu' in job) else 'OMP_NUM_THREADS=48'
        if job not in ('p6s_preflight', 'p6s_report'):
            assert _body(job).index(threads) < _body(job).index('--name '), job


def test_every_input_is_checked_and_exists():
    pre = _text('p6s_preflight')
    for f in GEN.INPUTS:
        assert f in pre, f
    ref = REPO.parent / 'results' / 'package2_results' / 'reference'
    for f in GEN.INPUTS:
        if f.startswith('"$RESULTS/package2_stage2/reference"'):
            if not ref.exists():
                pytest.skip('the delivered results are not on this machine')
            assert (ref / f.split('/')[-1]).exists(), f
        else:
            assert (REPO / f).exists(), f


def test_p6s_is_a_stage_of_the_cluster_scripts():
    cluster = REPO / 'scripts' / 'cluster'
    assert 'p6s)  export PKG="$RESULTS/package6_item6_seed0"' in (cluster / 'env.sh').read_text()
    assert '|a3e|a3f|p6|p6s|p6r1|p6r2|p6a|p6h|p6g|p6q1|p6q2|p6x|p6o)$' in (cluster / 'sbatch.sh').read_text()
    assert 'LILQ_WAVE" == p6s' in (cluster / 'submit_lib.sh').read_text()
    assert _module('stage_report', cluster / 'package2' / 'stage_report.py').STAGES['p6s'] == 'package6_item6_seed0'


def test_stage_report_packs_the_seed0_stage(tmp_path, monkeypatch):
    sr = _module('stage_report', REPO / 'scripts' / 'cluster' / 'package2' / 'stage_report.py')
    pkg = tmp_path / 'results' / 'package6_item6_seed0' / 'P6_6' / 'networks' / 'pb_P100_wlil' / 'nil_n_s0_cpu'
    pkg.mkdir(parents=True)
    (pkg / 'run.json').write_text('{}\n')
    logs = tmp_path / 'logs'
    logs.mkdir()
    for name in ('lilq-p6s-gpu-pb-lil.601.out', 'lilq-p6s-report.699.out', 'lilq-p6-report.501.out'):
        (logs / name).write_text('log\n')
    monkeypatch.setenv('SLURM_JOB_ID', '699')
    monkeypatch.delenv('CLUSTER', raising=False)
    tar_path = sr.report('p6s', tmp_path / 'results', logs_dir=logs, sacct=False)
    assert tar_path.name == 'package6_item6_seed0.tar.gz'
    with tarfile.open(tar_path) as tar:
        names = set(tar.getnames())
    assert {'package6_item6_seed0/P6_6/networks/pb_P100_wlil/nil_n_s0_cpu/run.json',
            'package6_item6_seed0/slurm_logs/lilq-p6s-gpu-pb-lil.601.out'} <= names
    assert not any('report.699' in n or 'p6-report' in n for n in names)


# ---------------------------------------------------------------- the submission script and the jobs (bash)

def _fake_cluster(tmp_path, dry):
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
    return re.search(r'(p6s_[a-z0-9_]+)\.slurm', line).group(1)


@pytest.mark.skipif(os.name == 'nt', reason='runs the bash submission script')
def test_dry_run_checks_all_20_jobs_and_submits_nothing(tmp_path):
    env, log = _fake_cluster(tmp_path, True)
    out = subprocess.run(['bash', str(SUBMIT)], env=env, capture_output=True, text=True)
    assert out.returncode == 0 and 'DRY RUN OK' in out.stdout, out.stdout + out.stderr
    assert 'Package 6, item 6, the seed-0 stage (results/package6_item6_seed0)' in out.stdout
    lines = log.read_text().splitlines()
    assert len(lines) == 20 and all('--account=000000000000' in l and '--test-only' in l for l in lines)
    assert not any('--dependency' in l for l in lines)
    js = GEN.jobs()
    for l in lines:
        cls = js[f'{_job(l)}.slurm'][1]
        assert ('--exclusive' in l) == (cls == 'timed-cpu'), l
        assert ('gpu:a100:2' in l) == (cls == 'gpu-pair'), l


@pytest.mark.skipif(os.name == 'nt', reason='runs the bash submission script')
def test_submission_chains_the_jobs(tmp_path):
    env, log = _fake_cluster(tmp_path, False)
    out = subprocess.run(['bash', str(SUBMIT)], env=env, capture_output=True, text=True)
    assert out.returncode == 0, out.stdout + out.stderr
    lines = log.read_text().splitlines()
    order = [_job(l) for l in lines]
    assert sorted(order) == sorted(JOBS) and order[0] == 'p6s_preflight' and order[-1] == 'p6s_report'
    ids = {_job(l): 101 + i for i, l in enumerate(lines)}
    by = {_job(l): l for l in lines}
    pre = ids['p6s_preflight']
    runs = [j for j in JOBS if j.startswith(('p6s_lil_', 'p6s_cpu_', 'p6s_gpu_'))]
    assert '--dependency' not in by['p6s_preflight']
    for job in runs:
        assert f'--dependency=afterok:{pre} ' in by[job], job
    for job in ('p6s_repeat_cpu', 'p6s_adam_cpu', 'p6s_adam_gpu'):
        dep = re.search(r'--dependency=(\S+)', by[job]).group(1)
        assert dep.startswith(f'afterok:{pre},afterany:') and all(f':{ids[j]}' in dep for j in runs), job
    rep = re.search(r'--dependency=(\S+)', by['p6s_report']).group(1)
    assert rep.startswith('afterany:') and all(f':{ids[j]}' in rep for j in JOBS[1:-1]) and f':{pre}' not in rep


def _stand_in(tmp_path, script):
    bin_ = tmp_path / 'bin'
    bin_.mkdir()
    for name, text in script.items():
        (bin_ / name).write_text('#!/bin/bash\n' + text)
        (bin_ / name).chmod(0o755)
    return dict(os.environ, PATH=f"{bin_}:{os.environ['PATH']}", LOG=str(tmp_path / 'log'), PKG='pkg', RESULTS='res')


@pytest.mark.skipif(os.name == 'nt', reason='runs the bash job script')
def test_a_gpu_job_stops_before_its_runs_when_the_gate_fails(tmp_path):
    env = _stand_in(tmp_path, {
        'python': 'echo "python $* CVD=${CUDA_VISIBLE_DEVICES:-}" >> "$LOG"\ncase "$*" in *" gate "*) exit 1;; esac\nexit 0\n',
        'nvidia-smi': 'echo "GPU 0: A100"; echo "GPU 1: A100"\n'})
    out = subprocess.run(['bash', '-c', 'set -euo pipefail\n' + _body('p6s_gpu_pb_lil')], env=env,
                         capture_output=True, text=True, timeout=60)
    assert out.returncode != 0 and 'THE PAIRING GATE DID NOT PASS' in out.stdout
    log = (tmp_path / 'log').read_text()
    assert ' solo --bench pb --weight lil ' in log and '--gate 0' in log and '--gate 1' in log
    assert ' net ' not in log                                       # no timed run


@pytest.mark.skipif(os.name == 'nt', reason='runs the bash job script')
def test_a_gpu_job_runs_both_parts_after_the_gate(tmp_path):
    env = _stand_in(tmp_path, {'python': 'echo "python $* CVD=${CUDA_VISIBLE_DEVICES:-}" >> "$LOG"\nexit 0\n',
                               'nvidia-smi': 'echo "GPU 0: A100"; echo "GPU 1: A100"\n'})
    out = subprocess.run(['bash', '-c', 'set -euo pipefail\n' + _body('p6s_gpu_bl_nominal')], env=env,
                         capture_output=True, text=True, timeout=60)
    assert out.returncode == 0 and 'PAIR DONE' in out.stdout, out.stdout + out.stderr
    log = (tmp_path / 'log').read_text().splitlines()
    nets = [l for l in log if ' net ' in l]
    assert sorted(nets) == sorted(['python experiments/p6_6_jobs.py --require-openmp module net --bench bl --weight nominal '
                                   f'--device cuda --part {i}/2 --out pkg --reference-dir res/package2_stage2/reference CVD={i}'
                                   for i in (0, 1)])


@pytest.mark.skipif(os.name == 'nt', reason='runs the bash job script')
def test_the_adam_gpu_job_runs_only_the_repeat_when_nothing_chose_the_a100(tmp_path):
    env = _stand_in(tmp_path, {'python': 'echo "python $*" >> "$LOG"\ncase "$*" in *"list --stage adam-large"*) echo 0;; esac\nexit 0\n',
                               'nvidia-smi': 'echo "GPU 0: A100"; echo "GPU 1: A100"\n'})
    out = subprocess.run(['bash', '-c', 'set -euo pipefail\n' + _body('p6s_adam_gpu')], env=env,
                         capture_output=True, text=True, timeout=60)
    assert out.returncode == 0 and 'the repeat only' in out.stdout, out.stdout + out.stderr
    log = (tmp_path / 'log').read_text()
    assert 'repeat --device cuda' in log and ' solo ' not in log and 'adam-large --bench' not in log
