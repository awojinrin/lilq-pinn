"""Package 6, item 6, the gravity case's LiL runs and seed 0 (stage p6g): its generator, its jobs, its inputs and
the pinned A100 pairs."""
import importlib.util
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
CLUSTER = REPO / 'scripts' / 'cluster'
HERE = CLUSTER / 'package6_item6'
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def _module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


GG = _module('p6g_generate', HERE / '_generate_gravity.py')
from experiments import p6_6_jobs as J          # noqa: E402
from experiments import p6_6_lil as L           # noqa: E402
from experiments import p6_6_networks as p66    # noqa: E402
from experiments.p4_common import part_of      # noqa: E402

B = 'bl_gravity30'
NETS = [f'p6g_lil_{B}', f'p6g_cpu_{B}_nominal', f'p6g_cpu_{B}_lil', f'p6g_gpu_{B}_nominal', f'p6g_gpu_{B}_lil']
NAMES = ['p6g_preflight'] + NETS + ['p6g_adam_cpu', 'p6g_adam_gpu', 'p6g_report']


def _body(name):
    return (HERE / f'{name}.slurm').read_text().split('set -euo pipefail\n', 1)[1]


def test_the_jobs_are_as_generated_and_lf(tmp_path):
    GG.main(tmp_path)
    assert sorted(p.stem for p in tmp_path.glob('*.slurm')) == sorted(NAMES)
    assert sorted(p.stem for p in HERE.glob('p6g_*.slurm')) == sorted(NAMES)
    for p in list(tmp_path.glob('*.slurm')) + [tmp_path / 'submit_p6g.sh']:
        assert p.read_bytes() == (HERE / p.name).read_bytes(), p.name
        assert b'\r' not in p.read_bytes()


def test_the_stage_is_gravity_only_its_lil_runs_and_seed_0_at_both_weights():
    assert f'lil --bench {B} ' in _body(f'p6g_lil_{B}') and L.SIZES[B] == tuple(p * p for p in range(8, 49, 8))
    for w in p66.WEIGHTS:
        assert f'net --bench {B} --weight {w} --device cpu ' in _body(f'p6g_cpu_{B}_{w}')
        gpu = _body(f'p6g_gpu_{B}_{w}')
        assert [p for p in ('0/2', '1/2') if f'net --bench {B} --weight {w} --device cuda --part {p} ' in gpu] == ['0/2', '1/2']
    for name in NAMES:
        body = _body(name)
        assert not re.search(r'--bench (bl|pb|bratu_type) ', body), name          # no other problem
        assert ' repeat ' not in body, name                                         # S5 was the seed-0 stage's
    adam = {k: _body(f'p6g_adam_{k}') for k in ('cpu', 'gpu')}
    for w in p66.WEIGHTS:
        assert f'adam-large --bench {B} --weight {w} --device cpu ' in adam['cpu']
        assert all(f'adam-large --bench {B} --weight {w} --device cuda --part {p} ' in adam['gpu'] for p in ('0/2', '1/2'))
    assert f'list --stage adam-large --device cuda --out "$PKG" --bench {B}' in adam['gpu']


def test_the_a100_jobs_are_pinned_pairs():
    for name in (f'p6g_gpu_{B}_nominal', f'p6g_gpu_{B}_lil', 'p6g_adam_gpu'):
        body = _body(name)
        starts = re.findall(r'export CUDA_VISIBLE_DEVICES=(\S+)\n  until_end (.*)', body)
        assert len(starts) >= 5, name
        for cvd, cmd in starts:
            assert cvd == f'$u{cvd[-1]}' and cmd.startswith(f'taskset -c "$c{cvd[-1]}" python '), (name, cmd)
        assert body.index('affinity-check') < body.index(' solo ') < body.index('PAIRING GATE DID NOT PASS')
    assert '--check-item P6_6/adam_large ' in _body('p6g_adam_gpu')
    report = _body('p6g_report')
    assert 'pairing --out "$PKG" ||' in report and 'pairing --out "$PKG" --check-item P6_6/adam_large' in report
    assert 'stage_report.py --stage p6g' in report


def test_the_preflight_checks_the_inputs_copies_the_reference_and_runs_k5():
    body = _body('p6g_preflight')
    order = ['inputs OK', 'sha256sum -c --quiet', f'cp "$RESULTS/package6_delivered"/{GG.REFERENCE} "$PKG/{p66.GRAVITY_REFERENCE}/"',
             'require_openmp', 'pytest tests/', 'p6_checks.py k5g', f's3 --bench {B} ', 'PREFLIGHT OK']
    at = [body.index(s) for s in order]
    assert at == sorted(at)
    assert f'--package1-tables "$RESULTS/package6_delivered"/{GG.P1_TABLES}' in body


def test_the_manifest_is_the_laptops_inputs():
    lines = (REPO / GG.MANIFEST).read_text().splitlines()
    assert [l.split('  ', 1)[1] for l in lines] == [GG.REFERENCE, GG.P1_TABLES]


def test_the_submission_header_states_the_su_and_the_projection():
    text = (HERE / 'submit_p6g.sh').read_text()
    js = GG.jobs()
    assert f'{GG.g6.su_requested(js):,.0f} SU requested' in text and 'about 2,000' in text


def test_p6g_is_a_stage_of_the_cluster_scripts():
    assert 'p6g)  export PKG="$RESULTS/package6_item6_gravity_seed0"' in (CLUSTER / 'env.sh').read_text()
    assert '|p6a|p6h|p6g)$' in (CLUSTER / 'sbatch.sh').read_text()
    assert 'LILQ_WAVE" == p6g' in (CLUSTER / 'submit_lib.sh').read_text()
    assert _module('sr', CLUSTER / 'package2' / 'stage_report.py').STAGES['p6g'] == 'package6_item6_gravity_seed0'


def test_the_seed0_runs_split_evenly_on_the_a100():
    for w in p66.WEIGHTS:
        runs = J.seed0_runs(B, w, 'cuda')
        assert sorted(part_of(runs, '0/2') + part_of(runs, '1/2')) == sorted(runs)


# ---------------------------------------------------------------- bash

def _fake(tmp_path, scripts):
    bin_ = tmp_path / 'bin'
    bin_.mkdir(parents=True)
    for k, v in scripts.items():
        (bin_ / k).write_text('#!/bin/bash\n' + v)
        (bin_ / k).chmod(0o755)
    return bin_


@pytest.mark.skipif(os.name == 'nt', reason='runs the bash job script')
def test_a_gravity_a100_job_runs_every_process_pinned(tmp_path):
    bin_ = _fake(tmp_path, {
        'nvidia-smi': 'case "$*" in *--query-gpu*) echo "0, GPU-aaa, 00000000:07:00.0"; echo "1, GPU-bbb, 00000000:B7:00.0";; '
                      '-L) echo "GPU 0: A100"; echo "GPU 1: A100";; esac\n',
        'taskset': 'echo "taskset $2" >> "$LOG"; shift 2; exec "$@"\n',
        'python': 'echo "python $* CVD=${CUDA_VISIBLE_DEVICES:-}" >> "$LOG"\nexit 0\n'})
    for bus, cpus in (('0000:07:00.0', '0-46:2'), ('0000:b7:00.0', '1-47:2')):
        d = tmp_path / 'sys' / 'bus' / 'pci' / 'devices' / bus
        d.mkdir(parents=True)
        (d / 'local_cpulist').write_text(cpus + '\n')
    env = dict(os.environ, PATH=f"{bin_}:{os.environ['PATH']}", LOG=str(tmp_path / 'log'), PKG='pkg', RESULTS='res',
               LILQ_SYSFS=str(tmp_path / 'sys'))
    out = subprocess.run(['bash', '-c', 'set -euo pipefail\n' + _body(f'p6g_gpu_{B}_lil')], env=env,
                         capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stdout + out.stderr
    log = (tmp_path / 'log').read_text().splitlines()
    runs = [l for l in log if re.search(r' (net|solo) ', l)]
    assert len(runs) == 5
    for l in runs:
        gpu1 = '--gate 1' in l or '--part 1/2' in l
        assert l.endswith('CVD=GPU-bbb' if gpu1 else 'CVD=GPU-aaa'), l
    assert [l for l in log if l.startswith('taskset')] == ['taskset 0-46:2', 'taskset 0-46:2', 'taskset 1-47:2',
                                                          'taskset 0-46:2', 'taskset 1-47:2']


@pytest.mark.skipif(os.name == 'nt', reason='runs the bash submission script')
def test_the_submission_chains_the_stage_and_checks_the_shell(tmp_path):
    bin_ = _fake(tmp_path, {
        'sbatch': 'n=$(cat "$(dirname "$0")/n" 2>/dev/null || echo 100); echo $((n+1)) > "$(dirname "$0")/n"\n'
                  'echo "$*" >> "$(dirname "$0")/log"; echo $((n+1))\n',
        'python': f'exec "{sys.executable}" "$@"\n'})
    env = dict(os.environ, PATH=f"{bin_}:{os.environ['PATH']}", LILQ_ACCOUNT='000000000000', YES='1',
               LILQ_RESULTS=str(tmp_path / 'results'))
    for k in ('CLUSTER', 'LILQ_HOME', 'VIRTUAL_ENV', 'CONDA_PREFIX'):
        env.pop(k, None)
    out = subprocess.run(['bash', str(HERE / 'submit_p6g.sh')], env=env, capture_output=True, text=True)
    assert out.returncode != 0 and 'STOPPING' in out.stderr and not (bin_ / 'log').exists()   # no venv: refused
    out = subprocess.run(['bash', str(HERE / 'submit_p6g.sh')], env=dict(env, LILQ_HOME_CHECK='0'),
                         capture_output=True, text=True)
    assert out.returncode == 0, out.stdout + out.stderr
    lines = (bin_ / 'log').read_text().splitlines()
    order = [re.search(r'(p6g_\w+)\.slurm', l).group(1) for l in lines]
    assert order[0] == 'p6g_preflight' and order[-1] == 'p6g_report' and sorted(order) == sorted(NAMES)
    assert order[1:6] == NETS
    for l in lines[1:6]:
        assert '--dependency=afterok:101 ' in l
    nets = ':'.join(str(102 + i) for i in range(5))
    for l in lines[6:8]:
        assert f'--dependency=afterok:101,afterany:{nets} ' in l
    assert f'--dependency=afterany:{nets}:107:108 ' in lines[-1] + ' '
