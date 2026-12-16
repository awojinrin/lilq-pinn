"""Package 6, item 6, the CPU-affinity diagnostic (stage p6a): its generator, its job, the GPU-to-CPU binding
and the table of windows."""
import importlib.util
import json
import os
import re
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
CLUSTER = REPO / 'scripts' / 'cluster'
HERE = CLUSTER / 'package6_item6'


def _module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


GA = _module('p6a_generate', HERE / '_generate_affinity.py')
from experiments import p6_6_jobs as J          # noqa: E402

JOB = HERE / 'p6a_affinity.slurm'


def _body():
    return JOB.read_text().split('set -euo pipefail\n', 1)[1]


def test_the_job_is_as_generated_and_lf(tmp_path, monkeypatch):
    monkeypatch.setattr(GA, 'HERE', tmp_path)
    GA.main()
    for name in ('p6a_affinity.slurm', 'submit_p6a.sh'):
        assert (tmp_path / name).read_bytes() == (HERE / name).read_bytes(), name
        assert b'\r' not in (HERE / name).read_bytes()
    text = JOB.read_text()
    assert '#SBATCH --job-name=lilq-p6a-affinity' in text and 'lilq-resources: gpu-pair' in text


def test_the_job_runs_every_window_unpinned_then_pinned_and_prints_the_table():
    body = _body()
    labels = re.findall(r'--label (r\$\{r\}_\w+)', body)
    assert labels == [f'r${{r}}_{m}_{k}_gpu{g}' for m in ('free', 'pinned') for k in ('solo', 'pair') for g in (0, 1)]
    assert 'for r in 1 2; do' in body
    free = body[body.index('_free_solo_gpu0') - 200:body.index('[[ $pin == 1 ]]')]
    assert 'taskset' not in free and 'CUDA_VISIBLE_DEVICES=0;' in free and 'CUDA_VISIBLE_DEVICES=1;' in free
    pinned = body[body.index('[[ $pin == 1 ]]'):body.index('done\necho "THE WINDOWS')]
    assert pinned.count('taskset -c "$c0"') == 2 and pinned.count('taskset -c "$c1"') == 2
    assert 'CUDA_VISIBLE_DEVICES=$u0' in pinned and 'CUDA_VISIBLE_DEVICES=$u1' in pinned
    assert body.index('gpu_bind 1') < body.index('affinity-check') < body.index('for r in')
    assert body.index("require_openmp('module')") < body.index('provenance --out "$PKG" --name affinity')
    for line in re.findall(r'p6_6_jobs\.py [^\n]* window [^\n]*', body):
        assert '--require-openmp module' in line
    assert body.index('affinity --out "$PKG"') < body.index('stage_report.py --stage p6a')
    assert 'OMP_NUM_THREADS=24' in body


def test_cpulists_and_the_check():
    assert J.cpulist('0-3,8,10-11') == [0, 1, 2, 3, 8, 10, 11] and J.cpulist('') == []
    assert J.affinity_check('0-23', '24-47')['passed'] is True
    assert J.affinity_check('0-47', '0-47')['passed'] is False
    assert J.affinity_check('', '24-47')['passed'] is False


def test_the_table_reads_every_window(tmp_path):
    for label, ev, s in (('r1_free_solo_gpu0', 4000, 60.0), ('r1_pinned_pair_gpu1', 4800, 60.0)):
        d = tmp_path / J.AFFINITY_ITEM / label / 'networks_checks' / 'solo_bl_P2500_wlil_nil_n_s0_cuda'
        d.mkdir(parents=True)
        (d / 'run.json').write_text(json.dumps({'label': label, 'evaluations': ev, 'solver_s': s, 'cpu_affinity_n': 24}))
    rows = {r['label']: r for r in J.affinity_table(tmp_path)}
    assert rows['r1_free_solo_gpu0']['s_per_evaluation'] == pytest.approx(0.015)
    assert rows['r1_pinned_pair_gpu1']['s_per_evaluation'] == pytest.approx(0.0125)
    assert (tmp_path / J.AFFINITY_ITEM / 'affinity.json').exists()


def test_p6a_is_a_stage_of_the_cluster_scripts():
    assert 'p6a)  export PKG="$RESULTS/package6_item6_affinity"' in (CLUSTER / 'env.sh').read_text()
    assert '|p6r1|p6r2|p6a|p6h|p6g|p6q1|p6q2|p6x|p6o)$' in (CLUSTER / 'sbatch.sh').read_text()
    assert 'LILQ_WAVE" == p6a' in (CLUSTER / 'submit_lib.sh').read_text()
    assert _module('sr', CLUSTER / 'package2' / 'stage_report.py').STAGES['p6a'] == 'package6_item6_affinity'


# ---------------------------------------------------------------- bash

def _stand_in(tmp_path, scripts):
    bin_ = tmp_path / 'bin'
    bin_.mkdir()
    for name, text in scripts.items():
        (bin_ / name).write_text('#!/bin/bash\n' + text)
        (bin_ / name).chmod(0o755)
    return dict(os.environ, PATH=f"{bin_}:{os.environ['PATH']}", LOG=str(tmp_path / 'log'), PKG=str(tmp_path / 'pkg'),
                RESULTS='res', LILQ_SYSFS=str(tmp_path / 'sys'))


SMI = ('case "$*" in *--query-gpu*) echo "0, GPU-aaa, 00000000:07:00.0"; echo "1, GPU-bbb, 00000000:B7:00.0";; '
       '-L) echo "GPU 0: A100"; echo "GPU 1: A100";; *) echo "topology";; esac\n')


def _sysfs(tmp_path, cpus):
    for bus, c in zip(('0000:07:00.0', '0000:b7:00.0'), cpus):
        d = tmp_path / 'sys' / 'bus' / 'pci' / 'devices' / bus
        d.mkdir(parents=True)
        (d / 'local_cpulist').write_text(c + '\n')


@pytest.mark.skipif(os.name == 'nt', reason='runs the bash job script')
def test_gpu_bind_reads_each_gpus_uuid_and_cpus(tmp_path):
    env = _stand_in(tmp_path, {'nvidia-smi': SMI})
    _sysfs(tmp_path, ('0-23', '24-47'))
    gb = GA.g6.GPU_BIND
    out = subprocess.run(['bash', '-c', gb + 'gpu_bind 0; echo "$GPU_UUID $GPU_CPUS"; gpu_bind 1; echo "$GPU_UUID $GPU_CPUS"'],
                         env=env, capture_output=True, text=True, timeout=30)
    assert out.stdout.split('\n')[:2] == ['GPU-aaa 0-23', 'GPU-bbb 24-47'], out.stdout + out.stderr
    out = subprocess.run(['bash', '-c', gb + 'gpu_bind 2'], env=env, capture_output=True, text=True, timeout=30)
    assert out.returncode != 0 and 'NO GPU 2' in out.stdout


@pytest.mark.skipif(os.name == 'nt', reason='runs the bash job script')
def test_the_job_pins_each_process_to_its_gpus_cpus(tmp_path):
    env = _stand_in(tmp_path, {
        'nvidia-smi': SMI, 'lscpu': 'echo cpus\n',
        'taskset': 'echo "taskset $1 $2" >> "$LOG"; shift 2; exec "$@"\n',
        'python': 'echo "python $* CVD=${CUDA_VISIBLE_DEVICES:-}" >> "$LOG"\nexit 0\n'})
    _sysfs(tmp_path, ('0-23', '24-47'))
    out = subprocess.run(['bash', '-c', 'set -euo pipefail\n' + _body()], env=env, capture_output=True, text=True,
                         timeout=60)
    assert out.returncode == 0 and 'AFFINITY DIAGNOSTIC DONE' in out.stdout, out.stdout + out.stderr
    log = (tmp_path / 'log').read_text().splitlines()
    windows = [l for l in log if ' window ' in l]
    assert len(windows) == 16
    for l in windows:
        label = re.search(r'--label (\S+)', l).group(1)
        gpu = label[-1]
        want = ('GPU-aaa' if gpu == '0' else 'GPU-bbb') if '_pinned_' in label else gpu
        assert l.endswith(f'CVD={want}'), l
    assert log.count('taskset -c 0-23') == 4 and log.count('taskset -c 24-47') == 4
    assert 'GPU 0: GPU-aaa, CPUs 0-23' in (tmp_path / 'pkg' / J.AFFINITY_ITEM / 'topology.txt').read_text()


@pytest.mark.skipif(os.name == 'nt', reason='runs the bash job script')
def test_overlapping_cpu_lists_skip_the_pinned_windows(tmp_path):
    env = _stand_in(tmp_path, {
        'nvidia-smi': SMI, 'lscpu': 'echo cpus\n', 'taskset': 'echo "taskset $*" >> "$LOG"\n',
        'python': 'echo "python $*" >> "$LOG"\ncase "$*" in *affinity-check*) exit 1;; esac\nexit 0\n'})
    _sysfs(tmp_path, ('0-47', '0-47'))
    out = subprocess.run(['bash', '-c', 'set -euo pipefail\n' + _body()], env=env, capture_output=True, text=True,
                         timeout=60)
    assert out.returncode == 0 and 'THE PINNED WINDOWS ARE SKIPPED' in out.stdout, out.stdout + out.stderr
    log = (tmp_path / 'log').read_text()
    assert 'taskset' not in log and '_pinned_' not in log and log.count(' window ') == 8
