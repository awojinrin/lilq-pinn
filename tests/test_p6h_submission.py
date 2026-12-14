"""Package 6, item 6, the one-hidden-layer set (stage p6h): its run lists, its generator, its jobs and the
check folders of its A100 pairs."""
import importlib.util
import json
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


GH = _module('p6h_generate', HERE / '_generate_onehidden.py')
from experiments import p6_6_jobs as J          # noqa: E402
from experiments.p4_common import part_of      # noqa: E402

NAMES = ['p6h_preflight', 'p6h_lilq', 'p6h_cpu_1of2', 'p6h_cpu_2of2', 'p6h_gpu_1of2', 'p6h_gpu_2of2', 'p6h_report']


def _body(name):
    return (HERE / f'{name}.slurm').read_text().split('set -euo pipefail\n', 1)[1]


def test_the_set_is_the_instructions_and_ordered_method_width_draw():
    cpu, cuda = J.rf_runs('cpu'), J.rf_runs('cuda')
    assert len(cpu) == 24 and len(cuda) == 36
    assert {r[2] for r in cpu} == {'nil_n', 'nil_n_adam'} and {r[2] for r in cuda} == {'nil_n', 'nil_n_adam', 'lm'}
    assert cpu[:3] == [(100, 0, 'nil_n'), (100, 1, 'nil_n'), (100, 2, 'nil_n')]
    for part in ('0/4', '1/4', '2/4', '3/4'):                     # every A100 part gets 3 runs of each method
        got = part_of(cuda, part)
        assert sorted(r[2] for r in got) == sorted(['nil_n', 'nil_n_adam', 'lm'] * 3)


def test_the_jobs_are_as_generated_and_lf(tmp_path):
    GH.main(tmp_path)
    assert sorted(p.stem for p in tmp_path.glob('*.slurm')) == sorted(NAMES)
    assert sorted(p.stem for p in HERE.glob('p6h_*.slurm')) == sorted(NAMES)
    for p in list(tmp_path.glob('*.slurm')) + [tmp_path / 'submit_p6h.sh']:
        assert p.read_bytes() == (HERE / p.name).read_bytes(), p.name
        assert b'\r' not in p.read_bytes()


def test_every_run_is_in_one_job_once():
    seen = {'cpu': [], 'cuda': []}
    for name in NAMES:
        for device, part in re.findall(r' rf --device (\S+) --part (\S+) ', _body(name)):
            seen[device] += part_of(J.rf_runs(device), part)
    for device in seen:
        assert sorted(seen[device]) == sorted(J.rf_runs(device)), device
    assert ' rf-lilq ' in _body('p6h_lilq') and '--delivered-root "$RESULTS/package5_delivered"' in _body('p6h_lilq')


def test_the_a100_jobs_are_pinned_pairs_with_their_own_gate_and_start_check():
    report = _body('p6h_report')
    for j, first in ((1, '0/4'), (2, '2/4')):
        body = _body(f'p6h_gpu_{j}of2')
        starts = re.findall(r'export CUDA_VISIBLE_DEVICES=(\S+)\n  until_end (.*)', body)
        assert len(starts) == 5
        for cvd, cmd in starts:
            assert cvd == f'$u{cvd[-1]}' and cmd.startswith(f'taskset -c "$c{cvd[-1]}" python '), cmd
        item = J.rf_check_item(first)
        assert body.count(f'rf-solo --part {first} --check-item {item} ') == 3
        assert f'rf-gate --part {first} --check-item {item} --gpu 0 ' in body
        assert body.index('rf-start --device cuda') < body.index('affinity-check') < body.index(' rf-solo ')
        assert body.index('PAIRING GATE DID NOT PASS') < body.index(' rf --device cuda ')
        m, draw, method = J.rf_gate_config(part_of(J.rf_runs('cuda'), first))
        assert (m, draw, method) in part_of(J.rf_runs('cuda'), first) and method == 'nil_n'
        assert f'rf-pairing --check-item {item} ' in report
    assert 'stage_report.py --stage p6h' in report


def test_the_preflight_checks_the_inputs_their_checksums_and_the_start_check():
    body = _body('p6h_preflight')
    assert 'data/package5/halton_seed0.npz' in body and GH.MANIFEST in body
    assert body.index('sha256sum -c --quiet') < body.index('rf-start --device cpu') < body.index('PREFLIGHT OK')
    assert 'for m in p6_6_jobs p6_6_rf; do' in body
    for name in NAMES:
        for line in re.findall(r'p6_6_jobs\.py (?:--require-openmp module )?(rf(?:-start|-lilq|-solo)?) ', _body(name)):
            pass
        for line in re.findall(r'p6_6_jobs\.py [^\n]* (?:rf|rf-start|rf-lilq|rf-solo) --', _body(name)):
            assert '--require-openmp module' in line, (name, line)


def test_the_manifest_covers_the_12_delivered_runs():
    lines = (REPO / GH.MANIFEST).read_text().splitlines()
    files = [l.split('  ', 1)[1] for l in lines]
    assert len(files) == 37 and files[0] == 'P5_4_pb/terminal_4b.csv'
    for m in (100, 200, 400, 800):
        for d in (0, 1, 2):
            for f in ('run.json', 'iterations.csv', 'betas.npy'):
                assert f'P5_4_pb/random_features/P{m}_sigma4_draw{d}/{f}' in files


def test_p6h_is_a_stage_of_the_cluster_scripts():
    assert 'p6h)  export PKG="$RESULTS/package6_item6_onehidden"' in (CLUSTER / 'env.sh').read_text()
    assert '|p6a|p6h)$' in (CLUSTER / 'sbatch.sh').read_text()
    assert 'LILQ_WAVE" == p6h' in (CLUSTER / 'submit_lib.sh').read_text()
    assert _module('sr', CLUSTER / 'package2' / 'stage_report.py').STAGES['p6h'] == 'package6_item6_onehidden'


def test_rf_pairing_reads_the_jobs_timed_run(tmp_path):
    from experiments import a3_networks as a3n
    from experiments import p6_6_rf as rf
    item = J.rf_check_item('0/4')
    m, draw, method = J.rf_gate_config(part_of(J.rf_runs('cuda'), '0/4'))
    solo = a3n.check_dir_of(tmp_path, J.RF_BENCH, 4 * m, method, draw, 'cuda', item=item)
    timed = rf.run_dir_of(tmp_path, m, draw, method, 'cuda')
    for d, ev in ((solo, 4000), (timed, 40000)):
        d.mkdir(parents=True)
        (d / 'run.json').write_text(json.dumps({'m': m, 'draw': draw, 'method_key': method, 'device': 'cuda',
                                                'evaluations': ev, 'solver_s': ev * 0.0151}))
    res = J.rf_pairing(tmp_path, item)
    assert res['passed'] is True and res['rows'][0]['other_over_solo_minus_1'] == pytest.approx(0.0)


# ---------------------------------------------------------------- bash

def _fake(tmp_path, scripts):
    bin_ = tmp_path / 'bin'
    bin_.mkdir(parents=True)
    for k, v in scripts.items():
        (bin_ / k).write_text('#!/bin/bash\n' + v)
        (bin_ / k).chmod(0o755)
    return bin_


@pytest.mark.skipif(os.name == 'nt', reason='runs the bash job script')
def test_an_a100_job_runs_every_process_pinned(tmp_path):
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
    out = subprocess.run(['bash', '-c', 'set -euo pipefail\n' + _body('p6h_gpu_2of2')], env=env, capture_output=True,
                         text=True, timeout=60)
    assert out.returncode == 0 and 'THE ONE-HIDDEN-LAYER PAIR 2 OF 2' in out.stdout, out.stdout + out.stderr
    log = (tmp_path / 'log').read_text().splitlines()
    runs = [l for l in log if re.search(r' rf(-solo)? ', l)]
    assert len(runs) == 5
    for l in runs:
        gpu1 = '--gate 1' in l or '--part 3/4' in l
        assert l.endswith('CVD=GPU-bbb' if gpu1 else 'CVD=GPU-aaa'), l
    assert [l for l in log if 'rf-start' in l][0].endswith('CVD=')            # the start check: not a timed run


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
    out = subprocess.run(['bash', str(HERE / 'submit_p6h.sh')], env=env, capture_output=True, text=True)
    assert out.returncode != 0 and 'STOPPING' in out.stderr and not (bin_ / 'log').exists()   # no venv: refused
    out = subprocess.run(['bash', str(HERE / 'submit_p6h.sh')], env=dict(env, LILQ_HOME_CHECK='0'),
                         capture_output=True, text=True)
    assert out.returncode == 0, out.stdout + out.stderr
    lines = (bin_ / 'log').read_text().splitlines()
    order = [re.search(r'(p6h_\w+)\.slurm', l).group(1) for l in lines]
    assert order[0] == 'p6h_preflight' and order[-1] == 'p6h_report' and sorted(order) == sorted(NAMES)
    for l in lines[1:-1]:
        assert '--dependency=afterok:101 ' in l
    assert '--dependency=afterany:' + ':'.join(str(102 + i) for i in range(5)) in lines[-1]
