"""Package 6, LiL-Q at the larger gravity sizes (stage p6x; the advisor's reply to the gravity rows, 15 December
2026, Section 2): its generator, its jobs, its inputs and the submission chain."""
import importlib.util
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
CLUSTER = REPO / 'scripts' / 'cluster'
HERE = CLUSTER / 'package6'
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def _module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _Lazy:
    """The generator and item 2's module, imported on first use: they import torch, which the bash tests'
    own environment need not have."""
    def __init__(self, load):
        self._load, self._m = load, None

    def __getattr__(self, name):
        if self._m is None:
            self._m = self._load()
        return getattr(self._m, name)


GX = _Lazy(lambda: _module('p6x_generate', HERE / '_generate_sizes.py'))
i2 = _Lazy(lambda: importlib.import_module('experiments.p6_2_bl_gravity30'))

NAMES = ['p6x_preflight', 'p6x_runs', 'p6x_report']


def _body(name):
    return (HERE / f'{name}.slurm').read_text().split('set -euo pipefail\n', 1)[1]


def test_the_jobs_are_as_generated_and_lf(tmp_path):
    GX.main(tmp_path)
    assert sorted(p.stem for p in tmp_path.glob('*.slurm')) == sorted(NAMES)
    assert sorted(p.stem for p in HERE.glob('p6x_*.slurm')) == sorted(NAMES)
    for p in list(tmp_path.glob('*.slurm')) + [tmp_path / 'submit_p6x.sh']:
        assert p.read_bytes() == (HERE / p.name).read_bytes(), p.name
        assert b'\r' not in p.read_bytes()


def test_the_runs_are_item_2s_at_p_56_and_64_only():
    body = _body('p6x_runs')
    steps = re.findall(r'until_end python experiments/p6_2_bl_gravity30\.py (\w+) (.*)', body)
    assert [s for s, _ in steps] == ['runs', 'time', 'summarize']
    for s, args in steps[:2]:
        assert args == '--out "$PKG" --family bl_sine_gravity30 --P 3136 4096'
    assert i2.EXTENSION_SIZES == (3136, 4096)
    assert 'lilq-resources: timed-cpu' in (HERE / 'p6x_runs.slurm').read_text()
    for word in ('trf', 'lil_n', 'p6_6_jobs', 'networks'):      # LiL-Q only (the reply: no trf, no LiL-N, no networks)
        assert word not in body


def test_the_preflight_checks_the_inputs_and_copies_item_2s_references():
    body = _body('p6x_preflight')
    assert 'sha256sum -c --quiet "$OLDPWD/data/package6/lilq_sizes_inputs.sha256"' in body
    assert 'cp -r "$RESULTS/package6_delivered"/P6_2_bl_gravity30/reference "$RESULTS/package6_delivered"/P6_2_bl_gravity30/P5_1_weights "$PKG/P6_2_bl_gravity30/"' in body
    assert 'python -m pytest tests/' in body and body.rstrip().endswith('echo "PREFLIGHT OK"')


def test_the_manifest_is_the_inputs_the_runs_read():
    lines = (REPO / GX.MANIFEST).read_text().splitlines()
    assert [l.split('  ', 1)[1] for l in lines] == [f'{i2.ITEM}/{f}' for f in GX.ITEM_INPUTS]
    gravity = (REPO / 'data' / 'package6' / 'item6_gravity_inputs.sha256').read_text()
    assert lines[0].split('  ')[0] in gravity                   # the same finite-difference reference as stage p6g


def test_the_submission_header_states_the_su():
    text = (HERE / 'submit_p6x.sh').read_text()
    js = GX.jobs()
    assert f'{GX.su_requested(js):,.0f} SU requested' in text and GX.su_requested(js) < 300


def test_p6x_is_a_stage_of_the_cluster_scripts():
    assert 'p6x)  export PKG="$RESULTS/package6_lilq_sizes"' in (CLUSTER / 'env.sh').read_text()
    assert '|p6g|p6q1|p6q2|p6x|p6o)$' in (CLUSTER / 'sbatch.sh').read_text()
    assert 'LILQ_WAVE" == p6x' in (CLUSTER / 'submit_lib.sh').read_text()
    assert _module('sr', CLUSTER / 'package2' / 'stage_report.py').STAGES['p6x'] == 'package6_lilq_sizes'


def _fake(tmp_path, scripts):
    bin_ = tmp_path / 'bin'
    bin_.mkdir(parents=True)
    for k, v in scripts.items():
        (bin_ / k).write_text('#!/bin/bash\n' + v)
        (bin_ / k).chmod(0o755)
    return bin_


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
    out = subprocess.run(['bash', str(HERE / 'submit_p6x.sh')], env=env, capture_output=True, text=True)
    assert out.returncode != 0 and 'STOPPING' in out.stderr and not (bin_ / 'log').exists()   # no venv: refused
    out = subprocess.run(['bash', str(HERE / 'submit_p6x.sh')], env=dict(env, LILQ_HOME_CHECK='0'),
                         capture_output=True, text=True)
    assert out.returncode == 0, out.stdout + out.stderr
    lines = (bin_ / 'log').read_text().splitlines()
    assert [re.search(r'(p6x_\w+)\.slurm', l).group(1) for l in lines] == NAMES
    assert '--dependency=afterok:101 ' in lines[1] + ' ' and '--dependency=afterany:102 ' in lines[2] + ' '


@pytest.mark.skipif(os.name == 'nt', reason='runs the bash submission script')
def test_the_dry_run_checks_every_job(tmp_path):
    bin_ = _fake(tmp_path, {'sbatch': 'echo "$*" >> "$(dirname "$0")/log"; echo "sbatch: Job 1 to start at now"\n',
                            'python': f'exec "{sys.executable}" "$@"\n'})
    env = dict(os.environ, PATH=f"{bin_}:{os.environ['PATH']}", LILQ_ACCOUNT='000000000000', YES='1', DRY_RUN='1',
               LILQ_HOME_CHECK='0', LILQ_RESULTS=str(tmp_path / 'results'))
    out = subprocess.run(['bash', str(HERE / 'submit_p6x.sh')], env=env, capture_output=True, text=True)
    assert out.returncode == 0 and 'DRY RUN OK' in out.stdout, out.stdout + out.stderr
    lines = (bin_ / 'log').read_text().splitlines()
    assert len(lines) == 3 and all('--test-only' in l for l in lines)
