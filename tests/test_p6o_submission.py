"""Package 6, item 6: seed 0 of Adam then L-BFGS on the device the advisor's ruling chose (stage p6o; 8.4's
"Seeds 0 to 2, on the device chosen for L-BFGS", with the reply to the gravity rows, Section 1): its run list,
its generator, its jobs and the submission chain."""
import importlib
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


class _Lazy:
    """The generator and the job module, imported on first use: they import torch, which the bash tests'
    own environment need not have."""
    def __init__(self, load):
        self._load, self._m = load, None

    def __getattr__(self, name):
        if self._m is None:
            self._m = self._load()
        return getattr(self._m, name)


GO = _Lazy(lambda: _module('p6o_generate', HERE / '_generate_override.py'))
J = _Lazy(lambda: importlib.import_module('experiments.p6_6_jobs'))

NAMES = ['p6o_preflight', 'p6o_adam_gpu', 'p6o_report']


def _body(name):
    return (HERE / f'{name}.slurm').read_text().split('set -euo pipefail\n', 1)[1]


def test_the_one_run_is_seed_0_of_adam_then_lbfgs_at_gravity_p2500_the_lil_weight_on_the_a100():
    import experiments.p6_6_networks as p66
    runs = {(b, w, d): J.override_runs(b, w, d) for b in p66.BENCHES for w in p66.WEIGHTS for d in ('cpu', 'cuda')}
    assert {k: v for k, v in runs.items() if v} == {('bl_gravity30', 'lil', 'cuda'): [(2500, False, 'nil_n_adam', 0)]}


def test_an_override_to_the_rules_own_device_or_no_override_gives_no_run(tmp_path):
    rows = {'bl_P2500_wlil': {'device': 'cuda', 'rule_device': 'cuda', 'override': 'x'},
            'bl_P8x20_wlil': {'device': 'cuda'},
            'bl_P2500_wnominal': {'device': 'cpu', 'rule_device': 'cuda', 'override': 'y'}}
    path = tmp_path / 'choices.json'
    path.write_text(json.dumps(rows))
    assert J.override_runs('bl', 'lil', 'cuda', path) == []
    assert J.override_runs('bl', 'nominal', 'cpu', path) == [(2500, False, 'nil_n_adam', 0)]
    assert J.override_runs('bl', 'nominal', 'cuda', path) == []


def test_the_adam_large_command_takes_the_override_list(tmp_path, monkeypatch):
    """--from-overrides: the runs come from the frozen choices, not from the seed-0 results in --out."""
    seen, jobs = {}, importlib.import_module('experiments.p6_6_jobs')     # the module itself (J is lazy)
    monkeypatch.setattr(jobs, 'run_list', lambda bench, weight, device, todo, *a, **k: seen.update(todo=todo, label=a[-1]) or 0)
    jobs.main(['adam-large', '--bench', 'bl_gravity30', '--weight', 'lil', '--device', 'cuda', '--part', '0/2',
            '--from-overrides', '--out', str(tmp_path)])
    assert seen == {'todo': [(2500, False, 'nil_n_adam', 0)], 'label': 'adam-large_override_bl_gravity30_wlil_cuda_0of2'}
    seen.clear()
    jobs.main(['adam-large', '--bench', 'bl_gravity30', '--weight', 'lil', '--device', 'cuda', '--part', '1/2',
            '--from-overrides', '--out', str(tmp_path)])
    assert seen == {}                                             # the second process has no run


def test_the_jobs_are_as_generated_and_lf(tmp_path):
    GO.main(tmp_path)
    assert sorted(p.stem for p in tmp_path.glob('*.slurm')) == sorted(NAMES)
    assert sorted(p.stem for p in HERE.glob('p6o_*.slurm')) == sorted(NAMES)
    for p in list(tmp_path.glob('*.slurm')) + [tmp_path / 'submit_p6o.sh']:
        assert p.read_bytes() == (HERE / p.name).read_bytes(), p.name
        assert b'\r' not in p.read_bytes()


def test_the_a100_job_is_the_gravity_stages_with_the_override_list():
    """Stage p6g's A100 Adam job, but for the run list and the walltime: the same gate, the same pinning."""
    def norm(text, stage):
        out = []
        for l in text.replace(stage, 'XX').splitlines():
            if l.startswith('#') or l.startswith('LILQ_WALL_S=') or 'list --stage' in l or 'adam-large' in l:
                continue
            out.append(l)
        return out
    assert norm((HERE / 'p6o_adam_gpu.slurm').read_text(), 'p6o') == norm((HERE / 'p6g_adam_gpu.slurm').read_text(), 'p6g')
    body = _body('p6o_adam_gpu')
    assert 'list --stage adam-override --device cuda --bench bl_gravity30' in body
    runs = re.findall(r'adam-large (.*?) --out', body)
    assert runs == ['--bench bl_gravity30 --weight lil --device cuda --part 0/2 --from-overrides',
                    '--bench bl_gravity30 --weight lil --device cuda --part 1/2 --from-overrides']
    assert 'lilq-resources: gpu-pair' in (HERE / 'p6o_adam_gpu.slurm').read_text()


def test_the_preflight_checks_the_gravity_inputs_and_stops_without_a_run():
    body = _body('p6o_preflight')
    assert 'sha256sum -c --quiet "$OLDPWD/data/package6/item6_gravity_inputs.sha256"' in body
    assert 'list --stage adam-override --device cuda --bench bl_gravity30' in body
    assert '[[ "$n" -gt 0 ]] || { echo "NO RUN TO MAKE: STOPPING"; exit 1; }' in body
    assert 'python -m pytest tests/' in body and body.rstrip().endswith('echo "PREFLIGHT OK"')


def test_the_report_has_no_pairing_check_and_the_one_run_runs_alone():
    """The pairing check needs the stage's own timed run of the gate's configuration; p6o has none."""
    assert 'p6_6_jobs.py pairing' not in _body('p6o_report')
    assert len(J.override_runs('bl_gravity30', 'lil', 'cuda')) == 1     # part 1/2 (GPU 1) has no run


def test_the_submission_header_states_the_su():
    text = (HERE / 'submit_p6o.sh').read_text()
    js = GO.jobs()
    req = GO.g6.su_requested(js)
    assert f'{req:,.0f} SU requested' in text and req < 250


def test_p6o_is_a_stage_of_the_cluster_scripts():
    assert 'p6o)  export PKG="$RESULTS/package6_item6_override"' in (CLUSTER / 'env.sh').read_text()
    assert '|p6g|p6q1|p6q2|p6x|p6o)$' in (CLUSTER / 'sbatch.sh').read_text()
    assert 'LILQ_WAVE" == p6o' in (CLUSTER / 'submit_lib.sh').read_text()
    assert _module('sr', CLUSTER / 'package2' / 'stage_report.py').STAGES['p6o'] == 'package6_item6_override'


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
    out = subprocess.run(['bash', str(HERE / 'submit_p6o.sh')], env=env, capture_output=True, text=True)
    assert out.returncode != 0 and 'STOPPING' in out.stderr and not (bin_ / 'log').exists()   # no venv: refused
    out = subprocess.run(['bash', str(HERE / 'submit_p6o.sh')], env=dict(env, LILQ_HOME_CHECK='0'),
                         capture_output=True, text=True)
    assert out.returncode == 0, out.stdout + out.stderr
    lines = (bin_ / 'log').read_text().splitlines()
    assert [re.search(r'(p6o_\w+)\.slurm', l).group(1) for l in lines] == NAMES
    assert '--dependency=afterok:101 ' in lines[1] + ' ' and '--dependency=afterany:102 ' in lines[2] + ' '


@pytest.mark.skipif(os.name == 'nt', reason='runs the bash submission script')
def test_the_dry_run_checks_every_job(tmp_path):
    bin_ = _fake(tmp_path, {'sbatch': 'echo "$*" >> "$(dirname "$0")/log"; echo "sbatch: Job 1 to start at now"\n',
                            'python': f'exec "{sys.executable}" "$@"\n'})
    env = dict(os.environ, PATH=f"{bin_}:{os.environ['PATH']}", LILQ_ACCOUNT='000000000000', YES='1', DRY_RUN='1',
               LILQ_HOME_CHECK='0', LILQ_RESULTS=str(tmp_path / 'results'))
    out = subprocess.run(['bash', str(HERE / 'submit_p6o.sh')], env=env, capture_output=True, text=True)
    assert out.returncode == 0 and 'DRY RUN OK' in out.stdout, out.stdout + out.stderr
    lines = (bin_ / 'log').read_text().splitlines()
    assert len(lines) == 3 and all('--test-only' in l for l in lines)
