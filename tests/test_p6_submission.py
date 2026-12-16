"""Package 6's submission (items 1 to 5, stage p6): the job scripts (as generated, LF), their classes and
the SU plan, every step of every item in a job, the inputs and checks of the preflight, the p6 stage in
the cluster scripts and the report, and the submission script (bash): every job once, in order, with its
dependencies, and the dry run."""

import importlib.util
import os
import re
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
P6 = REPO / 'scripts' / 'cluster' / 'package6'
SUBMIT = P6 / 'submit_p6.sh'
JOBS = ('p6_preflight', 'p6_ref_item2', 'p6_ref_item5', 'p6_untimed', 'p6_timed_a', 'p6_timed_b', 'p6_beltrami',
        'p6_report')
CLASS = {'p6_preflight': 'cpu-mem', 'p6_ref_item2': 'cpu-mem', 'p6_ref_item5': 'cpu-mem', 'p6_untimed': 'cpu-mem',
         'p6_timed_a': 'timed-cpu', 'p6_timed_b': 'timed-cpu', 'p6_beltrami': 'timed-cpu', 'p6_report': 'cpu'}


def _module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


GEN = _module('p6_generate_jobs', P6 / '_generate_jobs.py')


def _text(name):
    return (P6 / f'{name}.slurm').read_text()


def test_job_scripts_their_classes_and_the_su_plan():
    js = GEN.jobs()
    assert {p.stem for p in P6.glob('p6_*.slurm')} == set(JOBS) == {n[:-6] for n in js}
    for name, cls in CLASS.items():
        t = _text(name)
        assert re.search(rf'^# lilq-resources: {cls} ', t, re.M), name
        assert re.search(r'#SBATCH --job-name=lilq-p6-[a-z0-9-]+\n', t), name     # the report finds the logs by it
        assert 'source scripts/cluster/env.sh\nset -euo pipefail\n' in t, name
    req = GEN.su_requested(js)
    assert f'{req:,.0f} SU requested' in SUBMIT.read_text()
    assert GEN.su_expected(js) <= req <= 500                       # within the advisor's cap for items 1 to 5
    # the report's step limits fit its walltime
    limits = [int(m) for m in re.findall(r'timeout (\d+)m ', _text('p6_report'))]
    assert sum(limits) < GEN.hours(js['p6_report.slurm'][2]) * 60
    # every walltime at least MARGIN times its expected time, rounded up to 15 min
    assert GEN.walltime(3600) == '01:30:00' and GEN.walltime(60) == '00:15:00'


def test_job_scripts_are_as_generated_and_lf(tmp_path, monkeypatch):
    monkeypatch.setattr(GEN, 'HERE', tmp_path)
    GEN.main()
    for p in tmp_path.iterdir():
        assert p.read_bytes() == (P6 / p.name).read_bytes(), p.name
    for p in P6.iterdir():
        assert not p.is_file() or b'\r' not in p.read_bytes(), p.name                              # bash on the cluster


def test_every_step_of_items_1_to_5_is_in_a_job():
    t = {name: _text(name) for name in JOBS}
    # K1 to K3 in the preflight, after the suite; sympy's version is checked
    pre = t['p6_preflight']
    assert pre.index('pytest') < pre.index('p6_checks.py k1') < pre.index('p6_checks.py k2') < pre.index('p6_checks.py k3')
    assert f"sympy.__version__ != '{GEN.SYMPY}'" in pre
    # item 1: both run processes, then the constants and the figure; the clean timings on a whole node
    assert 'p6_1_bratu_type.py runs --out "$PKG" --ratios 10 &' in t['p6_untimed']
    assert 'p6_1_bratu_type.py runs --out "$PKG" --ratios 5 20 &' in t['p6_untimed']
    unt = t['p6_untimed']
    assert unt.index('wait "$pid"') < unt.index('p6_1_bratu_type.py constants') < unt.index('p6_1_bratu_type.py plot')
    assert 'p6_1_bratu_type.py time --out "$PKG"' in t['p6_timed_a']
    # Addendum 1: square collocation, timed in the same job as item 1's LiL-Q runs, right after them
    ta = t['p6_timed_a']
    assert ta.count('p6_1_bratu_type.py square --out "$PKG"') == 1
    assert ta.index('p6_1_bratu_type.py time ') < ta.index('p6_1_bratu_type.py square ') \
        < ta.index('p6_2_bl_gravity30.py time ')
    # item 2: references (80, then 88 if 80 stopped by the rule, then the choice), the four families, timings
    r2 = t['p6_ref_item2']
    assert r2.index('fd-reference') < r2.index('fine 40m 80') < r2.index('ref-ok --case gravity30 --p-ref 80') \
        < r2.index('fine 60m 88') < r2.index('p6_2_bl_gravity30.py choose')
    fams = re.search(r'for family in ([a-z0-9_ ]+); do\n +until_end python experiments/p6_2_bl_gravity30.py runs .*'
                     r'--family "\$family" & pids\+=\(\$!\)\n', unt).group(1).split()
    assert sorted(fams) == sorted(['bl_sine_gravity30', 'bl_cheb_gravity30', 'bl_sine_viscous', 'bl_cheb_viscous'])
    assert unt.count('& pids+=($!)') == 5 and 'OMP_NUM_THREADS=3 ' in unt      # 2 + 1 loop line (4 processes) + 2 = 8 processes
    assert 'p6_2_bl_gravity30.py time --out "$PKG"' in t['p6_timed_a']
    # item 3: every group once, Beltrami on its own node
    for g in GEN.ITEM3_TIMED:
        assert t['p6_timed_a'].count(f'p6_3_estimate.py run --group {g} ') == 1, g
    assert 'p6_3_estimate.py run --group beltrami ' in t['p6_beltrami']
    # item 4: every ladder group once
    for g in GEN.ITEM4:
        assert t['p6_timed_b'].count(f'p6_4_ladders.py run --group {g} ') == 1, g
    # item 5: references, then the three problems
    assert 'p6_5_reuse.py references --out "$PKG"' in t['p6_ref_item5']
    for prob in ('pb', 'bratu_type', 'bl'):
        assert f'p6_5_reuse.py run --problem {prob} --out "$PKG"' in unt, prob
    # the summaries and the tarball
    for i in range(1, 6):
        assert f'ITEM {i} SUMMARY FAILED' in t['p6_report']
    assert 'stage_report.py --stage p6 ' in t['p6_report']


def test_the_groups_are_the_drivers():
    sys.path.insert(0, str(REPO))
    from experiments import p6_3_estimate as i3, p6_4_ladders as i4
    assert set(GEN.ITEM3_TIMED) | {'beltrami'} == set(i3.GROUPS)
    assert set(GEN.ITEM4) == set(i4.GROUPS)


def test_every_job_checks_the_openmp_library_and_records_itself_before_any_run():
    """Section 1 ("for every job": node, threads, library versions) and Package 5's OpenMP check: each job
    imports every Package 6 driver and stops unless it loaded the GCC module's library, then writes its
    own provenance record, before its first driver call. The report job runs no driver: record only."""
    import importlib.util as iu
    for d in GEN.DRIVERS:
        assert iu.find_spec(f'experiments.{d}') is not None or (REPO / 'experiments' / f'{d}.py').exists(), d
    for job in JOBS:
        body = _text(job).split('set -euo pipefail\n', 1)[1]
        record = body.index(f'p4_checks.py provenance --out "$PKG" --name {job[3:]}')
        first_run = min((body.index(f'python {m}') for m in (GEN.I1, GEN.I2, GEN.I3, GEN.I4, GEN.I5, GEN.CHK)
                         if f'python {m}' in body), default=None)
        if job == 'p6_report':
            assert 'require_openmp' not in body
            assert record < body.index('summarize')
            continue
        check = body.index(f"for m in {' '.join(GEN.DRIVERS)}; do")
        assert "require_openmp('module')" in body[check:record]
        assert check < record < first_run, job
    untimed = _text('p6_untimed')
    assert untimed.index('OMP_NUM_THREADS=3') < untimed.index('--name untimed')   # the record shows the 3 threads


def test_every_input_is_checked_and_exists_in_the_package5_and_package4_results():
    pre = _text('p6_preflight')
    for f in GEN.INPUTS:
        assert f in pre, f
    local = {'"$RESULTS/package5"': REPO.parent / 'results' / 'package5_results' / 'grace' / 'extracted' / 'package5',
             '"$RESULTS/package4"': REPO.parent / 'results' / 'package4_results' / 'grace' / 'extracted' / 'package4',
             '"$RESULTS/package2_stage2/reference"': REPO.parent / 'results' / 'package2_results' / 'reference'}
    if not all(p.exists() for p in local.values()):
        pytest.skip('the delivered results are not on this machine')
    for f in GEN.INPUTS:
        root = next((k for k in local if f.startswith(k)), None)
        path = (local[root] / f[len(root) + 1:]) if root else REPO / f
        assert path.exists(), f


def test_p6_is_a_stage_of_the_cluster_scripts():
    cluster = REPO / 'scripts' / 'cluster'
    assert 'p6)   export PKG="$RESULTS/package6"' in (cluster / 'env.sh').read_text()
    assert '|a3e|a3f|p6|p6s|p6r1|p6r2|p6a|p6h|p6g|p6q1|p6q2|p6x|p6o)$' in (cluster / 'sbatch.sh').read_text()
    assert 'LILQ_WAVE" == p6' in (cluster / 'submit_lib.sh').read_text()
    assert _module('stage_report', cluster / 'package2' / 'stage_report.py').STAGES['p6'] == 'package6'


def test_stage_report_packs_package6(tmp_path, monkeypatch):
    sr = _module('stage_report', REPO / 'scripts' / 'cluster' / 'package2' / 'stage_report.py')
    pkg = tmp_path / 'results' / 'package6' / 'P6_3_estimate'
    pkg.mkdir(parents=True)
    (pkg / 'estimate.csv').write_text('group\n')
    logs = tmp_path / 'logs'
    logs.mkdir()
    for name in ('lilq-p6-timed-a.601.out', 'lilq-p6-report.699.out', 'lilq-p5-item1.501.out'):
        (logs / name).write_text('log\n')
    monkeypatch.setenv('SLURM_JOB_ID', '699')
    monkeypatch.delenv('CLUSTER', raising=False)
    tar_path = sr.report('p6', tmp_path / 'results', logs_dir=logs, sacct=False)
    assert tar_path.name == 'package6.tar.gz'
    with tarfile.open(tar_path) as tar:
        names = set(tar.getnames())
    assert {'package6/P6_3_estimate/estimate.csv', 'package6/slurm_logs/lilq-p6-timed-a.601.out'} <= names
    assert not any('report.699' in n or 'p5' in n for n in names)


# ---------------------------------------------------------------- the submission script (bash)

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
    return re.search(r'(p6_[a-z0-9_]+)\.slurm', line).group(1)


@pytest.mark.skipif(os.name == 'nt', reason='runs the bash submission script')
def test_dry_run_checks_all_8_jobs_and_submits_nothing(tmp_path):
    env, log = _fake_cluster(tmp_path, True)
    out = subprocess.run(['bash', str(SUBMIT)], env=env, capture_output=True, text=True)
    assert out.returncode == 0 and 'DRY RUN OK' in out.stdout, out.stdout + out.stderr
    assert 'Package 6, items 1 to 5 (results/package6)' in out.stdout
    lines = log.read_text().splitlines()
    assert len(lines) == 8 and all('--account=000000000000' in l and '--test-only' in l for l in lines)
    assert not any('--dependency' in l for l in lines)
    for l in lines:
        cls = CLASS[_job(l)]
        assert ('--exclusive' in l) == (cls == 'timed-cpu'), l
        assert ('--mem=96G' in l) == (cls == 'cpu-mem'), l


@pytest.mark.skipif(os.name == 'nt', reason='runs the bash submission script')
def test_submission_chains_the_jobs(tmp_path):
    env, log = _fake_cluster(tmp_path, False)
    out = subprocess.run(['bash', str(SUBMIT)], env=env, capture_output=True, text=True)
    assert out.returncode == 0, out.stdout + out.stderr
    lines = log.read_text().splitlines()
    assert [_job(l) for l in lines] == list(JOBS)
    ids = {_job(l): 101 + i for i, l in enumerate(lines)}
    by = {_job(l): l for l in lines}
    pre, r2, r5 = ids['p6_preflight'], ids['p6_ref_item2'], ids['p6_ref_item5']
    assert '--dependency' not in by['p6_preflight']
    for job in ('p6_ref_item2', 'p6_ref_item5', 'p6_beltrami'):
        assert f'--dependency=afterok:{pre} ' in by[job], job
    assert f'--dependency=afterok:{pre},afterany:{r2}:{r5} ' in by['p6_untimed']
    for job in ('p6_timed_a', 'p6_timed_b'):                     # item 3 and 4's gravity groups need item 2's references
        assert f'--dependency=afterok:{pre},afterany:{r2} ' in by[job], job
    rep = by['p6_report']
    assert 'afterany' in rep and all(f':{ids[j]}' in rep for j in JOBS[1:-1]) and f':{pre}' not in rep


@pytest.mark.skipif(os.name == 'nt', reason='runs the bash job script')
def test_item2_reference_falls_back_when_p88_hits_its_limit(tmp_path):
    """p6_ref_item2 with a stand-in `python`: p = 80 stops by the rule, p = 88 is stopped at its limit
    (timeout's exit 124), so `choose` runs (and decides) and the job goes on to the figure."""
    body = _text('p6_ref_item2').split('set -euo pipefail\n', 1)[1]
    bin_ = tmp_path / 'bin'
    bin_.mkdir()
    (bin_ / 'python').write_text('#!/bin/bash\necho "python $*" >> "$LOG"\n'
                                 'case "$*" in *"fine --p 88"*) exit 124;; esac\nexit 0\n')
    (bin_ / 'python').chmod(0o755)
    env = dict(os.environ, PATH=f"{bin_}:{os.environ['PATH']}", LOG=str(tmp_path / 'log'), PKG='pkg', RESULTS='res')
    out = subprocess.run(['bash', '-c', 'set -euo pipefail\n' + body], env=env, capture_output=True, text=True,
                         timeout=30)
    assert out.returncode == 0, out.stdout + out.stderr
    assert 'FINE REFERENCE p = 88: STOPPED OR FAILED (exit 124)' in out.stdout
    log = (tmp_path / 'log').read_text().splitlines()
    n = len(GEN.DRIVERS)                       # first the OpenMP check of every driver, then the job's record
    assert all(c.startswith('python -c ') and 'require_openmp' in c for c in log[:n])
    assert log[n] == 'python experiments/p4_checks.py provenance --out pkg --name ref_item2'
    calls = [c.split()[2] for c in log[n + 1:]]
    assert calls == ['fd-reference', 'fine', 'ref-ok', 'fine', 'choose', 'plot']


@pytest.mark.skipif(os.name == 'nt', reason='runs the bash job script')
def test_the_preflight_stops_on_a_failed_check(tmp_path):
    """A check that exits 1 (K2 here) ends the preflight with an error, so nothing after it runs (and
    the other jobs, afterok, never start)."""
    body = _text('p6_preflight').split('set -euo pipefail\n', 1)[1]
    body = body[body.index('python experiments/p6_checks.py k1'):]
    bin_ = tmp_path / 'bin'
    bin_.mkdir()
    (bin_ / 'python').write_text('#!/bin/bash\necho "python $*" >> "$LOG"\ncase "$*" in *"checks.py k2"*) exit 1;; esac\nexit 0\n')
    (bin_ / 'python').chmod(0o755)
    env = dict(os.environ, PATH=f"{bin_}:{os.environ['PATH']}", LOG=str(tmp_path / 'log'), PKG='pkg', RESULTS='res')
    out = subprocess.run(['bash', '-c', 'set -euo pipefail\n' + body], env=env, capture_output=True, text=True,
                         timeout=30)
    assert out.returncode != 0 and 'PREFLIGHT OK' not in out.stdout
    assert [c.split()[2] for c in (tmp_path / 'log').read_text().splitlines()] == ['k1', 'k2']
