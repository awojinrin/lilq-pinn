"""Package 6's assembly (experiments/p6_assemble.py) on a small fake of Grace's tree. The five summaries
are stand-ins (the real ones read full run folders); they rewrite and write files as the real ones do:
item 1 rewrites Grace's table (delta_X moved by round-off), item 2 writes tables Grace never had (its
summary was stopped there), item 4 rewrites its JSON summary and adds the comparisons."""

import json
import subprocess
from pathlib import Path

import pytest

import experiments.p6_assemble as m

REPO = Path(__file__).resolve().parents[1]
T1 = 'p,P,lam,delta_X,eX_over_delta,eX\r\n5,25,10000.0,0.05,1.8,0.09\r\n'
K4 = {'K4': {'bratu_type': {'rtol': 0.01, 'max_rel_diff': 2e-7, 'passed': True},
             'pb_cheb_s2': {'rtol': 0.01, 'max_rel_diff': 0.06, 'passed': False}},
      'compare_expected': {}, 'K4_passed': False}
K3_ROW = {'key': 'bratu_type', 'P': 169, 'row': 'bratu_type P = 169, + 4 own', 'rule_step': 2,
          'columns': {c: {'ours': v, 'advisor': None, 'relative_difference': None, 'within': None}
                      for c, v in (('error', 0.01128), ('estimate', 0.01124), ('q', 0.0949))},
          'passed': None}


def _git(*a):
    out = subprocess.run(['git', *a], cwd=REPO, capture_output=True, text=True)
    return out.stdout.strip() if out.returncode == 0 else None


needs_git = pytest.mark.skipif(_git('rev-parse', 'HEAD~1') is None, reason='needs a git checkout with history')


def _fake_grace(root, commit, q_advisor=0.0949):
    g = root / 'package6'
    w = lambda rel, text: (g / rel).parent.mkdir(parents=True, exist_ok=True) or (g / rel).write_bytes(text.encode())  # noqa: E731
    j = lambda rel, obj: w(rel, json.dumps(obj, indent=2) + '\n')  # noqa: E731
    j('COMMIT', {'commit': commit, 'tree_hash': 'abc', 'source': 'bundle', 'locked_at_utc': 'then'})
    w('P6_1_bratu_type/terminal.csv', T1)
    (g / 'P6_2_bl_gravity30' / 'P5_1_weights').mkdir(parents=True)
    w('P6_3_estimate/estimate.csv', 'problem,P,q\r\nbratu_type,169,0.0949\r\n')
    j('P6_4_ladders/summary.json', K4)
    j('P6_5_reuse/summary.json', {'pb': {'rows': 27, 'unsafe': 0}})
    j('P6_checks/k1_lil.json', {'check': 'K1 (LiL rows)', 'passed': True})
    j('P6_checks/k2.json', {'check': 'K2', 'passed': True})
    j('P6_checks/k3.json', {'check': 'K3', 'rows': [K3_ROW], 'rows_compared': False,
                            'linear': {'passed': True, 'rows': []}, 'passed': True})
    cpu = {'model': 'Intel(R) Xeon(R) Gold 6248R CPU @ 3.00GHz', 'logical_cores': 48}
    pools = [{'internal_api': 'flexiblas', 'version': '3.4.4', 'num_threads': 48, 'filepath': '/sw/libflexiblas.so.3'},
             {'internal_api': 'openblas', 'version': '0.3.27', 'num_threads': 48,
              'filepath': '/sw/lib/libopenblas_skylakexp-r0.3.27.so'}]
    for t, job, node in (('timed_a', '52', 'c062'), ('timed_b', '53', 'c306')):
        j(f'provenance/{t}/hardware.json', {'cpu': {**cpu, 'hostname': node}, 'threads': {'threadpools': pools},
                                            'scheduler': {'SLURM_JOB_ID': job, 'SLURM_JOB_NAME': f'lilq-p6-{t}',
                                                          'SLURM_JOB_PARTITION': 'medium'}})
    w('slurm_logs/lilq-p6-preflight.51.out', 'provenance lock OK: commit x\njob 51 on c058: 24 threads, 24 cores '
                                             'usable, OverSubscribe=OK\n1198 passed, 53 skipped\nPREFLIGHT OK\n')
    w('slurm_logs/lilq-p6-timed-a.52.out', 'provenance lock OK\njob 52 on c062: 48 threads, 48 cores usable, '
                                           'OverSubscribe=NO\n')
    w('sacct.txt', 'JobID JobName Partition AllocTRES Elapsed State ExitCode\n---- ---- ----\n'
                   '51 lilq-p6-preflight medium billing=24,cpu=24,mem=96G 00:13:24 COMPLETED 0:0\n'
                   '52 lilq-p6-timed-a medium billing=48,cpu=48 01:18:39 COMPLETED 0:0\n')
    w('su_per_job.csv', 'job_id,job_name,alloc_tres,elapsed_h,state,su_per_hour,su,note\n'
                        '51,lilq-p6-preflight,cpu=24,0.2233,COMPLETED,24,5.4,\n'
                        '52,lilq-p6-timed-a,cpu=48,1.3108,COMPLETED,48,62.9,\n')
    w('report_log.txt', 'p6 report\n')
    adv = root / 'advisor'
    adv.mkdir()
    (adv / 'expected_estimate.json').write_text(json.dumps(
        {'bratu_type': [{'P': 169, 'error': 0.01128, 'estimate': 0.01124, 'q': q_advisor}]}))
    (adv / 'expected_bratu_type.json').write_text('{}')
    (adv / 'ref_ladder.py').write_text('# not an expected file\n')
    square = root / 'expected_square_from_addendum1_table.json'
    square.write_text('{"5": {"steps": 5, "eH2": 0.587, "eL2": 0.232}}\n')
    extra = root / 'extra.txt'
    extra.write_text('54|lilq-p6-report|billing=24,cpu=24,mem=96G,node=1|300|COMPLETED\n')
    return g, adv, square, extra


@pytest.fixture
def stand_ins(monkeypatch):
    import experiments.p6_1_bratu_type as item1
    import experiments.p6_2_bl_gravity30 as item2
    import experiments.p6_3_estimate as item3
    import experiments.p6_4_ladders as item4
    import experiments.p6_5_reuse as item5
    state = {'change': None, 'k4': None}

    def s1(out, expected=None, expected_square=None):
        t = T1.replace('0.05,', '0.05000000000005,')                   # 1e-12 relative: round-off in delta_X
        if state['change']:
            t = t.replace(*state['change'])
        (Path(out) / item1.ITEM / 'terminal.csv').write_bytes(t.encode())
        (Path(out) / item1.ITEM / 'square_compare_expected.csv').write_text('p\n5\n')

    def s2(out, package5, reference_dir, expected=None):
        (Path(out) / item2.ITEM / 'terminal.csv').write_text('family,P\nbl_sine_gravity30,64\n')
        (Path(out) / item2.ITEM / 'references.json').write_text('{}')

    def s4(out, expected_dir=None):
        res = json.loads(json.dumps(K4))
        res['compare_expected'] = {'bratu_type': [{'P': 25, 'two_figures': True}]}
        if state['k4']:
            res['K4']['bratu_type']['max_rel_diff'] = state['k4']
        # as Path.write_text writes it on Windows: CRLF
        (Path(out) / item4.ITEM / 'summary.json').write_bytes(json.dumps(res, indent=2).replace('\n', '\r\n').encode())

    monkeypatch.setattr(item1, 'summarize', s1)
    monkeypatch.setattr(item2, 'summarize', s2)
    monkeypatch.setattr(item3, 'summarize', lambda out, expected_path=None: None)
    monkeypatch.setattr(item4, 'summarize', s4)
    monkeypatch.setattr(item5, 'summarize', lambda out, expected_dir=None: None)

    def norms(out, package5, reference_dir, log):     # the real one builds every problem's reference
        (Path(out) / 'reference_norms.json').write_text('{}\n')
        log.append('reference_norms.json: stand-in')
    monkeypatch.setattr(m, 'reference_norms', norms)
    return state


@needs_git
def test_the_assembly_and_its_records(tmp_path, stand_ins):
    g, adv, square, extra = _fake_grace(tmp_path, _git('rev-parse', 'HEAD~1'))
    out = tmp_path / 'out'
    summary, total = m.assemble(g, out, tmp_path, tmp_path, adv, square, extra)
    assert summary == {'K1': True, 'K2': True, 'K3': True, 'K4': False}
    assert (out / 'P6_1_bratu_type/terminal.csv').read_bytes() == (g / 'P6_1_bratu_type/terminal.csv').read_bytes()
    assert (out / 'P6_2_bl_gravity30/terminal.csv').exists()                 # item 2's tables: the assembly's
    k4 = (out / 'P6_4_ladders/summary.json').read_bytes()
    assert b'\r' not in k4 and json.loads(k4)['compare_expected']            # the rerun's kept, with LF
    rec = json.loads((out / m.RECORD).read_text())
    assert rec['largest_relative_difference_grace_vs_assembly']['P6_1_bratu_type/terminal.csv delta_X'] == \
        pytest.approx(1e-12, rel=1e-3)
    k3 = json.loads((out / m.K3_COMPARED).read_text())
    assert k3['passed'] and k3['rows'][0]['columns']['q']['advisor'] == 0.0949
    assert json.loads((out / 'P6_checks/k3.json').read_text())['rows_compared'] is False     # Grace's kept
    checks = json.loads((out / 'checks.json').read_text())
    assert checks['K4'] is False and checks['K4_ladders']['pb_cheb_s2']['passed'] is False
    log = (out / 'assembly_log.txt').read_text()
    assert 'K4 fails on pb_cheb_s2' in log and "item 2: summarized here (Grace's summary was stopped" in log
    assert 'P6_2_bl_gravity30/terminal.csv' in log and 'transcribed table' in log
    assert total == pytest.approx(5.4 + 62.9 + 2.0) and 'from sacct after it ended' in (out / 'su.csv').read_text()
    hw = json.loads((out / 'hardware.json').read_text())
    assert hw['timed_jobs']['provenance/timed_b']['node'] == 'c306' and hw['jobs']['51']['node'] == 'c058'
    env = (out / 'environment.txt').read_text()
    assert '1198 passed, 53 skipped' in env and 'sympy 1.14.0' in env and 'OpenBLAS 0.3.27' in env
    assert (out / 'DECISIONS_package6.md').read_text().startswith('# DECISIONS.md: the Package 6 entries')
    prov = json.loads((out / 'provenance.json').read_text())
    assert set(prov['advisor_files']) == {'expected_estimate.json', 'expected_bratu_type.json'}
    assert prov['addendum1_expected']['file'] == square.name
    assert not (out / 'expected_estimate.json').exists()                    # the advisor's files are not copied
    m.assemble(g, out, tmp_path, tmp_path, adv, square, extra)               # a second time: the same result


@needs_git
def test_a_table_that_differs_outside_delta_P_stops_the_assembly(tmp_path, stand_ins):
    g, adv, square, extra = _fake_grace(tmp_path, _git('rev-parse', 'HEAD~1'))
    stand_ins['change'] = (',0.09', ',0.0901')
    with pytest.raises(SystemExit, match='differ from Grace'):
        m.assemble(g, tmp_path / 'out', tmp_path, tmp_path, adv, square, extra)


@needs_git
def test_a_json_summary_that_differs_stops_the_assembly(tmp_path, stand_ins):
    g, adv, square, extra = _fake_grace(tmp_path, _git('rev-parse', 'HEAD~1'))
    stand_ins['k4'] = 3e-7
    with pytest.raises(SystemExit, match='differs from Grace'):
        m.assemble(g, tmp_path / 'out', tmp_path, tmp_path, adv, square, extra)


@needs_git
def test_k3_is_the_exit_code_and_k4_is_not(tmp_path, stand_ins):
    g, adv, square, _ = _fake_grace(tmp_path, _git('rev-parse', 'HEAD~1'))
    args = ['--grace', str(g), '--out', str(tmp_path / 'out'), '--package5', str(tmp_path), '--reference-dir',
            str(tmp_path), '--advisor', str(adv), '--expected-square', str(square)]
    assert m.main(args) == 0                                                  # K4 fails: reported, not a stop
    g2, adv2, square2, _ = _fake_grace(tmp_path / 'b', _git('rev-parse', 'HEAD~1'), q_advisor=0.12)
    args2 = ['--grace', str(g2), '--out', str(tmp_path / 'out2'), '--package5', str(tmp_path), '--reference-dir',
             str(tmp_path), '--advisor', str(adv2), '--expected-square', str(square2)]
    assert m.main(args2) == 1                                                 # K3's q off by 21%: K3 fails


def test_the_assembly_refuses_runs_from_another_line(tmp_path, stand_ins):
    g, adv, square, extra = _fake_grace(tmp_path, '0' * 40)
    with pytest.raises(SystemExit):
        m.assemble(g, tmp_path / 'out', tmp_path, tmp_path, adv, square, extra)
