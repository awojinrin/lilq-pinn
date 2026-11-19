"""experiments.a3_checks: checks S1 to S6, the run list and the tables of Addendum 3 (Sections 6 and 8)."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from experiments import a3_checks as ac
from experiments import a3_errors as ae
from experiments import a3_lil as a3l
from experiments import a3_networks as a3n

RESULTS = Path(__file__).resolve().parents[2] / 'results'


@pytest.fixture(autouse=True)
def _float64():
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(old)


@pytest.fixture
def ref(tmp_path):
    d = tmp_path / 'ref'
    d.mkdir()
    xb, t = np.linspace(-1, 1, 11), np.linspace(0, 1, 9)
    np.savez(d / 'burgers_cole_hopf.npz', x=xb, t=t, u=-np.outer(np.sin(np.pi * xb), np.exp(-t)))
    xl, tl = np.linspace(0, 1, 13), np.linspace(0, 0.4, 7)
    np.savez(d / 'bl_fd_ref_viscous_nu0.1.npz', x=xl, t=tl, u=np.outer(1 - xl, 1 + tl))
    return d


def _record(out, rel, **fields):
    d = Path(out) / rel
    d.mkdir(parents=True, exist_ok=True)
    rec = {'benchmark': 'burgers', 'P': 25, 'size': '25', 'deep': False, 'seed': 0, 'device': 'cpu',
           'method_key': 'nil_n', 'exit': 'test', 'test': 'gradient', 'time_s': 1.0, 'safeguard_s': 3600.0,
           'iterations': 10, 'exit_loss': 1e-3, 'start_loss': 2.0, **fields}
    (d / 'run.json').write_text(json.dumps(rec))
    return d


def test_the_run_list_is_section_3s():
    runs = ac.expected_runs()
    nets = [d for k, d in runs if k == 'networks']
    assert len(nets) == 770 and sum('/lm_' in d for d in nets) == 110            # 660 L-BFGS-type, 110 LM
    assert sum(d.endswith('_cuda') for d in nets) == 330 and not any('/lm_' in d and d.endswith('_cuda') for d in nets)
    assert sum('_P8x20/' in d for d in nets) == 3 * 7 * 5
    lil = [d for k, d in runs if k == 'lil']
    assert len(lil) == 40 and sorted(d for d in lil if '/lilq_' in d) == \
        ['A3/lil/bl_P1600/lilq_cpu', 'A3/lil/bl_P2304/lilq_cpu']
    assert len(set(d for _, d in runs)) == len(runs)


def test_missing_lists_what_has_no_run_json(tmp_path):
    _record(tmp_path, 'A3/networks/burgers_P25/nil_n_s0_cpu')
    gone = ac.missing(tmp_path)
    assert len(gone) == 809 and 'A3/networks/burgers_P25/nil_n_s0_cpu' not in gone


def test_s1_needs_the_test_named_and_the_safeguard_not_reached(tmp_path):
    base = 'A3/networks/burgers_P25'
    _record(tmp_path, f'{base}/nil_n_s0_cpu')
    _record(tmp_path, f'{base}/nil_q_s0_cpu', method_key='nil_q', test='stalled')
    _record(tmp_path, f'{base}/lm_s0_cpu', method_key='lm', test='`xtol` termination condition is satisfied.',
            lm_status=3)
    _record(tmp_path, f'{base}/nil_n_s1_cpu', exit='budget', test=None, time_s=3600.5)
    assert ac.s1(tmp_path) == {'exits': {'test': 3, 'budget': 1}, 'failing': [], 'passed': True}
    _record(tmp_path, f'{base}/nil_n_s2_cpu', test='stalled')                     # not an L-BFGS test
    _record(tmp_path, f'{base}/lm_s1_cpu', method_key='lm', test='max_nfev', lm_status=0)
    _record(tmp_path, f'{base}/nil_q_s1_cpu', method_key='nil_q', test='stalled', time_s=3600.0)
    out = ac.s1(tmp_path)
    assert not out['passed'] and len(out['failing']) == 3


def _history(item3, rel, loss):
    d = Path(item3) / 'networks' / rel
    d.mkdir(parents=True)
    with open(d / 'history.csv', 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['iteration', 'evaluations', 'time_s', 'loss', 'error'])
        w.writerow([0, 1, 0.001, repr(loss), 0.99])


def test_s2_compares_the_start_with_item_3s_row_0_of_the_matching_run(tmp_path):
    out, item3 = tmp_path / 'out', tmp_path / 'item3'
    _history(item3, 'burgers_P25/nil_n_s0_cpu', 2.0)
    _history(item3, 'burgers_P25/nil_q_s0_cuda', 2.0)
    _record(out, 'A3/networks/burgers_P25/nil_n_adam_s0_cpu', method_key='nil_n_adam', start_loss=2.0 * (1 + 1e-13))
    _record(out, 'A3/networks/burgers_P25/nil_q_s0_cuda', method_key='nil_q', device='cuda')
    _record(out, 'A3/networks/burgers_P25/nil_n_s3_cpu', seed=3)                       # seeds 0 to 2 only
    _record(out, 'A3/networks/pb_P100/nil_n_s0_cpu', benchmark='pb', P=100)           # not an item 3 size
    _record(out, 'A3/networks/burgers_P8x20/nil_n_s0_cpu', P=3025, deep=True)
    out2 = ac.s2(out, item3)
    assert out2['n'] == 2 and out2['passed'] and out2['worst_rel_diff'] <= 1e-12
    _record(out, 'A3/networks/burgers_P25/nil_n_s0_cpu', start_loss=2.0 * (1 + 1e-9))
    assert not ac.s2(out, item3)['passed']


def test_s3_s4_writes_its_file(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(a3n, 's3_check', lambda b, P, s: seen.append(('s3', b, P)) or {'passed': True})
    monkeypatch.setattr(a3n, 's4_check', lambda P, deep=False: seen.append(('s4', P, deep)) or {'passed': True})
    out = ac.s3_s4(tmp_path)
    assert out['S3']['passed'] and out['S4']['passed']
    assert [x for x in seen if x[0] == 's3'] == [('s3', 'bl', 64), ('s3', 'burgers', 25), ('s3', 'pb', 100)]
    assert [x[1] for x in seen if x[0] == 's4'] == [100, 225, 400, 625, 2500, 4900, 3025]
    assert json.loads((tmp_path / 'A3' / 'checks' / 's3_s4.json').read_text()) == out


@pytest.mark.parametrize('s4_passes', [True, False])
def test_the_s3s4_command_exits_1_if_a_check_fails(tmp_path, monkeypatch, s4_passes):
    monkeypatch.setattr(a3n, 's3_check', lambda b, P, s: {'passed': True})
    monkeypatch.setattr(a3n, 's4_check', lambda P, deep=False: {'passed': s4_passes})
    if s4_passes:
        ac.main(['s3s4', '--out', str(tmp_path)])
    else:
        with pytest.raises(SystemExit) as e:
            ac.main(['s3s4', '--out', str(tmp_path)])
        assert e.value.code == 1


def test_the_checks_read_both_stages_and_a_run_in_both_raises(tmp_path):
    e, f = tmp_path / 'package5_a3_estimate', tmp_path / 'package5_a3_full'
    named = {'lm': {'test': 'xtol', 'lm_status': 3}, 'nil_q': {'test': 'stalled'},
             'trf': {'test': 'ftol', 'solver_record': {'status': 2}}}
    for root, methods in ((e, ('lm', 'nil_n')), (f, ('nil_n_adam', 'nil_q'))):   # seed 0 in the estimate stage
        for m in methods:
            _record(root, a3n.run_dir_of('', 'burgers', 25, m, 0, 'cpu').as_posix(), method_key=m, **named.get(m, {}))
    for m in a3n.METHODS:
        _record(f / 'repeat', a3n.run_dir_of('', 'burgers', 25, m, 0, 'cpu').as_posix(), method_key=m,
                **named.get(m, {}))
    for m in ('trf', 'lbfgs'):
        for root in (e, e / 'repeat'):
            _record(root, a3l.run_dir_of('', 'burgers', 36, m).as_posix(), method_key=m, **named.get(m, {}))
    out = ac.s5([e, f])
    assert all(out['pairs'][f'networks {m}']['passed'] for m in a3n.METHODS), out
    assert all(out['pairs'][f'lil {m}']['passed'] for m in ('trf', 'lbfgs'))
    assert len(ac.missing([e, f])) == 810 - 6 and ac.s1([e, f])['passed']
    assert {r['run'].split('/')[0] for r in ac.s2([e, f], tmp_path / 'item3')['rows']} == {e.name, f.name}
    _record(f, a3n.run_dir_of('', 'burgers', 25, 'lm', 0, 'cpu').as_posix(), method_key='lm')
    with pytest.raises(ValueError, match='under two roots'):
        ac.s1([e, f])


def test_s5_pairs_each_method_with_its_repeat(tmp_path):
    for root in (tmp_path, tmp_path / 'repeat'):
        for m in a3n.METHODS:
            _record(root, a3n.run_dir_of('', 'burgers', 25, m, 0, 'cpu').as_posix(), method_key=m)
        for m in ('trf', 'lbfgs'):
            _record(root, a3l.run_dir_of('', 'burgers', 36, m).as_posix(), method_key=m)
    _record(tmp_path, 'A3/lil/bl_P1600/lilq_cpu', method_key='lilq', timing_matches=True)
    assert ac.s5(tmp_path)['passed']
    _record(tmp_path / 'repeat', a3n.run_dir_of('', 'burgers', 25, 'nil_q', 0, 'cpu').as_posix(),
            method_key='nil_q', iterations=11)
    out = ac.s5(tmp_path)
    assert not out['passed'] and not out['pairs']['networks nil_q']['passed']


def test_s5s_repeat_runs_go_to_their_own_folder(tmp_path, ref, monkeypatch):
    calls = []
    monkeypatch.setattr(a3n, 'run', lambda *a, **k: calls.append(('n', a[2], Path(a[4]))))
    monkeypatch.setattr(a3l, 'run', lambda *a, **k: calls.append(('l', a[2], Path(a[3]))))
    ac.repeat(tmp_path, ref)
    assert {c[2] for c in calls} == {tmp_path / 'repeat'} and len(calls) == 6


def test_the_tables_count_the_tests_and_take_medians():
    rows = [{'problem': 'burgers', 'method': 'NiL-N (L-BFGS)', 'device': 'cpu', 'size': '25', 'exit': e,
             'time_s': str(t), 'solver_s': str(t / 2), 'error': str(err)}
            for e, t, err in [('test', 1.0, 0.1), ('test', 3.0, 0.3), ('budget', 3601.0, 0.2)]]
    rows.append({'problem': 'pb', 'method': 'LiL-Q', 'device': 'cpu', 'size': '100', 'exit': 'test', 'time_s': '',
                 'solver_s': '0.03', 'error': '0.05'})
    t = ac.tables(rows)
    b, = t['burgers']
    assert (b['runs'], b['by_test'], b['other_exits'], b['median_time_s'], b['median_error']) == \
        (3, 2, {'budget': 1}, 3.0, 0.2)
    assert t['pb'][0]['median_time_s'] is None
    md = ac.tables_markdown(t)
    assert '| NiL-N (L-BFGS) | cpu | 25 | 3 | 2 | budget 1 | 3 | 1.5 | 0.2 |' in md and '| n/r |' in md


@pytest.mark.skipif(not (RESULTS / 'package5_results' / 'P5_3_cost').exists(), reason='published results not here')
def test_s6_on_the_published_rows(tmp_path):
    reference = RESULTS / 'package2_results' / 'reference'
    item3 = RESULTS / 'package5_results' / 'P5_3_cost'
    pb = {'p4_2a': RESULTS / 'package4_results' / 'P4_2_pb_inclusions', 'p5_4a': RESULTS / 'package5_results' / 'P5_4_pb'}
    rows = ae.item3_rows(item3, reference) + ae.pb_rows(pb['p4_2a'], 'p4_2a') + ae.pb_rows(pb['p5_4a'], 'p5_4a')
    ae.write_exits(tmp_path / 'exits.csv', rows)
    out = ac.s6(ae.read_exits(tmp_path / 'exits.csv'), reference, item3, pb)
    assert out['n'] == 38 and out['passed'] and out['worst_rel_diff'] < ac.TABLE_RTOL


@pytest.mark.skipif(not (RESULTS / 'package5_results' / 'P5_3_cost').exists(), reason='published results not here')
def test_assemble_writes_exits_tables_and_checks(tmp_path):
    reference = RESULTS / 'package2_results' / 'reference'
    out = tmp_path / 'out'
    a3n.run('burgers', 25, 'nil_n', 0, out, reference, safeguard_s=0.0)
    a3l.run('pb', 100, 'trf', out, reference)
    ac.main(['assemble', '--out', str(out), '--reference-dir', str(reference),
             '--item3', str(RESULTS / 'package5_results' / 'P5_3_cost'),
             '--p4-2a', str(RESULTS / 'package4_results' / 'P4_2_pb_inclusions'),
             '--p5-4a', str(RESULTS / 'package5_results' / 'P5_4_pb')])
    a3 = out / 'A3'
    assert len(ae.read_exits(a3 / 'exits.csv')) == 2 + 38
    checks = json.loads((a3 / 'checks' / 'checks.json').read_text())
    assert checks['S1']['passed'] and checks['S6']['passed'] and len(checks['missing_runs']) == 810 - 2
    assert not checks['S3_S4']['passed'] and not checks['S5']['passed']           # not run here
    md = (a3 / 'tables.md').read_text(encoding='utf-8')
    assert '### Burgers' in md and '### Poisson-Boltzmann with inclusions' in md and '| LiL-Q | cpu | 1764 |' in md
