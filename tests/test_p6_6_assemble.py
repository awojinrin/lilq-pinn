"""Package 6, item 6's assembly (experiments/p6_6_assemble.py): S1's named tests, the tables by weight, the
delivered residual logs, S5 and the trf/LiL-Q comparison, on small synthetic records."""
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from experiments import p6_6_assemble as A


def _row(**kw):
    base = {'problem': 'pb', 'method': 'NiL-N (L-BFGS)', 'weight': 'nominal', 'device': 'cpu', 'size': '100',
            'exit': 'test', 'test': 'change', 'time_s': 10.0, 'solver_s': 9.0, 'safeguard_s': 1200.0,
            'l2_error': 1e-3, 'xnorm_error_relative': 1e-2, 'source': 'x'}
    base.update(kw)
    return base


@pytest.mark.parametrize('method,test,ok', [
    ('NiL-N (L-BFGS)', 'change', True), ('NiL-N (L-BFGS)', 'gradient', True), ('NiL-N (L-BFGS)', 'ftol', False),
    ('NiL-Q (L-BFGS)', 'stalled', True), ('NiL-Q (L-BFGS)', 'optimizer_stall', True),
    ('NiL-N (Levenberg-Marquardt)', 'ftol and xtol', True), ('NiL-N (Levenberg-Marquardt)', 'change', False),
    ('NiL-N (library trust region, cross-check)', '`ftol` termination condition is satisfied.', True),
    ('LiL-Q, library solver (trf)', '`gtol` termination condition is satisfied.', True),
    ('LiL-Q', 'rule fired', True), ('LiL-Q', '', False)])
def test_s1_names_each_methods_tests(method, test, ok):
    assert A._named(_row(method=method, test=test)) is ok


def test_s1_fails_a_test_exit_at_the_safeguard_and_counts_exits():
    rows = [_row(), _row(exit='budget', test=None, time_s=1200.0), _row(time_s=1200.0)]
    out = A.s1(rows)
    assert out['exits'] == {'test': 2, 'budget': 1} and not out['passed']
    assert len(out['failing']) == 1 and out['failing'][0]['before_safeguard'] is False
    assert A.s1(rows[:2])['passed']


def test_tables_are_per_problem_and_weight_with_medians():
    rows = [_row(time_s=t, l2_error=e) for t, e in ((1.0, 1e-3), (3.0, 3e-3), (2.0, 2e-3))]
    rows += [_row(weight='lil', exit='budget', test=None), _row(method='LiL-Q', weight='lil')]
    tabs = A.tables(rows)
    nominal, = tabs['pb']['nominal']
    assert (nominal['runs'], nominal['by_test'], nominal['median_time_s'], nominal['median_l2_error']) == (3, 3, 2.0, 2e-3)
    lil = tabs['pb']['lil']
    assert [t['method'] for t in lil] == ['LiL-Q', 'NiL-N (L-BFGS)']          # LiL-Q first, by METHOD_ORDER
    assert lil[1]['by_test'] == 0 and lil[1]['other_exits'] == {'budget': 1}
    md = A.tables_markdown(tabs)
    assert 'Poisson-Boltzmann with inclusions, network weight 10' in md and 'the LiL-Q weight, 1000' in md


def test_delivered_residual_reads_both_logs(tmp_path):
    a = tmp_path / 'a'
    a.mkdir()
    (a / 'iterations.csv').write_text('k,norm_R_h\n0,8.0\n1,2.0\n2,0.5\n')
    assert A.delivered_residual(a, 2) == (0.5, 8.0)
    b = tmp_path / 'b'
    b.mkdir()
    (b / 'history.csv').write_text('iteration,evaluations,time_s,loss,error\n0,0,0,16.0,1\n3,3,1,0.25,0.1\n')
    assert A.delivered_residual(b, 3) == (0.5, 4.0)


def test_s5_compares_each_repeat_with_its_first_run(tmp_path):
    rec = {'exit': 'test', 'test': 'change', 'iterations': 10, 'exit_loss': 1.0, 'time_s': 5.0}
    for base in (tmp_path, tmp_path / 'repeat'):
        d = base / 'P6_6' / 'networks' / 'bl_P64_wnominal' / 'nil_n_s0_cpu'
        d.mkdir(parents=True)
        (d / 'run.json').write_text(json.dumps(rec))
    assert A.s5([tmp_path])['passed']
    d = tmp_path / 'repeat' / 'P6_6' / 'networks' / 'bl_P64_wnominal' / 'nil_n_s0_cpu'
    (d / 'run.json').write_text(json.dumps({**rec, 'iterations': 11}))
    assert not A.s5([tmp_path])['passed']


def test_trf_beside_lilq_pairs_sizes():
    rows = [_row(method='LiL-Q', size='100', xnorm_error_relative=2e-2, l2_error=1e-3),
            _row(method='LiL-Q, library solver (trf)', size='100', xnorm_error_relative=3e-2, l2_error=2e-3,
                 exit='test', test='`gtol` termination condition is satisfied.'),
            _row(method='LiL-Q', size='196', xnorm_error_relative=1e-3)]
    out = A.trf_beside_lilq(rows)
    assert [o['P'] for o in out] == [100, 196]
    assert out[0]['trf_over_lilq'] == pytest.approx(1.5) and out[1]['trf_over_lilq'] is None
