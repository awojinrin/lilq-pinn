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


# ---------------------------------------------------------------- the one-hidden-layer set (8.4)

def _rf(method, m=100, draw=0, device='cpu', **kw):
    label = method if method == A.RF_LILQ_LABEL else f'{method}{A.RF_SUFFIX}'
    return _row(method=label, size=f'm{m}', seed=draw, device=device, weight='lil', _set='rf', _m=m, _draw=draw, **kw)


@pytest.mark.parametrize('method,test,ok', [
    ('NiL-N (L-BFGS)', 'change', True), ('NiL-N (Levenberg-Marquardt)', 'gtol', True),
    ('NiL-N (Levenberg-Marquardt)', 'change', False), (A.RF_LILQ_LABEL, 'rule fired', True), (A.RF_LILQ_LABEL, '', False)])
def test_s1_names_the_one_hidden_layer_sets_tests(method, test, ok):
    assert A._named(_rf(method, test=test)) is ok


def test_the_one_hidden_layer_set_stays_out_of_the_problem_tables_trf_and_s6():
    rows = [_row(), _rf(A.RF_LILQ_LABEL), _rf('NiL-N (L-BFGS)')]
    tabs = A.tables(rows)
    assert sum(len(v) for p in tabs.values() for v in p.values()) == 1
    assert A.trf_beside_lilq(rows) == [] and A.s6(rows)['n'] == 0


def test_rf_beside_lilq_pairs_each_run_with_lilq_of_the_same_width_and_draw():
    rows = [_rf(A.RF_LILQ_LABEL, draw=0, l2_error=1e-4, xnorm_error_relative=1e-3),
            _rf(A.RF_LILQ_LABEL, draw=1, l2_error=2e-4, xnorm_error_relative=2e-3),
            _rf('NiL-N (L-BFGS)', draw=1, l2_error=4e-4, xnorm_error_relative=1e-3),
            _rf('NiL-N (L-BFGS)', m=200, draw=1)]                 # no LiL-Q at m = 200: no ratio
    out = A.rf_beside_lilq(rows)
    assert len(out) == 2
    assert out[0]['draw'] == 1 and out[0]['l2_over_lilq'] == pytest.approx(2.0) and out[0]['h2_over_lilq'] == pytest.approx(0.5)
    assert out[1]['m'] == 200 and out[1]['l2_over_lilq'] is None


def test_rf_tables_take_medians_over_the_draws_and_count_exits():
    rows = [_rf('NiL-N (L-BFGS)', draw=d, time_s=t, l2_error=e) for d, t, e in ((0, 1.0, 1e-3), (1, 3.0, 3e-3), (2, 2.0, 2e-3))]
    rows.append(_rf('NiL-N (L-BFGS)', draw=2, device='cuda', exit='budget', test=None))
    tab = A.rf_tables(rows)
    cpu = [t for t in tab if t['device'] == 'cpu'][0]
    assert cpu['runs'] == 3 and cpu['by_test'] == 3 and cpu['median_time_s'] == 2.0 and cpu['median_l2_error'] == 2e-3
    assert [t for t in tab if t['device'] == 'cuda'][0]['other_exits'] == {'budget': 1}


def test_rf_checks_report_the_start_check_and_the_rule_within_k_max(tmp_path):
    d = tmp_path / 'stage' / A.ITEM
    (d / 'rf_checks').mkdir(parents=True)
    (d / 'rf_checks' / 'start_cpu.json').write_text(json.dumps(
        [{'m': 100, 'draw': 0, 'device': 'cpu', 'rel_diff': 2e-16, 'tol': 1e-12, 'passed': True}]))
    for m, fired, same in ((100, True, True), (800, False, False)):
        (d / 'rf_lilq' / f'm{m}_draw0').mkdir(parents=True)
        (d / 'rf_lilq' / f'm{m}_draw0' / 'timing.json').write_text(json.dumps(
            {'m': m, 'draw': 0, 'rule_fired_within_k_max': fired, 'rule_step': 4 if fired else None, 'delivered_rule_step': 4,
             'same_rule_step': fired, 'returned_beta_rel_diff': 0.01, 'returned_beta_tol': 1e-3, 'kappa_retained_returned': 5e11,
             'same_returned_iterate': same, 'eL2': 1.1e-8, 'eH2': 2e-6, 'delivered_eL2': 1e-8, 'delivered_eH2': 2e-6,
             'median_s': 2.5}))
    out = A.rf_checks([tmp_path / 'stage'])
    assert out['start']['passed'] and out['start']['n'] == 1 and out['start']['devices'] == ['cpu']
    assert out['rule_fired_within_k_max'] == '1 of 2' and out['same_returned_iterate'] == '1 of 2'
    assert out['lilq'][0]['error_rel_diff_to_delivered']['eL2'] == pytest.approx(0.1)


# ---------------------------------------------------------------- the LiL-Q rows' setup (reply to report 2, Section 2)

def test_fill_lilq_setup_takes_trf_build_unless_the_delivered_time_includes_it():
    rows = [_row(method=A.LILQ_LABEL, problem='bl', size='1024', setup_s=None, note='reused',
                 _build_in_time=False, _delivered_setup_s=0.390),
            _row(method=A.LILQ_LABEL, problem='pb', size='900', setup_s=None, note='reused',
                 _build_in_time=True, _delivered_setup_s=None),
            _row(method=A.LILQ_LABEL, problem='bratu_type', size='1089', setup_s=None, note='reused',
                 _build_in_time=False, _delivered_setup_s=None),           # no trf run at this size
            _row(method='LiL-Q, library solver (trf)', problem='bl', size='1024', setup_s=0.394),
            _row(method='LiL-Q, library solver (trf)', problem='pb', size='900', setup_s=0.5),
            _rf(A.RF_LILQ_LABEL, setup_s=None, note='rf')]
    out = A.fill_lilq_setup(rows)
    assert out[0]['setup_s'] == 0.394 and 'trf run of the same size' in out[0]['note'] and '0.39 s' in out[0]['note']
    assert out[1]['setup_s'] is None and 'already includes the system build' in out[1]['note'] and '0.5 s' in out[1]['note']
    assert out[2]['setup_s'] is None and 'no trf run' in out[2]['note']
    assert out[5]['note'] == 'rf' and out[3]['setup_s'] == 0.394            # others untouched


def test_s3_reads_the_seed0_file_and_the_gravity_stages_file(tmp_path):
    a, g = tmp_path / 'seed0', tmp_path / 'gravity'
    for root, name in ((a, 's3.json'), (g, 's3_bl_gravity30.json')):
        (root / 'P6_6' / 'checks').mkdir(parents=True)
        (root / 'P6_6' / 'checks' / name).write_text(json.dumps({'passed': True}))
    out = A.s3([a, g])
    assert set(out['stages']) == {'seed0', 'gravity/bl_gravity30'} and out['passed']
    (g / 'P6_6' / 'checks' / 's3_bl_gravity30.json').write_text(json.dumps({'passed': False}))
    assert not A.s3([a, g])['passed']


def test_k5_gravity_is_absent_without_the_gravity_stage_and_read_with_it(tmp_path):
    assert A.k5_gravity([tmp_path]) is None
    (tmp_path / 'P6_checks').mkdir()
    (tmp_path / 'P6_checks' / 'k5_gravity.json').write_text(json.dumps({'relative_difference': 0.0, 'passed': True}))
    assert A.k5_gravity([tmp_path])['passed']


def test_reused_sources_of_the_gravity_case_take_item_2s_sine_runs_at_weight_1e4(tmp_path):
    item2 = tmp_path / 'P6_2_bl_gravity30'
    item2.mkdir()
    head = 'family,P,lam,rule_step,returned_iterate,eX,time_s\n'
    rows = ['bl_sine_gravity30,64,10000.0,4,5,0.57,0.03', 'bl_sine_gravity30,64,10.0,6,7,0.9,0.03',
            'bl_cheb_gravity30,64,10000.0,5,6,0.96,0.04', 'bl_sine_viscous,1600,10000.0,5,6,0.1,9.0']
    (item2 / 'terminal.csv').write_text(head + '\n'.join(rows) + '\n')
    t = item2 / 'timing' / 'bl_sine_gravity30_P64'
    t.mkdir(parents=True)
    (t / 'run.json').write_text(json.dumps({'setup_s': 0.008}))
    s, = A.reused_sources('bl_gravity30', tmp_path, tmp_path, tmp_path)
    assert (s['P'], s['returned'], s['rule_fired'], s['time_s'], s['delivered_setup_s'], s['build_in_time']) == \
        (64, 5, True, 0.03, 0.008, False)
    assert s['dir'] == item2 / 'P5_1_weights' / 'bl_sine_gravity30' / 'P64_lam10000'
    assert s['published'] == {'xnorm_error_relative': 0.57}


# ---------------------------------------------------------------- the reply to the gravity rows, Section 2

def _gravity_item2(root, rows, sizes):
    item2 = root / 'P6_2_bl_gravity30'
    item2.mkdir(parents=True)
    head = ('family,P,lam,rule_step,returned_iterate,eL2,eX,eL2_last,eX_last,rank_gelsy,delta_X,'
            'gate_h21_fine_difference,x_ratio_reported,eX_over_delta,time_s\n')
    (item2 / 'terminal.csv').write_text(head + '\n'.join(rows) + '\n')
    for P, setup in sizes:
        t = item2 / 'timing' / f'bl_sine_gravity30_P{P}'
        t.mkdir(parents=True)
        (t / 'run.json').write_text(json.dumps({'setup_s': setup}))
        d = item2 / 'P5_1_weights' / 'bl_sine_gravity30' / f'P{P}_lam10000'
        d.mkdir(parents=True)
        (d / 'iterations.csv').write_text('k,kappa_retained,kappa_raw\n' + ''.join(f'{k},{100 + k},{200 + k}\n' for k in range(61)))


def test_the_larger_gravity_sizes_come_from_stage_p6x_only(tmp_path):
    delivered, p6x = tmp_path / 'p6', tmp_path / 'p6x'
    _gravity_item2(delivered, ['bl_sine_gravity30,64,10000.0,4,5,1e-3,0.57,,,64,0.5,1.38e-5,True,1.1,0.03'], [(64, 0.008)])
    _gravity_item2(p6x, ['bl_sine_gravity30,3136,10000.0,4,5,1e-7,2e-5,,,3136,1e-5,1.38e-5,False,,30.0',
                         'bl_sine_gravity30,4096,10000.0,None,None,1e-7,,2e-7,3e-5,4096,1e-6,1.38e-5,False,,90.0',
                         'bl_sine_gravity30,64,10000.0,4,5,1e-3,0.57,,,64,0.5,1.38e-5,True,1.1,0.03'],
                   [(3136, 0.4), (4096, 0.9), (64, 0.008)])
    assert [s['P'] for s in A.reused_sources('bl_gravity30', delivered, tmp_path, tmp_path)] == [64]
    src = A.reused_sources('bl_gravity30', delivered, tmp_path, tmp_path, lilq_sizes=p6x)
    assert [(s['P'], s.get('larger')) for s in src] == [(64, False), (3136, True), (4096, True)]
    a, b = src[1], src[2]
    assert (a['returned'], a['rule_fired'], a['delivered_setup_s'], a['published']) == (5, True, 0.4, {'xnorm_error_relative': 2e-5})
    assert a['terminal']['kappa_at_rule'] == {'kappa_retained': 104.0, 'kappa_raw': 204.0, 'kappa_source': A.KAPPA_LOGGED}
    # the rule did not fire within K_max: a result, at the last iterate (the reply: "do not change settings")
    assert (b['returned'], b['rule_fired'], b['published']) == (60, False, {'xnorm_error_relative': 3e-5})
    assert b['terminal']['kappa_at_rule'] == {'kappa_retained': None, 'kappa_raw': None, 'kappa_source': None}


def test_the_larger_pb_sizes_are_package_5s_delivered_runs(tmp_path):
    p4 = tmp_path / 'p4' / 'P4_2_pb_inclusions' / 'lilq'
    p4.mkdir(parents=True)
    (p4 / 'terminal.csv').write_text('p,P,seed,rule_step,returned_iterate,median_time_s,eL2,eH2\n10,100,0,3,4,0.1,0.05,0.4\n')
    p5 = tmp_path / 'p5' / 'P5_4_pb'
    p5.mkdir(parents=True)
    (p5 / 'terminal_4a.csv').write_text('p,P,seed,rule_step,returned_iterate,median_time_s,eL2,eH2\n'
                                        '34,1156,0,4,5,4.7,1.7e-10,1.7e-8\n34,1156,1,4,5,4.6,1.7e-10,1.5e-8\n'
                                        '42,1764,0,5,6,19.5,6.5e-14,5.2e-12\n')
    src = A.reused_sources('pb', tmp_path, tmp_path / 'p5', tmp_path / 'p4')
    assert [(s['P'], s.get('larger', False), s['build_in_time'], s['delivered_setup_s']) for s in src] == \
        [(100, False, True, None), (1156, True, True, None), (1764, True, True, None)]
    assert src[2]['dir'] == p5 / 'lilq' / 'p42_seed0' and src[2]['returned'] == 6 and src[2]['time_s'] == 19.5
    assert 'reused' in src[2]['from'] and 'Package 5 item 4a' in src[2]['from']


def test_setup_s_without_a_trf_run_is_the_runs_own_build_or_empty_when_timed_inside():
    lil = A.LILQ_LABEL
    rows = [{'problem': 'bl_gravity30', 'method': lil, 'size': '4096', 'note': 'n', '_delivered_setup_s': 0.9},
            {'problem': 'pb', 'method': lil, 'size': '1764', 'note': 'n', '_build_in_time': True, '_delivered_setup_s': None},
            {'problem': 'bl_gravity30', 'method': lil, 'size': '64', 'note': 'n', '_delivered_setup_s': 0.008},
            {'problem': 'bl_gravity30', 'method': 'LiL-Q, library solver (trf)', 'size': '64', 'setup_s': 0.02, 'note': ''}]
    A.fill_lilq_setup(rows)
    assert rows[0]['setup_s'] == 0.9 and "own recorded build" in rows[0]['note']
    assert rows[1]['setup_s'] is None and 'no trf run at this size' in rows[1]['note']
    assert rows[2]['setup_s'] == 0.02                       # a trf run of the same size: as delivered (unchanged)


def test_larger_sizes_flags_gravity_errors_below_three_times_the_references_own():
    def row(P, eX, fired=True):
        t = {'rule_step': '4' if fired else 'None', 'rank_gelsy': str(P), 'eL2': '1e-7', 'eX': str(eX) if fired else '',
             'eL2_last': '' if fired else '2e-7', 'eX_last': '' if fired else str(eX), 'delta_X': '1e-6',
             'gate_h21_fine_difference': '1.38e-5', 'x_ratio_reported': 'False', 'eX_over_delta': '',
             'kappa_at_rule': ({'kappa_retained': 350.0, 'kappa_raw': 351.0, 'kappa_source': 'x'} if fired
                               else {'kappa_retained': None, 'kappa_raw': None, 'kappa_source': None})}
        return {'problem': 'bl_gravity30', 'size': str(P), 'iterations': 5 if fired else 60, 'l2_error': 1e-7,
                'xnorm_error_relative': eX, 'setup_s': 0.5, 'time_s': 30.0, 'source': 's', '_larger': True, '_terminal': t}
    out = A.larger_sizes([row(4096, 5e-5, fired=False), row(3136, 2e-5), {'_larger': False}])
    assert [(o['P'], o['p'], o['below_three_times_reference']) for o in out] == [(3136, 56, True), (4096, 64, False)]
    assert out[0]['three_times_reference'] == pytest.approx(4.14e-5) and out[0]['exit'] == 'rule fired at step 4'
    assert out[1]['exit'].startswith('K_max') and out[1]['returned_iterate'] == 60 and out[1]['kappa_retained_at_rule'] is None


def test_a_condition_number_the_log_skipped_is_computed_from_the_runs_iterate(tmp_path):
    """Above the log's SVD cutoff (P > 3,200) the log has no condition number: it is computed after the run."""
    (tmp_path / 'iterations.csv').write_text('k,kappa_retained,kappa_raw\n4,,\n5,,\n')
    seen = []
    out = A._kappa_at(tmp_path, '5', 4096, compute=lambda d, P, k: seen.append((P, k)) or
                      {'kappa_retained': 619.0, 'kappa_raw': 619.0})
    assert seen == [(4096, 5)] and out == {'kappa_retained': 619.0, 'kappa_raw': 619.0, 'kappa_source': A.KAPPA_AFTER}


def test_the_computed_condition_number_is_the_logs_where_both_exist(tmp_path):
    """Item 2's gravity system at P = 64 from zero coefficients: the after-the-run SVD equals the tracker's."""
    import numpy as np
    from experiments import p5_1_weights as p51
    from lilq.instrumentation import conditioning_via_svd
    _, _, _, rows = p51.bl_setup('sine', 'gravity30', 64, 1e4)
    beta = np.linspace(-0.1, 0.1, 64)
    np.save(tmp_path / 'betas.npy', np.stack([np.zeros(64), beta]))
    A_, _ = rows.assemble(beta)
    assert A._gravity_system_kappa(tmp_path, 64, 1) == conditioning_via_svd(A_)
