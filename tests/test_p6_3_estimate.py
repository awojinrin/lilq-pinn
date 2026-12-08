"""experiments.p6_3_estimate: the table of Section 5.4, one row's record, resuming, and the summary."""

import json

from experiments import p6_3_estimate as r3
from experiments import p6_problems as pp


def test_the_tables_rows():
    n = {g: sum(len(rows) for _, _, rows in r3.configs(g)) for g in ('bratu_type', 'burgers', 'kovasznay',
                                                                  'elasticity', 'beltrami', 'pb_rf')}
    assert n == {'bratu_type': 7, 'burgers': 6, 'kovasznay': 3, 'elasticity': 4, 'beltrami': 2, 'pb_rf': 14}
    (_, _, rows), = r3.configs('bratu_type')
    assert [pl for pl, _ in rows[0][1]] == ['+4', '+8'] and rows[0][2] == ('own', 'same')


def test_one_linear_row_its_check_resume_and_summary(tmp_path, monkeypatch):
    def tiny(group, *a):
        yield 'elasticity', pp.Elasticity(), [(4, [('+2', 6)], ('own',))]
    monkeypatch.setattr(r3, 'configs', tiny)
    done = r3.run_group('elasticity', tmp_path, repeats=1)
    rec = json.loads(done[0].read_text())
    o, = rec['estimates']
    assert rec['solve']['linear'] and o['step_vs_difference'] <= 1e-10 and o['P_plus'] == 72
    assert len(o['t_estimate_runs_s']) == 1 and o['t_estimate_over_solve'] > 0
    assert (done[0].parent / 'coefficients' / 'elasticity_N4_cplus_N6_own.npy').exists()
    assert r3.run_group('elasticity', tmp_path, repeats=1) == []           # written: skipped
    s = r3.summarize(tmp_path)
    assert s['rows'] == 2                                                 # u_x and u_y
    assert all(0.5 < v < 1.5 for v in o['estimate_over_error'].values())


def test_compare_expected_reads_the_files_keys(tmp_path):
    lines = [{'config': 'bratu_type', 'enrichment': '+4', 'points': 'own', 'P': 25, 'estimate_over_error': 0.981,
              'q': 0.19}]
    exp = tmp_path / 'e.json'
    exp.write_text(json.dumps({'bratu_type': [{'P': 25, 'estimate_over_error': 0.9799, 'q': 0.186}]}))
    out = r3.compare_expected(lines, exp)
    assert out[0]['present'] and out[0]['two_figures']
