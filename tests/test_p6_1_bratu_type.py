"""Package 6, item 1: the run plan, one small run end to end, the comparison with the advisor's values;
Addendum 1's square collocation on the same problem."""

import json

import numpy as np
import pytest

pytest.importorskip('sympy')

from experiments import p6_1_bratu_type as i1  # noqa: E402


def test_plan_is_section_3():
    runs = i1.plan()
    assert len(runs) == len(set(runs))
    assert {(p, 10, 1e4) for p in (5, 9, 13, 17, 21, 25, 29, 33)} <= set(runs)
    for w in (10.0, 1e3, 1e6):
        assert {p for p, r, ww in runs if ww == w} == {5, 9, 13, 17, 21, 25}
    for r in (5, 20):
        assert {p for p, rr, w in runs if rr == r and w == 1e4} == {5, 9, 13, 17, 21, 25}
    assert len(runs) == 8 + 18 + 12


@pytest.fixture(scope='module')
def small(tmp_path_factory):
    out = tmp_path_factory.mktemp('p61')
    i1.run(9, 10, 1e4, out, k_max=12)
    return out


def test_small_run_terminal_and_expected(small, tmp_path):
    d = i1.run_dir_of(small, 9, 10, 1e4)
    meta = json.loads((d / 'run.json').read_text())['package6']
    assert meta['p'] == 9 and meta['lam'] == 1e4 and meta['problem']['lambda'] == 6.2
    norms = i1.Norms()
    row = i1.terminal_row(d, norms.deltas(9))
    assert row['rule_fired'] and row['returned_iterate'] == row['rule_step'] + 1
    assert row['delta_H2_gelsy'] == pytest.approx(row['delta_H2_gelsd'], rel=1e-6)
    assert row['eH2'] == pytest.approx(9.75e-2, rel=0.05)                 # expected_bratu_type.json, p = 9
    assert row['eL2_quad'] == pytest.approx(7.31e-3, rel=0.05)
    exp = tmp_path / 'e.json'
    exp.write_text(json.dumps({'10000_9': {'it': 6, 'errX': 9.75e-2, 'deltaX': 9.65e-2, 'ratioX': 1.01,
                                           'errL2': 7.31e-3}}))
    cmp = i1.compare_expected([{**row, 'ratio': 10}], exp)
    assert cmp[0]['two_figures']


def test_constants_and_plot(small, monkeypatch):
    monkeypatch.setattr(i1, 'RHO_SIZES', (9,))
    monkeypatch.setattr(i1, 'RHO_RATIOS', (10,))
    consts, rho = i1.constants(small)
    assert consts and consts[0]['computable'] in (True, False)
    assert rho and all(r['rho_r'] >= 1 - 1e-9 for r in rho)               # collocation never beats the best
    i1.plot(small, p=9)
    z = np.load(small / i1.ITEM / 'solution_plot.npz')
    assert z['u'].shape == z['u_star'].shape == (201, 201)
    assert np.max(np.abs(z['u'] - z['u_star'])) < 0.05


# ---------------------------------------------------------------- Addendum 1: square collocation

# Addendum 1's table (8 December 2026), the rows at p = 5 and 9: Newton steps, H2 and L2 errors
ADDENDUM_1 = {5: {'steps': 5, 'eH2': 5.87e-1, 'eL2': 2.32e-1}, 9: {'steps': 5, 'eH2': 1.01e-1, 'eL2': 6.90e-3}}


@pytest.fixture(scope='module')
def square(tmp_path_factory):
    out = tmp_path_factory.mktemp('p61sq')
    i1.square_runs(out, sizes=(5, 9), repeats=1)
    return out


def test_square_runs_match_the_addendum_and_store_the_solution(square):
    for p in (5, 9):
        d = i1.square_dir(square, p)
        rec = json.loads((d / 'run.json').read_text())
        assert rec['unknowns'] == (p - 2) ** 2 and rec['stop'] == 'tolerance' and rec['tol'] == 1e-9
        assert rec['newton_steps'] == ADDENDUM_1[p]['steps'] and rec['timing_matches']
        assert rec['eH2'] == pytest.approx(ADDENDUM_1[p]['eH2'], rel=0.05)            # two figures
        assert rec['eL2_quad'] == pytest.approx(ADDENDUM_1[p]['eL2'], rel=0.05)
        assert rec['time_s'] > 0 and len(rec['time_runs_s']) == 1
        z = np.load(d / 'solution.npz')
        assert z['u'].shape == (p, p) and z['x'].shape == (p,)
        assert np.abs(z['u'][[0, -1], :]).max() < 1e-10 * np.abs(z['u']).max()      # zero on the boundary
        assert np.abs(z['u'][:, [0, -1]]).max() < 1e-10 * np.abs(z['u']).max()
        assert (d / 'history.csv').exists()


def test_square_runs_resume_and_the_table_sits_beside_lilq(square):
    f = i1.square_dir(square, 9) / 'run.json'
    before = f.read_bytes()
    i1.square_runs(square, sizes=(9,), repeats=1)                     # done before: skipped, not rerun
    assert f.read_bytes() == before
    lil = [{'p': 9, 'ratio': i1.RATIO, 'lam': i1.MAIN_WEIGHT, 'P': 81, 'returned_iterate': 6, 'eH2': 9.75e-2,
            'eL2_quad': 7.31e-3, 'time_s': 0.5, 'timing_matches': True},
           {'p': 9, 'ratio': 5, 'lam': i1.MAIN_WEIGHT, 'P': 81, 'eH2': 1.0}]           # another ratio: not used
    rows = i1.square_table(square, lil)
    assert [r['p'] for r in rows] == [5, 9]
    assert rows[1]['lilq_eH2'] == 9.75e-2 and rows[1]['lilq_time_s'] == 0.5 and rows[0]['lilq_eH2'] is None
    assert (square / i1.ITEM / 'square_vs_lilq.csv').exists()
    cmp = i1.compare_square_expected(rows, {str(p): v for p, v in ADDENDUM_1.items()})
    assert [c['p'] for c in cmp] == [5, 9] and all(c['two_figures'] for c in cmp)
    off = i1.compare_square_expected(rows, {9: {**ADDENDUM_1[9], 'eH2': 2 * ADDENDUM_1[9]['eH2']}})
    assert not off[0]['two_figures']                                   # a real difference is reported, not hidden
