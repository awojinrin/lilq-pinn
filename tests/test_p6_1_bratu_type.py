"""Package 6, item 1: the run plan, one small run end to end, the comparison with the advisor's values."""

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
