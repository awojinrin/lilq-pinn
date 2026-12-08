"""experiments.p6_5_reuse: the data sets, the decision rule, and reading the advisor's files."""

from pathlib import Path

import pytest

from experiments import p6_5_reuse as r5

SEND = Path(__file__).resolve().parents[2] / 'advisor' / 'package6' / 'send_to_gbenga'


def test_the_data_sets():
    assert len(r5.PB_DATA) == 9 and len(r5.BL_CASES) == 6
    assert r5.changed_bl_cases() == ['gravity30c0.5', 'gravity30c0.3', 'gravity20', 'gravity45', 'gravity60']
    rows = list(r5.cases('bratu_type'))
    assert len(rows) == 10 and {(r[3], r[4], r[5]) for r in rows} == {(21, 25, 1e-3)}
    assert rows[3][2].problem.lam == 3.0 and rows[5][2].problem.center == 0.8


def test_pb_data_reach_the_system_and_the_norms():
    rows = [r for r in r5.cases('pb') if r[0] == 'cheb p=22']
    names = [r[1] for r in rows]
    cfg = dict(zip(names, (r[2] for r in rows)))
    assert len(rows) == 9 and cfg['kappa^2 = 8'].data.kap2 == 8.0 and cfg['width 4'].norms.data.width == 4.0
    assert cfg['baseline'].reference_norm() != cfg['amplitudes doubled'].reference_norm()


def test_decision_rule_and_outcome():
    block, name, cfg, space, plus, tol = next(iter(r5.cases('bratu_type')))
    r = r5.decide(cfg, space, plus, tol)
    # expected_reuse_bratu_type.txt, baseline: error 8.854e-05, est/err 1.00, q 0.078, reuse, ok
    assert r['error_relative'] == pytest.approx(8.854e-05, rel=2e-3) and r['q'] == pytest.approx(0.078, abs=1e-3)
    assert (r['decision'], r['decision_ref_script'], r['outcome']) == ('reuse', 'reuse', 'right')


@pytest.mark.skipif(not SEND.exists(), reason="the advisor's files are not beside the repository")
def test_reads_his_files():
    n = {k: len(r5.read_expected(SEND / f)) for k, f in r5.EXPECTED.items()}
    assert n == {'pb': 27, 'bratu_type': 10, 'bl': 6}
    first = r5.read_expected(SEND / r5.EXPECTED['bl'])[0]
    assert first == {'error': 5.034e-02, 'estimate_over_error': 0.95, 'q': 0.283, 'decision': 'reuse', 'truth': 'ok'}
