"""experiments.p6_4_ladders: the random-feature ladder's spaces, a small ladder against his file and K4,
the warm start, and the tolerance table."""

import numpy as np
import pytest

from experiments import p6_4_ladders as lad
from experiments import p6_problems as pp
from experiments.p4_common import iterate_to_rule
from lilq import estimate as es


def test_rf_ladder_sizes_and_nesting():
    s = lad.rf_ladder_spaces(1)
    assert [x.P for x in s] == [100, 150, 225, 337, 505, 757, 1135]
    for a, b in zip(s, s[1:]):
        assert np.array_equal(b.a[:a.P], a.a) and np.array_equal(b.c[:a.P], a.c)
    assert not np.array_equal(lad.rf_ladder_spaces(0)[1].a[100:], s[1].a[100:])     # draw 1: its own features


def test_warm_start_is_iterating_from_the_embedded_function():
    cfg = pp.BratuType()
    c, _, _, _ = iterate_to_rule(cfg.system(5), cfg.start(5))
    c0, cp, A, f, _, rows = es.enriched_step(cfg, 5, c, 9, return_rows=True)
    a = iterate_to_rule(rows, None, first_step=(cp, np.linalg.norm(A @ cp - f)))
    b = iterate_to_rule(cfg.system(9), c0)
    assert a[1] == b[1] and np.array_equal(a[0], b[0])


def test_small_bratu_ladder_matches_his_file_and_k4():
    res, _ = lad.run_ladder(pp.BratuType(), [5, 9, 13], repeats=1)
    lv = res['levels']
    assert len(lv) == 3 and 'q' not in lv[-1] and res['K4']['passed']
    # expected_ladder_bratu_type.json, levels 0 and 1: est/err 0.980 and 0.995, q 0.186 and 0.118
    assert lv[0]['estimate_over_error'] == pytest.approx(0.97995, abs=5e-4)
    assert lv[1]['estimate_over_error'] == pytest.approx(0.99462, abs=5e-4)
    assert lv[0]['q'] == pytest.approx(0.18594, abs=5e-4) and lv[1]['q'] == pytest.approx(0.11848, abs=5e-4)
    assert lv[2]['t_cum_s'] >= lv[1]['t_cum_s'] >= lv[0]['t_cum_s'] > 0


def test_decisions_table():
    levels = [{'P': 25, 'error_relative': 0.5, 'estimate_relative_after': 0.4, 'q': 0.5, 't_cum_s': 1.0, 't_direct_s': 1.0},
              {'P': 81, 'error_relative': 0.05, 'estimate_relative_after': 0.05, 'q': 0.1, 't_cum_s': 3.0, 't_direct_s': 2.0},
              {'P': 169, 'error_relative': 0.004, 't_cum_s': 6.0, 't_direct_s': 4.0}]
    rows = lad.decisions(levels)
    # half-decades from 10^-1 down, inside [0.004, 0.5]: 0.1, 0.0316, 0.01
    assert [r['tol'] for r in rows] == pytest.approx([0.1, 10 ** -1.5, 0.01])
    r = rows[0]                       # level 0 fails q; level 1: 1.5 x 0.05 <= 0.1 and q 0.1 <= 0.4
    assert (r['level_chosen'], r['level_smallest_meeting'], r['cost_ratio'], r['chosen_meets_tol']) == (1, 1, 1.5, True)
    for r in rows[1:]:                # no level's 1.5 x estimate meets them; the last level has no estimate
        assert r['level_chosen'] is None and r['level_smallest_meeting'] == 2 and r['cost_ratio'] is None


def test_k4_measure_handles_fields_and_a_zero_direct_error():
    assert lad.k4_rel_diff(1.01e-3, 1.0e-3) == pytest.approx(0.01)
    assert lad.k4_rel_diff({'u': 2.0, 'p': 1.0}, {'u': 2.0, 'p': 1.1}) == pytest.approx(0.1 / 1.1)
    assert lad.k4_rel_diff(0.0, 0.0) == 0.0 and lad.k4_rel_diff(1e-9, 0.0) == float('inf')
