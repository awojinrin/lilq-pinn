"""Package 6, check K2's comparison (the runs themselves take minutes: run by ``p6_checks.py k2``)."""

from experiments import p6_checks as k


def test_compare_equal_and_close():
    new = {'rule_step': 6, 'returned_iterate': '7', 'eX': 0.0568256}
    old = {'rule_step': '6', 'returned_iterate': 7, 'eX': '0.05682560112408373'}
    diffs, ok = k._compare(new, old, ('rule_step', 'returned_iterate'), ('eX',))
    assert ok and diffs['eX']['within']


def test_compare_fails_on_step_or_value():
    _, ok = k._compare({'rule_step': 5}, {'rule_step': 6}, ('rule_step',), ())
    assert not ok
    _, ok = k._compare({'eX': 1.01}, {'eX': 1.0}, (), ('eX',))
    assert not ok                                  # 1e-2 > K2_RTOL
    _, ok = k._compare({'rule_step': ''}, {'rule_step': None}, ('rule_step',), ())
    assert ok                                      # the rule never fired in either: equal


def test_k3_linear_holds_on_own_points_and_fails_on_the_same_set():
    own = k.k3_linear(sizes=(5,), enrich=(2,))
    assert own['passed'] and own['rows'][0]['rel_max_diff'] <= k.K3_LINEAR_TOL
    # negative control: on V's points the step is not the V+ solution's difference, and the check says so
    same = k.k3_linear(sizes=(5,), enrich=(2,), points='same')
    assert not same['passed'] and same['rows'][0]['rel_max_diff'] > 1e-6
