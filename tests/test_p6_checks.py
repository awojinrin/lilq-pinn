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
