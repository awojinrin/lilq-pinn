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


def test_k3_rows_are_compared_with_the_advisor_s_values_at_the_assembly():
    """On Grace the rows are recorded without a verdict; k3_compare fills in his values and the verdict
    at K3_RTOL (relative to his value), each column on its own."""
    cols = {theirs: {'ours': v, 'advisor': None, 'relative_difference': None, 'within': None}
            for (_, theirs), v in zip(k.K3_COLUMNS, (1.0e-3, 2.0e-3, 0.10))}
    rows = [{'key': 'bratu_type', 'P': 169, 'columns': cols, 'passed': None}]
    his = {'bratu_type': [{'P': 25, 'error': 9.0, 'estimate': 9.0, 'q': 9.0},
                          {'P': 169, 'error': 1.0e-3 * (1 + 0.9 * k.K3_RTOL), 'estimate': 2.0e-3, 'q': 0.10 * (1 + 1.1 * k.K3_RTOL)}]}
    out = k.k3_compare(rows, his)[0]
    assert out['columns']['error']['within'] and out['columns']['estimate']['within']
    assert not out['columns']['q']['within'] and out['passed'] is False
    assert out['columns']['estimate']['advisor'] == 2.0e-3
