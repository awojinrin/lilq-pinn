"""experiments.a3_estimate: the SU estimate of the whole addendum from the seed-0 runs (Section 7, steps 2
and 3). The rules as stated in its docstring, on made-up records."""

import json

import pytest

from experiments import a3_estimate as est
from experiments import a3_networks as a3n


def _rec(root, bench, size, method, device, time_s, solver_s=None, evaluations=100):
    deep = size == '8x20'
    P = a3n.DEEP_P if deep else int(size)
    d = a3n.run_dir_of(root, bench, P, method, 0, device, deep)
    d.mkdir(parents=True, exist_ok=True)
    (d / 'run.json').write_text(json.dumps({'benchmark': bench, 'size': size, 'method_key': method, 'device': device,
                                            'time_s': time_s, 'solver_s': time_s if solver_s is None else solver_s,
                                            'evaluations': evaluations}))


def test_every_configuration_is_costed_and_a_missing_one_at_the_safeguard(tmp_path):
    e = est.estimate(tmp_path)
    n = sum(len(s) + 1 for s in a3n.SIZES.values())                  # 21 two-layer sizes + 3 deep
    assert len(e['rows']) == n * 7 and len(e['missing_seed0']) == n * 3
    per = est.SAFEGUARD_S + est.OVERHEAD_S
    assert all(r['per_seed_s'] == per for r in e['rows'])
    cpu = 4 * n * 5 * per / 3600 * 48                                 # lm + three L-BFGS-type, cpu
    gpu = 3 * n * 5 * per / 3600 * 96
    assert e['network_su'] == pytest.approx(cpu + gpu) and not e['within_cap'] and e['spent_su_seed0'] == 0


def test_the_rules_lm_lbfgs_adam_nilq(tmp_path):
    _rec(tmp_path, 'burgers', '25', 'lm', 'cpu', 40.0)
    _rec(tmp_path, 'burgers', '25', 'nil_n', 'cpu', 20.0, solver_s=10.0, evaluations=1000)   # 0.01 s/evaluation
    _rec(tmp_path, 'burgers', '25', 'nil_n', 'cuda', 3000.0, solver_s=2990.0, evaluations=1000)
    e = est.estimate(tmp_path)
    row = {(r['bench'], r['size'], r['method'], r['device']): r for r in e['rows']}
    assert row[('burgers', '25', 'lm', 'cpu')]['per_seed_s'] == 40.0 + est.OVERHEAD_S
    assert row[('burgers', '25', 'nil_n', 'cpu')]['per_seed_s'] == 20.0 + est.OVERHEAD_S
    assert row[('burgers', '25', 'nil_q', 'cpu')]['per_seed_s'] == 20.0 + est.OVERHEAD_S        # as L-BFGS
    assert row[('burgers', '25', 'nil_n_adam', 'cpu')]['per_seed_s'] == pytest.approx(20.0 + 100.0 + est.OVERHEAD_S)
    assert row[('burgers', '25', 'nil_n_adam', 'cuda')]['per_seed_s'] == est.SAFEGUARD_S + est.OVERHEAD_S  # capped
    assert 'burgers 25 lm cpu' not in e['missing_seed0'] and 'burgers 25 nil_n cuda' not in e['missing_seed0']
    spent = (40 + 20 + 2 * est.OVERHEAD_S) / 3600 * 48 + (3000 + est.OVERHEAD_S) / 3600 * 96
    assert e['spent_su_seed0'] == pytest.approx(spent)


def test_the_command_writes_json_and_markdown(tmp_path):
    _rec(tmp_path, 'pb', '8x20', 'lm', 'cpu', 10.0)
    est.main(['--out', str(tmp_path)])
    e = json.loads((tmp_path / 'A3' / 'estimate.json').read_text())
    assert e['cap_su'] == 12_000 and e['write_if_cost_passes_su'] == pytest.approx(1.25 * e['network_su'])
    assert 'pb 8x20 lm cpu' not in e['missing_seed0']
    md = (tmp_path / 'A3' / 'estimate.md').read_text(encoding='utf-8')
    assert '| lm | cpu |' in md and 'Cap: 12,000 SU' in md
