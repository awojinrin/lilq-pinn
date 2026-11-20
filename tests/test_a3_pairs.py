"""experiments.a3_networks: the A100 pairs of item 3's layout (solo check, pairing gate, pairing check) and the
command line's sizes and parts. Run on the CPU with a short window: the logic, not the A100."""

import json

import pytest
import torch

from experiments import a3_networks as a3n


@pytest.fixture(autouse=True)
def _float64():
    old = torch.get_default_dtype()
    yield
    torch.set_default_dtype(old)


def test_sizes_and_parts():
    assert a3n.parse_size('8x20') == (a3n.DEEP_P, True) and a3n.parse_size('2500') == (2500, False)
    runs = list(range(7))
    assert a3n.part_of(runs, '0/2') == [0, 2, 4, 6] and a3n.part_of(runs, '1/2') == [1, 3, 5]
    with pytest.raises(ValueError):
        a3n.part_of(runs, '2/2')


def test_compare_clocks_is_seconds_per_evaluation():
    solo = {'solver_s': 10.0, 'evaluations': 100}
    assert a3n.compare_clocks(solo, {'solver_s': 10.4, 'evaluations': 100})['passed']
    out = a3n.compare_clocks(solo, {'solver_s': 22.0, 'evaluations': 200})          # 10% slower per evaluation
    assert not out['passed'] and out['other_over_solo_minus_1'] == pytest.approx(0.1)
    assert a3n.compare_clocks(solo, {'solver_s': 0.0, 'evaluations': 0})['passed'] is None


def test_the_gate_needs_all_three_runs_from_this_job(tmp_path, monkeypatch):
    monkeypatch.setattr(a3n, 'SOLO_S', 1.0)
    monkeypatch.setenv('SLURM_JOB_ID', '111')
    for g in (None, 0, 1):
        a3n.solo('pb', 100, 'nil_n', 0, tmp_path, device='cpu', gate=g)
    row = a3n.gate(tmp_path, 'pb', 100, 'nil_n', 0, 'cpu', 0)
    assert row['passed'] is not None and 'other_over_solo_minus_1' in row
    assert json.loads((tmp_path / 'A3' / 'networks_checks' / 'gate_pb_P100_nil_n_s0_cpu.json').read_text()) == row
    monkeypatch.setenv('SLURM_JOB_ID', '222')                                        # a resubmitted job
    assert a3n.gate(tmp_path, 'pb', 100, 'nil_n', 0, 'cpu', 0)['passed'] is None


def test_pairing_compares_each_solo_with_its_run(tmp_path, monkeypatch):
    monkeypatch.setattr(a3n, 'SOLO_S', 1.0)
    a3n.solo('pb', 100, 'nil_n', 0, tmp_path, device='cpu')
    assert a3n.pairing(tmp_path)['rows'][0]['reason'] == 'no finished paired run'
    a3n.run('pb', 100, 'nil_n', 0, tmp_path, device='cpu', safeguard_s=1.0)
    row, = a3n.pairing(tmp_path)['rows']
    assert row['passed'] is not None and row['evaluations_solo'] > 0


def test_the_gate_command_exits_1_unless_it_passed(tmp_path):
    with pytest.raises(SystemExit) as e:
        a3n.main(['gate', '--bench', 'pb', '--size', '100', '--gpu', '0', '--out', str(tmp_path)])
    assert e.value.code == 1


def test_the_run_command_takes_8x20_and_a_part(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(a3n, 'run', lambda *a, **k: seen.append((a[1], a[2], a[3], a[7])) or {})
    monkeypatch.setattr(a3n, 'warm_up', lambda *a, **k: {})
    a3n.main(['run', '--bench', 'pb', '--sizes', '100', '8x20', '--methods', 'nil_n', '--seeds', '0', '1',
              '--part', '1/2', '--out', str(tmp_path)])
    assert seen == [(100, 'nil_n', 1, False), (a3n.DEEP_P, 'nil_n', 1, True)]


def test_a_network_run_that_raises_is_recorded_and_the_next_one_runs(tmp_path, monkeypatch):
    def run(bench, P, method, seed, *a, **k):
        if seed == 0:
            raise RuntimeError('CUDA out of memory (simulated)')
        return {'seed': seed}
    monkeypatch.setattr(a3n, 'run', run)
    monkeypatch.setattr(a3n, 'warm_up', lambda *a, **k: {})
    with pytest.raises(SystemExit):
        a3n.main(['run', '--bench', 'pb', '--sizes', '100', '--methods', 'nil_n', '--seeds', '0', '1',
                  '--out', str(tmp_path)])
    err = json.loads((a3n.run_dir_of(tmp_path, 'pb', 100, 'nil_n', 0, 'cpu') / 'error.json').read_text())
    assert 'out of memory' in err['error']
