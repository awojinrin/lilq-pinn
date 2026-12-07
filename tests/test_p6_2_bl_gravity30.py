"""Package 6, item 2: the named gravity case, the plan, and the chain end to end at small sizes
(the finite-difference reference coarse, fine references at p = 16 and 8, one run at P = 64)."""

import json

import numpy as np
import pytest

from experiments import p3_2_bl_certified as p32
from experiments import p5_1_weights as p51
from experiments import p6_2_bl_gravity30 as i2


def test_case_names():
    assert p32.case_info('gravity')['ic'] is None and p32.case_info('viscous')['ic'] is None
    assert p32.case_info('gravity30')['ic'] == (30.0, 0.4)
    assert p32.case_info('gravity30c0.5')['ic'] == (30.0, 0.5)
    assert p32.case_info('gravity30')['T'] == p32.CASES['gravity']['T']
    assert p32.gravity_case_name(45, 0.4) == 'gravity45' and p32.gravity_case_name(30, 0.3) == 'gravity30c0.3'
    with pytest.raises(KeyError):
        p32.case_info('gravityX')
    with pytest.raises(ValueError):
        p32.physics_for('gravity30', ic=(45, 0.4))
    assert p51.bl_parts('bl_sine_gravity30c0.5') == ('sine', 'gravity30c0.5')


def test_plan_is_section_4():
    runs = i2.plan()
    assert len(runs) == len(set(runs)) == 2 * 6 + 2 * 3 * 4 + 2 * 2
    assert {P for f, P, w in runs if f == 'bl_sine_gravity30' and w == 1e4} == {64, 256, 576, 1024, 1600, 2304}
    assert {P for f, P, w in runs if f.endswith('viscous')} == {1600, 2304}
    assert {w for f, P, w in runs if f.endswith('viscous')} == {1e4}


def test_chosen_record_reads_named_cases(tmp_path):
    d = p51.reference_dir_bl(tmp_path)
    d.mkdir(parents=True)
    (d / 'chosen_gravity30.json').write_text(json.dumps({'p_ref': 88}))
    (d / 'chosen_viscous.json').write_text(json.dumps({'p_ref': 88}))
    (d / 'chosen_gravity30.json.tmp').write_text('{}')
    assert set(p51.chosen_record(tmp_path)) == {'gravity30', 'viscous'}


def test_chain_at_small_sizes(tmp_path):
    out = tmp_path
    path = i2.fd_reference(out, first=400, last=800, agreement=1e-2)
    with np.load(path) as z:
        meta = json.loads(str(z['meta']))
        assert z['u'].shape == (201, 201) and meta['passed']
        assert z['u'][0, 0] == pytest.approx(1 - 1 / (1 + np.exp(30 * 0.4)), rel=1e-12)   # the steepness-30 step
    for p in (16, 8):
        i2.fine(out, p)
    rec = i2.choose(out, p_ref=16)
    assert rec['p_ref'] == 16 and not rec['fallback']
    i2.runs(out, None, None, families=['bl_sine_gravity30'], sizes=[64])
    d = p51.run_dir_of(i2.item_root(out), 'bl_sine_gravity30', 64, 1e4)
    run = json.loads((d / 'run.json').read_text())['package5']
    assert run['family'] == 'bl_sine_gravity30'
    rows, records = i2.summarize(out, None, None)
    assert sorted(r['lam'] for r in rows) == [10.0, 1e3, 1e4, 1e6]          # P = 64 at its four weights
    assert all(r['rule_step'] is not None for r in rows)
    r = records['gravity30']
    assert r['p_ref'] == 16 and r['l2_vs_fd_t_positive'] > 0
    assert r['l2_vs_fd_recomputed'] == pytest.approx(r['l2_vs_fd'], rel=1e-6)
    i2.plot(out)
    z = np.load(i2.item_root(out) / 'reference_plot.npz')
    assert z['lines'].shape == (401, 3) and z['u_grid'].shape == z['u_fd'].shape == (201, 201)
