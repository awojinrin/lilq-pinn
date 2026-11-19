"""experiments.a3_errors: the error at each exit from the saved solution, and exits.csv (Addendum 3,
Sections 4 and 8). The reused LiL-Q rows are the published ones; check S6 recomputes their errors."""

import csv
import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from experiments import a3_errors as ae
from experiments import a3_grid
from experiments import a3_lil as a3l
from experiments import a3_networks as a3n
from experiments import p5_3_lil as p53

RESULTS = Path(__file__).resolve().parents[2] / 'results'      # the laptop's published results, when present


@pytest.fixture(autouse=True)
def _float64():
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(old)


@pytest.fixture
def ref(tmp_path):
    d = tmp_path / 'ref'
    d.mkdir()
    xb, t = np.linspace(-1, 1, 11), np.linspace(0, 1, 9)
    np.savez(d / 'burgers_cole_hopf.npz', x=xb, t=t, u=-np.outer(np.sin(np.pi * xb), np.exp(-t)))
    xl, tl = np.linspace(0, 1, 13), np.linspace(0, 0.4, 7)
    np.savez(d / 'bl_fd_ref_viscous_nu0.1.npz', x=xl, t=tl, u=np.outer(1 - xl, 1 + tl))
    return d


def test_every_run_gets_a_row_with_section_8s_columns_and_its_error_from_the_saved_solution(ref, tmp_path):
    out = tmp_path / 'out'
    a3n.run('burgers', 25, 'nil_n', 0, out, ref, safeguard_s=0.0)
    a3l.run('pb', 100, 'trf', out, ref)
    ae.main(['--out', str(out), '--reference-dir', str(ref)])
    rows = ae.read_exits(out / 'A3' / 'exits.csv')
    assert tuple(rows[0]) == ae.COLUMNS and len(rows) == 2
    for r in rows:
        u, bench = a3_grid.load_solution(out.parent / r['source'])
        assert float(r['error']) == a3_grid.Grid(bench, ref).error(u)
        rec = json.loads((out.parent / r['source'] / 'run.json').read_text())
        assert r['exit'] == rec['exit'] and float(r['time_s']) == rec['time_s'] and r['commit'] == rec['commit']
    net, lil = rows
    assert (net['problem'], net['size'], net['seed'], net['exit']) == ('burgers', '25', '0', 'budget')
    assert (lil['problem'], lil['size'], lil['seed'], lil['exit']) == ('pb', '100', '0', 'test')


def test_a_run_without_its_solution_is_kept_and_flagged(ref, tmp_path):
    out = tmp_path / 'out'
    a3l.run('burgers', 36, 'trf', out, ref)
    os.remove(a3l.run_dir_of(out, 'burgers', 36, 'trf') / 'solution.npz')
    row, = ae.run_rows(out, ae.Grids(ref))
    assert row['error'] is None and row['note'] == 'no solution.npz'


def _fake_pb_folder(root, which, p, seed, beta, eL2=0.123):
    """A Package 4/5-shaped folder with one published row."""
    table, runs, _ = ae.PB_REUSED[which]
    d = root / runs / f'p{p}_seed{seed}'
    d.mkdir(parents=True)
    np.save(d / 'beta_returned.npy', beta)
    (d / 'run.json').write_text(json.dumps({'commit': 'abc'}))
    (root / table).parent.mkdir(parents=True, exist_ok=True)
    with open(root / table, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=['p', 'P', 'N', 'seed', 'rule_step', 'returned_iterate', 'eL2',
                                           'norm_N_returned', 'median_time_s', 'timed_solves',
                                           'timing_matches_logged'])
        w.writeheader()
        w.writerow({'p': p, 'P': p * p, 'N': 919, 'seed': seed, 'rule_step': 2, 'returned_iterate': 3,
                    'eL2': eL2, 'norm_N_returned': 2.0, 'median_time_s': 0.03, 'timed_solves': '[3]',
                    'timing_matches_logged': 'True'})


def test_the_reused_poisson_boltzmann_rows_are_the_published_ones(tmp_path, ref):
    beta = np.random.default_rng(0).standard_normal(100) * 0.01
    _fake_pb_folder(tmp_path / 'p4', 'p4_2a', 10, 1, beta)
    row, = ae.pb_rows(tmp_path / 'p4', 'p4_2a')
    assert row['error'] == 0.123 and row['solver_s'] == 0.03 and row['time_s'] is None and row['exit_loss'] == 4.0
    assert (row['seed'], row['iterations'], row['exit'], row['commit']) == (1, 3, 'test', 'abc')
    grids = ae.Grids(ref)
    from problems.poisson_boltzmann import Norms
    assert ae.recomputed_error(row, grids, ref, pb_folders={'p4_2a': tmp_path / 'p4'}) == \
        grids['pb'].error(Norms().values(beta, 10))


@pytest.mark.skipif(not (RESULTS / 'package5_results' / 'P5_3_cost').exists(), reason='published results not here')
def test_the_published_rows_and_their_recomputed_errors():
    """On the laptop: 38 reused rows (item 3: 7 Burgers + 4 BL; Package 4 2a: 18; 4a: 9), each recomputed
    error within half a unit of the third significant figure of the published one (S6's cutoff)."""
    reference = RESULTS / 'package2_results' / 'reference'
    item3 = RESULTS / 'package5_results' / 'P5_3_cost'
    pb = {'p4_2a': RESULTS / 'package4_results' / 'P4_2_pb_inclusions', 'p5_4a': RESULTS / 'package5_results' / 'P5_4_pb'}
    rows = ae.item3_rows(item3, reference) + ae.pb_rows(pb['p4_2a'], 'p4_2a') + ae.pb_rows(pb['p5_4a'], 'p5_4a')
    assert len(rows) == 38
    published = json.loads((item3 / 'lil' / 'burgers_P36' / 'lilq_cpu' / 'run.json').read_text())
    assert rows[0]['error'] == published['final_error'] and rows[0]['solver_s'] == published['time_s']
    grids = ae.Grids(reference)
    for r in rows:
        e = ae.recomputed_error(r, grids, reference, item3, pb)
        assert abs(e - r['error']) <= 5e-4 * abs(r['error']), r['source']
