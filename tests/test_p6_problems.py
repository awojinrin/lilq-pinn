"""experiments.p6_problems: the embeddings keep the function (the estimate's step 1), the norms are the
delivered ones, and elasticity's solve is the delivered solve."""

import numpy as np
import pytest

from experiments import p6_problems as pp


def test_embed_tensor_keeps_the_x_outer_layout():
    c = np.arange(1.0, 10.0)                       # p = 3
    B = pp.embed_tensor(c, 3, 5).reshape(5, 5)
    assert np.array_equal(B[:3, :3], c.reshape(3, 3)) and not B[3:].any() and not B[:, 3:].any()


@pytest.mark.parametrize('make, space, plus', [
    (lambda: pp.BratuType(), 5, 9),
    (lambda: pp.Burgers(), 5, 9),
    (lambda: pp.PoissonBoltzmann('cheb'), 6, 10),
    (lambda: pp.Elasticity(), 4, 6),
    (lambda: pp.Kovasznay(n_eval=40), 5, 8),
    (lambda: pp.Beltrami(), 'B1', 'B2'),
    (lambda: pp.Darcy('S1'), 6, 9),
])
def test_embedding_keeps_the_function(make, space, plus):
    cfg = make()
    c = np.random.default_rng(0).standard_normal(cfg.size(space))
    a, b = cfg.norm(space, c, False), cfg.norm(plus, cfg.embed(c, space, plus), False)
    if isinstance(a, dict):
        assert a.keys() == b.keys() and all(b[k] == pytest.approx(a[k], rel=1e-12) for k in a)
    else:
        assert b == pytest.approx(a, rel=1e-12)


def test_random_feature_enrichment_appends_and_keeps_the_function():
    cfg = pp.PoissonBoltzmann('rf', seed=0)
    space = pp.rf_space(100, 4.0, 0)
    plus = pp.rf_enriched(space, 0)
    assert cfg.size(plus) == 150
    c = np.random.default_rng(1).standard_normal(100)
    assert cfg.norm(plus, cfg.embed(c, space, plus), False) == pytest.approx(cfg.norm(space, c, False), rel=1e-12)


def test_elasticity_solve_is_the_delivered_solve_and_its_errors_are_p2_10s():
    from problems.elasticity import CompatibleManufacturedElasticityPhysics, ElasticityConfig, solve_elasticity
    cfg = pp.Elasticity()
    c = cfg.solve(6)
    ec = ElasticityConfig(N_x=6, N_y=6, k_ratio=cfg.k_ratio)
    r = solve_elasticity(ec, verbose=False, physics=CompatibleManufacturedElasticityPhysics(ec), diagnostics=False)
    assert np.array_equal(c, np.concatenate([r['theta_u'], r['theta_v']]))
    err, ref = cfg.error(6, c), cfg.reference_norm()
    assert err['u_x'] / ref['u_x'] == pytest.approx(r['rel_l2_ux'], rel=1e-8)
    assert err['u_y'] / ref['u_y'] == pytest.approx(r['rel_l2_uy'], rel=1e-8)
    # the same point set has the rows of N = 6 and the columns of N = 8
    A, _ = cfg.system(8, points_of=6).assemble(None)
    A6, _ = cfg.system(6).assemble(None)
    assert A.shape == (A6.shape[0], cfg.size(8))


def test_embed_block_any_shape():
    c = np.arange(6.0)
    B = pp.embed_block(c, (2, 3), (3, 5)).reshape(3, 5)
    assert np.array_equal(B[:2, :3], c.reshape(2, 3)) and B.sum() == c.sum()


def test_beltrami_returned_iterate_is_the_rules(tmp_path):
    """``Beltrami.delivered`` reads beta^(k_rule): the rule's step + 1, not the paper's criterion."""
    import csv
    cfg = pp.Beltrami()
    d = tmp_path / 'B1_L1_lam1e4'
    (d / 'coefficients').mkdir(parents=True)
    # chi below tau_chi and ||r|| flat from step 1 on: the rule fires at step 2 (n_s = 2) -> iterate 3
    rows = [{'k': k, 'rel_dbeta': 1.0, 'chi': 0.5 if k == 0 else 0.01, 'norm_Rlin_h': 1.0} for k in range(6)]
    with open(d / 'iterations.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for k in range(1, 7):
        np.save(d / 'coefficients' / f'beta_{k}.npy', np.full(cfg.size('B1'), float(k)))
    c, k, n = cfg.delivered(d)
    from lilq.instrumentation import stall_rule_index
    i = stall_rule_index([r['chi'] for r in rows], [r['norm_Rlin_h'] for r in rows])
    assert k == i + 1 and c[0] == k and n == 6


def test_kovasznay_rows_identity_and_rule():
    """A(c) c - f(c) is the nonlinear residual (derived independently in ``KovasznayRows.residual``)."""
    from experiments.p4_common import iterate_to_rule
    cfg = pp.Kovasznay(n_eval=40)
    rows = cfg.system(6)
    c = np.random.default_rng(2).standard_normal(cfg.size(6)) * 0.1
    A, f = rows.assemble(c)
    assert np.linalg.norm(A @ c - f - rows.residual(c)) <= 1e-12 * np.linalg.norm(f)
    c, k, _, _ = iterate_to_rule(rows, cfg.start(6))
    assert k is not None and all(np.isfinite(list(cfg.error(6, c).values())))


def test_darcy_step_is_the_difference_of_the_solves():
    from lilq import estimate as es
    cfg = pp.Darcy('S1')
    c = cfg.solve(6)
    o, c_plus = es.estimate(cfg, 6, c, 9, repeats=0)
    c9 = cfg.solve(9)
    assert np.max(np.abs(c_plus - c9)) <= 1e-10 * np.max(np.abs(c9))
    assert set(o['estimate_over_error']) == {'p'}
