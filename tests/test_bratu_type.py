"""Package 6, items 1 and 2: the Bratu-type problem (sympy source), its LiL rows, check K1, and the
gravity case's initial step as an argument."""

import math

import numpy as np
import pytest
import scipy.linalg as sla

pytest.importorskip('sympy')

from experiments import p2_16_certified as p216  # noqa: E402
from experiments import p5_1_weights as p51  # noqa: E402
from experiments import p6_checks as k  # noqa: E402
from lilq.xnorm import XNorm  # noqa: E402
from problems.bratu_type import PAPER, Manufactured  # noqa: E402


def test_source_is_the_equation_of_the_components():
    x, y = np.random.default_rng(0).random((2, 500))
    c = PAPER.components(x, y)
    s = c['u_xx'] + c['u_yy'] + PAPER.lam * np.exp(c['u'])
    assert np.max(np.abs(PAPER.source(x, y) - s)) <= 1e-12 * np.max(np.abs(s))


def test_derivatives_against_central_differences():
    """Independent of sympy: fourth-order central differences, h = 1e-3 (error ~ 1e-10 at this scale)."""
    x, y = np.random.default_rng(1).uniform(0.1, 0.9, (2, 50))
    h = 1e-3
    u = lambda a, b: PAPER.components(a, b)['u']  # noqa: E731
    d1 = lambda f, a, b: (-f(a + 2 * h, b) + 8 * f(a + h, b) - 8 * f(a - h, b) + f(a - 2 * h, b)) / (12 * h)  # noqa: E731
    d2 = lambda f, a, b: (-f(a + 2 * h, b) + 16 * f(a + h, b) - 30 * f(a, b) + 16 * f(a - h, b)  # noqa: E731
                          - f(a - 2 * h, b)) / (12 * h * h)
    c = PAPER.components(x, y)
    assert np.allclose(c['u_x'], d1(u, x, y), atol=1e-8)
    assert np.allclose(c['u_y'], d1(lambda b, a: u(a, b), y, x), atol=1e-8)
    assert np.allclose(c['u_xx'], d2(u, x, y), atol=1e-5)
    assert np.allclose(c['u_yy'], d2(lambda b, a: u(a, b), y, x), atol=1e-5)
    assert np.allclose(c['u_xy'], d1(lambda a, b: PAPER.components(a, b)['u_y'], x, y), atol=1e-8)


def test_boundary_zero_and_data_as_rationals():
    t = np.linspace(0, 1, 101)
    for x, y in ((t, 0 * t), (t, 0 * t + 1), (0 * t, t), (0 * t + 1, t)):
        assert np.max(np.abs(PAPER.components(x, y)['u'])) < 1e-15
    m = Manufactured(amplitude=1.0, lam=3.0)
    assert m.components(np.array([0.5]), np.array([0.5]))['u'][0] == pytest.approx(1.0)   # tanh(0) = 0


def test_k1_passes_and_catches_a_wrong_lambda():
    r = k.k1_rows(PAPER, 9)
    assert r['passed'] and r['interior_relative'] <= k.K1_TOL
    g = p216.grid('bratu', 81, 10, lam_aux=1e4)
    rows = p216.Rows('bratu', 9, g['blocks'], PAPER)
    xi, yi, _ = g['blocks']['interior']
    c = PAPER.components(xi, yi)
    wrong = p216.bratu_residual(c['u_xx'] + c['u_yy'], c['u'], p216.LAM_BRATU + 1.0, rows.source)
    assert np.max(np.abs(wrong)) / np.max(np.abs(rows.source)) > 1e-3


def test_classical_rows_unchanged_by_default():
    g = p216.grid('bratu', 25, 10)
    rows = p216.Rows('bratu', 5, g['blocks'])
    assert rows.source is None and rows.lam_pde == p216.LAM_BRATU
    with pytest.raises(ValueError):
        p216.Rows('burgers', 5, p216.grid('burgers', 25, 10)['blocks'], PAPER)


def test_torch_residual_matches_rows():
    torch = pytest.importorskip('torch')
    g = p216.grid('bratu', 81, 10, lam_aux=1e4)
    rows = p216.Rows('bratu', 9, g['blocks'], Manufactured(lam=3.0))
    beta = np.random.default_rng(2).normal(size=81) * 0.1
    R = p216.assemble(rows, beta)[2]
    Rt = torch.cat([r for _, r in p216.torch_residual(rows, torch.device('cpu'))(
        torch.as_tensor(beta))]).numpy()
    assert np.max(np.abs(R - Rt)) <= 1e-12 * np.max(np.abs(R))


def _solve(p, lam_bc=1e4):
    sr = p51.ScalarRows('bratu', p * p, lam_bc, problem=PAPER)
    beta = np.zeros(p * p)
    for _ in range(30):
        A, f = sr.assemble(beta)
        new = sla.lstsq(A, f, lapack_driver='gelsy', cond=np.finfo(float).eps, check_finite=False)[0]
        done = np.linalg.norm(A @ (new - beta)) <= 1e-6 * np.linalg.norm(A @ new)
        beta = new
        if done:
            break
    x, y, w = p51.quadrature('bratu')
    xn = XNorm(w, PAPER.components(x, y), p51.H2)
    return xn.error_of(p51.scalar_mats('bratu', p, x, y), beta)


@pytest.mark.parametrize('p, expected', [(9, 9.75e-2), (13, 1.13e-2)])
def test_h2_error_as_expected(p, expected):
    """expected_bratu_type.json, weight 10^4 (the advisor's update test; two figures)."""
    assert _solve(p) == pytest.approx(expected, rel=0.05)


# ---------------------------------------------------------------- item 2: the gravity case's step

def test_gravity_step_is_an_argument():
    from experiments import p3_2_bl_certified as p32
    x = np.linspace(0, 1, 11)
    _, ph100 = p32.physics_for('gravity')
    _, ph30 = p32.physics_for('gravity', ic=(30, 0.4))
    assert np.allclose(ph100.initial_condition(x), 1 - 1 / (1 + np.exp(-100 * (x - 0.4))))
    assert np.allclose(ph30.initial_condition(x), 1 - 1 / (1 + np.exp(-30 * (x - 0.4))))
    _, ph = p32.physics_for('gravity', ic=(45, 0.5))
    assert ph.initial_condition(np.array([0.5]))[0] == pytest.approx(0.5)
    with pytest.raises(ValueError):
        p32.physics_for('viscous', ic=(30, 0.4))


def test_reference_depends_on_the_step():
    import dataclasses
    from experiments import p3_2_bl_certified as p32
    from problems.buckley_leverett import reference_solution
    c100, _ = p32.physics_for('gravity')
    c30 = dataclasses.replace(c100, ic_steepness=30.0)
    a, b = reference_solution(c100, 400), reference_solution(c30, 400)
    assert np.max(np.abs(a - b)) > 1e-2
    assert math.isclose(b[0, 0], 1 - 1 / (1 + math.exp(30 * 0.4)), rel_tol=1e-12)
