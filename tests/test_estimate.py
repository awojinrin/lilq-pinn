"""lilq.estimate: the two-level estimate of Package 6, item 3 (Section 5.1), on a made-up linear problem
whose answers are known by hand, and its point-set argument."""

import numpy as np
import pytest

from lilq import estimate as es


class Poly:
    """Least-squares fit of f(x) = e^x by polynomials of degree < space on Chebyshev points (2 per
    function). The norm of X is the discrete L2 norm on a fixed fine grid."""

    X = np.linspace(-1, 1, 401)

    def __init__(self):
        self.calls = []

    def _pts(self, n):
        k = np.arange(2 * n)
        return np.cos(np.pi * (k + 0.5) / (2 * n))

    def system(self, space, points_of=None):
        self.calls.append((space, points_of))
        x = self._pts(space if points_of is None else points_of)
        A = np.vander(x, space, increasing=True)
        return type('Rows', (), {'assemble': staticmethod(lambda c: (A, np.exp(x)))})

    def embed(self, c, space, plus):
        return np.concatenate([c, np.zeros(plus - space)])

    def _vals(self, space, c):
        return np.vander(self.X, space, increasing=True) @ c

    def norm(self, space, c, lifted):
        return float(np.linalg.norm(self._vals(space, c)))

    def error(self, space, c):
        return float(np.linalg.norm(self._vals(space, c) - np.exp(self.X)))

    def reference_norm(self):
        return float(np.linalg.norm(np.exp(self.X)))


def _solve(cfg, n):
    A, f = cfg.system(n).assemble(None)
    return es.lstsq(A, f)[0]


def test_step_is_the_difference_of_the_two_fits_and_q_is_its_residual_ratio():
    cfg = Poly()
    c = _solve(cfg, 4)
    out, c_plus = es.estimate(cfg, 4, c, 7, repeats=0)
    c7 = _solve(cfg, 7)
    assert np.allclose(c_plus, c7, rtol=0, atol=1e-12 * np.abs(c7).max())
    d = c_plus - cfg.embed(c, 4, 7)
    assert out['estimate'] == pytest.approx(cfg.norm(7, d, False), rel=1e-12)
    A, f = cfg.system(7).assemble(None)
    assert out['q'] == pytest.approx(np.linalg.norm(A @ c_plus - f) / np.linalg.norm(A @ d), rel=1e-12)
    # a well-resolved enrichment: the estimate is the error to the figures the item asks for
    assert out['estimate_over_error'] == pytest.approx(1.0, abs=0.01)
    assert out['estimate_relative'] == pytest.approx(out['estimate'] / out['reference_norm'])
    assert (out['P'], out['P_plus'], out['rows'], out['rank']) == (4, 7, 14, 7)
    assert out['t_estimate_s'] is None and 't_estimate_over_solve' not in out


def test_point_sets_and_timing():
    cfg = Poly()
    c = _solve(cfg, 4)
    cfg.calls.clear()
    out, _ = es.estimate(cfg, 4, c, 7, points='same', repeats=2, t_solve=0.5)
    assert cfg.calls == [(7, 4)] * 3                  # basis of V+ on V's points: the step and 2 timings
    assert out['rows'] == 8 and len(out['t_estimate_runs_s']) == 2
    assert out['t_estimate_over_solve'] == pytest.approx(out['t_estimate_s'] / 0.5)
    with pytest.raises(ValueError):
        es.estimate(cfg, 4, c, 7, points='other')


def test_dict_norms_are_reported_per_field():
    class Two(Poly):
        def norm(self, space, c, lifted):
            v = super().norm(space, c, lifted)
            return {'a': v, 'b': 2 * v}

        def error(self, space, c):
            v = super().error(space, c)
            return {'a': v, 'b': 2 * v}

        def reference_norm(self):
            v = super().reference_norm()
            return {'a': v, 'b': 2 * v}

    cfg = Two()
    out, _ = es.estimate(cfg, 4, _solve(cfg, 4), 7, repeats=0)
    assert set(out['estimate_over_error']) == {'a', 'b'}
    assert out['estimate_over_error']['a'] == pytest.approx(out['estimate_over_error']['b'])
    assert out['estimate_relative']['a'] == pytest.approx(out['estimate_relative']['b'])
