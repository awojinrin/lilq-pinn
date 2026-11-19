"""lilq.library_stopping: library solvers ended by their own tests (Package 5, Addendum 3)."""

import math
import time

import pytest
import torch
from torch.nn.utils import parameters_to_vector

import lilq.library_stopping as ls


@pytest.fixture(autouse=True)
def _float64():
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(old)


def _problem(seed=0, n=6):
    """A small smooth least-squares problem: mean((A tanh(B theta) - b)^2)."""
    g = torch.Generator().manual_seed(seed)
    A, B, b = torch.randn(20, n, generator=g), torch.randn(n, n, generator=g), torch.randn(20, generator=g)
    theta = torch.nn.Parameter(0.1 * torch.randn(n, generator=g))
    return [theta], (lambda: ((A @ torch.tanh(B @ theta) - b) ** 2).mean())


def test_the_settings_are_the_addendums():
    assert ls.LBFGS_SETTINGS == dict(lr=1.0, max_iter=10 ** 9, max_eval=10 ** 9, tolerance_grad=1e-7,
                                     tolerance_change=1e-9, history_size=100, line_search_fn='strong_wolfe')
    assert (ls.ADAM_STEPS, ls.ADAM_LR, ls.SAFEGUARD_S) == (10_000, 1e-3, 3600.0)


def test_one_call_ends_by_a_test_and_equals_the_library_used_directly():
    params, f = _problem()
    res = ls.run_lbfgs(params, f)
    assert res['exit'] == 'test' and res['test'] in ('gradient', 'change') and res['iterations'] > 5
    mine = parameters_to_vector(params).detach().clone()
    params2, f2 = _problem()                                  # the library alone, the same settings
    opt = torch.optim.LBFGS(params2, **ls.LBFGS_SETTINGS)

    def closure():
        opt.zero_grad()
        loss = f2()
        loss.backward()
        return loss
    opt.step(closure)
    assert torch.equal(mine, parameters_to_vector(params2).detach())
    assert res['evaluations'] == opt.state[opt._params[0]]['func_evals']
    assert res['exit_loss'] == pytest.approx(f().item(), rel=0, abs=0)
    assert res['test'] == ('gradient' if res['grad_max'] <= 1e-7 else 'change')


def test_item_3s_stepping_follows_the_same_path_until_the_test():
    """Item 3 called step() with max_iter=1, tolerances 0 (stall rule 'f1') and max_eval=15. Until
    the library's test would fire, its iterates are those of one call with the tests on: the basis
    of the a priori estimate of 18 November 2026 (the change test read from item 3's logs)."""
    params, f = _problem(1)
    res = ls.run_lbfgs(params, f)
    params2, f2 = _problem(1)
    opt = torch.optim.LBFGS(params2, lr=1.0, max_iter=1, max_eval=15, tolerance_grad=0.0, tolerance_change=0.0,
                            history_size=100, line_search_fn='strong_wolfe')
    path, losses = [parameters_to_vector(params2).detach().clone()], [f2().item()]

    def closure():
        opt.zero_grad()
        loss = f2()
        loss.backward()
        return loss
    for _ in range(res['iterations']):
        opt.step(closure)
        path.append(parameters_to_vector(params2).detach().clone())
        losses.append(f2().item())
    final = parameters_to_vector(params).detach()
    # bit for bit: the last iterate of the one call is item 3's iterate after as many steps, or one
    # fewer when the call ended on "not a descent direction" (PyTorch counts that iteration but
    # takes no step); item 3's line searches never needed its cap of 14 evaluations here
    assert torch.equal(final, path[-1]) or torch.equal(final, path[-2])
    assert all(torch.equal(a, b) is False for a, b in zip(path[1:-2], path[2:-1]))       # it moved every step


def test_the_safeguard_ends_at_the_smallest_loss_evaluated():
    params, f = _problem(2)
    seen = []

    def counted():
        loss = f()
        seen.append((loss.item(), parameters_to_vector(params).detach().clone()))
        if len(seen) == 7:                       # the clock passes the deadline after 7 evaluations
            res_deadline[0] = time.perf_counter() - 1.0
        return loss
    res_deadline = [math.inf]

    class Clock(ls.Tracker):
        def check_clock(self):
            if time.perf_counter() > res_deadline[0]:
                raise ls.Safeguard
    orig = ls.Tracker
    ls.Tracker = Clock
    try:
        res = ls.run_lbfgs(params, counted)
    finally:
        ls.Tracker = orig
    assert res['exit'] == 'budget' and res['test'] is None and res['evaluations'] == 7
    best = min(seen, key=lambda s: s[0])
    assert torch.equal(parameters_to_vector(params).detach(), best[1]) and res['exit_loss'] == best[0]


def test_a_deadline_in_the_past_stops_before_the_first_evaluation():
    params, f = _problem(3)
    x0 = parameters_to_vector(params).detach().clone()
    res = ls.run_lbfgs(params, f, deadline=time.perf_counter() - 1.0)
    assert res['exit'] == 'budget' and res['evaluations'] == 0
    assert torch.equal(parameters_to_vector(params).detach(), x0)        # nothing evaluated: unchanged


def test_a_non_finite_loss_is_a_failure_at_the_smallest_finite_loss():
    params, f = _problem(4)
    n = [0]

    def blows_up():
        n[0] += 1
        loss = f()
        return loss * math.nan if n[0] == 5 else loss
    res = ls.run_lbfgs(params, blows_up)
    assert res['exit'] == 'failure' and res['evaluations'] == 5
    assert math.isfinite(f().item())


def test_adam_then_lbfgs_equals_adam_then_the_library():
    params, f = _problem(5)
    res = ls.run_lbfgs(params, f, adam_steps=25)
    assert res['adam_steps'] == 25 and res['exit'] == 'test'
    params2, f2 = _problem(5)
    adam = torch.optim.Adam(params2, lr=1e-3)
    for _ in range(25):
        adam.zero_grad()
        f2().backward()
        adam.step()
    opt = torch.optim.LBFGS(params2, **ls.LBFGS_SETTINGS)

    def closure():
        opt.zero_grad()
        loss = f2()
        loss.backward()
        return loss
    opt.step(closure)
    assert torch.equal(parameters_to_vector(params).detach(), parameters_to_vector(params2).detach())
    assert res['evaluations'] == 25 + opt.state[opt._params[0]]['func_evals']


def _quasilinear(seed=0, n=5):
    """mean((A u + u*u - b)^2), linearized at u0 as mean((A u + 2 u0 u - u0^2 - b)^2) (Newton's)."""
    g = torch.Generator().manual_seed(seed)
    A = torch.eye(n) * 3 + 0.3 * torch.randn(n, n, generator=g)
    b = torch.randn(n, generator=g)
    u = torch.nn.Parameter(torch.zeros(n))
    frozen = {}
    full = lambda: ((A @ u + u * u - b) ** 2).mean()

    def relinearize():
        frozen['u0'] = u.detach().clone()
    lin = lambda: ((A @ u + 2 * frozen['u0'] * u - frozen['u0'] ** 2 - b) ** 2).mean()
    return [u], full, relinearize, lin


@pytest.mark.parametrize('fresh', [False, True])
def test_nil_q_ends_by_the_outer_change_test(fresh):
    params, full, relin, lin = _quasilinear()
    full_at_start = full().item()
    res = ls.run_nil_q(params, full, relin, lin, inner_cap=100, fresh_per_linearization=fresh)
    assert res['exit'] == 'test' and res['test'] == 'change' and res['fresh_per_linearization'] is fresh
    assert res['outer_iterations'] >= 2 and res['exit_loss'] < full_at_start
    assert res['full_loss_evaluations'] == res['outer_iterations'] + 1


def test_nil_q_inner_cap_is_max_iter_and_one_optimizer_serves_the_run():
    params, full, relin, lin = _quasilinear(1)
    made = []
    real = ls.lbfgs

    def spy(p, max_iter=None):
        made.append(max_iter)
        return real(p, max_iter=max_iter)
    ls.lbfgs = spy
    try:
        res = ls.run_nil_q(params, full, relin, lin, inner_cap=2)
        assert made == [2] and res['outer_iterations'] > 1          # A: one optimizer, Package 1's inner cap
        made.clear()
        params, full, relin, lin = _quasilinear(1)
        res = ls.run_nil_q(params, full, relin, lin, inner_cap=2, fresh_per_linearization=True)
        assert made == [2] * res['outer_iterations']                 # B: one per linearization
    finally:
        ls.lbfgs = real


def test_nil_q_safeguard_keeps_the_best_outer_iterate():
    params, full, relin, lin = _quasilinear(2)
    res = ls.run_nil_q(params, full, relin, lin, inner_cap=1, deadline=time.perf_counter() - 1.0)
    assert res['exit'] == 'budget' and res['outer_iterations'] == 0


# ---------------------------------------------------------------- MINPACK Levenberg-Marquardt (2.4)

def _residual_problem(seed=0, n=4, m=12):
    """r(x) = A tanh(B x) - b, with its Jacobian, as NumPy functions."""
    import numpy as np
    rng = np.random.default_rng(seed)
    A, B, b = rng.standard_normal((m, n)), rng.standard_normal((n, n)), rng.standard_normal(m)
    fun = lambda x: A @ np.tanh(B @ x) - b
    jac = lambda x: (A * (1 - np.tanh(B @ x) ** 2)) @ B
    return fun, jac, 0.1 * rng.standard_normal(n)


def test_minpack_ends_by_its_test_and_equals_scipy_used_directly():
    import numpy as np
    from scipy.optimize import least_squares
    fun, jac, x0 = _residual_problem()
    res = ls.run_minpack_lm(fun, jac, x0)
    ref = least_squares(fun, x0, jac=jac, method='lm', x_scale='jac')
    assert res['exit'] == 'test' and res['status'] in ls.MINPACK_TESTS and res['test'] == ref.message
    assert np.array_equal(res['x'], ref.x) and (res['nfev'], res['njev']) == (ref.nfev, ref.njev)
    assert res['start_loss'] == float(fun(x0) @ fun(x0)) and res['exit_loss'] == float(ref.fun @ ref.fun)
    assert res['evaluations'] >= res['nfev'] and res['jacobians'] >= res['njev']   # SciPy's own extra calls


def test_minpack_safeguard_ends_at_the_last_jacobian_point():
    import numpy as np
    fun, jac, x0 = _residual_problem(1)
    jac_points = []

    def counted_jac(x):                          # the clock passes the deadline during the fourth Jacobian
        if len(jac_points) == 3:
            raise ls.Safeguard
        jac_points.append(np.array(x, copy=True))
        return jac(x)
    res = ls.run_minpack_lm(fun, counted_jac, x0)
    assert res['exit'] == 'budget' and res['status'] is None and res['jacobians'] == 3
    assert np.array_equal(res['x'], jac_points[-1])


def test_minpack_deadline_in_the_past_and_non_finite():
    import numpy as np
    fun, jac, x0 = _residual_problem(2)
    res = ls.run_minpack_lm(fun, jac, x0, deadline=time.perf_counter() - 1.0)
    assert res['exit'] == 'budget' and res['evaluations'] == 0 and np.array_equal(res['x'], x0)
    n = [0]

    def blows_up(x):
        n[0] += 1
        return fun(x) * (np.nan if n[0] == 4 else 1.0)
    res = ls.run_minpack_lm(blows_up, jac, x0)
    assert res['exit'] == 'failure' and res['evaluations'] == 4 and res['jacobians'] >= 1


def test_trf_at_its_defaults_equals_scipy_used_directly():
    import numpy as np
    from scipy.optimize import least_squares
    fun, jac, x0 = _residual_problem(3)
    res = ls.run_trf(fun, jac, x0)
    ref = least_squares(fun, x0, jac=jac, method='trf')
    assert res['exit'] == 'test' and res['options'] == {'method': 'trf'}
    assert np.array_equal(res['x'], ref.x) and (res['nfev'], res['njev'], res['test']) == (ref.nfev, ref.njev, ref.message)
