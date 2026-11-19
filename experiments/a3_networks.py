"""
Package 5, Addendum 3: the network runs, each solver ended by its own test
==========================================================================

The addendum (18 November 2026) asks, for each method, the time and the error at
the stop of its library's standard test. Sections 2 to 4.

**The same problems as item 3, by construction.** As in item 3
(``p5_3_networks``), each problem's own ``run_nil_n`` / ``run_nil_q`` is called
with the four-method configuration (``p2_8_lm_networks.setup``) and the seed;
only its solver is replaced, so the network, the pretraining, the collocation
set, the boundary and initial data and the loss weights are Package 1's. The
replacement solvers are :mod:`lilq.library_stopping`'s:

- ``nil_n``: PyTorch L-BFGS, one ``step`` call (2.1);
- ``nil_n_adam``: 10,000 Adam steps, then that call (2.2);
- ``nil_q``: Package 1's outer loop with one L-BFGS call per linearization, its
  inner cap (``max_inner_iters_nn``) as ``max_iter``, and the outer change test
  (2.3). ``fresh`` gives each linearization a new optimizer (the question put to
  the advisor; default: one optimizer, as Package 1).

The deep network (3.2) is ``deep=True``: 8 hidden layers of width 20
(``nn_hidden_layers``, ``nn_hidden_dim``), at the point counts of P = 3,025.

**The clock** (Section 4) runs from the starting data to the exit: setup,
pretraining, the Adam steps and the solver. ``time_s`` is all of it;
``solver_s`` the solver alone; ``setup_s`` and ``pretrain_s`` beside them. The
safeguard is measured on the same clock (``safeguard_s`` after the run's
start). No error is computed during a run.
"""

import dataclasses
import os
import sys
import time
from unittest import mock

_proj = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _proj not in sys.path:
    sys.path.insert(0, _proj)

import lilq.blas_threads  # noqa: F401  (must import before numpy)
import numpy  # noqa: F401  (before torch, as Package 1 and item 3: the GCC module's OpenMP library)
import torch

from experiments import p2_8_lm_networks as p28
from lilq import library_stopping as ls
from lilq.metrics import _synchronize
from lilq.provenance import capture_blas_thread_env
from lilq.solvers import weighted_loss

METHODS = ('nil_n', 'nil_n_adam', 'nil_q')
LABELS = {'nil_n': 'NiL-N (L-BFGS)', 'nil_n_adam': 'NiL-N (Adam, then L-BFGS)', 'nil_q': 'NiL-Q (L-BFGS)'}
DEEP = {'nn_hidden_layers': 8, 'nn_hidden_dim': 20}
DEEP_P = 3025                       # the deep network's point counts: those of P = 3,025 (n = 55)


def size_label(P, deep):
    return '8x20' if deep else str(P)


def solve(bench, P, method, seed, device='cpu', deep=False, safeguard_s=ls.SAFEGUARD_S, fresh=False,
          adam_steps=ls.ADAM_STEPS):
    """One run. Returns ``(model, record)``; the model holds the exit parameters."""
    if method not in METHODS:
        raise ValueError(f'method must be one of {METHODS}')
    torch.set_default_dtype(torch.float64)
    mod, config, opt = p28.setup(bench, DEEP_P if deep else P)
    config = dataclasses.replace(config, init_seed=seed)
    if deep:
        opt = dataclasses.replace(opt, **DEEP)
    dev = torch.device(device)
    got, record = {}, {}
    real_pretrain = mod.pretrain_nn

    def timed_pretraining(*args, **kwargs):
        _synchronize()
        t = time.perf_counter()
        out = real_pretrain(*args, **kwargs)
        _synchronize()
        record['pretrain_s'] = time.perf_counter() - t
        return out

    def nil_n(pde_fn, bc_fn, model, x_pde, y_pde, bc_data, lambda_pde=1.0, lambda_bc=10.0, lambda_ic=10.0, **_):
        got['solver_start'] = time.perf_counter()
        got['n_points'] = _count_points(x_pde, bc_data)
        model.train()
        loss = lambda: weighted_loss(pde_fn(model, x_pde, y_pde), bc_fn, model, bc_data,
                                     lambda_pde, lambda_bc, lambda_ic)[0]
        got['result'] = ls.run_lbfgs(model.parameters(), loss, deadline=got['deadline'],
                                     adam_steps=adam_steps if method == 'nil_n_adam' else 0)
        return model, None, {}

    def nil_q(pde_fn, lin_fn, bc_fn, model, x_pde, y_pde, bc_data, lambda_pde=1.0, lambda_bc=10.0, lambda_ic=10.0,
              max_inner_iters=None, **_):
        got['solver_start'] = time.perf_counter()
        got['n_points'] = _count_points(x_pde, bc_data)
        frozen = {}

        def relinearize():                       # Package 1's: the frozen data at the current iterate
            model.eval()
            frozen['data'] = lin_fn(model, x_pde, y_pde, None)
            model.train()
        full = lambda: weighted_loss(pde_fn(model, x_pde, y_pde), bc_fn, model, bc_data,
                                     lambda_pde, lambda_bc, lambda_ic)[0]
        lin = lambda: weighted_loss(lin_fn(model, x_pde, y_pde, frozen['data']), bc_fn, model, bc_data,
                                    lambda_pde, lambda_bc, lambda_ic)[0]
        model.train()
        got['inner_cap'] = max_inner_iters
        got['result'] = ls.run_nil_q(model.parameters(), full, relinearize, lin, max_inner_iters,
                                     deadline=got['deadline'], fresh_per_linearization=fresh)
        return model, None, {}

    name, solver, runner = (('solve_nil_q', nil_q, mod.run_nil_q) if method == 'nil_q'
                            else ('solve_nil_n', nil_n, mod.run_nil_n))
    _synchronize()
    t0 = time.perf_counter()
    got['deadline'] = t0 + safeguard_s
    with mock.patch.object(mod, 'pretrain_nn', timed_pretraining), mock.patch.object(mod, name, solver):
        model, _, summary = runner(config, opt, device=dev, verbose=False)
    res = got['result']
    setup_s = got['solver_start'] - t0 - record.get('pretrain_s', 0.0)
    record.update({
        'benchmark': bench, 'P': P if not deep else DEEP_P, 'size': size_label(P, deep), 'deep': bool(deep),
        'method': LABELS[method], 'method_key': method, 'solver': 'torch.optim.LBFGS' + (
            ' after torch.optim.Adam' if method == 'nil_n_adam' else ''),
        'seed': seed, 'collocation_seed': config.seed, 'device': device,
        'n_params': int(sum(p.numel() for p in model.parameters())),
        'n_points': got['n_points'],
        'exit': res['exit'], 'test': res['test'], 'iterations': res['iterations'], 'evaluations': res['evaluations'],
        'solver_s': res['solver_s'], 'setup_s': setup_s, 'time_s': setup_s + record.get('pretrain_s', 0.0) + res['solver_s'],
        'safeguard_s': safeguard_s, 'start_loss': res['start_loss'], 'exit_loss': res['exit_loss'],
        'grad_max': res['grad_max'], 'pretrain_loss': summary.get('pretrain_loss'),
        'adam_steps': res.get('adam_steps'), 'nil_q_outer_iterations': res.get('outer_iterations'),
        'nil_q_inner_cap': got.get('inner_cap'), 'nil_q_fresh_per_linearization': res.get('fresh_per_linearization'),
        'nil_q_full_loss_evaluations': res.get('full_loss_evaluations'),
        'lbfgs_settings': ls.LBFGS_SETTINGS, 'thread_env': capture_blas_thread_env(),
        'torch_threads': torch.get_num_threads(),
    })
    return model, record


def _count_points(x_pde, bc_data):
    """The collocation points the solver receives: interior, and each boundary and initial set
    (``bc_data``'s ``x_*`` tensors)."""
    return int(x_pde.shape[0]) + sum(int(v.shape[0]) for k, v in bc_data.items()
                                     if k.startswith('x_') and torch.is_tensor(v))
