"""
Poisson-Boltzmann around three inclusions: the networks (Package 5, Addendum 3, Section 3.3)
==========================================================================================

The equation, domain, manufactured solution and point generators are those
of :mod:`problems.poisson_boltzmann` (the LiL runs):

    -Lap u + kappa^2 sinh(u) = rho   in Omega,      u = g   on dOmega.

The networks live in this separate module so that the LiL module, whose
code produced the Package 4 and 5 results, stays unchanged.

**The network runs follow the other problems' NiL-N and NiL-Q runners**
(``problems/bratu.py``, the problem Poisson-Boltzmann replaces):
- the network is :class:`lilq.nn.MLP`, two hidden tanh layers with width
  matched to P = p^2 (:func:`lilq.nn.network_shape`), seeded by
  :func:`lilq.utils.nn_init_seed`;
- it is pretrained to the LiL runs' initial guess, zero, on the 50 x 50 grid
  of the bounding box [-BOX, BOX]^2, with Bratu's settings (1,000 epochs, as
  BL; Burgers uses 500; tolerance 1e-4 for all three);
- the loss is the mean squared interior residual plus ``lambda_bc = 10``
  times the mean squared boundary residual.

**The points** (3.3):
- interior: ``k_ratio * P`` = 10 P points, the first ones in Omega of the
  scrambled Halton sequence of the collocation seed (42), drawn by the LiL
  runs' generator (:func:`problems.poisson_boltzmann.halton`) or read from
  the shipped draw (``halton_dir``, as Packages 4 and 5);
- boundary: :func:`problems.poisson_boltzmann.boundary` on the outer curve and
  the three circles, about ``boundary_share`` = 15% of all points (the other
  network problems' share; the user's decision of 19 November 2026, with the
  alternatives put to the advisor). Every boundary point has the same weight
  in the mean.

The residual has the sign of the LiL systems
(``poisson_boltzmann.System.residual``):
r = -(u_xx + u_yy) + kappa^2 sinh(u) - rho. NiL-Q linearizes sinh about the
frozen network u0, as ``System.linearized``:
r_lin = -(u_xx + u_yy) + c u - (rho - kappa^2 sinh(u0) + c u0), with
c = kappa^2 cosh(u0).
"""

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from lilq.nn import MLP, network_shape
from lilq.pretraining import pretrain_nn
from lilq.solvers import line_search_cap, solve_nil_n, solve_nil_q
from lilq.utils import DEVICE, nn_init_seed, set_seed
from problems import poisson_boltzmann as pb


@dataclass
class PBNetConfig:
    """The problem and its network point set. P = N_x N_y = p^2 sets the network's width and the point counts."""
    N_x: int = 10
    N_y: int = 10
    k_ratio: int = 10                 # interior points per unit of P (3.3: ten per parameter)
    boundary_share: float = 0.15      # boundary points as a share of all points
    seed: int = 42                    # the collocation (Halton) seed
    init_seed: Optional[int] = None   # the network's; None = seed (lilq.utils.nn_init_seed)
    halton_dir: Optional[str] = None  # the shipped draw (halton_seed{seed}.npz); None draws it here
    x_domain: Tuple[float, float] = (-pb.BOX, pb.BOX)   # the bounding box: the pretraining grid
    y_domain: Tuple[float, float] = (-pb.BOX, pb.BOX)


@dataclass
class PBNetOptConfig:
    """The optimizer settings, the fields of the other problems' ``OptConfig``."""
    max_iterations: int = 10000
    max_line_searches: Optional[int] = None
    R_tol: float = 1e-4
    lambda_pde: float = 1.0
    stall_rule: str = 'pytorch'
    lambda_bc: float = 10.0
    max_quasi_iters_nn: int = 25
    max_inner_iters_nn: int = 300
    pretrain_epochs: int = 1000
    pretrain_tol: float = 1e-4
    pretrain_grid: int = 50
    nn_hidden_layers: int = 2
    nn_hidden_dim: Optional[int] = None


def paper_setup(n):
    """``(config, opt)`` at P = n^2. NiL-Q's inner cap and outer cap are Bratu's (``experiments.run_bratu``):
    Package 1 never ran Poisson-Boltzmann networks, and Bratu is the problem it replaces (a question put to the
    advisor, with the alternatives)."""
    from experiments.run_bratu import DEFAULT_PRETRAIN_EPOCHS, MAX_LBFGS_PER_QUASI_ITER, MAX_QUASI_ITERS
    config = PBNetConfig(N_x=n, N_y=n)
    opt = PBNetOptConfig(max_quasi_iters_nn=MAX_QUASI_ITERS, max_inner_iters_nn=MAX_LBFGS_PER_QUASI_ITER.get(n, 300),
                         pretrain_epochs=DEFAULT_PRETRAIN_EPOCHS)
    return config, opt


def initial_guess(x, y):
    """The LiL runs' initial guess: zero."""
    if isinstance(x, torch.Tensor):
        return torch.zeros_like(x.flatten())
    return np.zeros_like(np.asarray(x, dtype=float).flatten())


# ---------------------------------------------------------------- the points

def counts(config):
    """``(interior, boundary request)``: k_ratio P interior points, and the boundary's share of all points."""
    n_int = int(config.k_ratio * config.N_x * config.N_y)
    return n_int, int(round(n_int * config.boundary_share / (1 - config.boundary_share)))


def points(config):
    """``(x_int, y_int, x_b, y_b)`` as NumPy arrays: the network's collocation set."""
    n_int, nb = counts(config)
    if config.halton_dir:
        from experiments.p4_2_pb_inclusions import Halton
        x, y = Halton(config.halton_dir).take(config.seed, n_int)
    else:
        x, y = pb.halton(n_int, config.seed)
    xb, yb, _ = pb.boundary(nb)
    return np.asarray(x), np.asarray(y), xb, yb


def collocation(config, device):
    """``(x_pde, y_pde, bc_data, source)`` as the solvers take them; ``source`` is rho at the interior points."""
    x, y, xb, yb = points(config)
    t = lambda a: torch.tensor(np.asarray(a, dtype=np.float64).reshape(-1, 1), dtype=torch.float64,  # noqa: E731
                               device=device)
    x_pde, y_pde = t(x).requires_grad_(True), t(y).requires_grad_(True)
    bc_data = {'x_boundary': t(xb), 'y_boundary': t(yb), 'g_boundary': t(pb.u_exact(xb, yb)), 'device': device}
    return x_pde, y_pde, bc_data, t(pb.rho(x, y))


# ---------------------------------------------------------------- residuals

def _second_derivatives(model, x, y):
    xy = torch.cat([x.reshape(-1, 1), y.reshape(-1, 1)], dim=1)
    u = model(xy)
    du = torch.autograd.grad(u, xy, torch.ones_like(u), create_graph=True, retain_graph=True)[0]
    u_x, u_y = du[:, 0:1], du[:, 1:2]
    u_xx = torch.autograd.grad(u_x, xy, torch.ones_like(u_x), create_graph=True, retain_graph=True)[0][:, 0:1]
    u_yy = torch.autograd.grad(u_y, xy, torch.ones_like(u_y), create_graph=True, retain_graph=True)[0][:, 1:2]
    return u, u_xx, u_yy


def _compute_pde_residual_nn(model, x, y, source):
    """-(u_xx + u_yy) + kappa^2 sinh(u) - rho, with ``source`` = rho at (x, y)."""
    u, u_xx, u_yy = _second_derivatives(model, x, y)
    return -(u_xx + u_yy) + pb.KAP2 * torch.sinh(u) - source


def _compute_bc_residual_nn(model, bc_data):
    """The mean squared Dirichlet residual over the four boundary curves; no initial condition."""
    xy = torch.cat([bc_data['x_boundary'], bc_data['y_boundary']], dim=1)
    return nn.MSELoss()(model(xy), bc_data['g_boundary']), None


def _make_linearized_residual_fn(source):
    """NiL-Q's linearized residual (the module docstring). ``frozen_data`` None: freeze at the current network."""
    def compute_linearized_residual(model, x, y, frozen_data):
        if frozen_data is None:
            xy = torch.cat([x.reshape(-1, 1), y.reshape(-1, 1)], dim=1)
            model.eval()
            with torch.no_grad():
                u0 = model(xy)
            model.train()
            c = (pb.KAP2 * torch.cosh(u0)).detach()
            return {'c': c, 'rhs': (source - pb.KAP2 * torch.sinh(u0) + c * u0).detach()}
        u, u_xx, u_yy = _second_derivatives(model, x, y)
        return -(u_xx + u_yy) + frozen_data['c'] * u - frozen_data['rhs']
    return compute_linearized_residual


# ---------------------------------------------------------------- the runners

def _start(config, opt, device, verbose):
    set_seed(nn_init_seed(config))
    n_hidden, hidden_dim = network_shape(opt, config.N_x, config.N_y)
    model = MLP(hidden_dim=hidden_dim, num_layers=n_hidden).to(device)
    pretrain_loss = pretrain_nn(model, initial_guess, config.x_domain, config.y_domain, device,
                                n_grid=opt.pretrain_grid, max_epochs=opt.pretrain_epochs, tol=opt.pretrain_tol,
                                verbose=verbose)
    return model, pretrain_loss


def run_nil_n(config: PBNetConfig, opt: PBNetOptConfig, device=DEVICE, verbose=True):
    """NiL-N on Poisson-Boltzmann (the structure of the other problems' ``run_nil_n``)."""
    model, pretrain_loss = _start(config, opt, device, verbose)
    x_pde, y_pde, bc_data, source = collocation(config, device)
    pde_fn = lambda m, x, y: _compute_pde_residual_nn(m, x, y, source)  # noqa: E731
    model, metrics, summary = solve_nil_n(
        pde_fn, _compute_bc_residual_nn, model, x_pde, y_pde, bc_data,
        lambda_pde=opt.lambda_pde, lambda_bc=opt.lambda_bc, max_iterations=opt.max_iterations,
        max_line_searches=line_search_cap(opt.max_iterations, opt.max_line_searches),
        R_tol=opt.R_tol, verbose=verbose, stall_rule=opt.stall_rule)
    summary['pretrain_loss'] = float(pretrain_loss)
    return model, metrics, summary


def run_nil_q(config: PBNetConfig, opt: PBNetOptConfig, device=DEVICE, verbose=True):
    """NiL-Q on Poisson-Boltzmann (the structure of the other problems' ``run_nil_q``)."""
    model, pretrain_loss = _start(config, opt, device, verbose)
    x_pde, y_pde, bc_data, source = collocation(config, device)
    pde_fn = lambda m, x, y: _compute_pde_residual_nn(m, x, y, source)  # noqa: E731
    model, metrics, summary = solve_nil_q(
        pde_fn, _make_linearized_residual_fn(source), _compute_bc_residual_nn, model, x_pde, y_pde, bc_data,
        lambda_pde=opt.lambda_pde, lambda_bc=opt.lambda_bc, max_quasi_iters=opt.max_quasi_iters_nn,
        max_inner_iters=opt.max_inner_iters_nn,
        max_line_searches=line_search_cap(opt.max_quasi_iters_nn * opt.max_inner_iters_nn, opt.max_line_searches),
        R_tol=opt.R_tol, verbose=verbose, stall_rule=opt.stall_rule)
    summary['pretrain_loss'] = float(pretrain_loss)
    return model, metrics, summary
