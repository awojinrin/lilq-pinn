"""Package 5, Addendum 3: the network's depth and width as optimizer-config fields.

The defaults build the published network (two hidden layers, width matched to the basis size); the
deep network of the addendum (8 hidden layers of width 20) has 3,021 parameters."""

import dataclasses
from unittest import mock

import pytest
import torch

from experiments import p2_8_lm_networks as p28
from lilq.nn import MLP, calculate_hidden_dim, network_shape


class _Built(Exception):
    pass


def _model_of(bench, P, **opt_fields):
    """The network the problem's NiL-N and NiL-Q runners build, before any training."""
    mod, config, opt = p28.setup(bench, P)
    opt = dataclasses.replace(opt, **opt_fields)
    models = []

    def catch(*args, **kwargs):
        models.append(next(a for a in args if isinstance(a, MLP)))
        raise _Built

    for runner, solver in (('run_nil_n', 'solve_nil_n'), ('run_nil_q', 'solve_nil_q')):
        with mock.patch.object(mod, 'pretrain_nn', lambda *a, **k: 0.0), mock.patch.object(mod, solver, catch):
            with pytest.raises(_Built):
                getattr(mod, runner)(config, opt, device=torch.device('cpu'), verbose=False)
    return config, models


def _shape(model):
    linears = [m for m in model.modules() if isinstance(m, torch.nn.Linear)]
    return len(linears) - 1, linears[0].out_features, sum(p.numel() for p in model.parameters())


@pytest.mark.parametrize('bench, P', [('burgers', 625), ('bl', 1024), ('bratu', 225)])
def test_the_defaults_build_the_published_network(bench, P):
    config, models = _model_of(bench, P)
    ny = config.N_t if hasattr(config, 'N_t') else config.N_y
    width = calculate_hidden_dim(2, config.N_x, ny)
    for m in models:
        assert _shape(m)[:2] == (2, width)
        assert _shape(m)[2] == 2 * width + width + width * width + width + width + 1


@pytest.mark.parametrize('bench', ['burgers', 'bl', 'pb'])
def test_the_deep_network_of_the_addendum(bench):
    _, models = _model_of(bench, 3025, nn_hidden_layers=8, nn_hidden_dim=20)
    for m in models:
        assert _shape(m) == (8, 20, 3021)


def test_network_shape_reads_the_fields_and_falls_back_on_old_configs():
    class Old:                       # a config saved before the fields existed
        pass
    assert network_shape(Old(), 25, 25) == (2, calculate_hidden_dim(2, 25, 25))
    _, _, opt = p28.setup('burgers', 625)
    assert network_shape(opt, 25, 25) == (2, calculate_hidden_dim(2, 25, 25))
    assert network_shape(dataclasses.replace(opt, nn_hidden_layers=3), 25, 25) == (3, calculate_hidden_dim(3, 25, 25))
