"""Frozen-margin preservation and whole-coast bound mechanics."""

import json

import numpy as np
import pytest

from env.scene import REPO_ROOT,load_env_config
from env.safety import load_coast_parameters
from coast_envelope import WholeCoastEnvelope


def envelope():
    path = REPO_ROOT/'data/calibration/rotation_envelope.json'
    return WholeCoastEnvelope(**json.loads(path.read_text())['parameters'])


def test_original_margin_is_preserved_and_stationary_band_has_feasible_clearance():
    p = envelope()
    original = load_coast_parameters(load_env_config())
    assert (p.eps,p.tau_h,p.k)==(original.eps,original.tau_h,original.k)
    assert p.edge_upper([0.,0.],.05)<.025
    assert p.edge_upper([0.,0.],.05)>.005


def test_constant_budget_survives_zero_instantaneous_spin_and_friction_order():
    p = envelope()
    q = p.quantities(np.array([[0.,0.],[.3,.1],[-.2,0.]]),.1)
    assert np.all(q['correction']>0.)
    assert np.all(q['upper']>=q['base'])
    assert p.edge_upper([.4,0.],.05)>p.edge_upper([.4,0.],.1)
    assert q['upper'][0,1]>=p.rho*p.theta_budget


def test_no_hidden_physics_inputs_and_invalid_states_rejected():
    p = envelope()
    with pytest.raises(ValueError):
        p.quantities(np.array([[np.nan,0.]]),.1)
    with pytest.raises(ValueError):
        p.quantities(np.zeros((1,2)),0.)
    with pytest.raises(TypeError):
        p.edge_upper([0.,0.],.1,com_offset=[0.,0.])
