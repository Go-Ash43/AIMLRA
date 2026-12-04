"""Observation compatibility, privacy and causal history contracts for the GPU add-on."""

import copy

import gymnasium as gym
import numpy as np
import pytest
from gymnasium import spaces
from stable_baselines3.common.vec_env import DummyVecEnv

from env.gym_env import EdgeSlideEnv
from env.history import HistoryWrapper
from env.observation import ObservationSpec
from training.common import environment_hashes, make_env


def test_spec_preserves_original_observation_values_and_permits_declarative_order():
    spec = ObservationSpec.load()
    state = {"pose": np.array([0.4, 0.1, 0.3]), "velocity": np.array([0.2, -0.1, 0.4]),
             "overhang": -0.31, "tip_pos": np.array([0.25, 0.1, 0.69]), "tip_vel": np.array([0.2, 0, 0]),
             "q": np.arange(7)*0.1, "cabinet_height": 0.8, "d": 0.37, "min_link_clearance": 0.04,
             "slack_flag": False, "mu": 123, "mass": 123, "com_offset": [9, 9, 9]}
    expected = np.array([-0.4, 0.1, np.cos(0.3), np.sin(0.3), 0.2, -0.1, 0.4, -0.31,
                         0.25, 0.1, 0.69, 0.2, 0, 0, *np.arange(7)*0.1, 0.8, 0.37, 0.04, 0], dtype=np.float32)
    np.testing.assert_array_equal(spec.pack(state, 0.8), expected)
    reordered = copy.deepcopy(spec.document)
    reordered["fields"] = reordered["fields"][::-1]
    np.testing.assert_array_equal(ObservationSpec(reordered).pack(state, 0.8), expected[::-1])
    scaled = copy.deepcopy(spec.document)
    scaled["fields"][0].update(offset=-0.5, scale=0.1)
    assert ObservationSpec(scaled).pack(state, 0.8)[0] == pytest.approx(1.0)


@pytest.mark.parametrize("fault", ["hidden", "duplicate", "component", "scale", "nan"])
def test_spec_rejects_invalid_or_privileged_inputs(fault):
    doc = copy.deepcopy(ObservationSpec.load().document)
    if fault == "hidden":
        doc["fields"][0]["source"] = "mu"
    elif fault == "duplicate":
        doc["fields"][0]["name"] = doc["fields"][1]["name"]
    elif fault == "component":
        doc["fields"][0]["component"] = 100
    elif fault == "scale":
        doc["fields"][0]["scale"] = 0
    else:
        doc["fields"][0]["offset"] = float("nan")
    with pytest.raises(ValueError):
        ObservationSpec(doc)


class CountingEnv(gym.Env):
    """Distinct reset/terminal values reveal history leakage and action alignment."""

    def __init__(self):
        self.observation_space = spaces.Box(-np.inf, np.inf, (1,), dtype=np.float32)
        self.action_space = spaces.Box(-1, 1, (2,), dtype=np.float32)
        self.episode = 0

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.episode += 1
        self.t = 0
        return np.array([self.episode*10], dtype=np.float32), {}

    def step(self, action):
        self.t += 1
        return np.array([self.episode*10+self.t], dtype=np.float32), 0.0, False, self.t == 2, {}


def test_history_padding_alignment_copy_and_reset():
    env = HistoryWrapper(CountingEnv(), k=3)
    obs, _ = env.reset()
    np.testing.assert_array_equal(obs.reshape(3, 3), [[10, 0, 0]]*3)
    action = np.array([0.125, -0.25], dtype=np.float32)
    obs, *_ = env.step(action)
    np.testing.assert_array_equal(obs.reshape(3, 3), [[10, 0, 0], [10, 0, 0], [11, 0.125, -0.25]])
    obs[:] = 123
    action[:] = 1
    terminal, _, _, truncated, _ = env.step(np.zeros(2, dtype=np.float32))
    assert truncated
    np.testing.assert_array_equal(terminal.reshape(3, 3)[1], [11, 0.125, -0.25])
    obs, _ = env.reset()
    np.testing.assert_array_equal(obs.reshape(3, 3), [[20, 0, 0]]*3)


def test_autoreset_keeps_terminal_history_out_of_next_episode():
    vec = DummyVecEnv([lambda: HistoryWrapper(CountingEnv(), k=2)])
    try:
        vec.reset()
        vec.step(np.array([[0.125, 0]], dtype=np.float32))
        obs, _, done, info = vec.step(np.array([[0.25, 0]], dtype=np.float32))
        assert done[0]
        np.testing.assert_array_equal(obs[0].reshape(2, 3), [[20, 0, 0]]*2)
        np.testing.assert_array_equal(info[0]["terminal_observation"].reshape(2, 3), [[11, 0.125, 0], [12, 0.25, 0]])
    finally:
        vec.close()


def test_history_preserves_physics_reward_info_and_current_observation():
    plain, wrapped = EdgeSlideEnv(), HistoryWrapper(EdgeSlideEnv(), k=2)
    baseline, _ = plain.reset(seed=15110)
    history, _ = wrapped.reset(seed=15110)
    np.testing.assert_array_equal(history.reshape(2, 27)[-1, :25], baseline)
    for action in (np.array([0.25, 0], dtype=np.float32), np.array([0.125, -0.25], dtype=np.float32)):
        current, reward, terminated, truncated, info = plain.step(action)
        stacked, h_reward, h_term, h_trunc, h_info = wrapped.step(action)
        np.testing.assert_array_equal(stacked.reshape(2, 27)[-1, :25], current)
        np.testing.assert_array_equal(plain.core.data.qpos, wrapped.unwrapped.core.data.qpos)
        assert (reward, terminated, truncated, info) == (h_reward, h_term, h_trunc, h_info)


def test_history_default_and_worker_selection_are_explicit():
    current, history = make_env(0, 15111), make_env(0, 15111, history=True)
    try:
        assert current.observation_space.shape == (25,)
        assert history.observation_space.shape == (16*27,)
        bound = environment_hashes()
        assert {"configs/obs_spec.yaml", "configs/history.yaml", "env/history.py", "env/observation.py"}.issubset(bound)
    finally:
        current.close()
        history.close()
