"""The configured KL limit reaches real SB3 training and actually limits update epochs."""

import numpy as np
import pytest
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from training.common import load_ppo_config, make_env
from training.train import ppo_options


@pytest.mark.parametrize("limit", [0, -1, float("nan"), float("inf")])
def test_invalid_update_limits_are_rejected(limit):
    cfg = {**load_ppo_config(), "target_kl": limit}
    with pytest.raises(ValueError, match="target_kl"):
        ppo_options(cfg)


def test_absent_update_limit_preserves_historical_library_default():
    cfg = load_ppo_config()
    cfg.pop("target_kl", None)
    assert "target_kl" not in ppo_options(cfg)


def test_real_core_ppo_stops_excessive_updates():
    torch.set_num_threads(1)
    cfg = {**load_ppo_config(), "n_steps": 8, "batch_size": 16, "n_epochs": 10,
           "learning_rate": .1, "target_kl": 1e-9}
    raw = DummyVecEnv([lambda rank=rank: make_env(rank, 15100) for rank in range(4)])
    vec = VecNormalize(raw)
    try:
        model = PPO("MlpPolicy", vec, seed=15100, device="cpu", verbose=0,
            policy_kwargs={"net_arch": [16, 16], "log_std_init": cfg["log_std_init"]}, **ppo_options(cfg))
        model.learn(32)
        assert model.target_kl == 1e-9 and model.num_timesteps == 32
        assert 0 < model._n_updates < cfg["n_epochs"]
        assert np.isfinite(model.logger.name_to_value["train/approx_kl"])
    finally:
        vec.close()
