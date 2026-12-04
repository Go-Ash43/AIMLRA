"""Small real-core checkpoint/normalization roundtrip and resumed step counting."""

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from training.common import make_env
from training.train import save_pair
from training.train import validate_resume_metadata


def test_checkpoint_normalization_and_resume(tmp_path):
    torch.set_num_threads(1)
    raw = DummyVecEnv([lambda rank=rank: make_env(rank, 15100) for rank in range(4)])
    vec = VecNormalize(raw)
    try:
        model = PPO("MlpPolicy", vec, n_steps=8, batch_size=16, n_epochs=1, seed=15100,
                    policy_kwargs={"net_arch": [16, 16]}, device="cpu", verbose=0)
        model.learn(32)
        assert model.num_timesteps == 32
        save_pair(model, vec, tmp_path / "checkpoint")
        observations = vec.get_original_obs()[:3].copy()
        vec.training = False
        vec.norm_reward = False
        expected = model.predict(vec.normalize_obs(observations.copy()), deterministic=True)[0]
        restored = VecNormalize.load(str(tmp_path / "checkpoint.pkl"), raw)
        restored.training = False
        restored.norm_reward = False
        reloaded = PPO.load(str(tmp_path / "checkpoint.zip"), env=restored, device="cpu")
        actual = reloaded.predict(restored.normalize_obs(observations.copy()), deterministic=True)[0]
        np.testing.assert_array_equal(expected, actual)
        restored.training = True
        restored.norm_reward = True
        reloaded.learn(32, reset_num_timesteps=False)
        assert reloaded.num_timesteps == 64
    finally:
        vec.close()


def test_resume_metadata_cannot_mislabel_policy_or_scientific_inputs(tmp_path):
    import json
    import pytest

    checkpoint = tmp_path / "checkpoint.zip"
    cfg, hashes = {"bounded_mean": True, "seed": 12100}, {"env/core.py": "source"}
    with pytest.raises(ValueError, match="saved run metadata"):
        validate_resume_metadata(checkpoint, cfg, hashes)
    (tmp_path / "metadata.json").write_text(json.dumps({"ppo_config": cfg, "environment_hashes": hashes}))
    validate_resume_metadata(checkpoint, cfg, hashes)
    with pytest.raises(ValueError, match="configuration or scientific"):
        validate_resume_metadata(checkpoint, {**cfg, "bounded_mean": False}, hashes)
    with pytest.raises(ValueError, match="configuration or scientific"):
        validate_resume_metadata(checkpoint, cfg, {"env/core.py": "changed"})
