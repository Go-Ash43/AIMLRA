"""Mean bounds and PPO log-density/reload contracts for the declared smoke candidate."""

import numpy as np
import torch
from gymnasium import spaces

from training.bounded_policy import BoundedMeanPolicy


def test_bounded_mean_has_consistent_sampling_log_density_and_reload(tmp_path):
    torch.set_num_threads(1)
    obs = spaces.Box(-np.inf, np.inf, (25,), dtype=np.float32)
    action = spaces.Box(-1, 1, (2,), dtype=np.float32)
    policy = BoundedMeanPolicy(obs, action, lambda _: 0.0001, net_arch=[8, 8], log_std_init=-1.0)
    inputs = torch.linspace(-2, 2, 75).reshape(3, 25)
    with torch.no_grad():
        policy.action_net.bias[:] = torch.tensor([100.0, -100.0])
        distribution = policy.get_distribution(inputs)
        mean = distribution.distribution.mean.clone()
        assert torch.all(torch.abs(mean) <= 1)
        torch.testing.assert_close(distribution.distribution.stddev, torch.full((3, 2), np.exp(-1.0)))
        sampled, _, log_probability = policy(inputs, deterministic=False)
        _, evaluated, entropy = policy.evaluate_actions(inputs, sampled)
        torch.testing.assert_close(log_probability, evaluated, rtol=0, atol=0)
        assert torch.all(torch.isfinite(entropy))
        expected = policy.predict(inputs.numpy(), deterministic=True)[0]
        policy.save(tmp_path / "policy")
        loaded = BoundedMeanPolicy.load(tmp_path / "policy")
        np.testing.assert_array_equal(loaded.predict(inputs.numpy(), deterministic=True)[0], expected)
