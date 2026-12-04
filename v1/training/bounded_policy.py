"""Optional Gaussian PPO actor with its mean parameter inside normalized action bounds."""

from __future__ import annotations

import torch
from stable_baselines3.common.distributions import DiagGaussianDistribution
from stable_baselines3.common.policies import ActorCriticPolicy


class BoundedMeanPolicy(ActorCriticPolicy):
    """Use tanh for the Gaussian mean; retain Gaussian sampling and its exact log density.

    This changes the mean parameterization only. SB3 still records sampled Gaussian
    actions and applies the existing environment-bound clipping at execution.
    """

    def _get_action_dist_from_latent(self, latent_pi: torch.Tensor):
        if not isinstance(self.action_dist, DiagGaussianDistribution):
            raise ValueError("bounded mean requires the diagonal Gaussian PPO policy")
        mean = torch.tanh(self.action_net(latent_pi))
        return self.action_dist.proba_distribution(mean, self.log_std)
