"""Causal friction estimation coupled to the public-state coast filter."""

from filters import SafetyFilter
from friction_estimator import FrictionEstimator


class AdaptiveCoastFilter(SafetyFilter):
    """Coast/QP semantics with a causal public-state fifth-percentile estimate."""

    def __init__(self, config=None, estimator_config=None):
        self.estimator = FrictionEstimator(estimator_config)
        super().__init__("coast", config)

    def reset(self):
        super().reset()
        self.estimator.reset()
        self.mu_hat = self.estimator.estimate()["mu_hat"]

    def filter(self, state, u_nominal):
        estimate = self.estimator.update(state)
        # The posterior is ALREADY over effective friction; do not map it again.
        self.mu_hat = estimate["mu_hat"]
        applied, info = super().filter(state, u_nominal)
        info.update(mode="learned_coast", mu_post_std=estimate["mu_post_std"],
                    friction_estimate=estimate)
        return applied, info
