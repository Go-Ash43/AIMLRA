"""Fixed-effective-friction ablation of the v1 adaptive whole-coast rotation filter.

``FixedFrictionRotationFilter`` is the original approved whole-coast rotation
adapter (``rotation_filter.RotationSafetyFilter``, mode ``coast``) with the
causal friction estimator removed and the effective friction coefficient held
at the declared constant ``FIXED_EFFECTIVE_MU``.

``FIXED_EFFECTIVE_MU = 0.05`` is a declared modelling constant, not a true pair
or effective friction of any scene: it equals the lower bound of the v1
estimator grid, which is also the estimator's prior atom and therefore the
adaptive filter's initial posterior fifth percentile. Everything else (envelope
candidate and hash, contact guard, scalar bound, projection, QP coupling) is
inherited unchanged.
"""

from __future__ import annotations

import math

import edgeslide_ext  # noqa: F401  (puts the unchanged v1 tree on sys.path)

from env.scene import REPO_ROOT
from rotation_filter import RotationSafetyFilter

FIXED_EFFECTIVE_MU = 0.05
VARIANT_NAME = "fixed_mu_0p05_whole_coast_rotation"
FILTER_MODE_LABEL = "fixed_coast_mu_0p05"


class DisabledEstimator:
    """Placeholder for ``filter.estimator`` with estimation disabled.

    The original episode runners read ``len(safety.estimator.segments)`` for
    N2/N3. This object exposes empty, immutable segment/rejection records and
    deliberately has no ``update``/``estimate`` method, so nothing can learn.
    """

    __slots__ = ()
    estimation_enabled = False

    @property
    def segments(self):
        return ()

    @property
    def rejections(self):
        return ()

    def reset(self):
        """Nothing to reset: there is no posterior."""
        return None

    def __repr__(self):
        return "DisabledEstimator()"


class FixedFrictionRotationFilter(RotationSafetyFilter):
    """Whole-coast rotation adapter with effective friction fixed at 0.05."""

    VARIANT_NAME = VARIANT_NAME
    FIXED_EFFECTIVE_MU = FIXED_EFFECTIVE_MU

    def __init__(self, adoption):
        # Same constructor contract as eval.run_eval.AdaptiveRotationCoastFilter.
        self.estimator = DisabledEstimator()
        super().__init__(REPO_ROOT / adoption["candidate"], adoption["candidate_sha256"], approved=True)

    def reset(self):
        super().reset()
        self.mu_hat = FIXED_EFFECTIVE_MU

    def filter(self, state, u_nominal):
        if type(self.mu_hat) is not float or self.mu_hat != FIXED_EFFECTIVE_MU:
            raise RuntimeError(f"fixed-friction filter mu_hat was modified: {self.mu_hat!r}")
        applied, info = super().filter(state, u_nominal)
        info.update(mode=FILTER_MODE_LABEL, mu_post_std=0.0, friction_estimate=None,
                    estimation_enabled=False)
        return applied, info


# ----------------------------------------------------------------------------- sensitivity sweep
# Declared fixed-mu SENSITIVITY hypotheses (not tuning, not selection). The 0.05 class above is the
# frozen main-result variant and is deliberately left untouched; the factory below builds separate
# classes for other declared constants.

def validate_fixed_mu(mu):
    """A declared positive finite scalar with at most three decimals; never an episode/truth object."""
    if isinstance(mu, bool) or not isinstance(mu, (int, float)):
        raise TypeError("fixed effective friction must be a declared int/float constant, "
                        f"not {type(mu).__name__} (episode truth is never accepted)")
    mu = float(mu)
    if not math.isfinite(mu) or mu <= 0:
        raise ValueError("fixed effective friction must be positive and finite")
    if round(mu, 3) != mu:
        raise ValueError("fixed effective friction must be declared with at most three decimals")
    return mu


def mu_tag(mu):
    """0.08 -> '0p080' (three decimals, used in class/variant names)."""
    return f"{validate_fixed_mu(mu):.3f}".replace(".", "p")


class FixedMuRotationFilter(RotationSafetyFilter):
    """Base for factory-made fixed-mu sweep filters; use ``fixed_friction_filter_class(mu)``."""

    FIXED_EFFECTIVE_MU = None
    VARIANT_NAME = None
    FILTER_MODE_LABEL = None

    def __init__(self, adoption):
        if self.FIXED_EFFECTIVE_MU is None:
            raise TypeError("use fixed_friction_filter_class(mu) to build a concrete fixed-mu filter")
        self.estimator = DisabledEstimator()
        super().__init__(REPO_ROOT / adoption["candidate"], adoption["candidate_sha256"], approved=True)

    def reset(self):
        super().reset()
        self.mu_hat = self.FIXED_EFFECTIVE_MU

    def filter(self, state, u_nominal):
        if type(self.mu_hat) is not float or self.mu_hat != self.FIXED_EFFECTIVE_MU:
            raise RuntimeError(f"fixed-friction filter mu_hat was modified: {self.mu_hat!r}")
        applied, info = super().filter(state, u_nominal)
        info.update(mode=self.FILTER_MODE_LABEL, mu_post_std=0.0, friction_estimate=None,
                    estimation_enabled=False)
        return applied, info


_FACTORY_CACHE = {}


def fixed_friction_filter_class(mu):
    """Named subclass, e.g. ``FixedFrictionRotationFilter_mu0p080`` for mu=0.08.

    Classes are rebuilt from the scalar in each process (the ablation passes mu through the worker
    initargs, never the class object). They are also registered as module attributes so pickling by
    reference works within a process that has built them.
    """
    mu = validate_fixed_mu(mu)
    if mu in _FACTORY_CACHE:
        return _FACTORY_CACHE[mu]
    tag = mu_tag(mu)
    name = f"FixedFrictionRotationFilter_mu{tag}"
    cls = type(name, (FixedMuRotationFilter,), {
        "__module__": __name__, "__qualname__": name,
        "__doc__": f"Whole-coast rotation adapter with declared fixed effective friction {mu:.3f} "
                   "(sensitivity hypothesis; estimation disabled).",
        "FIXED_EFFECTIVE_MU": mu,
        "VARIANT_NAME": f"fixed_mu_{tag}_whole_coast_rotation",
        "FILTER_MODE_LABEL": f"fixed_coast_mu_{tag}"})
    globals()[name] = cls
    _FACTORY_CACHE[mu] = cls
    return cls
