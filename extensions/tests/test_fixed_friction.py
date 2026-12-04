"""Fixed-friction rotation filter: fixed mu, no learning, same interface/outputs as the adaptive filter."""

import numpy as np
import pytest

import edgeslide_ext  # noqa: F401
from edgeslide_ext.fixed_friction import (FIXED_EFFECTIVE_MU, VARIANT_NAME, DisabledEstimator,
                                          FixedFrictionRotationFilter)

from env.arm_qp import ObjectConstraint
from env.core import EdgeSlideCore
from env.scene import REPO_ROOT
from env.episodes import load_frozen
from eval.run_eval import AdaptiveRotationCoastFilter, load_controller_config
from friction_estimator import FrictionConfig
from rotation_filter import RotationSafetyFilter
from scripted import ScriptedController

IGNORED_INFO = {"mode", "mu_post_std", "friction_estimate", "estimation_enabled", "filter_ms"}


@pytest.fixture(scope="module")
def adoption():
    return load_controller_config()


@pytest.fixture(scope="module")
def real_states():
    """Public states from a short real core episode (scripted proposals, no filter)."""
    core = EdgeSlideCore()
    episode = sorted(load_frozen("eval_ood"), key=lambda e: e["seed"])[0]
    state = core.reset(episode=episode)
    policy = ScriptedController()
    policy.reset(episode["controller_seed"])
    states, commands = [], []
    for _ in range(60):
        raw = policy.act(state)
        states.append(state)
        commands.append(core.limit_command(raw))
        tr = core.step(raw)
        state = tr.state
        if tr.terminated or tr.truncated:
            break
    return states, commands


def synthetic_states(base, n=400, seed=7):
    """Varied public states derived from a real one (pose near the edge, contact on/off/unknown)."""
    rng = np.random.default_rng(seed)
    t0 = float(base["t"])
    out = []
    for i in range(n):
        s = dict(base)
        pose = np.array(base["pose"], dtype=float).copy()
        pose[0] += rng.uniform(-0.1, 0.25)
        pose[1] += rng.uniform(-0.05, 0.05)
        pose[2] += rng.uniform(-0.3, 0.3)
        s["pose"] = pose
        s["velocity"] = np.array([rng.uniform(-0.2, 0.6), rng.uniform(-0.2, 0.2), rng.uniform(-1, 1)])
        tip = np.array(base["tip_pos"], dtype=float).copy()
        tip[:2] = pose[:2] + rng.uniform(-0.3, 0.1, size=2)
        s["tip_pos"] = tip
        s["tip_vel"] = np.array([rng.uniform(-0.3, 0.5), rng.uniform(-0.2, 0.2), 0.0])
        s["contact"] = [True, False, None][i % 3]
        s["t"] = t0 + 0.04 * (i + 1)
        out.append(s)
    return out


def assert_same_output(a, b):
    (ua, ia), (ub, ib) = a, b
    assert np.array_equal(ua, ub)
    assert set(ia) - IGNORED_INFO == set(ib) - IGNORED_INFO
    for key in set(ia) - IGNORED_INFO:
        va, vb = ia[key], ib[key]
        if isinstance(va, ObjectConstraint) or isinstance(vb, ObjectConstraint):
            assert type(va) is type(vb)
            assert np.array_equal(va.normal, vb.normal) and va.bound == vb.bound
        elif isinstance(va, np.ndarray):
            assert np.array_equal(va, vb)
        else:
            assert va == vb or (va != va and vb != vb), key


def test_adaptive_initial_mu_hat_is_bitwise_0p05(adoption):
    f = AdaptiveRotationCoastFilter(adoption)
    f.reset()
    assert type(f.mu_hat) is float
    assert np.float64(f.mu_hat).tobytes() == np.float64(0.05).tobytes()
    assert f.mu_hat == FIXED_EFFECTIVE_MU == FrictionConfig().grid_lower
    assert f.estimator.estimate()["mu_post_std"] > 0
    f.close()


def test_same_hierarchy_and_interface(adoption):
    fixed = FixedFrictionRotationFilter(adoption)
    adaptive = AdaptiveRotationCoastFilter(adoption)
    assert isinstance(fixed, RotationSafetyFilter) and not isinstance(fixed, AdaptiveRotationCoastFilter)
    assert FixedFrictionRotationFilter.VARIANT_NAME == VARIANT_NAME
    assert (fixed.mode, fixed.oracle, fixed.research) == (adaptive.mode, adaptive.oracle, adaptive.research) == (
        "coast", False, False)
    assert fixed.candidate_sha256 == adaptive.candidate_sha256 == adoption["candidate_sha256"]
    assert fixed.envelope == adaptive.envelope
    assert (fixed.cap, fixed.delta, fixed.parameters, fixed.config) == (
        adaptive.cap, adaptive.delta, adaptive.parameters, adaptive.config)
    fixed.close(), adaptive.close()


def test_disabled_estimator_cannot_learn():
    est = DisabledEstimator()
    assert est.segments == () and est.rejections == ()
    assert not hasattr(est, "update") and not hasattr(est, "estimate") and not hasattr(est, "posterior")
    with pytest.raises(AttributeError):
        est.segments = [1]
    with pytest.raises(AttributeError):
        est.posterior = None


def test_fixed_mu_constant_over_many_varied_calls(adoption, real_states):
    states, commands = real_states
    f = FixedFrictionRotationFilter(adoption)
    f.reset()
    rng = np.random.default_rng(3)
    statuses = set()
    for s in states + synthetic_states(states[-1]):
        _, info = f.filter(s, rng.uniform(-0.5, 0.5, size=2))
        statuses.add(info["status"])
        assert f.mu_hat == FIXED_EFFECTIVE_MU and info["mu_hat"] == FIXED_EFFECTIVE_MU
        assert info["mode"] == "fixed_coast_mu_0p05" and info["mu_post_std"] == 0.0
        assert info["friction_estimate"] is None and info["estimation_enabled"] is False
        assert len(f.estimator.segments) == 0
    assert {"separated_no_object_authority"} < statuses  # contact guard on and off both exercised
    f.reset()
    assert f.mu_hat == FIXED_EFFECTIVE_MU
    f.close()


def test_mutation_guard(adoption, real_states):
    f = FixedFrictionRotationFilter(adoption)
    f.mu_hat = 0.1
    with pytest.raises(RuntimeError):
        f.filter(real_states[0][0], np.zeros(2))
    f.close()


def free_slide(t0, mu=0.1, v0=0.5, n=20, dt=0.04):
    """Clean decelerating free slide followed by contact, which closes the segment."""
    states = []
    for i in range(n):
        v = max(v0 - mu * 9.81 * i * dt, 0.0)
        states.append({"t": t0 + dt * (i + 1), "velocity": np.array([v, 0.0, 0.0]), "contact": False})
    states.append({"t": t0 + dt * (n + 1), "velocity": np.array([0.0, 0.0, 0.0]), "contact": True})
    return states


def test_fixed_does_not_learn_where_adaptive_does(adoption, real_states):
    base = real_states[0][-1]
    adaptive, fixed = AdaptiveRotationCoastFilter(adoption), FixedFrictionRotationFilter(adoption)
    adaptive.reset(), fixed.reset()
    for partial in free_slide(float(base["t"])):
        s = {**base, **partial}
        adaptive.filter(s, np.zeros(2))
        fixed.filter(s, np.zeros(2))
    assert len(adaptive.estimator.segments) >= 1  # the original estimator consumed a segment
    assert fixed.mu_hat == FIXED_EFFECTIVE_MU and fixed.estimator.segments == ()
    adaptive.close(), fixed.close()


def test_outputs_identical_to_adaptive_while_adaptive_mu_is_0p05(adoption, real_states):
    states, commands = real_states
    adaptive, fixed = AdaptiveRotationCoastFilter(adoption), FixedFrictionRotationFilter(adoption)
    adaptive.reset(), fixed.reset()
    compared = 0
    rng = np.random.default_rng(11)
    sequence = list(zip(states, commands)) + [(s, rng.uniform(-0.5, 0.5, size=2))
                                              for s in synthetic_states(states[-1], n=300, seed=5)]
    for s, u in sequence:
        a = adaptive.filter(s, u)
        b = fixed.filter(s, u)
        assert a[1]["mode"] == "learned_coast" and b[1]["mode"] == "fixed_coast_mu_0p05"
        if adaptive.mu_hat == FIXED_EFFECTIVE_MU:
            assert_same_output(a, b)
            assert np.array_equal(adaptive.previous_applied, fixed.previous_applied)
            compared += 1
    assert compared == len(sequence)  # adaptive mu_hat stayed at the lower atom throughout
    adaptive.close(), fixed.close()


# ----------------------------------------------------------------------------- fixed-mu sweep factory
from edgeslide_ext.fixed_friction import (FixedMuRotationFilter, fixed_friction_filter_class,  # noqa: E402
                                          mu_tag, validate_fixed_mu)


@pytest.mark.parametrize("mu,tag", [(0.06, "0p060"), (0.08, "0p080"), (0.1, "0p100"), (0.2, "0p200")])
def test_factory_exact_mu_names_and_no_learning(adoption, real_states, mu, tag):
    cls = fixed_friction_filter_class(mu)
    assert cls is fixed_friction_filter_class(mu)  # cached, one class per declared value
    assert cls.__name__ == f"FixedFrictionRotationFilter_mu{tag}" and mu_tag(mu) == tag
    assert cls.VARIANT_NAME == f"fixed_mu_{tag}_whole_coast_rotation"
    assert issubclass(cls, RotationSafetyFilter) and not issubclass(cls, FixedFrictionRotationFilter)
    f, ref = cls(adoption), FixedFrictionRotationFilter(adoption)
    assert (f.mode, f.oracle, f.research, f.candidate_sha256, f.envelope, f.cap, f.delta, f.parameters, f.config) == (
        ref.mode, ref.oracle, ref.research, ref.candidate_sha256, ref.envelope, ref.cap, ref.delta, ref.parameters,
        ref.config)
    f.reset()
    assert type(f.mu_hat) is float and np.float64(f.mu_hat).tobytes() == np.float64(mu).tobytes()
    states, _ = real_states
    rng = np.random.default_rng(1)
    for s in states + synthetic_states(states[-1], n=150):
        _, info = f.filter(s, rng.uniform(-0.5, 0.5, size=2))
        assert f.mu_hat == mu and info["mu_hat"] == mu and info["mu_post_std"] == 0.0
        assert info["mode"] == f"fixed_coast_mu_{tag}" and info["estimation_enabled"] is False
        assert f.estimator.segments == () and not hasattr(f.estimator, "update")
    f.mu_hat = 0.05
    with pytest.raises(RuntimeError):
        f.filter(states[0], np.zeros(2))
    f.close(), ref.close()


def test_factory_filter_matches_rotation_filter_with_same_declared_mu(adoption, real_states):
    """Only mu changes: equals the plain approved rotation filter with mu_hat set to the same constant."""
    states, commands = real_states
    f = fixed_friction_filter_class(0.08)(adoption)
    plain = RotationSafetyFilter(REPO_ROOT / adoption["candidate"], adoption["candidate_sha256"], approved=True)
    f.reset(), plain.reset()
    plain.mu_hat = 0.08
    for s, u in zip(states, commands):
        assert_same_output(f.filter(s, u), plain.filter(s, u))
    f.close(), plain.close()


@pytest.mark.parametrize("bad", [0, -0.1, float("nan"), float("inf"), True, "0.1", None, np.float32(0.1),
                                 {"mu": 0.1}, 0.0805])
def test_factory_rejects_undeclared_values(bad):
    with pytest.raises((TypeError, ValueError)):
        validate_fixed_mu(bad)
    with pytest.raises((TypeError, ValueError)):
        fixed_friction_filter_class(bad)


def test_factory_base_is_abstract(adoption):
    with pytest.raises(TypeError):
        FixedMuRotationFilter(adoption)
