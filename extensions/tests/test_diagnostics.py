"""Diagnostics must be observation-only: identical commands, info and estimator state."""
from __future__ import annotations

import copy
import inspect
import json

import numpy as np
import pytest

import edgeslide_ext  # noqa: F401  (puts the unchanged v1 tree on sys.path)
from edgeslide_ext.diagnostics import instrument, pop_last

from env.core import EdgeSlideCore
from env.episodes import load_frozen
from env.safety import CoastParameters
from eval.run_eval import AdaptiveRotationCoastFilter, load_controller_config
from scripted import ScriptedController

TIMING_KEYS = {"filter_ms"}


@pytest.fixture(scope="module")
def adoption():
    return load_controller_config()


def make_filter(cls, adoption):
    f = cls(adoption)
    f.parameters = CoastParameters(**adoption["controller_coast_parameters"])
    f.reset()
    return f


def estimator_state(estimator):
    return {"posterior": estimator.posterior.copy(), "segments": copy.deepcopy(estimator.segments),
            "rejections": copy.deepcopy(estimator.rejections), "_samples": list(estimator._samples),
            "_last_t": estimator._last_t,
            "_velocity": None if estimator._velocity is None else estimator._velocity.copy(),
            "_spin": estimator._spin}


def assert_same(a, b, path="root"):
    if isinstance(a, dict):
        assert isinstance(b, dict) and set(a) == set(b), path
        for key in a:
            assert_same(a[key], b[key], f"{path}.{key}")
    elif isinstance(a, (list, tuple)):
        assert type(a) is type(b) and len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            assert_same(x, y, f"{path}[{i}]")
    elif isinstance(a, np.ndarray):
        assert isinstance(b, np.ndarray) and a.dtype == b.dtype and np.array_equal(a, b), path
    elif hasattr(a, "bound") and hasattr(a, "normal"):
        assert type(a) is type(b) and np.array_equal(a.normal, b.normal) and a.bound == b.bound, path
    elif isinstance(a, float) and np.isnan(a):
        assert isinstance(b, float) and np.isnan(b), path
    else:
        assert type(a) is type(b) and a == b, f"{path}: {a!r} != {b!r}"


def lockstep(states_and_commands, adoption, step_hook=None):
    plain = make_filter(AdaptiveRotationCoastFilter, adoption)
    diag = make_filter(instrument(AdaptiveRotationCoastFilter), adoption)
    for state, nominal in states_and_commands:
        a1, i1 = plain.filter(state, nominal)
        a2, i2 = diag.filter(state, nominal)
        assert a1.dtype == a2.dtype and np.array_equal(a1, a2)
        assert_same({k: v for k, v in i1.items() if k not in TIMING_KEYS},
                    {k: v for k, v in i2.items() if k not in TIMING_KEYS})
        assert_same(estimator_state(plain.estimator), estimator_state(diag.estimator))
        assert plain.mu_hat == diag.mu_hat
        assert np.array_equal(plain.previous_applied, diag.previous_applied)
        if step_hook:
            step_hook(a2, i2)
    return plain, diag


def check_payload(diag):
    before = estimator_state(diag.estimator)
    payload = diag.diagnostic_payload()
    assert_same(before, estimator_state(diag.estimator))
    text = json.dumps(payload, allow_nan=False)
    assert json.loads(text) == payload
    return payload


def test_contract_shape(adoption):
    cls = instrument(AdaptiveRotationCoastFilter)
    assert cls.__name__ == "DiagnosticAdaptiveRotationCoastFilter"
    assert issubclass(cls, AdaptiveRotationCoastFilter)
    assert inspect.signature(cls) == inspect.signature(AdaptiveRotationCoastFilter)
    pop_last()
    assert pop_last() is None
    first = make_filter(cls, adoption)
    second = make_filter(cls, adoption)
    assert pop_last() is second and pop_last() is None
    del first


def core_stream(adoption, steps=120):
    """Real public states from a frozen eval_id episode driven by the scripted controller + live filter."""
    core = EdgeSlideCore()
    episode = sorted(load_frozen("eval_id"), key=lambda e: e["seed"])[0]
    state = core.reset(episode=episode)
    policy = ScriptedController()
    policy.reset(episode["controller_seed"])
    driver = make_filter(AdaptiveRotationCoastFilter, adoption)
    out = []
    for _ in range(steps):
        raw = policy.act(state)
        nominal = core.limit_command(raw)
        applied, info = driver.filter(state, nominal)
        out.append((copy.deepcopy(state), nominal.copy()))
        tr = core.step(raw, u_applied=applied, object_constraint=info["object_constraint"], mu_hat=info["mu_hat"],
                       mu_post_std=info["mu_post_std"], controller_id="N2", plan_ms=0.)
        state = tr.state
        if tr.terminated or tr.truncated:
            break
    return out


def test_core_episode_bitwise_identical(adoption):
    stream = core_stream(adoption)
    plain, diag = lockstep(stream, adoption)
    payload = check_payload(diag)
    assert len(payload["steps"]) == len(stream)
    assert payload["summary"]["diag_errors"] == 0
    assert payload["summary"]["rejected_segments"] == len(plain.estimator.rejections)
    # A second reset clears the log but keeps identical behaviour.
    diag.reset()
    assert diag.diagnostic_payload()["steps"] == []


def synthetic_stream(template):
    """Public states: one long decelerating slide (accepted), one short slide (rejected), one open slide."""
    dt, t, rows = .04, 0., []

    def add(speed, contact):
        nonlocal t
        state = {k: (np.array(v, copy=True) if isinstance(v, np.ndarray) else v) for k, v in template.items()}
        state["t"], state["contact"] = t, contact
        state["velocity"] = np.array([speed, 0., 0.])
        state["tip_pos"] = template["tip_pos"] - np.array([.3, 0., 0.])  # far from slab: no contact guard
        rows.append((state, np.array([0., 0.])))
        t += dt

    for _ in range(3):
        add(0., True)
    speed = .5
    while speed > .07:                        # mu=0.1 Coulomb deceleration, ~0.45 s eligible
        add(speed, False)
        speed -= .1 * 9.81 * dt
    for _ in range(3):
        add(0., True)
    speed = .3
    while speed > .07:                        # mu=0.6: too short after the 0.12 s transient
        add(speed, False)
        speed -= .6 * 9.81 * dt
    for _ in range(2):
        add(0., True)
    for _ in range(4):                        # still open when the stream stops
        add(.3, False)
    return rows


def test_synthetic_accepted_rejected_and_trailing(adoption):
    core = EdgeSlideCore()
    template = core.reset(episode=sorted(load_frozen("eval_id"), key=lambda e: e["seed"])[0])
    plain, diag = lockstep(synthetic_stream(template), adoption)
    assert len(plain.estimator.segments) == 1
    assert any(r["reason"] == "insufficient_duration_or_samples" for r in plain.estimator.rejections)
    payload = check_payload(diag)
    summary = payload["summary"]
    assert summary["accepted_segments"] == 1 and summary["rejected_segments"] == len(plain.estimator.rejections)
    assert summary["rejections_by_reason"]["insufficient_duration_or_samples"] >= 1
    new_segments = [r for s in payload["steps"] for r in s["new_segments"]]
    new_rejections = [r for s in payload["steps"] for r in s["new_rejections"]]
    assert len(new_segments) == 1 and new_segments[0]["mu_measurement"] is not None
    assert new_segments[0]["end_reason"] == "contact" and new_segments[0]["fit_duration"] > .2
    assert len(new_rejections) == len(plain.estimator.rejections)
    assert all(r["detected_at_t"] is not None for r in payload["segments"] + payload["rejections"])
    assert sum(s["sample_appended"] for s in payload["steps"]) == summary["eligible_steps"] > 0
    assert payload["steps"][-1]["open_segment_samples"] == 4
    trailing = payload["trailing_segment_at_episode_end"]
    assert trailing["counterfactual"] is True and trailing["controller_saw"] is False
    assert trailing["open_samples"] == 4
    assert trailing["classification"] == "rejected:insufficient_duration_or_samples"
    assert trailing["row"]["end_reason"] == "end_of_stream"
    # Live estimator still has its open segment and was not finalized.
    assert len(diag.estimator._samples) == 4
    assert len(diag.estimator.rejections) == len(plain.estimator.rejections)


class _Disabled:
    """Mimics a fixed-friction variant's estimator: no update(), empty bookkeeping."""

    def __init__(self):
        self.segments, self.rejections = [], []

    def reset(self):
        pass

    def estimate(self):
        return {"mu_hat": .05, "mu_post_std": 0., "posterior_mean": .05, "credible_low": .05,
                "credible_high": .05, "segments": 0, "rejected_segments": 0, "information_gain": 0.}


class _FixedFilter(AdaptiveRotationCoastFilter):
    def __init__(self, adoption):
        super().__init__(adoption)
        self.estimator = _Disabled()

    def reset(self):
        super(AdaptiveRotationCoastFilter, self).reset()
        self.mu_hat = .05

    def filter(self, state, u_nominal):
        applied, info = super(AdaptiveRotationCoastFilter, self).filter(state, u_nominal)
        info.update(mode="fixed_coast_mu_0p05")
        return applied, info


def _fixed_classes():
    classes = [_FixedFilter]
    try:  # the ablation variant, when present in this package
        from edgeslide_ext.fixed_friction import FixedFrictionRotationFilter
        classes.append(FixedFrictionRotationFilter)
    except ImportError:
        pass
    return classes


@pytest.mark.parametrize("fixed_cls", _fixed_classes(), ids=lambda c: c.__name__)
def test_fixed_variant_payload(adoption, fixed_cls):
    stream = core_stream(adoption, steps=40)
    plain, diag = make_filter(fixed_cls, adoption), make_filter(instrument(fixed_cls), adoption)
    for state, nominal in stream:
        a1, i1 = plain.filter(state, nominal)
        a2, i2 = diag.filter(state, nominal)
        assert np.array_equal(a1, a2)
        assert_same({k: v for k, v in i1.items() if k not in TIMING_KEYS},
                    {k: v for k, v in i2.items() if k not in TIMING_KEYS})
    payload = diag.diagnostic_payload()
    json.dumps(payload, allow_nan=False)
    assert payload["summary"]["live_estimator"] is False
    assert payload["summary"]["info_modes"] == ["fixed_coast_mu_0p05"]
    assert payload["summary"]["diag_errors"] == 0
    assert payload["trailing_segment_at_episode_end"]["available"] is False
    assert all(s["mu_hat"] == .05 and s["sample_appended"] is False for s in payload["steps"])


def test_label_rules():
    from edgeslide_ext.diag_analysis import label
    base = {"band_lo": .03, "band_hi": .05, "W_A": 0., "W_S": 0., "W_G": 0., "W_P": .1}
    assert label("success", base) == "success"
    assert label("timeout", {**base, "final_overhang": .06}) == "timeout_beyond_band"
    assert label("timeout", {**base, "final_overhang": .04}) == "timeout_in_band_not_held"
    assert label("timeout", {**base, "final_overhang": .02, "W_A": .6, "W_G": .02, "W_S": .6}) == \
        "timeout_short_filter_capped_approach"
    assert label("timeout", {**base, "final_overhang": .02, "W_S": .6}) == "timeout_short_separated_no_authority"
    assert label("timeout", {**base, "final_overhang": .02, "W_P": 0.}) == "timeout_short_proposal_not_advancing"
    assert label("timeout", {**base, "final_overhang": .02}) == "timeout_short_other"
