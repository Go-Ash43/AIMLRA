"""Read-only per-control-step instrumentation of v1 friction-learning safety filters.

Contract (used by the ablation runner):

``instrument(cls)``
    Returns a subclass named ``f"Diagnostic{cls.__name__}"`` with the same
    constructor signature and identical ``filter()``/``reset()`` outputs. Every
    ``filter()`` call appends one diagnostic row to an internal list; ``reset()``
    clears the list (one log per episode). Each construction registers the
    instance so that ``pop_last()`` returns the most recently constructed
    instrumented instance (and clears the registry), or ``None``.

``instance.diagnostic_payload()``
    JSON-serializable dict (finite floats only, ``None`` for missing values)
    with the per-step log, the episode-level estimator summary, and a
    counterfactual ``trailing_segment_at_episode_end`` classification obtained
    by calling ``end_stream()`` on a ``copy.deepcopy`` of the estimator. The live
    estimator is never mutated; the controller never saw that classification.

Capture is strictly read-only: the wrapper calls the parent ``filter()`` first
and only then reads copies of public filter outputs and estimator state
(including private ``_samples``/``_velocity``/``_spin``). The returned command
and ``info`` dict are passed through unchanged (no keys are added). The only
estimator method called on the live object is ``estimate()``, and only when the
filter ``info`` carries no ``friction_estimate`` (``estimate()`` builds a new
dict from the posterior and does not mutate it). Any exception raised inside
the capture is recorded in the row (``diag_error``) and never propagates.

Works for the original adaptive filter (``self.estimator`` is a real
``FrictionEstimator``) and for fixed-friction variants whose ``self.estimator``
has no ``update`` method and empty ``segments``/``rejections``.
"""
from __future__ import annotations

import copy
import functools
import inspect
import math
from collections import Counter
from typing import Any

import numpy as np

SCHEMA = "edgeslide_ext.diagnostics/v1"
MU_FLOOR = 0.05
TRAILING_NOTE = ("Counterfactual bookkeeping only: end_stream() was run on a deep copy of the estimator "
                 "after the episode ended. The controller never saw this classification and the live "
                 "estimator/posterior was not changed.")

_LAST: list[Any] = []


def pop_last():
    """Most recently constructed instrumented filter (registry is cleared), or None."""
    instance = _LAST[-1] if _LAST else None
    _LAST.clear()
    return instance


def _register(instance):
    _LAST.clear()
    _LAST.append(instance)


def clean(value):
    """Recursively convert to JSON-native types; non-finite floats become None."""
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        value = float(value)
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if hasattr(value, "bound") and hasattr(value, "normal"):  # ObjectConstraint-like
        return {"normal": clean(np.asarray(value.normal)), "bound": clean(value.bound)}
    return repr(value)


def _rows(estimator, name):
    rows = getattr(estimator, name, None)
    return list(rows) if isinstance(rows, (list, tuple)) else []


def _samples(estimator):
    samples = getattr(estimator, "_samples", None)
    return list(samples) if isinstance(samples, list) else None


def _estimator_counts(estimator):
    samples = _samples(estimator)
    return {"segments": len(_rows(estimator, "segments")), "rejections": len(_rows(estimator, "rejections")),
            "samples": None if samples is None else len(samples)}


def _segment_row(row, t_detected):
    keys = ("start", "end", "duration", "samples", "end_reason", "fit_samples", "fit_start", "fit_duration",
            "reason", "mu_measurement", "sigma_mu", "r_squared")
    out = {k: copy.deepcopy(row.get(k)) for k in keys}
    if "posterior_after" in row:
        out["posterior_after"] = copy.deepcopy(row["posterior_after"])
    out["detected_at_t"] = t_detected
    return out


def _estimate_fields(estimate):
    keys = ("mu_hat", "posterior_mean", "mu_post_std", "credible_low", "credible_high", "information_gain",
            "segments", "rejected_segments")
    return {f"est_{k}": (estimate or {}).get(k) for k in keys}


def is_live_estimator(estimator):
    return estimator is not None and callable(getattr(estimator, "update", None))


class _DiagnosticMixin:
    """Shared bookkeeping; concrete subclasses are created by instrument()."""

    def _diag_init_log(self):
        self._diag_steps = []
        self._diag_errors = 0

    def _diag_capture(self, state, u_nominal, applied, info, before):
        row: dict[str, Any] = {"step": len(self._diag_steps)}
        try:
            t = float(state["t"])
            row["t"] = t
            contact = state.get("contact")
            row["contact_inferred"] = None if contact is None else bool(contact)
            u = np.asarray(u_nominal, dtype=float).reshape(-1)
            a = np.asarray(applied, dtype=float).reshape(-1)
            row.update(u_nominal_x=float(u[0]), u_nominal_y=float(u[1]),
                       u_applied_x=float(a[0]), u_applied_y=float(a[1]))
            row["mu_hat"] = info.get("mu_hat", getattr(self, "mu_hat", None))
            row["mode"] = info.get("mode")
            estimator = getattr(self, "estimator", None)
            estimate = info.get("friction_estimate")
            if estimate is None and estimator is not None and callable(getattr(estimator, "estimate", None)):
                estimate = estimator.estimate()  # returns new dict; no state change
            row.update(_estimate_fields(estimate))
            after = _estimator_counts(estimator)
            row["accepted_segments"] = after["segments"]
            row["rejected_segments"] = after["rejections"]
            row["new_segments"] = [_segment_row(r, t) for r in _rows(estimator, "segments")[before["segments"]:]]
            row["new_rejections"] = [_segment_row(r, t) for r in _rows(estimator, "rejections")[before["rejections"]:]]
            samples = _samples(estimator)
            row["samples_before"], row["samples_after"] = before["samples"], after["samples"]
            row["sample_appended"] = bool(samples) and float(samples[-1][0]) == t
            row["open_segment_samples"] = None if samples is None else len(samples)
            row["open_segment_duration"] = (float(samples[-1][0] - samples[0][0]) if samples else
                                            (None if samples is None else 0.))
            velocity = getattr(estimator, "_velocity", None)
            spin = getattr(estimator, "_spin", None)
            velocity = None if velocity is None else np.array(velocity, dtype=float, copy=True)
            row["est_filtered_vx"] = None if velocity is None else float(velocity[0])
            row["est_filtered_vy"] = None if velocity is None else float(velocity[1])
            row["est_filtered_speed"] = None if velocity is None else float(np.linalg.norm(velocity))
            row["est_filtered_spin"] = None if spin is None else float(spin)
            for key in ("status", "active", "contact_guard", "gap", "d", "h_before", "frozen_h_before", "bound",
                        "intervened", "feasible_speed_ball", "barrier_state_feasible", "uncontrollable"):
                row[f"filter_{key}"] = copy.deepcopy(info.get(key))
            constraint = info.get("object_constraint")
            row["object_constraint_present"] = constraint is not None
            row["object_constraint_bound"] = None if constraint is None else float(constraint.bound)
        except Exception as error:  # never let diagnostics change control flow
            self._diag_errors += 1
            row["diag_error"] = f"{type(error).__name__}: {error}"
        self._diag_steps.append(clean(row))

    def _diag_trailing(self):
        estimator = getattr(self, "estimator", None)
        base = {"label": "trailing_segment_at_episode_end", "counterfactual": True, "controller_saw": False,
                "note": TRAILING_NOTE}
        if not is_live_estimator(estimator) or not callable(getattr(estimator, "end_stream", None)):
            return {**base, "available": False, "classification": "not_applicable_no_live_estimator", "row": None}
        replica = copy.deepcopy(estimator)
        open_samples = len(_samples(replica) or [])
        n_rejections = len(_rows(replica, "rejections"))
        accepted = replica.end_stream()
        if accepted is not None:
            classification, row = "accepted", _segment_row(accepted, None)
            row["counterfactual_posterior_after"] = row.pop("posterior_after", None)
        elif len(_rows(replica, "rejections")) > n_rejections:
            row = _segment_row(replica.rejections[-1], None)
            classification = f"rejected:{row['reason']}"
        else:
            classification, row = "no_open_segment", None
        return {**base, "available": True, "open_samples": open_samples, "classification": classification,
                "row": row}

    def diagnostic_payload(self):
        """JSON-serializable per-step log and episode summary; live estimator untouched."""
        estimator = getattr(self, "estimator", None)
        steps = list(self._diag_steps)
        segments = [_segment_row(r, None) for r in _rows(estimator, "segments")]
        rejections = [_segment_row(r, None) for r in _rows(estimator, "rejections")]
        for collection, key in ((segments, "new_segments"), (rejections, "new_rejections")):
            detected = [s["t"] for s in steps for _ in s.get(key, [])]
            for row, t in zip(collection, detected):
                row["detected_at_t"] = t
        mu = [s.get("mu_hat") for s in steps if s.get("mu_hat") is not None]
        eligible = [s for s in steps if s.get("sample_appended")]
        estimate = None
        if estimator is not None and callable(getattr(estimator, "estimate", None)):
            try:
                estimate = estimator.estimate()
            except Exception:
                estimate = None
        try:
            trailing = self._diag_trailing()
        except Exception as error:
            trailing = {"label": "trailing_segment_at_episode_end", "counterfactual": True, "available": False,
                        "classification": "error", "error": f"{type(error).__name__}: {error}", "row": None}
        summary = {
            "steps": len(steps),
            "diag_errors": self._diag_errors,
            "live_estimator": is_live_estimator(estimator),
            "estimator_class": None if estimator is None else type(estimator).__name__,
            "filter_mode_attr": getattr(self, "mode", None),
            "info_modes": sorted({s.get("mode") for s in steps if s.get("mode") is not None}),
            "accepted_segments": len(segments),
            "rejected_segments": len(rejections),
            "rejections_by_reason": dict(Counter(r["reason"] for r in rejections)),
            "end_reasons_accepted": dict(Counter(r["end_reason"] for r in segments)),
            "end_reasons_rejected": dict(Counter(r["end_reason"] for r in rejections)),
            "eligible_steps": len(eligible),
            "mu_hat_min": min(mu) if mu else None,
            "mu_hat_max": max(mu) if mu else None,
            "mu_hat_ever_not_floor": any(abs(m - MU_FLOOR) > 1e-12 for m in mu),
            "final_estimate": estimate,
            "first_t": steps[0].get("t") if steps else None,
            "last_t": steps[-1].get("t") if steps else None,
        }
        return clean({"schema": SCHEMA, "filter_class": type(self).__name__,
                      "base_filter_class": getattr(type(self), "_diag_base_name", None),
                      "summary": summary, "segments": segments, "rejections": rejections,
                      "trailing_segment_at_episode_end": trailing, "steps": steps})


def instrument(cls):
    """Return ``Diagnostic<cls>``: same signature/outputs, plus a per-step diagnostic log."""

    def __init__(self, *args, **kwargs):
        self._diag_init_log()
        cls.__init__(self, *args, **kwargs)
        _register(self)

    def reset(self, *args, **kwargs):
        result = cls.reset(self, *args, **kwargs)
        self._diag_init_log()
        return result

    def filter(self, state, u_nominal):
        before = _estimator_counts(getattr(self, "estimator", None))
        applied, info = cls.filter(self, state, u_nominal)
        self._diag_capture(state, u_nominal, applied, info, before)
        return applied, info

    functools.update_wrapper(__init__, cls.__init__)
    __init__.__signature__ = inspect.signature(cls.__init__)
    functools.update_wrapper(reset, cls.reset)
    functools.update_wrapper(filter, cls.filter)
    for f in (__init__, reset, filter):
        del f.__wrapped__
    name = f"Diagnostic{cls.__name__}"
    return type(name, (cls, _DiagnosticMixin), {"__init__": __init__, "reset": reset, "filter": filter,
                                                "__module__": __name__, "__qualname__": name,
                                                "_diag_base_name": cls.__name__,
                                                "__doc__": f"Read-only diagnostic wrapper of {cls.__name__}."})
