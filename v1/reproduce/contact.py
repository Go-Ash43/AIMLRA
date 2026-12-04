"""Independent contact-label and delayed-force validation."""
from __future__ import annotations
import contextlib
from typing import Iterator
import mujoco
import numpy as np
from env.contacts import classify_contacts, step_with_checks
from env.core import EdgeSlideCore
def endpoint_indices(case: dict, dt: float, count: int) -> np.ndarray:
    """Require every original endpoint plus its delayed measurement; never trim."""
    times = np.asarray(case["all_time"], dtype=float)
    targets = np.asarray(case["source_time"], dtype=float)
    n = len(times)
    if (times.ndim != 1 or n < 4 or not np.all(np.isfinite(times))
            or not np.allclose(np.diff(times), dt, rtol=0, atol=1e-9)):
        raise ValueError("invalid physics cadence")
    if targets.shape != (count,) or not np.all(np.isfinite(targets)) or np.any(np.diff(targets) <= 0):
        raise ValueError("all declared endpoints required in order")
    indices = np.array([int(np.argmin(np.abs(times - t))) for t in targets])
    if (len(set(indices)) != count or not np.allclose(times[indices], targets, rtol=0, atol=1e-9)
            or np.any(indices < 2) or np.any(indices + 1 >= n)):
        raise ValueError("missing source history or latency tail; no endpoint may be dropped")
    for name in ("all_truth", "all_evidence", "interval_force", "tip"):
        if len(case[name]) != n:
            raise ValueError(f"misaligned array {name}")
    evidence = np.asarray(case["all_evidence"])
    force = np.asarray(case["interval_force"])
    if (not np.all(np.isfinite(evidence[indices])) or not np.all(np.isfinite(evidence[indices + 1]))
            or not np.all(np.isfinite(force[indices + 1])) or np.any(force[indices + 1] < 0)
            or np.asarray(case["tip"]).shape != (n, 3) or not np.all(np.isfinite(case["tip"]))):
        raise ValueError("invalid detector inputs or force truth")
    if "force_source_time" in case:
        if (not np.allclose(case["force_source_time"][indices + 1], targets, rtol=0, atol=1e-9)
                or not np.allclose(case["force_available_time"][indices + 1], targets + dt, rtol=0, atol=1e-9)):
            raise ValueError("force source/availability mismatch")
    if "truth" in case and not np.array_equal(case["truth"], case["all_truth"][indices]):
        raise ValueError("source geometric labels disagree")
    return indices


def confusion(prediction: np.ndarray, truth: np.ndarray) -> dict:
    """Count both classes explicitly; an all-negative case cannot pass by itself."""
    p, y = np.asarray(prediction, dtype=bool), np.asarray(truth, dtype=bool)
    if p.ndim != 1 or p.shape != y.shape or not len(y):
        raise ValueError("nonempty matching label vectors required")
    tp, tn = int(np.sum(p & y)), int(np.sum(~p & ~y))
    return {"n": len(y), "tp": tp, "tn": tn, "fp": int(np.sum(p & ~y)),
            "fn": int(np.sum(~p & y)), "accuracy": (tp + tn) / len(y),
            "both_classes": bool(np.any(y) and np.any(~y))}


def score(cases: list[dict], predictions: list[np.ndarray], design: dict, target: str,
          force_threshold: float | None = None) -> dict:
    """Report source-aligned target metrics without substituting one target for another."""
    if len(cases) != len(predictions) or not cases:
        raise ValueError("one prediction vector per case required")
    rows = []
    threshold = design["force_truth_newtons"] if force_threshold is None else force_threshold
    if target not in ("force", "geometric"):
        raise ValueError("unknown truth definition")
    for case, prediction in zip(cases, predictions):
        k = endpoint_indices(case, design["timestep"], design["endpoints"])
        truth = case["all_truth"][k] if target == "geometric" else case["interval_force"][k + 1] > threshold
        row = {"seed": case["seed"], **confusion(prediction, truth)}
        row["passed"] = row["both_classes"] and row["accuracy"] > design["accuracy_min"]
        rows.append(row)
    totals = {key: sum(r[key] for r in rows) for key in ("n", "tp", "tn", "fp", "fn")}
    return {"target": target, "force_threshold_newtons": threshold if target == "force" else None,
            "cases": rows, "totals": totals,
            "pooled_accuracy": (totals["tp"] + totals["tn"]) / totals["n"],
            "minimum_accuracy": min(r["accuracy"] for r in rows),
            "passed": all(r["passed"] for r in rows)}


def fingertip_force(model, data, ids) -> float:
    """Evaluator-only summed translational magnitude, excluding contact torque."""
    total = 0.0
    force = np.zeros(6)
    for index, contact in enumerate(classify_contacts(model, data, ids)):
        if contact.kind == "finger_slab":
            mujoco.mj_contactForce(model, data, index, force)
            total += float(np.linalg.norm(force[:3]))
    if not np.isfinite(total):
        raise ValueError("non-finite force truth")
    return total


class DualAuditCore(EdgeSlideCore):
    """Record synchronized geometry and prior interval load without changing runtime."""

    def __init__(self):
        self.samples = []
        self.force_record = (np.nan, np.nan, np.nan)
        super().__init__()

    @contextlib.contextmanager
    def capture_forces(self) -> Iterator[None]:
        """Scope instrumentation to this core; restore mj_step even on failure."""
        original = mujoco.mj_step

        def measured(model, data, *args, **kwargs):
            if args or kwargs:
                raise ValueError("force recorder requires single-step calls")
            source = float(data.time)
            result = original(model, data)
            if model is getattr(self, "model", None) and data is self.data:
                self.force_record = (source, float(data.time), fingertip_force(model, data, self.ids))
            return result

        mujoco.mj_step = measured
        try:
            yield
        finally:
            mujoco.mj_step = original

    def _measure(self, data, advance=True):
        super()._measure(data, advance)
        self.samples.append({"all_time": float(data.time), "all_truth": self.true_info()["contact"],
                             "all_evidence": np.nan if self._contact is None else self._contact.evidence,
                             "tip": data.site_xpos[self.ids.tip_site].copy(),
                             "force_source_time": self.force_record[0],
                             "force_available_time": self.force_record[1],
                             "interval_force": self.force_record[2]})


class AuditCore(DualAuditCore):
    """Retain public observation histories and evaluator labels in separate arrays."""

    def _measure(self, data, advance=True):
        applied = data.ctrl[self.ids.arm_actuator_ids].copy()
        super()._measure(data, advance)
        measurement = self._contact
        self.samples[-1].update(
            q=data.qpos[self.ids.arm_qpos_adr].copy(),
            qvel=data.qvel[self.ids.arm_dof_adr].copy(),
            fingers=data.qpos[self.ids.finger_qpos_adr].copy(),
            applied_control=applied,
            estimated_pose=self.estimator.estimate().pose.copy(),
            all_runtime_prediction=False if measurement is None else measurement.contact,
            measurement_source_time=np.nan if measurement is None else measurement.source_time)


def predict(evidence: np.ndarray, tip: np.ndarray, dt: float, threshold: float,
            lower: float, upper: float, hold: int, acceleration_offset: int = 0) -> np.ndarray:
    """At k+1 report source k, using no force or object truth, including unloaded intervals."""
    n = len(evidence)-1
    index = np.arange(n)
    if acceleration_offset not in (0, 1):
        raise ValueError("acceleration cannot use encoders after the declared availability time")
    x = tip[:, 0]
    aindex = index+acceleration_offset
    acceleration = (x[aindex]-2*x[np.maximum(aindex-1, 0)]+x[np.maximum(aindex-2, 0)])/dt**2
    event = np.nan_to_num(evidence, nan=0.0) > threshold
    previous = np.zeros(n, dtype=bool)
    for lag in range(1, hold+1):
        valid = index+1-lag >= 0
        previous |= valid & event[np.maximum(index+1-lag, 0)]
    return event[1:] | (previous & (acceleration >= lower) & (acceleration <= upper))


