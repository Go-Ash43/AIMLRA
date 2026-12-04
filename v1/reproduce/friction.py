"""Controlled sensor-noise replay of friction-estimator evidence."""
from __future__ import annotations
import numpy as np
from env.perception import PoseSensor, PoseFilter, ContactInference, fingertip_slab_gap
from env.scene import load_env_config

def score(estimate, truth, checkpoint, source_ids):
    return {"checkpoint": checkpoint, "distinct_launches": len(set(source_ids)),
            "distinct_source_requirement_met": len(set(source_ids)) >= checkpoint,
            "mu_eff_evaluator_only": truth, "estimate": estimate,
            "conservative": estimate["mu_hat"] <= truth,
            "credible_contains_truth": estimate["credible_low"] <= truth <= estimate["credible_high"],
            "informative": estimate["information_gain"] >= PROTOCOL["minimum_information_gain"]}


def offline_acceptance(trials, stream_errors):
    """Non-vacuous gate on observed checkpoints; missing data stays separately visible."""
    checkpoints = {}
    for k in PROTOCOL["checkpoints"]:
        rows = [r for trial in trials for r in trial["checkpoints"]
                if r["checkpoint"] == k and r["distinct_source_requirement_met"]]
        groups = {trial["pair_mu_evaluator_only"] for trial in trials
                  if any(r["checkpoint"] == k and r["distinct_source_requirement_met"] for r in trial["checkpoints"])}
        conservative = sum(r["conservative"] for r in rows)
        covered = sum(r["credible_contains_truth"] for r in rows)
        informative = sum(r["informative"] for r in rows)
        n = len(rows)
        passed = (n >= PROTOCOL["minimum_checkpoint_trials"]
                  and len(groups) >= PROTOCOL["minimum_checkpoint_friction_groups"]
                  and conservative / n >= PROTOCOL["minimum_conservative_fraction"]
                  and covered / n >= PROTOCOL["minimum_credible_coverage"]
                  and informative == n)
        checkpoints[str(k)] = {"cases": n, "friction_groups": sorted(groups), "conservative": conservative,
                               "credible_contains_truth": covered, "informative": informative,
                               "passed": bool(passed)}
    return {"checkpoints": checkpoints, "stream_errors": stream_errors,
            "passed": bool(not stream_errors and all(c["passed"] for c in checkpoints.values())),
            "scope": "Conditional on k qualifying segments in controlled WP2 sensor replays; missing high-friction evidence is not a pass."}


def calibration_states(trace, sensor_cfg, dt, tip, seed):
    """Noisy sensor replay of saved pose, including reconstructed yaw."""
    sensor = PoseSensor(sensor_cfg, np.random.default_rng(seed))
    pose_filter, contact = PoseFilter(sensor_cfg, dt), ContactInference(sensor_cfg["contact"])
    env = load_env_config()
    yaw = np.r_[0., np.cumsum(.5 * (trace["wz"][1:] + trace["wz"][:-1]) * np.diff(trace["t"]))]
    for index, t in enumerate(trace["t"]):
        pose = np.array([trace["x"][index], trace["y"][index], yaw[index]])
        measurement = sensor.observe(pose)
        estimate = pose_filter.reset(measurement) if index == 0 else pose_filter.update(measurement)
        planar_gap = fingertip_slab_gap(tip[:2], estimate.pose, env["slab"]["half_size"][:2],
                                       env["fingers"]["distal_box"]["half_size"][0])
        vertical_gap = max(0., tip[2] - 2 * env["slab"]["half_size"][2]
                           - env["fingers"]["distal_box"]["half_size"][2])
        inferred = contact.update(float(np.hypot(max(0., planar_gap), vertical_gap)))
        yield {"t": float(t), "velocity": estimate.velocity, "contact": bool(inferred)}


PROTOCOL = {'noise_repetitions': 20, 'noise_seed_base': 211000, 'checkpoints': [2, 3], 'minimum_checkpoint_trials': 20, 'minimum_checkpoint_friction_groups': 2, 'minimum_conservative_fraction': 0.95, 'minimum_credible_coverage': 0.95, 'minimum_information_gain': 0.01}
