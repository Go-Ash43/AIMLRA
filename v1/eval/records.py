"""Numeric trajectory serialization and episode-level outcome accounting."""

from pathlib import Path
import numpy as np
from env.perception import fingertip_slab_gap

def episode_metrics(records, event, env_config, separation_gap=.002):
    """Retain all falls plus nonvacuous actual touching/separation denominators."""
    if not records:
        raise ValueError("episode requires saved controls")
    ever_touch = False
    separated = False
    separation_time = None
    native_release = 0
    for r in records:
        touching = bool(r["contact_true"])
        gap = fingertip_slab_gap(r["tip_pos"][:2], r["slab_pose_true"], env_config["slab"]["half_size"][:2],
                                 env_config["fingers"]["distal_box"]["half_size"][0])
        if ever_touch and not touching and gap > separation_gap:
            if not separated:
                separation_time = float(r["t"])
            separated = True
        native_release += r["event"] == "release"
        ever_touch |= touching
    times = np.array([r["plan_ms"] for r in records])
    return {"event": event, "steps": len(records), "success": event == "success", "fell": event == "fall",
            "ever_true_touch": bool(ever_touch), "separated_after_touch": bool(separated),
            "first_separation_time": separation_time, "native_release_events": int(native_release),
            "post_touch_fall": bool(event == "fall" and ever_touch),
            "post_separation_fall": bool(event == "fall" and separated),
            "time_to_success": float(records[-1]["t"]) if event == "success" else None,
            "final_overhang": float(records[-1]["overhang_true"]),
            "true_contact_fraction": float(np.mean([r["contact_true"] for r in records])),
            "mean_plan_ms": float(np.mean(times)), "p95_plan_ms": float(np.percentile(times, 95)),
            "maximum_tip_speed": float(max(np.linalg.norm(r["tip_vel"][:2]) for r in records)),
            "maximum_slab_speed": float(max(np.linalg.norm(r["slab_vel_true"][:2]) for r in records)),
            "maximum_tip_height_error": float(max(abs(r["tip_pos"][2] - env_config["tip"]["height"]) for r in records)),
            "minimum_link_clearance": float(min(r["min_link_clearance"] for r in records)),
            "filter_interventions": int(sum(bool(r["filter_intervened"]) for r in records)),
            "object_conflicts": int(sum(r["qp_slack_obj"] > env_config["task"]["reward"]["slack_flag_threshold"] for r in records)),
            "max_object_slack": float(max(r["qp_slack_obj"] for r in records)),
            "max_arm_slack": float(max(r["qp_slack_arm"] for r in records))}


def save_records(path: Path, records: list[dict]) -> None:
    """Persist every core schema field with no pickle-dependent object arrays."""
    arrays = {}
    for key in records[0]:
        values = [r[key] if r[key] is not None else np.nan for r in records]
        array = np.asarray(values)
        if array.dtype.kind == "O":
            raise ValueError(f"object array is not allowed: {key}")
        arrays[key] = array
    np.savez_compressed(path, **arrays)


PUBLIC_FIELDS = ("pose", "velocity", "tip_pos", "tip_vel", "q", "overhang", "cabinet_height",
                 "d", "min_link_clearance", "slack_flag", "band_target")

def public_record(state):
    """Log exactly the public pre-command inputs, separately from evaluator truth."""
    return {**{f"observation_{key}": np.asarray(state[key]).copy() for key in PUBLIC_FIELDS},
            "observation_t": float(state["t"]),
            "observation_contact": -1 if state["contact"] is None else int(state["contact"])}


