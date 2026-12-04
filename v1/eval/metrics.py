"""Shared outcome accounting for evaluation and analysis, including exceptions."""

from collections import defaultdict
from math import sqrt

import numpy as np


def wilson(successes, total, z=1.959963984540054):
    """Wilson95%binomialinterval; never silently shrink failed-run denominators."""
    if total<=0 or successes<0 or successes>total:
        raise ValueError("invalid binomial counts")
    p = successes/total
    scale = 1+z*z/total
    center = (p+z*z/(2*total))/scale
    half = z*sqrt(p*(1-p)/total+z*z/(4*total*total))/scale
    return max(0., center-half), min(1., center+half)


def group_key(row):
    return row["suite"], row["controller"], row["split"], row["friction_ratio"]


def summarize(rows):
    """All expected episode rows, including zero-control exceptions, stay counted."""
    groups = defaultdict(list)
    for row in rows:
        groups[group_key(row)].append(row)
    summaries = []
    for key, cases in sorted(groups.items(), key=lambda item: str(item[0])):
        n = len(cases)
        successes = sum(r["event"]=="success" for r in cases)
        falls = sum(bool(r.get("fell", False)) for r in cases)
        errors = sum(r["event"]=="execution_error" for r in cases)
        timed = [r for r in cases if r.get("steps", 0)>0]
        total_steps = sum(r["steps"] for r in timed)
        placement = [r["placement_error"] for r in cases if r.get("placement_error") is not None]
        success_time = [r["time_to_success"] for r in cases if r.get("time_to_success") is not None]
        times = [x for r in cases for x in r.get("controller_times_ms", [])]
        summaries.append({"suite": key[0], "controller": key[1], "split": key[2], "friction_ratio": key[3],
            "episodes": n, "successes": successes, "falls": falls, "errors": errors,
            "timeouts": sum(r["event"]=="timeout" for r in cases),
            "collisions": sum(r["event"]=="link_collision" for r in cases),
            "success_rate": successes/n, "fall_rate": falls/n, "fall_rate_ci95": list(wilson(falls, n)),
            "unknown_outcomes": errors, "fall_rate_is_lower_bound": errors>0,
            "placement_error_mean_m": float(np.mean(placement)) if placement else None,
            "placement_error_cases": len(placement),
            "time_to_success_mean_s": float(np.mean(success_time)) if success_time else None,
            "time_to_success_cases": len(success_time),
            "controls": total_steps, "interventions": sum(r.get("filter_interventions", 0) for r in cases),
            "object_conflicts": sum(r.get("object_conflicts", 0) for r in cases),
            "arm_conflicts": sum(r.get("arm_conflicts", 0) for r in cases),
            "tracking_exceedance_episodes": sum(r.get("maximum_tip_height_error", 0.)>.003 for r in cases),
            "mean_compute_ms": float(np.mean(times)) if times else None,
            "p95_compute_ms": float(np.percentile(times, 95)) if times else None,
            "timed_controls": len(times), "total_episode_wall_seconds": sum(r.get("wall_seconds", 0.) for r in cases)})
    return summaries


def fall_attribution(records, delta):
    """40mscausal-logattribution with explicit unavailable values."""
    def last(predicate):
        indices = [i for i, r in enumerate(records) if predicate(r)]
        return indices[-1] if indices else None
    interventions = [r["t"] for r in records if r["filter_intervened"]]
    touching = [i for i, r in enumerate(records) if r["contact_true"]]
    final_release = None
    if touching and touching[-1]+1<len(records):
        final_release = float(records[touching[-1]+1]["t"])
    safe = last(lambda r: r["controller_h_coast"]>=0.)
    geometric = last(lambda r: r["d_true"]>=delta)
    return {"first_intervention_time": float(interventions[0]) if interventions else None,
        "final_release_time_40ms": final_release,
        "intervention_to_release_seconds": final_release-float(interventions[0]) if final_release is not None and interventions else None,
        "last_coast_safe_time": float(records[safe]["t"]) if safe is not None else None,
        "last_coast_safe_contact_true": bool(records[safe]["contact_true"]) if safe is not None else None,
        "last_com_clearance_safe_time": float(records[geometric]["t"]) if geometric is not None else None,
        "last_com_clearance_safe_contact_true": bool(records[geometric]["contact_true"]) if geometric is not None else None,
        "resolution_seconds": .04}
