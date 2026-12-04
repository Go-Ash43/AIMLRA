"""Matched B3 vs N3 outcome-transition attribution (descriptive evidence, not causal claims).

Usage::

    python -m edgeslide_ext.attribution --a RUN_B3 --b RUN_N3 [--a-label B3] [--b-label N3]
        [--validate-a ppo] [--figure-max-cases 15] --output OUT_DIR

Cases are matched on (family, split, scene seed, training seed) from each run's declared manifest
(``edgeslide_ext.matched``). Every matched pair gets a transition class (direction a -> b):

* ``fall_introduced``  fall under b, not under a
* ``fall_prevented``   fall under a, not under b
* ``success_lost``     success under a, not under b (and not a fall_introduced case)
* ``success_gained``   success under b, not under a (and not a fall_prevented case)
* ``other_change`` / ``unchanged``

A pair can carry more than one flag (e.g. success -> fall is success_lost and fall_introduced);
``transition_class`` gives the primary class with falls first. For changed pairs the per-control npz
files are compared: first step at which the applied commands differ between a and b, first step at
which the true slab pose differs, and each side's first filter modification (u_applied differs from
u_rate_limited by more than 1e-12, v1's intervention tolerance). Fall cases add the fall-side row's
``fall_attribution`` fields, filter status / contact-guard history before the fall, separation time,
and final yaw / overhang / speed. All labels describe observed sequences in simulation, not causes.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from edgeslide_ext.matched import (TOTAL_LABEL, _split_order, load_run, paired_rows, write_csv, write_json)

INTERVENTION_TOL = 1e-12
PRE_FALL_WINDOW_S = 1.0
FALL_ATTRIBUTION_FIELDS = ("first_intervention_time", "final_release_time_40ms", "intervention_to_release_seconds",
                           "last_coast_safe_time", "last_coast_safe_contact_true", "last_com_clearance_safe_time",
                           "last_com_clearance_safe_contact_true")
CLASSES = ("fall_introduced", "fall_prevented", "success_lost", "success_gained", "other_change", "unchanged")
INTERPRETATION = ("Descriptive per-episode evidence from matched simulations of the same scene, policy and "
                  "perception seed. Times are 40 ms control-record times. Sequences are observed orderings of "
                  "logged events; they do not establish why an outcome changed.")


def transition_class(case: dict) -> str:
    if case["fall_introduced"]:
        return "fall_introduced"
    if case["fall_prevented"]:
        return "fall_prevented"
    if case["success_lost"]:
        return "success_lost"
    if case["success_gained"]:
        return "success_gained"
    return "other_change" if case["outcome_changed"] else "unchanged"


# ------------------------------------------------------------------------------------ npz evidence


def load_npz(run_dir, case_id):
    if not case_id:
        return None
    path = Path(run_dir) / f"{case_id}.npz"
    if not path.is_file():
        return None
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def first_difference(x, y):
    """First index (within the common prefix) where two per-control arrays differ exactly, else None."""
    if x is None or y is None:
        return None
    n = min(len(x), len(y))
    if n == 0:
        return None
    xa, ya = np.asarray(x[:n]), np.asarray(y[:n])
    diff = xa != ya
    if diff.ndim > 1:
        diff = diff.reshape(n, -1).any(axis=1)
    idx = np.flatnonzero(diff)
    return int(idx[0]) if idx.size else None


def first_filter_modification(arr) -> int | None:
    if arr is None or "u_applied" not in arr or "u_rate_limited" not in arr:
        return None
    gap = np.max(np.abs(np.asarray(arr["u_applied"]) - np.asarray(arr["u_rate_limited"])), axis=1)
    idx = np.flatnonzero(gap > INTERVENTION_TOL)
    return int(idx[0]) if idx.size else None


def _t(arr, i):
    return None if i is None or arr is None else float(arr["t"][i])


def side_summary(arr, row, prefix):
    """Endpoint and history descriptors for one side of a pair."""
    out = {}
    if arr is None:
        out[f"{prefix}_npz"] = False
        return out
    out[f"{prefix}_npz"] = True
    t = np.asarray(arr["t"], dtype=float)
    out[f"{prefix}_end_time_s"] = float(t[-1])
    out[f"{prefix}_controls"] = int(len(t))
    if "slab_pose_true" in arr:
        out[f"{prefix}_final_yaw_deg"] = float(np.degrees(arr["slab_pose_true"][-1, 2]))
        out[f"{prefix}_max_abs_yaw_deg"] = float(np.degrees(np.max(np.abs(arr["slab_pose_true"][:, 2]))))
    if "overhang_true" in arr:
        out[f"{prefix}_final_overhang_mm"] = 1000.0 * float(arr["overhang_true"][-1])
        out[f"{prefix}_max_overhang_mm"] = 1000.0 * float(np.max(arr["overhang_true"]))
    if "slab_vel_true" in arr:
        speed = np.linalg.norm(np.asarray(arr["slab_vel_true"])[:, :2], axis=1)
        out[f"{prefix}_final_slab_speed_mps"] = float(speed[-1])
        out[f"{prefix}_max_slab_speed_mps"] = float(speed.max())
    i = first_filter_modification(arr)
    out[f"{prefix}_first_filter_modification_time_s"] = _t(arr, i)
    if "u_applied" in arr and "u_rate_limited" in arr:
        gap = np.max(np.abs(arr["u_applied"] - arr["u_rate_limited"]), axis=1)
        out[f"{prefix}_filter_modified_controls"] = int(np.count_nonzero(gap > INTERVENTION_TOL))
    if "mu_hat" in arr:
        out[f"{prefix}_final_mu_hat"] = float(arr["mu_hat"][-1])
    if row is not None:
        out[f"{prefix}_first_separation_time_s"] = row.get("first_separation_time")
    return out


def filter_history(arr, prefix, window_s=PRE_FALL_WINDOW_S):
    """Filter status / activity / contact-guard counts over the episode and the final window before its end."""
    out = {}
    if arr is None or "filter_status" not in arr:
        return out
    t = np.asarray(arr["t"], dtype=float)
    status = np.asarray(arr["filter_status"]).astype(str)
    active = np.asarray(arr.get("filter_active", np.zeros(len(t), bool)), dtype=bool)
    guard = np.asarray(arr.get("filter_contact_guard", np.zeros(len(t), bool)), dtype=bool)
    late = t >= t[-1] - window_s + 1e-9
    out[f"{prefix}_filter_status_counts"] = dict(sorted(Counter(status.tolist()).items()))
    out[f"{prefix}_filter_status_counts_last_{window_s:g}s"] = dict(sorted(Counter(status[late].tolist()).items()))
    out[f"{prefix}_filter_active_fraction"] = float(active.mean())
    out[f"{prefix}_filter_active_fraction_last_{window_s:g}s"] = float(active[late].mean())
    out[f"{prefix}_contact_guard_controls"] = int(guard.sum())
    out[f"{prefix}_contact_guard_controls_last_{window_s:g}s"] = int(guard[late].sum())
    out[f"{prefix}_last5_filter_status"] = "|".join(status[-5:].tolist())
    if "contact_true" in arr:
        contact = np.asarray(arr["contact_true"], dtype=bool)
        idx = np.flatnonzero(contact)
        out[f"{prefix}_last_true_contact_time_s"] = float(t[idx[-1]]) if idx.size else None
    return out


def observed_sequence(ev: dict, a_label: str, b_label: str, fall_side: str | None) -> str:
    """Time-ordered list of logged events; descriptive only."""
    events = []

    def add(name, value):
        if value is not None:
            events.append((float(value), name))

    add(f"{a_label}/{b_label} applied commands first differ", ev.get("first_command_divergence_time_s"))
    add("true slab pose first differs", ev.get("first_state_divergence_time_s"))
    add(f"{b_label} filter first modifies command", ev.get("b_first_filter_modification_time_s"))
    add(f"{a_label} filter first modifies command", ev.get("a_first_filter_modification_time_s"))
    if fall_side:
        label = a_label if fall_side == "a" else b_label
        add(f"{label} first separation", ev.get(f"{fall_side}_first_separation_time_s"))
        add(f"{label} final release (40 ms)", ev.get("fall_final_release_time_40ms"))
        add(f"{label} last coast-safe record", ev.get("fall_last_coast_safe_time"))
        add(f"{label} last COM-clearance-safe record", ev.get("fall_last_com_clearance_safe_time"))
        add(f"{label} fall recorded", ev.get(f"{fall_side}_end_time_s"))
    events.sort()
    return "; ".join(f"t={t:.2f}s {name}" for t, name in events)


def pair_evidence(case: dict, a_dir, b_dir, row_a, row_b, a_label, b_label) -> dict:
    arr_a = load_npz(a_dir, case.get("case_id_a"))
    arr_b = load_npz(b_dir, case.get("case_id_b"))
    ev = {}
    i = first_difference(arr_a["u_applied"] if arr_a else None, arr_b["u_applied"] if arr_b else None)
    ev["first_command_divergence_step"] = i
    ev["first_command_divergence_time_s"] = _t(arr_a, i)
    if arr_a is not None and arr_b is not None and i is None:
        ev["command_divergence_note"] = ("identical over common prefix" if len(arr_a["t"]) == len(arr_b["t"])
                                         else "identical over common prefix; lengths differ")
    j = first_difference(arr_a["slab_pose_true"] if arr_a else None, arr_b["slab_pose_true"] if arr_b else None)
    ev["first_state_divergence_step"] = j
    ev["first_state_divergence_time_s"] = _t(arr_a, j)
    ev.update(side_summary(arr_a, row_a, "a"))
    ev.update(side_summary(arr_b, row_b, "b"))
    fall_side = "b" if case["fall_introduced"] else "a" if case["fall_prevented"] else None
    ev["fall_side"] = {"a": a_label, "b": b_label}.get(fall_side)
    if fall_side:
        row = row_b if fall_side == "b" else row_a
        fa = (row or {}).get("fall_attribution") or {}
        for key in FALL_ATTRIBUTION_FIELDS:
            ev[f"fall_{key}"] = fa.get(key)
        ev.update(filter_history(arr_b if fall_side == "b" else arr_a, "fall_side"))
        other = arr_a if fall_side == "b" else arr_b
        ev.update(filter_history(other, "nonfall_side"))
    ev["observed_sequence"] = observed_sequence(ev, a_label, b_label, fall_side)
    return ev, arr_a, arr_b


# ----------------------------------------------------------------------------------------- tables


def attribute(a_src, b_src):
    if set(a_src.declared) != set(b_src.declared):
        raise ValueError("attribution requires identical declared matched cohorts")
    cases = paired_rows(a_src, b_src, f"{a_src.label}->{b_src.label}")
    per_case, arrays = [], {}
    a_dir, b_dir = a_src.meta.get("path"), b_src.meta.get("path")
    for case in cases:
        key = (case["family"], case["split_raw"], case["seed"], case["training_seed"])
        row = dict(case)
        row["transition_class"] = transition_class(case)
        if case["outcome_changed"]:
            ev, arr_a, arr_b = pair_evidence(case, a_dir, b_dir, a_src.row(key), b_src.row(key),
                                             a_src.label, b_src.label)
            row.update(ev)
            if row["transition_class"] in ("fall_introduced", "fall_prevented"):
                arrays[case.get("case_id_b") or case.get("case_id_a")] = (row, arr_a, arr_b)
        per_case.append(row)
    return per_case, arrays


def _median(values):
    values = [v for v in values if v is not None]
    return float(np.median(values)) if values else None


def summary_rows(per_case):
    out = []
    seeds = sorted({c["training_seed"] for c in per_case}, key=lambda s: (s is None, s))
    for seed in seeds:
        sub = [c for c in per_case if c["training_seed"] == seed]
        splits = sorted({c["split"] for c in sub}, key=_split_order) + [TOTAL_LABEL]
        for split in splits:
            cs = sub if split == TOTAL_LABEL else [c for c in sub if c["split"] == split]
            row = {"family": cs[0]["family"], "training_seed": seed, "split": split, "n_declared": len(cs),
                   "a_label": cs[0]["a_label"], "b_label": cs[0]["b_label"]}
            for flag in ("fall_introduced", "fall_prevented", "success_lost", "success_gained"):
                row[f"{flag}_flags"] = sum(bool(c[flag]) for c in cs)
            counts = Counter(c["transition_class"] for c in cs)
            for cls in CLASSES:
                row[f"class_{cls}"] = counts[cls]
            intro = [c for c in cs if c["transition_class"] == "fall_introduced"]
            row["fall_introduced_case_ids"] = [c["case_id_b"] for c in intro]
            row["fall_prevented_case_ids"] = [c["case_id_a"] for c in cs if c["transition_class"] == "fall_prevented"]
            row["fall_introduced_median_first_command_divergence_s"] = _median(
                [c.get("first_command_divergence_time_s") for c in intro])
            row["fall_introduced_median_fall_time_s"] = _median([c.get("b_end_time_s") for c in intro])
            row["fall_introduced_with_b_filter_modification_before_fall"] = sum(
                c.get("b_first_filter_modification_time_s") is not None for c in intro)
            out.append(row)
    return out


# ----------------------------------------------------------------------------------------- figure


def group_figures(arrays, output, a_label, b_label, max_cases=15):
    """Plot every introduced fall per policy if that plotted cohort has fewer than max_cases cases."""
    intro = [(k, v) for k, v in arrays.items() if v[0]["transition_class"] == "fall_introduced"]
    if not intro or len(intro) >= max_cases:
        return []
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"a": "#6a4ce2", "b": "#257de0"}
    written = []
    for seed in sorted({v[0]["training_seed"] for _, v in intro}, key=str):
        group = [(k, v) for k, v in intro if v[0]["training_seed"] == seed]
        fig, axes = plt.subplots(len(group), 3, figsize=(10.5, 2.1 * len(group) + 0.9), squeeze=False)
        for r, (case_id, (row, arr_a, arr_b)) in enumerate(group):
            for side, arr, lab in (("a", arr_a, a_label), ("b", arr_b, b_label)):
                if arr is None:
                    continue
                t = arr["t"]
                axes[r, 0].plot(t, 1000 * arr["overhang_true"], color=colors[side], lw=1.4, label=lab)
                axes[r, 1].plot(t, np.linalg.norm(arr["slab_vel_true"][:, :2], axis=1), color=colors[side], lw=1.4)
                axes[r, 2].plot(t, np.degrees(arr["slab_pose_true"][:, 2]), color=colors[side], lw=1.4)
            for ax in axes[r]:
                for name, value, ls in (("cmd diverge", row.get("first_command_divergence_time_s"), ":"),
                                        ("last coast-safe", row.get("fall_last_coast_safe_time"), "--")):
                    if value is not None:
                        ax.axvline(value, color="#666666", lw=0.9, ls=ls)
                ax.spines[["top", "right"]].set_visible(False)
            axes[r, 0].axhline(40, color="#bbbbbb", lw=0.8)
            axes[r, 0].set_ylabel(f"{row['split']} {row['seed']}\noverhang (mm)", fontsize=8.5)
            axes[r, 1].set_ylabel("slab speed (m/s)", fontsize=8.5)
            axes[r, 2].set_ylabel("yaw (deg)", fontsize=8.5)
        for ax in axes[-1]:
            ax.set_xlabel("time (s)")
        axes[0, 0].legend(frameon=False, fontsize=8)
        fig.suptitle(f"Fall under {b_label} but not {a_label}, PPO seed {seed} (observed trajectories; "
                     "dotted = commands first differ, dashed = last coast-safe record)", x=0.01, ha="left",
                     fontsize=9.5)
        fig.tight_layout(rect=(0, 0, 1, 0.96))
        path = Path(output) / f"fall_introduced_seed_{seed}.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        written.append(str(path))
    return written


# ------------------------------------------------------------------------------------------- CLI


def reference_check(run_dir, family="ppo"):
    """Fresh run vs preserved v1 reference with the original differences/array_digest rules."""
    from edgeslide_ext.compare import validate_reference
    result = validate_reference(run_dir, family)
    failed = [c for c in result["per_case"] if not c["passed"]]
    return {k: v for k, v in result.items() if k != "per_case"} | {
        "failed_cases": [{"case_id": c["case_id"], "row_differences": c["row_differences"][:10],
                          "trajectory_differences": c["trajectory_differences"][:10]} for c in failed]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--a", required=True, help="run dir a (e.g. B3)")
    parser.add_argument("--b", required=True, help="run dir b (e.g. N3)")
    parser.add_argument("--a-label", default="B3")
    parser.add_argument("--b-label", default="N3")
    parser.add_argument("--validate-a", choices=["ppo", "mppi"], default=None,
                        help="also check run a against the preserved reference (edgeslide_ext.compare)")
    parser.add_argument("--figure-max-cases", type=int, default=15,
                        help="draw all introduced falls per seed if fewer introduced-fall cases than this")
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    a_src, b_src = load_run(args.a, args.a_label), load_run(args.b, args.b_label)
    per_case, arrays = attribute(a_src, b_src)
    summary = summary_rows(per_case)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    changed = [c for c in per_case if c["transition_class"] != "unchanged"]
    write_csv(out / "attribution_cases.csv", changed)
    write_json(out / "attribution_cases.json", changed)
    write_csv(out / "attribution_all_pairs.csv", [{k: c[k] for k in (
        "family", "split", "seed", "training_seed", "case_id_a", "case_id_b", "event_a", "event_b",
        "transition", "transition_class")} for c in per_case])
    write_csv(out / "attribution_summary.csv", summary)
    meta = {"direction": f"{args.a_label} -> {args.b_label}", "classes": CLASSES,
            "intervention_tolerance": INTERVENTION_TOL, "pre_fall_window_s": PRE_FALL_WINDOW_S,
            "interpretation_limits": INTERPRETATION, "a": a_src.meta, "b": b_src.meta,
            "pairs": len(per_case), "changed_pairs": len(changed), "fall_change_cases": len(arrays),
            "introduced_fall_cases": sum(c["transition_class"] == "fall_introduced" for c in per_case),
            "figure_selection": "every introduced-fall pair, grouped by policy, if fewer than figure_max_cases introduced falls",
            "figure_max_cases": args.figure_max_cases}
    if args.validate_a:
        meta["a_reference_check"] = reference_check(args.a, args.validate_a)
    meta["figures"] = group_figures(arrays, out, args.a_label, args.b_label, args.figure_max_cases)
    write_json(out / "attribution_summary.json", {"meta": meta, "rows": summary})
    for r in summary:
        print(f"seed={str(r['training_seed']):6s} {r['split']:26s} n={r['n_declared']:3d} "
              f"fall+ {r['class_fall_introduced']} fall- {r['class_fall_prevented']} "
              f"succ- {r['class_success_lost']} succ+ {r['class_success_gained']} other {r['class_other_change']}")
    if args.validate_a:
        rc = meta["a_reference_check"]
        print(f"reference check ({args.a_label}): passed={rc['passed']} {rc['cases_passed']}/{rc['cases']}")
    for f in meta["figures"]:
        print(f)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
