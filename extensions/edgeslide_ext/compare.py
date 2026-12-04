"""Reference validation and adaptive-vs-fixed variant comparison.

    python -m edgeslide_ext.compare validate --family {mppi,ppo} --run DIR --output FILE
    python -m edgeslide_ext.compare variants --adaptive DIR --fixed DIR --output DIR

``validate`` checks a fresh run against the preserved v1 reference
(``data/reference/baseline.json.gz`` or ``ppo.json.gz``) with the original
``reproduce.common.differences`` / ``array_digest`` rules.

``variants`` pairs episodes by case id and compares every trajectory field
under an explicit, self-describing partition (exact equality, atol=0, rtol=0).
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

import edgeslide_ext  # noqa: F401

from reproduce.common import array_digest, differences, is_timing, read_reference

REFERENCE_NAME = {"mppi": "baseline", "ppo": "ppo"}
EXTENSION_ROW_KEYS = frozenset({"ablation_variant"})

# ---- field partition for variant comparison --------------------------------------------
EXPECTED_TO_DIFFER = ("mu_post_std", "friction_segments")
IDENTIFIER_FIELDS = ("controller_id", "episode_id")
FILTER_DERIVED = ("mu_hat", "h_coast", "controller_h_coast", "filter_h_before", "filter_bound",
                  "constraint_bound")
ROW_KEY_FIELDS = ("event", "steps", "success", "fell", "placement_error", "final_overhang",
                  "time_to_success", "filter_interventions", "object_conflicts", "arm_conflicts")
ROW_IGNORED = ("npz_sha256", "policy_bundle", "ablation_variant", "error")
TOLERANCE = {"atol": 0.0, "rtol": 0.0, "nan_equal": True, "rule": "exact elementwise equality (np.array_equal)"}


def classify(field):
    if is_timing(field):
        return "timing_excluded"
    if field in EXPECTED_TO_DIFFER:
        return "expected_to_differ"
    if field in IDENTIFIER_FIELDS:
        return "identifier"
    if field in FILTER_DERIVED:
        return "filter_derived_mu_hat"
    return "physical_action_event"


def partition_description():
    return {"tolerance": TOLERANCE,
            "timing_excluded": "keys ending in _ms or reproduce.common.is_timing(key); never compared",
            "expected_to_differ": list(EXPECTED_TO_DIFFER),
            "identifier": list(IDENTIFIER_FIELDS),
            "filter_derived_mu_hat": {"fields": list(FILTER_DERIVED),
                                      "note": "expected equal iff mu_hat sequences are identical"},
            "physical_action_event": "every other trajectory field; compared exactly",
            "episode_row": {"compared_with": "reproduce.common.differences (timing keys skipped)",
                            "ignored": list(ROW_IGNORED), "key_fields_reported": list(ROW_KEY_FIELDS)}}


# ---- helpers -----------------------------------------------------------------------------

def load_summary(run_dir):
    return json.loads((Path(run_dir) / "summary.json").read_text())


def load_protocol(run_dir):
    path = Path(run_dir) / "protocol.json"
    return json.loads(path.read_text()) if path.is_file() else {}


def _strip(row):
    return {k: v for k, v in row.items() if k not in EXTENSION_ROW_KEYS}


def _load_npz(path):
    with np.load(path, allow_pickle=False) as arrays:
        return {key: arrays[key] for key in arrays.files}


def field_comparison(a, b):
    """Exact comparison of two arrays; returns dict with equality, first differing index and max |diff|."""
    result = {"equal": False, "shape_a": list(a.shape), "shape_b": list(b.shape),
              "first_divergence_step": None, "max_abs_diff": None}
    n = min(len(a), len(b)) if a.ndim and b.ndim else 0
    numeric = a.dtype.kind in "biuf" and b.dtype.kind in "biuf"
    same_tail = a.shape[1:] == b.shape[1:]
    if a.shape == b.shape:
        result["equal"] = bool(np.array_equal(a, b, equal_nan=numeric and a.dtype.kind == "f"
                                              and b.dtype.kind == "f"))
    if not same_tail:
        result["first_divergence_step"] = 0
        return result
    if a.ndim == 0:
        if not result["equal"]:
            result["first_divergence_step"] = 0
        return result
    pa, pb = a[:n], b[:n]
    if numeric:
        fa, fb = pa.astype(float), pb.astype(float)
        both_nan = np.isnan(fa) & np.isnan(fb)
        diff = np.where(both_nan, 0., np.abs(fa - fb))
        diff = np.where(np.isnan(diff), np.inf, diff)
        per_step = diff.reshape(n, -1).max(axis=1) if n else np.zeros(0)
        result["max_abs_diff"] = float(per_step.max()) if n else 0.0
        differing = np.flatnonzero(per_step > 0)
    else:
        differing = np.flatnonzero((pa != pb).reshape(n, -1).any(axis=1)) if n else np.zeros(0, int)
    if len(differing):
        result["first_divergence_step"] = int(differing[0])
    elif len(a) != len(b):
        result["first_divergence_step"] = n
    return result


# ---- (a) reference validation -----------------------------------------------------------

def validate_reference(run_dir, family):
    """Compare every episode row and trajectory field of a fresh run to the preserved v1 reference."""
    run_dir = Path(run_dir)
    reference = read_reference(REFERENCE_NAME[family])
    ref_rows = {row["case_id"]: row for row in reference["episodes"]}
    summary = load_summary(run_dir)
    cases = []
    for row in summary["episodes"]:
        case = row["case_id"]
        entry = {"case_id": case, "passed": False, "row_differences": [], "trajectory_differences": [],
                 "arrays_compared": 0, "event": row.get("event")}
        if case not in ref_rows:
            entry["row_differences"].append("no reference episode row")
            cases.append(entry)
            continue
        entry["reference_event"] = ref_rows[case].get("event")
        entry["row_differences"] = differences(_strip(row), ref_rows[case], "row")
        fields = reference["trajectories"].get(case)
        npz = run_dir / f"{case}.npz"
        if fields is None:
            entry["trajectory_differences"].append("no reference trajectory")
        elif not npz.is_file():
            entry["trajectory_differences"].append("missing trajectory")
        else:
            arrays = _load_npz(npz)
            scientific = {k for k in arrays if not k.endswith("_ms")}
            if scientific != set(fields):
                entry["trajectory_differences"].append(
                    f"field set differs: extra={sorted(scientific - set(fields))} missing={sorted(set(fields) - scientific)}")
            for key, expected in fields.items():
                entry["arrays_compared"] += 1
                if key not in arrays or array_digest(arrays[key]) != expected["sha256"]:
                    entry["trajectory_differences"].append(key)
        entry["passed"] = not entry["row_differences"] and not entry["trajectory_differences"]
        cases.append(entry)
    return {"family": family, "reference": REFERENCE_NAME[family], "run": str(run_dir),
            "passed": bool(cases) and all(c["passed"] for c in cases) and summary.get("coverage_passed", False),
            "coverage_passed": summary.get("coverage_passed"), "cases": len(cases),
            "cases_passed": sum(c["passed"] for c in cases),
            "max_steps": summary.get("max_steps"),
            "timings_compared_for_equality": False,
            "row_ignored_keys": ["timing keys", "npz_sha256", "policy_bundle", *sorted(EXTENSION_ROW_KEYS)],
            "per_case": cases}


# ---- (b) variant comparison -------------------------------------------------------------

def _family(protocol, rows):
    if protocol.get("family"):
        return protocol["family"]
    return "ppo" if rows and "training_seed" in rows[0] else "mppi"


def compare_case(adaptive_dir, fixed_dir, row_a, row_f):
    case = row_a["case_id"]
    result = {"case_id": case, "split": row_a.get("split"), "seed": row_a.get("seed"),
              "training_seed": row_a.get("training_seed"), "controller": row_a.get("controller")}
    for name, row in (("adaptive", row_a), ("fixed", row_f)):
        for key in ROW_KEY_FIELDS:
            result[f"{key}_{name}"] = row.get(key)
    ra = {k: v for k, v in row_a.items() if k not in ROW_IGNORED}
    rf = {k: v for k, v in row_f.items() if k not in ROW_IGNORED}
    row_diff = differences(rf, ra, "row") + [f"row/{k}: missing in adaptive" for k in rf
                                             if k not in ra and not is_timing(k)]
    result["row_differences"] = row_diff
    result["event_changed"] = row_a.get("event") != row_f.get("event")
    result["event_transition"] = f"{row_a.get('event')}->{row_f.get('event')}"
    result["rows_identical"] = not row_diff
    pa, pf = Path(adaptive_dir) / f"{case}.npz", Path(fixed_dir) / f"{case}.npz"
    if not (pa.is_file() and pf.is_file()):
        result.update(trajectories_present=False, physical_identical=False, filter_derived_identical=False,
                      n_fields_compared=0, first_divergence_step=None, max_abs_diff=None,
                      differing_physical_fields=[], field_set_identical=False)
        return result, {}
    a, f = _load_npz(pa), _load_npz(pf)
    fields = {}
    groups = {}
    for key in sorted(set(a) | set(f)):
        category = classify(key)
        groups.setdefault(category, []).append(key)
        if category == "timing_excluded":
            continue
        if key not in a or key not in f:
            fields[key] = {"category": category, "equal": False, "missing_in": "adaptive" if key not in a else "fixed"}
            continue
        fields[key] = {"category": category, **field_comparison(a[key], f[key])}
    physical = {k: v for k, v in fields.items() if v["category"] == "physical_action_event"}
    derived = {k: v for k, v in fields.items() if v["category"] == "filter_derived_mu_hat"}
    steps = [v["first_divergence_step"] for v in physical.values() if v.get("first_divergence_step") is not None]
    diffs = [v["max_abs_diff"] for v in physical.values() if v.get("max_abs_diff") is not None]
    derived_diffs = [v["max_abs_diff"] for v in derived.values() if v.get("max_abs_diff") is not None]

    def unique(arrays, key):
        return sorted({float(x) for x in np.unique(arrays[key])}) if key in arrays else None

    result.update(
        trajectories_present=True,
        field_set_identical=set(a) == set(f),
        physical_identical=all(v["equal"] for v in physical.values()) and set(a) == set(f),
        filter_derived_identical=all(v["equal"] for v in derived.values()),
        identifiers_identical=all(v["equal"] for k, v in fields.items() if v["category"] == "identifier"),
        n_fields_compared=len(physical),
        n_filter_derived_compared=len(derived),
        first_divergence_step=min(steps) if steps else None,
        max_abs_diff=max(diffs) if diffs else 0.0,
        filter_derived_max_abs_diff=max(derived_diffs) if derived_diffs else 0.0,
        differing_physical_fields=sorted(k for k, v in physical.items() if not v["equal"]),
        differing_filter_derived_fields=sorted(k for k, v in derived.items() if not v["equal"]),
        differing_expected_fields=sorted(k for k, v in fields.items()
                                         if v["category"] == "expected_to_differ" and not v["equal"]),
        mu_hat_values_adaptive=unique(a, "mu_hat"), mu_hat_values_fixed=unique(f, "mu_hat"),
        friction_segments_max_adaptive=int(np.max(a["friction_segments"])) if "friction_segments" in a and len(a["friction_segments"]) else None,
        friction_segments_max_fixed=int(np.max(f["friction_segments"])) if "friction_segments" in f and len(f["friction_segments"]) else None,
        mu_post_std_range_adaptive=[float(np.min(a["mu_post_std"])), float(np.max(a["mu_post_std"]))] if "mu_post_std" in a else None,
        mu_post_std_range_fixed=[float(np.min(f["mu_post_std"])), float(np.max(f["mu_post_std"]))] if "mu_post_std" in f else None,
        wall_seconds_adaptive=row_a.get("wall_seconds"), wall_seconds_fixed=row_f.get("wall_seconds"))
    return result, {"field_groups": groups, "fields": fields}


CSV_FIELDS = ("family", "split", "seed", "training_seed", "case_id",
              "event_adaptive", "event_fixed", "event_changed", "success_adaptive", "success_fixed", "fell_adaptive", "fell_fixed",
              "steps_adaptive", "steps_fixed", "placement_error_adaptive", "placement_error_fixed",
              "filter_interventions_adaptive", "filter_interventions_fixed",
              "physical_identical", "filter_derived_identical", "rows_identical", "n_fields_compared",
              "first_divergence_step", "max_abs_diff", "filter_derived_max_abs_diff",
              "differing_physical_fields", "differing_filter_derived_fields", "differing_expected_fields",
              "friction_segments_max_adaptive", "friction_segments_max_fixed",
              "mu_hat_values_adaptive", "mu_hat_values_fixed", "wall_seconds_adaptive", "wall_seconds_fixed")


def compare_variants(adaptive_dir, fixed_dir):
    sa, sf = load_summary(adaptive_dir), load_summary(fixed_dir)
    pa, pf = load_protocol(adaptive_dir), load_protocol(fixed_dir)
    rows_a = {r["case_id"]: r for r in sa["episodes"]}
    rows_f = {r["case_id"]: r for r in sf["episodes"]}
    family = _family(pa, sa["episodes"])
    paired = [c for c in rows_a if c in rows_f]
    per_case, detail = [], {}
    for case in paired:
        result, fields = compare_case(adaptive_dir, fixed_dir, rows_a[case], rows_f[case])
        result["family"] = family
        per_case.append(result)
        detail[case] = fields
    protocol_checks = {
        "family_matches": pa.get("family") == pf.get("family"),
        "variants": [pa.get("variant"), pf.get("variant")],
        "max_steps_matches": sa.get("max_steps") == sf.get("max_steps"),
        "source_digest_matches": pa.get("source_digest") == pf.get("source_digest"),
        "extension_digest_matches": (pa.get("extension") or {}).get("digest") == (pf.get("extension") or {}).get("digest"),
    }
    all_physical = bool(per_case) and all(c["physical_identical"] for c in per_case)
    transitions = _counts(c["event_transition"] for c in per_case if c["event_changed"])
    return {"family": family, "adaptive_run": str(adaptive_dir), "fixed_run": str(fixed_dir),
            "fixed_variant": pf.get("ablation_variant"),
            "fixed_effective_mu": pf.get("fixed_effective_mu",
                                         (pf.get("variant_definition") or {}).get("fixed_effective_mu")),
            "cases_event_changed": sum(c["event_changed"] for c in per_case),
            "event_transitions": transitions,
            "first_divergence_steps": {c["case_id"]: c.get("first_divergence_step") for c in per_case},
            "field_partition": partition_description(), "protocol_checks": protocol_checks,
            "cases_adaptive": len(rows_a), "cases_fixed": len(rows_f), "cases_paired": len(paired),
            "unpaired_adaptive": sorted(set(rows_a) - set(rows_f)),
            "unpaired_fixed": sorted(set(rows_f) - set(rows_a)),
            "all_physical_identical": all_physical and len(paired) == len(rows_a) == len(rows_f),
            "all_rows_identical": bool(per_case) and all(c["rows_identical"] for c in per_case),
            "all_filter_derived_identical": bool(per_case) and all(c.get("filter_derived_identical") for c in per_case),
            "cases_physical_identical": sum(bool(c["physical_identical"]) for c in per_case),
            "events": {"adaptive": _counts(c["event_adaptive"] for c in per_case),
                       "fixed": _counts(c["event_fixed"] for c in per_case)},
            "per_case": per_case, "field_detail": detail}


def _counts(values):
    out = {}
    for v in values:
        out[str(v)] = out.get(str(v), 0) + 1
    return dict(sorted(out.items()))


def write_csv(path, per_case):
    with Path(path).open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for row in per_case:
            writer.writerow({k: (";".join(map(str, row[k])) if isinstance(row.get(k), list) else row.get(k))
                             for k in CSV_FIELDS})


def _write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(value, indent=2) + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    v = sub.add_parser("validate", help="compare a fresh adaptive run with the preserved v1 reference")
    v.add_argument("--family", choices=tuple(REFERENCE_NAME), required=True)
    v.add_argument("--run", type=Path, required=True)
    v.add_argument("--output", type=Path, required=True, help="JSON file (must not exist)")
    c = sub.add_parser("variants", help="compare adaptive and fixed005 runs case by case")
    c.add_argument("--adaptive", type=Path, required=True)
    c.add_argument("--fixed", type=Path, required=True)
    c.add_argument("--output", type=Path, required=True, help="new directory (must not exist)")
    args = parser.parse_args(argv)
    if args.command == "validate":
        report = validate_reference(args.run, args.family)
        _write_json(args.output, report)
        print(json.dumps({"passed": report["passed"], "cases": report["cases"], "cases_passed": report["cases_passed"]}))
        return 0 if report["passed"] else 1
    report = compare_variants(args.adaptive, args.fixed)
    args.output.mkdir(parents=True, exist_ok=False)
    _write_json(args.output / "variant_comparison.json", report)
    write_csv(args.output / "variant_comparison.csv", report["per_case"])
    print(json.dumps({"cases_paired": report["cases_paired"], "all_physical_identical": report["all_physical_identical"],
                      "all_rows_identical": report["all_rows_identical"],
                      "cases_physical_identical": report["cases_physical_identical"],
                      "cases_event_changed": report["cases_event_changed"],
                      "event_transitions": report["event_transitions"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
