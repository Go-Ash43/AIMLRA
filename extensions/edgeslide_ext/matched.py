"""Matched (paired) outcome accounting for the adaptive vs fixed-0.05 ablation.

Usage::

    python -m edgeslide_ext.matched --adaptive RUN_A --fixed RUN_F [--adaptive RUN_A2 --fixed RUN_F2 ...]
        [--reference auto|baseline|ppo] --output OUT_DIR
    python -m edgeslide_ext.matched --a RUN_X --b RUN_Y --a-label B3 --b-label N3 --output OUT_DIR
    python -m edgeslide_ext.matched sensitivity --run RUN [--run RUN ...] [--oracle] --output OUT_DIR

Each ``--adaptive``/``--fixed`` pair (paired in the order given) is one family (mppi or ppo).
The declared case list comes from each run's protocol manifest (``protocol.json``), never from
completed rows. Cases are matched on (family, split, scene seed, training seed). A declared case
that has no row is kept as event ``missing``; ``execution_error`` rows are kept as such. Nothing
is dropped from a denominator.

Direction convention: every comparison is ``a -> b`` (columns ``*_a``, ``*_b``; labels in
``a_label``/``b_label``). For the ablation, a = adaptive (original N2/N3), b = fixed005.
"successes gained" = success under b but not under a; "successes lost" = success under a but
not under b; "falls prevented" = fall under a but not under b; "falls introduced" = fall under b
but not under a.

Outputs are descriptive counts only: no confidence intervals, significance tests or bootstrap.
PPO rows pooled over training seeds reuse the same scenes for every policy and are labelled as
descriptive pooled rows.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
from collections import Counter, OrderedDict
from pathlib import Path

import edgeslide_ext  # noqa: F401  (locates the unchanged v1 tree)

EVENTS = ("success", "fall", "timeout", "link_collision", "execution_error", "missing")
FAMILY_OF_CONTROLLER = {"N2": "mppi", "N3": "ppo"}
REFERENCE_OF_FAMILY = {"mppi": "baseline", "ppo": "ppo"}
SPLIT_LABEL = {"eval_id": "ID", "eval_ood": "OOD", "val": "VAL"}
TOTAL_LABEL = "ID+OOD descriptive total"


def pooled_label(k: int) -> str:
    return f"descriptive pooled over {k} dependent policies on shared scenes"


INTERPRETATION = (
    "Paired descriptive counts on a fixed, predeclared scene cohort. Changes between variants are observed "
    "associations under this cohort and simulator; no confidence intervals, significance tests or bootstrap "
    "are computed. PPO training seeds are evaluated on the same scenes, so per-seed rows are the primary unit "
    "and pooled PPO rows are descriptive only.")

# ----------------------------------------------------------------------------------------- loading


def _read_json(path: Path):
    return json.loads(Path(path).read_text())


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


_CASE_RE = [
    re.compile(r"^trained_seed_(?P<training_seed>\d+)_(?P<controller>[A-Za-z0-9]+)_(?P<split>eval_id|eval_ood|val)_(?P<seed>\d+)"),
    re.compile(r"^(?P<suite>[A-Za-z0-9]+)_(?P<controller>[A-Za-z0-9]+)_(?P<split>eval_id|eval_ood|val)_(?P<seed>\d+)"),
]


def parse_case_id(case_id: str) -> dict:
    """Best-effort parse of v1-style case ids (used only to complete manifest entries)."""
    for pattern in _CASE_RE:
        m = pattern.search(case_id)
        if m:
            out = {k: v for k, v in m.groupdict().items() if v is not None}
            out["seed"] = int(out["seed"])
            if "training_seed" in out:
                out["training_seed"] = int(out["training_seed"])
            return out
    return {}


_MANIFEST_KEYS = ("declared_cases", "manifest", "cases", "specs", "case_ids", "expected_cases")


def _find_manifest(obj):
    if isinstance(obj, dict):
        for key in _MANIFEST_KEYS:
            if key in obj and isinstance(obj[key], list) and obj[key]:
                return obj[key]
        for value in obj.values():
            if isinstance(value, dict):
                found = _find_manifest(value)
                if found:
                    return found
    return None


def _norm_ts(value):
    if value is None or value == "" or (isinstance(value, float) and math.isnan(value)):
        return None
    return int(value)


PPO_CONTROLLERS = {"B3", "B5", "N3"}
MPPI_CONTROLLERS = {"S0", "B1", "B2", "B6", "N1", "N2", "Oracle"}


def infer_family(entry: dict, family_hint=None) -> str:
    """Explicit family > run protocol family > known controller > training seed present (ppo)."""
    if entry.get("family"):
        return entry["family"]
    if family_hint:
        return family_hint
    controller = entry.get("controller")
    if controller in PPO_CONTROLLERS:
        return "ppo"
    if controller in MPPI_CONTROLLERS:
        return "mppi"
    if _norm_ts(entry.get("training_seed")) is not None:
        return "ppo"
    raise ValueError(f"cannot determine family for declared case {entry}")


def normalize_case(entry, family_hint=None) -> dict:
    if isinstance(entry, str):
        entry = {"case_id": entry}
    entry = dict(entry)
    entry.pop("episode", None)
    parsed = parse_case_id(str(entry.get("case_id", "")))
    for key, value in parsed.items():
        entry.setdefault(key, value)
    family = infer_family(entry, family_hint)
    if "split" not in entry or "seed" not in entry:
        raise ValueError(f"declared case lacks split/seed: {entry}")
    ts = _norm_ts(entry.get("training_seed"))
    if family == "ppo" and ts is None:
        raise ValueError(f"PPO declared case lacks training_seed: {entry}")
    entry.update(family=family, seed=int(entry["seed"]), training_seed=ts)
    return entry


def _is_non_main(entry) -> bool:
    """Friction-ratio sweep cells are outside the matched ablation (main ID/OOD and trained PPO only)."""
    if isinstance(entry, str):
        return entry.startswith("sweep_")
    return entry.get("friction_ratio") is not None or str(entry.get("suite", "")).startswith("sweep")


def case_key(case: dict) -> tuple:
    """Matching key: (family, split, scene seed, training seed)."""
    return (case["family"], case["split"], int(case["seed"]), _norm_ts(case.get("training_seed")))


class Source:
    """A set of declared cases with the row (or None) recorded for each."""

    def __init__(self, label, declared: "OrderedDict[tuple, dict]", rows: dict, meta: dict):
        self.label, self.declared, self.rows, self.meta = label, declared, rows, meta

    def row(self, key):
        return self.rows.get(key)


def load_run(run_dir, label=None) -> Source:
    """Declared cases from protocol.json; rows from summary.json plus any per-case <case_id>.json."""
    run = Path(run_dir)
    protocol_path = run / "protocol.json"
    if not protocol_path.is_file():
        raise FileNotFoundError(f"{run}: protocol.json is required (declared case list)")
    protocol = _read_json(protocol_path)
    family_hint = protocol.get("family")
    if family_hint is None and isinstance(protocol.get("manifest"), list) and protocol["manifest"]:
        first = protocol["manifest"][0]
        if isinstance(first, dict):
            family_hint = infer_family({k: v for k, v in first.items() if k != "family"})
    manifest = _find_manifest(protocol)
    summary_path = run / "summary.json"
    summary = _read_json(summary_path) if summary_path.is_file() else {}
    if manifest is None and isinstance(summary.get("expected_episodes"), list):
        manifest = summary["expected_episodes"]
    if not manifest:
        raise ValueError(f"{run}: no declared case manifest in protocol.json "
                         f"(looked for {', '.join(_MANIFEST_KEYS)}); refusing to infer it from completed rows")
    declared, excluded = OrderedDict(), []
    for entry in manifest:
        if _is_non_main(entry):
            excluded.append(entry.get("case_id") if isinstance(entry, dict) else entry)
            continue
        case = normalize_case(entry, family_hint)
        key = case_key(case)
        if key in declared:
            raise ValueError(f"{run}: duplicate declared key {key}")
        declared[key] = case
    by_case_id = {c.get("case_id"): k for k, c in declared.items() if c.get("case_id")}
    rows, extra, duplicates = {}, [], []

    def add(row):
        if _is_non_main(row):
            return
        try:
            key = case_key(normalize_case({k: v for k, v in row.items()}, family_hint))
        except ValueError:
            key = by_case_id.get(row.get("case_id"))
        if key is None or key not in declared:
            extra.append(row.get("case_id"))
            return
        if key in rows:
            if rows[key] is not row and rows[key].get("case_id") != row.get("case_id"):
                duplicates.append(row.get("case_id"))
            return
        rows[key] = row

    for row in summary.get("episodes", []) or []:
        add(row)
    for key, case in declared.items():  # partial runs: per-case json written before summary
        if key not in rows and case.get("case_id"):
            path = run / f"{case['case_id']}.json"
            if path.is_file():
                add(_read_json(path))
    variant = protocol.get("variant") or protocol.get("ablation_variant")
    if variant is None:
        variants = {r.get("ablation_variant") for r in rows.values()} - {None}
        variant = variants.pop() if len(variants) == 1 else "unknown"
    meta = {"kind": "run", "path": str(run.resolve()), "protocol_sha256": sha256_file(protocol_path),
            "summary_sha256": sha256_file(summary_path) if summary_path.is_file() else None,
            "variant": variant, "family": family_hint or sorted({k[0] for k in declared})[0],
            "declared": len(declared), "rows_found": len(rows),
            "rows_outside_manifest": extra, "excluded_non_main_declared_cases": excluded, "duplicate_rows": duplicates,
            "coverage_passed": summary.get("coverage_passed"), "max_steps_override": protocol.get("max_steps")}
    return Source(label or str(variant), declared, rows, meta)


def reference_rows(name: str, family: str) -> dict:
    """Archived reference rows keyed like run cases (main N2 for baseline, N3 for ppo)."""
    from reproduce.common import read_reference
    data = read_reference(name)
    controller = {"mppi": "N2", "ppo": "N3"}[family]
    out = {}
    for row in data["episodes"]:
        if row["controller"] != controller or row.get("friction_ratio") is not None:
            continue
        if family == "mppi" and row["suite"] != "main":
            continue
        key = case_key({**row, "family": family})
        if key in out:
            raise ValueError(f"duplicate archived row for {key}")
        out[key] = row
    return out


def reference_source(name: str, family: str, declared: "OrderedDict") -> Source:
    rows = reference_rows(name, family)
    meta = {"kind": "archived_reference", "reference": name, "family": family,
            "declared": len(declared), "rows_found": sum(k in rows for k in declared)}
    return Source("archived_reference", declared, rows, meta)


# -------------------------------------------------------------------------------------- per case


def event_of(row) -> str:
    if row is None:
        return "missing"
    event = row.get("event")
    return event if event in EVENTS else "execution_error"


def _mm(row):
    if row is None or row.get("placement_error") is None:
        return None
    return 1000.0 * float(row["placement_error"])


def _int(row, key):
    return None if row is None else int(row.get(key, 0) or 0)


def paired_rows(a: Source, b: Source, comparison: str) -> list[dict]:
    keys = list(a.declared)
    keys += [k for k in b.declared if k not in a.declared]
    out = []
    for key in keys:
        ra, rb = a.row(key), b.row(key)
        ea, eb = event_of(ra), event_of(rb)
        if key not in a.declared:
            ea = "not_declared"
        if key not in b.declared:
            eb = "not_declared"
        pa, pb = _mm(ra), _mm(rb)
        case_a = a.declared.get(key, {}).get("case_id")
        case_b = b.declared.get(key, {}).get("case_id")
        out.append({
            "comparison": comparison, "a_label": a.label, "b_label": b.label,
            "family": key[0], "split": SPLIT_LABEL.get(key[1], key[1]), "split_raw": key[1],
            "seed": key[2], "training_seed": key[3], "case_id_a": case_a, "case_id_b": case_b,
            "event_a": ea, "event_b": eb, "transition": f"{ea}->{eb}", "outcome_changed": ea != eb,
            "success_gained": eb == "success" and ea != "success",
            "success_lost": ea == "success" and eb != "success",
            "fall_prevented": ea == "fall" and eb != "fall",
            "fall_introduced": eb == "fall" and ea != "fall",
            "placement_error_mm_a": pa, "placement_error_mm_b": pb,
            "placement_error_delta_mm_b_minus_a": (pb - pa) if pa is not None and pb is not None else None,
            "controls_a": _int(ra, "steps"), "controls_b": _int(rb, "steps"),
            "interventions_a": _int(ra, "filter_interventions"), "interventions_b": _int(rb, "filter_interventions"),
            "object_conflicts_a": _int(ra, "object_conflicts"), "object_conflicts_b": _int(rb, "object_conflicts"),
            "arm_conflicts_a": _int(ra, "arm_conflicts"), "arm_conflicts_b": _int(rb, "arm_conflicts"),
        })
    return out


# ------------------------------------------------------------------------------------- aggregate


def _per1000(num, den):
    return None if not den else 1000.0 * num / den


def _mean(values):
    values = [v for v in values if v is not None]
    return (sum(values) / len(values) if values else None), len(values)


def aggregate(cases: list[dict], **labels) -> dict:
    row = dict(labels)
    n = len(cases)
    row["n_declared"] = n
    for side in ("a", "b"):
        ev = Counter(c[f"event_{side}"] for c in cases)
        row[f"successes_{side}"] = ev["success"]
        row[f"falls_{side}"] = ev["fall"]
        row[f"timeouts_{side}"] = ev["timeout"]
        row[f"link_collisions_{side}"] = ev["link_collision"]
        row[f"execution_errors_{side}"] = ev["execution_error"]
        row[f"missing_{side}"] = ev["missing"] + ev["not_declared"]
    row["successes_gained"] = sum(c["success_gained"] for c in cases)
    row["successes_lost"] = sum(c["success_lost"] for c in cases)
    row["net_success_change_b_minus_a"] = row["successes_gained"] - row["successes_lost"]
    row["falls_prevented"] = sum(c["fall_prevented"] for c in cases)
    row["falls_introduced"] = sum(c["fall_introduced"] for c in cases)
    row["outcome_changed_cases"] = sum(c["outcome_changed"] for c in cases)
    row["identical_outcomes"] = row["outcome_changed_cases"] == 0
    for side in ("a", "b"):
        mean, count = _mean([c[f"placement_error_mm_{side}"] for c in cases])
        row[f"placement_error_mean_mm_{side}"] = mean
        row[f"placement_error_cases_{side}"] = count
        controls = sum(c[f"controls_{side}"] or 0 for c in cases)
        inter = sum(c[f"interventions_{side}"] or 0 for c in cases)
        obj = sum(c[f"object_conflicts_{side}"] or 0 for c in cases)
        arm = sum(c[f"arm_conflicts_{side}"] or 0 for c in cases)
        row[f"controls_{side}"] = controls
        row[f"interventions_{side}"] = inter
        row[f"interventions_per_1000_controls_{side}"] = _per1000(inter, controls)
        row[f"object_conflicts_{side}"] = obj
        row[f"object_conflicts_per_1000_controls_{side}"] = _per1000(obj, controls)
        row[f"episodes_with_object_conflict_{side}"] = sum((c[f"object_conflicts_{side}"] or 0) > 0 for c in cases)
        row[f"arm_conflicts_{side}"] = arm
        row[f"arm_conflicts_per_1000_controls_{side}"] = _per1000(arm, controls)
        row[f"episodes_with_arm_conflict_{side}"] = sum((c[f"arm_conflicts_{side}"] or 0) > 0 for c in cases)
    mean, count = _mean([c["placement_error_delta_mm_b_minus_a"] for c in cases])
    row["paired_placement_delta_mean_mm_b_minus_a"] = mean
    row["paired_placement_delta_cases"] = count
    row["transition_counts"] = dict(sorted(Counter(c["transition"] for c in cases).items()))
    return row


def _split_order(split):
    return {"ID": 0, "OOD": 1, "VAL": 2}.get(split, 9), split


def aggregate_rows(cases: list[dict]) -> list[dict]:
    """family x split, ID+OOD total; PPO additionally per training seed and descriptive pooled."""
    out = []
    if not cases:
        return out
    comparison, a_label, b_label = cases[0]["comparison"], cases[0]["a_label"], cases[0]["b_label"]
    base = dict(comparison=comparison, a_label=a_label, b_label=b_label)
    for family in sorted({c["family"] for c in cases}):
        fam = [c for c in cases if c["family"] == family]
        splits = sorted({c["split"] for c in fam}, key=_split_order)
        seeds = sorted({c["training_seed"] for c in fam if c["training_seed"] is not None})
        if family == "ppo" or seeds:
            for seed in seeds:
                sub = [c for c in fam if c["training_seed"] == seed]
                for split in splits:
                    out.append(aggregate([c for c in sub if c["split"] == split], **base, family=family,
                                         level="per_training_seed", training_seed=seed, split=split,
                                         row_label=f"{family} seed {seed} {split}", aggregation_note="single policy"))
                out.append(aggregate(sub, **base, family=family, level="per_training_seed_total",
                                     training_seed=seed, split=TOTAL_LABEL,
                                     row_label=f"{family} seed {seed} {TOTAL_LABEL}",
                                     aggregation_note="single policy; " + TOTAL_LABEL))
            note = pooled_label(len(seeds))
            for split in splits:
                out.append(aggregate([c for c in fam if c["split"] == split], **base, family=family,
                                     level="pooled_training_seeds", training_seed="pooled", split=split,
                                     row_label=f"{family} pooled {split}", aggregation_note=note))
            out.append(aggregate(fam, **base, family=family, level="pooled_training_seeds_total",
                                 training_seed="pooled", split=TOTAL_LABEL, row_label=f"{family} pooled {TOTAL_LABEL}",
                                 aggregation_note=note + "; " + TOTAL_LABEL))
        else:
            for split in splits:
                out.append(aggregate([c for c in fam if c["split"] == split], **base, family=family,
                                     level="family_split", training_seed=None, split=split,
                                     row_label=f"{family} {split}", aggregation_note="single controller"))
            out.append(aggregate(fam, **base, family=family, level="family_total", training_seed=None,
                                 split=TOTAL_LABEL, row_label=f"{family} {TOTAL_LABEL}",
                                 aggregation_note=TOTAL_LABEL))
    return out


# ------------------------------------------------------------------------------------------ output


def _csv_value(value):
    if isinstance(value, (dict, list)):
        return json.dumps(value, sort_keys=True)
    if value is None:
        return ""
    return value


def write_csv(path: Path, rows: list[dict]):
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: _csv_value(row.get(k)) for k in fields})


def write_json(path: Path, obj):
    Path(path).write_text(json.dumps(obj, indent=1, sort_keys=False, default=str) + "\n")


def compare(pairs: list[tuple[Source, Source]], reference=None):
    """Returns (paired case rows, aggregate rows, metadata)."""
    all_cases, all_agg, comparisons, warnings = [], [], [], []
    for a, b in pairs:
        families = {k[0] for k in a.declared} | {k[0] for k in b.declared}
        if len(families) != 1:
            raise ValueError(f"one family per pair expected, got {families}")
        family = families.pop()
        if set(a.declared) != set(b.declared):
            warnings.append(f"{family}: declared case sets differ between {a.label} and {b.label} "
                            f"({len(set(a.declared) ^ set(b.declared))} keys); non-shared keys kept as 'not_declared'")
        todo = [(a, b, f"{a.label}->{b.label}")]
        ref = reference
        if ref == "auto":
            ref = REFERENCE_OF_FAMILY[family]
        if ref:
            if REFERENCE_OF_FAMILY[family] != ref:
                raise ValueError(f"reference {ref} does not hold family {family}")
            union = OrderedDict(a.declared)
            union.update((k, v) for k, v in b.declared.items() if k not in union)
            rsrc = reference_source(ref, family, union)
            todo += [(rsrc, a, f"archived_reference->{a.label}"), (rsrc, b, f"archived_reference->{b.label}")]
        for sa, sb, name in todo:
            cases = paired_rows(sa, sb, name)
            all_cases += cases
            all_agg += aggregate_rows(cases)
            comparisons.append({"comparison": name, "family": family, "a": sa.meta, "b": sb.meta,
                                "a_label": sa.label, "b_label": sb.label})
            for src in (sa, sb):
                if src.meta.get("max_steps_override") not in (None, ""):
                    warnings.append(f"{name}: {src.label} used max_steps={src.meta['max_steps_override']} "
                                    "(smoke/dev setting; not comparable to full-length episodes)")
                if src.meta.get("rows_outside_manifest"):
                    warnings.append(f"{src.label}: rows outside manifest ignored: {src.meta['rows_outside_manifest'][:5]}")
                if src.meta.get("excluded_non_main_declared_cases"):
                    warnings.append(f"{src.label}: {len(src.meta['excluded_non_main_declared_cases'])} non-main "
                                    "(friction-ratio sweep) declared cases excluded from matching")
                if src.meta.get("duplicate_rows"):
                    warnings.append(f"{src.label}: duplicate rows: {src.meta['duplicate_rows'][:5]}")
    meta = {"matching_key": ["family", "split", "seed", "training_seed"],
            "direction": "a -> b; gained/lost/prevented/introduced are changes from a to b",
            "denominator_rule": "every declared case counted; absent rows are 'missing', errors 'execution_error'",
            "placement_error": "mean |final overhang - target| in mm over all recorded endpoints (incl. failures); "
                               "count disclosed in placement_error_cases_*",
            "exposure_rule": "per 1,000 controls = 1000 * summed events / summed control steps",
            "ppo_pooling": pooled_label(3) + " (k = number of training seeds present); no CI/test/bootstrap",
            "interpretation_limits": INTERPRETATION, "comparisons": comparisons, "warnings": warnings}
    return all_cases, all_agg, meta


def write_outputs(output, cases, agg, meta):
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "paired_cases.csv", cases)
    write_json(out / "paired_cases.json", cases)
    write_csv(out / "matched_aggregate.csv", agg)
    write_json(out / "matched_aggregate.json", {"meta": meta, "rows": agg})
    write_json(out / "matched_meta.json", meta)


# ------------------------------------------------------------------------------- sensitivity

SENSITIVITY_NOTE = "declared sensitivity sweep; not used for selection; not tuning"
ORACLE_METHOD = "Oracle (privileged true mapped friction; different method, MPPI only)"


def _find_key(obj, name):
    if isinstance(obj, dict):
        if name in obj and not isinstance(obj[name], (dict, list)):
            return obj[name]
        for value in obj.values():
            found = _find_key(value, name)
            if found is not None:
                return found
    return None


def run_mu(run_dir):
    """(mu value or None, method label) from protocol.json: fixed_effective_mu anywhere in it."""
    protocol = _read_json(Path(run_dir) / "protocol.json")
    mu = _find_key(protocol, "fixed_effective_mu")
    variant = protocol.get("variant") or protocol.get("ablation_variant") or "unknown"
    if mu is not None:
        return float(mu), f"fixed-mu filter ({variant})"
    return None, f"{variant} (no fixed mu)"


def oracle_source(family="mppi") -> Source:
    from reproduce.common import read_reference
    rows = {}
    declared = OrderedDict()
    for row in read_reference("baseline")["episodes"]:
        if row["controller"] == "Oracle" and row["suite"] == "main" and row.get("friction_ratio") is None:
            case = normalize_case({**row, "family": family})
            declared[case_key(case)] = case
            rows[case_key(case)] = row
    return Source("Oracle", declared, rows, {"kind": "archived_reference", "reference": "baseline",
                                             "controller": "Oracle", "family": family})


def single_aggregate(src: Source, keys, **labels) -> dict:
    out = dict(labels)
    rows = [src.row(k) for k in keys]
    events = Counter(event_of(r) for r in rows)
    out["n_declared"] = len(keys)
    for name, ev in (("successes", "success"), ("falls", "fall"), ("timeouts", "timeout"),
                     ("link_collisions", "link_collision"), ("execution_errors", "execution_error"),
                     ("missing", "missing")):
        out[name] = events[ev]
    mean, count = _mean([_mm(r) for r in rows])
    out["placement_error_mean_mm"] = mean
    out["placement_error_cases"] = count
    controls = sum(_int(r, "steps") or 0 for r in rows)
    inter = sum(_int(r, "filter_interventions") or 0 for r in rows)
    obj = sum(_int(r, "object_conflicts") or 0 for r in rows)
    arm = sum(_int(r, "arm_conflicts") or 0 for r in rows)
    out.update(controls=controls, interventions=inter, interventions_per_1000_controls=_per1000(inter, controls),
               object_conflicts=obj, object_conflicts_per_1000_controls=_per1000(obj, controls),
               episodes_with_object_conflict=sum((_int(r, "object_conflicts") or 0) > 0 for r in rows),
               arm_conflicts=arm)
    return out


def sensitivity_rows(entries) -> list[dict]:
    """entries: list of (Source, mu, method). Rows per family x split (PPO per training seed) and an
    'ID+OOD descriptive total' per family (per seed for PPO). Missing/error cells stay in denominators."""
    out = []
    for source, mu, method in entries:
        base = dict(source_label=source.label, method=method, mu=mu if mu is not None else "n/a",
                    note=SENSITIVITY_NOTE, source=source.label if source.meta.get("path") else "archived:" + str(source.meta.get("reference")))
        keys = list(source.declared)
        for family in sorted({k[0] for k in keys}):
            fam = [k for k in keys if k[0] == family]
            seeds = sorted({k[3] for k in fam if k[3] is not None}) or [None]
            for seed in seeds:
                sub = [k for k in fam if k[3] == seed]
                splits = sorted({SPLIT_LABEL.get(k[1], k[1]) for k in sub}, key=_split_order)
                for split in splits:
                    out.append(single_aggregate(source, [k for k in sub if SPLIT_LABEL.get(k[1], k[1]) == split],
                                                **base, family=family, training_seed=seed, split=split))
                out.append(single_aggregate(source, sub, **base, family=family, training_seed=seed,
                                            split=TOTAL_LABEL))
    order = {"ID": 0, "OOD": 1, TOTAL_LABEL: 2}
    return sorted(out, key=lambda r: (r["family"], str(r["training_seed"]), order.get(r["split"], 3),
                                      r["mu"] if isinstance(r["mu"], float) else 99.0, r["method"]))


def sensitivity_main(argv):
    parser = argparse.ArgumentParser(prog="python -m edgeslide_ext.matched sensitivity",
                                     description="Per-mu outcome table for the " + SENSITIVITY_NOTE)
    parser.add_argument("--run", action="append", required=True,
                        help="run dir; mu read from protocol 'fixed_effective_mu' (repeatable)")
    parser.add_argument("--oracle", action="store_true",
                        help="add the archived main Oracle rows (different, privileged method; MPPI only)")
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    entries = []
    for run in args.run:
        mu, method = run_mu(run)
        src = load_run(run, label=Path(run).name)
        entries.append((src, mu, method))
    if args.oracle:
        entries.append((oracle_source(), None, ORACLE_METHOD))
    rows = sensitivity_rows(entries)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "sensitivity.csv", rows)
    meta = {"note": SENSITIVITY_NOTE, "denominator_rule": "every declared case counted; absent rows 'missing'",
            "intervals": "none (no CI, test or bootstrap)", "oracle": ORACLE_METHOD if args.oracle else None,
            "runs": [{"path": e[0].meta.get("path"), "mu": e[1], "method": e[2], "declared": len(e[0].declared),
                      "rows_found": len(e[0].rows), "max_steps_override": e[0].meta.get("max_steps_override")}
                     for e in entries]}
    write_json(out / "sensitivity.json", {"meta": meta, "rows": rows})
    for r in rows:
        print(f"{r['family']:4s} seed={str(r['training_seed']):6s} {r['split']:26s} mu={str(r['mu']):5s} "
              f"{r['method'][:28]:28s} n={r['n_declared']:3d} S/F/T/E/M={r['successes']}/{r['falls']}/"
              f"{r['timeouts']}/{r['execution_errors']}/{r['missing']}")
    return 0


def main(argv=None):
    import sys
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "sensitivity":
        return sensitivity_main(argv[1:])
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--adaptive", action="append", default=[], help="adaptive run dir (repeatable)")
    parser.add_argument("--fixed", action="append", default=[], help="fixed-0.05 run dir (repeatable, same order)")
    parser.add_argument("--adaptive-label", default="adaptive")
    parser.add_argument("--fixed-label", default="fixed005")
    parser.add_argument("--a", action="append", default=[], help="generic run dir a (repeatable)")
    parser.add_argument("--b", action="append", default=[], help="generic run dir b (repeatable, same order)")
    parser.add_argument("--a-label", default="a")
    parser.add_argument("--b-label", default="b")
    parser.add_argument("--reference", choices=["auto", "baseline", "ppo"], default=None,
                        help="adaptive/fixed only: also pair each run against the archived N2/N3 rows")
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    if bool(args.adaptive or args.fixed) == bool(args.a or args.b):
        parser.error("give either --adaptive/--fixed pairs or generic --a/--b pairs")
    if args.a or args.b:
        if args.reference:
            parser.error("--reference applies to --adaptive/--fixed (archived N2/N3) only")
        firsts, seconds, la, lb = args.a, args.b, args.a_label, args.b_label
    else:
        firsts, seconds, la, lb = args.adaptive, args.fixed, args.adaptive_label, args.fixed_label
    if len(firsts) != len(seconds):
        parser.error("first and second run dirs must be given the same number of times")
    pairs = [(load_run(a, la), load_run(f, lb)) for a, f in zip(firsts, seconds)]
    cases, agg, meta = compare(pairs, args.reference)
    write_outputs(args.output, cases, agg, meta)
    for row in agg:
        print(f"{row['comparison']:40s} {row['row_label']:42s} n={row['n_declared']:3d} "
              f"S {row['successes_a']}/{row['successes_b']} F {row['falls_a']}/{row['falls_b']} "
              f"T {row['timeouts_a']}/{row['timeouts_b']} E {row['execution_errors_a']}/{row['execution_errors_b']} "
              f"M {row['missing_a']}/{row['missing_b']} gained {row['successes_gained']} lost {row['successes_lost']} "
              f"prev {row['falls_prevented']} intro {row['falls_introduced']}")
    for w in meta["warnings"]:
        print("WARNING:", w)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
