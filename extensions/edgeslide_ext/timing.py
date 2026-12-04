"""Per-source controller-compute timing tables (never pooled across hosts or configurations).

Usage::

    python -m edgeslide_ext.timing [--run RUN_DIR [--label LABEL]]... [--archived baseline|ppo]... --output OUT_DIR

Controller compute per control = planner/inference (plan_ms) + filter (filter_ms) + arm QP (qp_ms);
reset, physics and core_ms are excluded. This is v1's ``controller_times_ms``. When per-case npz
files exist, the components are read from them and their sum is checked against the row values.

The budget is the control period, derived from the unchanged env config (sim.timestep x
sim.frame_skip, asserted to be 0.04 s = 40 ms). A control "exceeds" the budget only if strictly
greater than 40 ms. Percentiles use numpy's default linear interpolation over individual controls.

Every run directory and every archived reference is its own source; rows are per source x
controller x variant x training seed (plus, within one source only, an all-seeds row for PPO).
"""
from __future__ import annotations

import argparse
import json
import math
import platform
from collections import OrderedDict, defaultdict
from pathlib import Path

import numpy as np

import edgeslide_ext
from edgeslide_ext.matched import load_run, write_csv, write_json

ARCHIVED_CONTROLLERS = {"baseline": ("N2",), "ppo": ("N3",)}
FAMILY = {"N2": "mppi", "N3": "ppo"}
COMPONENTS = ("plan_ms", "filter_ms", "qp_ms")
INTERPRETATION_LIMITS = [
    "Offline simulated timing is not a real-time hardware capability claim: it depends on the host CPU, load, "
    "worker/thread counts and concurrent batches recorded per source, and excludes physics, reset, sensing and "
    "communication latency.",
    "Faster offline execution does not imply improved simulated safety or task performance; timing and outcomes "
    "are separate measurements.",
    "Sources (archived reference, each fresh host/configuration) are never pooled; compare them only as "
    "separately measured conditions.",
    "Archived reference host/configuration is unknown; archived values describe the recorded host/load only.",
]
ARCHIVED_N2_CLAIM = 0.956


def control_budget_ms(env_config_path=None) -> float:
    import yaml
    path = Path(env_config_path) if env_config_path else edgeslide_ext.V1_ROOT / "configs" / "env.yaml"
    cfg = yaml.safe_load(path.read_text())
    period = float(cfg["sim"]["timestep"]) * int(cfg["sim"]["frame_skip"])
    assert math.isclose(period, 0.04, rel_tol=0, abs_tol=1e-12), f"control period {period} s != 0.04 s"
    return 40.0


def stats(values, budget_ms=40.0) -> dict:
    v = np.asarray(values, dtype=float)
    if v.size == 0:
        return {"controls": 0, "controls_over_budget": 0, "fraction_over_budget": None, "p50_ms": None,
                "p95_ms": None, "p99_ms": None, "max_ms": None, "mean_ms": None}
    over = int(np.count_nonzero(v > budget_ms))
    p50, p95, p99 = np.percentile(v, [50, 95, 99])
    return {"controls": int(v.size), "controls_over_budget": over, "fraction_over_budget": over / v.size,
            "p50_ms": float(p50), "p95_ms": float(p95), "p99_ms": float(p99), "max_ms": float(v.max()),
            "mean_ms": float(v.mean())}


# ------------------------------------------------------------------------------------- host info


_HOST_KEYS = OrderedDict([
    ("cpu_model", ("cpu_model", "model_name", "processor")),
    ("nproc", ("nproc", "cpu_count", "logical_cpus", "os_cpu_count")),
    ("workers", ("workers", "worker_count", "n_workers")),
    ("rollout_threads", ("rollout_threads", "mppi_rollout_threads")),
    ("concurrent_batches", ("concurrent_batches", "concurrency", "concurrent_runs", "concurrent")),
    ("hostname", ("hostname", "host_name", "node", "hostname_sha256")),
    ("affinity_cpus", ("affinity_cpus",)),
])


def _flatten(obj, prefix=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from _flatten(v, f"{prefix}{k}.")
    else:
        yield prefix[:-1], obj


def host_info(protocol: dict) -> dict:
    flat = [(k, v) for k, v in _flatten({k: v for k, v in protocol.items()
                                         if k not in ("declared_cases", "manifest", "cases", "specs", "case_ids")})
            if not isinstance(v, list)]
    info = {}
    for field, names in _HOST_KEYS.items():
        value = "unknown"
        for key, val in flat:
            leaf = key.rsplit(".", 1)[-1].lower()
            if leaf in names and val not in (None, ""):
                value = val
                break
        info[field] = value
    if isinstance(info["hostname"], str) and len(info["hostname"]) == 64:
        info["hostname"] = "sha256:" + info["hostname"][:12]
    load = (protocol.get("host_start") or {}).get("loadavg_1_5_15")
    info["loadavg_1min_at_start"] = load[0] if load else "unknown"
    return info


def config_id(info: dict) -> str:
    return (f"w{info['workers']}-rt{info['rollout_threads']}-cb{info['concurrent_batches']}"
            f"-np{info['nproc']}").replace(" ", "")


def config_string(info: dict) -> str:
    """Host/config identity (load average is recorded per row but is not part of the identity)."""
    keys = ("cpu_model", "nproc", "affinity_cpus", "workers", "rollout_threads", "concurrent_batches", "hostname")
    return "; ".join(f"{k}={info[k]}" for k in keys)


# ------------------------------------------------------------------------------------- sources


def _npz_components(run: Path, case_id: str):
    for path in (run / f"{case_id}.npz", *run.glob(f"**/{case_id}.npz")):
        if path.is_file():
            with np.load(path) as data:
                if all(c in data.files for c in COMPONENTS):
                    return {c: np.asarray(data[c], dtype=float) for c in COMPONENTS}
            return None
    return None


def run_samples(run_dir, label=None):
    """Yield (group_meta, per-control compute array, component dict or None, consistency) for one run."""
    run = Path(run_dir)
    src = load_run(run)
    protocol = json.loads((run / "protocol.json").read_text())
    info = host_info(protocol)
    if (protocol.get("family") or src.meta["family"]) == "ppo":
        info["rollout_threads"] = "na-ppo"  # MPPI rollout threads are not used by the PPO family
    if protocol.get("max_steps") not in (None, ""):
        info["max_steps_override"] = protocol["max_steps"]
    source_label = label or protocol.get("source_label") or f"fresh-local-{config_id(info)}"
    groups = defaultdict(lambda: {"values": [], "comp": {c: [] for c in COMPONENTS}, "npz_cases": 0,
                                  "cases": 0, "max_abs_diff": 0.0, "length_mismatch": 0})
    for key, row in src.rows.items():  # load_run already excludes friction-ratio sweep cells
        controller = row.get("controller")
        g = groups[(controller, row.get("training_seed"))]
        times = np.asarray(row.get("controller_times_ms") or [], dtype=float)
        g["values"].append(times)
        g["cases"] += 1
        comp = _npz_components(run, row["case_id"]) if row.get("case_id") else None
        if comp is not None:
            total = comp["plan_ms"] + comp["filter_ms"] + comp["qp_ms"]
            if total.shape != times.shape:
                g["length_mismatch"] += 1
            else:
                g["max_abs_diff"] = max(g["max_abs_diff"], float(np.max(np.abs(total - times))) if times.size else 0.)
            for c in COMPONENTS:
                g["comp"][c].append(comp[c])
            g["npz_cases"] += 1
    variant = src.meta["variant"]
    for (controller, ts), g in sorted(groups.items(), key=lambda kv: str(kv[0])):
        comp = None
        if g["npz_cases"] == g["cases"] and g["cases"]:
            comp = {c: np.concatenate(g["comp"][c]) for c in COMPONENTS}
        meta = {"source_label": source_label, "source_kind": "fresh", "source_path": str(run.resolve()),
                "family": FAMILY.get(controller, src.meta["family"]), "controller": controller, "variant": variant,
                "training_seed": ts, "suite": "run", "episodes": g["cases"],
                "declared_episodes": len(src.declared), **info, "host_config": config_string(info),
                "config_id": config_id(info),
                "component_npz_cases": g["npz_cases"],
                "component_sum_vs_row_max_abs_diff_ms": g["max_abs_diff"] if g["npz_cases"] else None,
                "component_length_mismatch_cases": g["length_mismatch"]}
        yield meta, np.concatenate(g["values"]) if g["values"] else np.zeros(0), comp


def archived_samples(name):
    from reproduce.common import read_reference
    data = read_reference(name)
    groups = defaultdict(list)
    for row in data["episodes"]:
        if row["controller"] not in ARCHIVED_CONTROLLERS[name]:
            continue
        suite = "main" if row["suite"] == "main" or row["suite"].startswith("trained_seed") else row["suite"]
        groups[(suite, row["controller"], row.get("training_seed"))].append(row)
    info = {**{k: "unknown" for k in _HOST_KEYS}, "loadavg_1min_at_start": "unknown"}
    for (suite, controller, ts), rows in sorted(groups.items(), key=lambda kv: str(kv[0])):
        values = np.concatenate([np.asarray(r["controller_times_ms"], dtype=float) for r in rows])
        meta = {"source_label": "archived-reference", "source_kind": "archived", "source_path": f"reference:{name}",
                "family": FAMILY[controller], "controller": controller, "variant": "archived_original",
                "training_seed": ts, "suite": suite, "episodes": len(rows), "declared_episodes": len(rows),
                **info, "host_config": "unknown (archived reference)", "config_id": "archived-unknown",
                "component_npz_cases": 0, "component_sum_vs_row_max_abs_diff_ms": None,
                "component_length_mismatch_cases": 0,
                "note": "components unavailable: archived trajectories hold array digests only"}
        yield meta, values, None


# ------------------------------------------------------------------------------------- tables


def build(runs, archived, budget_ms):
    rows, samples = [], {}
    collected = []
    for run_dir, label in runs:
        collected += list(run_samples(run_dir, label))
    for name in archived:
        collected += list(archived_samples(name))
    # PPO all-seeds row within a single source only (same host/config); never across sources.
    by_source = defaultdict(list)
    for meta, values, comp in collected:
        by_source[(meta["source_label"], meta["source_path"], meta["suite"], meta["controller"], meta["variant"])].append(
            (meta, values, comp))
    final = []
    for key, items in by_source.items():
        final += items
        seeds = [m["training_seed"] for m, _, _ in items if m["training_seed"] is not None]
        if len(seeds) > 1:
            meta = dict(items[0][0], training_seed="all_seeds_within_source",
                        episodes=sum(m["episodes"] for m, _, _ in items),
                        note=(items[0][0].get("note", "") + "; " if items[0][0].get("note") else "")
                        + "descriptive: controls from dependent policies on shared scenes, same source only")
            comps = [c for _, _, c in items]
            comp = ({c: np.concatenate([x[c] for x in comps]) for c in COMPONENTS}
                    if all(x is not None for x in comps) else None)
            final.append((meta, np.concatenate([v for _, v, _ in items]), comp))
    for i, (meta, values, comp) in enumerate(final):
        gid = f"g{i:03d}"
        row = {"group_id": gid, **meta, "budget_ms": budget_ms, "budget_rule": "control > 40 ms (strict)",
               **stats(values, budget_ms)}
        if comp is not None:
            for c in COMPONENTS:
                s = stats(comp[c], budget_ms)
                row[f"{c}_mean"] = s["mean_ms"]
                row[f"{c}_p95"] = s["p95_ms"]
            recomputed = comp["plan_ms"] + comp["filter_ms"] + comp["qp_ms"]
            row["compute_from_components_fraction_over_budget"] = stats(recomputed, budget_ms)["fraction_over_budget"]
        else:
            for c in COMPONENTS:
                row[f"{c}_mean"] = None
                row[f"{c}_p95"] = None
        rows.append(row)
        samples[gid] = values
    return rows, samples


def claim_check(rows):
    for row in rows:
        if (row["source_kind"] == "archived" and row["controller"] == "N2" and row["suite"] == "main"):
            frac = row["fraction_over_budget"]
            return {"claim": "archived main N2: ~95.6% of controls > 40 ms", "claimed_fraction": ARCHIVED_N2_CLAIM,
                    "computed_fraction": frac, "controls": row["controls"],
                    "controls_over_budget": row["controls_over_budget"],
                    "consistent_to_0.1pct": abs(frac - ARCHIVED_N2_CLAIM) < 5e-4}
    return None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", action="append", default=[], help="run directory (repeatable)")
    parser.add_argument("--label", action="append", default=[],
                        help="source label for the matching --run (optional, same order)")
    parser.add_argument("--archived", action="append", default=[], choices=["baseline", "ppo"])
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    if len(args.label) > len(args.run):
        parser.error("more --label than --run")
    if not args.run and not args.archived:
        parser.error("give at least one --run or --archived")
    labels = args.label + [None] * (len(args.run) - len(args.label))
    budget = control_budget_ms()
    rows, samples = build(list(zip(args.run, labels)), args.archived, budget)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "timing_table.csv", rows)
    np.savez_compressed(out / "timing_samples.npz", **samples)
    meta = {"budget_ms": budget, "budget_derivation": "sim.timestep x sim.frame_skip = 0.002 s x 20 = 0.04 s",
            "exceedance_rule": "strictly > 40 ms", "compute_definition": "plan_ms + filter_ms + qp_ms per control; "
            "reset, physics and core_ms excluded", "percentile_method": "numpy linear interpolation over controls",
            "pooling": "none across sources (archived reference / each fresh host-configuration)",
            "archived_claim_check": claim_check(rows), "interpretation_limits": INTERPRETATION_LIMITS,
            "analysis_host": platform.node(), "samples_file": "timing_samples.npz (arrays keyed by group_id)"}
    write_json(out / "timing_table.json", {"meta": meta, "rows": rows})
    def f(x, nd=2):
        return "na" if x is None else f"{x:.{nd}f}"
    for r in rows:
        print(f"{r['source_label']:28s} {r['suite']:6s} {r['controller']} {str(r['variant']):18s} "
              f"seed={str(r['training_seed']):26s} n={r['controls']:6d} >40ms={r['controls_over_budget']:6d} "
              f"({f(100 * r['fraction_over_budget'] if r['fraction_over_budget'] is not None else None)}%) "
              f"p50={f(r['p50_ms'])} p95={f(r['p95_ms'])} p99={f(r['p99_ms'])} max={f(r['max_ms'], 1)} "
              f"mean={f(r['mean_ms'])}")
    if meta["archived_claim_check"]:
        print("claim check:", meta["archived_claim_check"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
