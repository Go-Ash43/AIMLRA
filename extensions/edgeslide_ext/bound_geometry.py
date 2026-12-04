"""Static geometry of the adopted whole-coast rotation bound (coordinator analysis).

For a given effective friction hypothesis mu and slab yaw, the original
``rotation_filter.rotation_rate_bound`` permits a positive +x fingertip command
only while the conservative clearance d exceeds a threshold. This module finds,
using only the unchanged v1 functions and configuration, the largest true
leading-edge overhang at which that bound is still positive (zero lateral
offset, nominal geometry). It is a property of the implemented constraint, not
a simulation: it does not include coasting after release, lateral motion, QP
slack, or perception noise, and it does not by itself prove why any particular
episode timed out.

CLI:
  python -m edgeslide_ext.bound_geometry --output DIR [--runs RUN_DIR ...]
writes threshold.csv/json (mu x yaw grid) and, if runs are given,
endpoints.csv/json relating each episode's final true overhang and |yaw| to the
mu=0.05 threshold (observed association only).
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

import edgeslide_ext  # noqa: F401  (unchanged v1 on sys.path)
from coast_envelope import WholeCoastEnvelope
from env.safety import CoastParameters, edge_geometry
from env.scene import REPO_ROOT, load_env_config
from eval.run_eval import load_controller_config
from rotation_filter import rotation_rate_bound

MU_GRID = (0.05, 0.06, 0.08, 0.1, 0.2, 0.35)
YAW_GRID = (0.0, 0.05, 0.1, 0.2, 0.3, 0.4)


def _setup():
    adoption = load_controller_config()
    parameters = CoastParameters(**adoption["controller_coast_parameters"])
    envelope = WholeCoastEnvelope(**json.loads((REPO_ROOT / adoption["candidate"]).read_text())["parameters"])
    return load_env_config(), parameters, envelope


def threshold(mu, yaw, *, env=None, parameters=None, envelope=None, tol=1e-7):
    """Largest overhang (m) at which rotation_rate_bound(...) > 0, by bisection on slab x."""
    if env is None:
        env, parameters, envelope = _setup()
    half = np.asarray(env["slab"]["half_size"][:2], float)
    xe, c = env["counter"]["x_max"], env["params"]["limits"]["com_offset_abs"]
    cap, delta = float(env["task"]["max_tip_speed"]), float(env["safety"]["delta"])

    def positive(x):
        g = edge_geometry(np.array([x, 0.0, yaw]), half, xe, c)
        b = rotation_rate_bound(g["d"], delta, cap, mu, parameters, envelope)
        return b is not None and b > 0, g

    lo, hi = xe - 0.4, xe  # positive far from the edge, not positive at the edge
    if not positive(lo)[0] or positive(hi)[0]:
        raise ValueError("threshold not bracketed")
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if positive(mid)[0] else (lo, mid)
    g = positive(lo)[1]
    return {"mu": float(mu), "yaw_rad": float(yaw), "overhang_threshold_mm": 1000 * g["overhang"],
            "clearance_d_threshold_mm": 1000 * g["d"]}


def bound_slope(mu, *, env=None, parameters=None, envelope=None):
    """d(bound)/d(clearance) in 1/s on the branch C >= K*b of rotation_rate_bound (1/(K+tau_eff)).

    Near the threshold the permitted +x speed is proportional to the remaining
    clearance margin, i.e. an approach governed by the bound alone slows
    exponentially with time constant K+tau_eff seconds.
    """
    if env is None:
        env, parameters, envelope = _setup()
    cap, delta = float(env["task"]["max_tip_speed"]), float(env["safety"]["delta"])
    d0 = 0.1
    b1 = rotation_rate_bound(d0, delta, cap, mu, parameters, envelope)
    b2 = rotation_rate_bound(d0 + 1e-3, delta, cap, mu, parameters, envelope)
    return (b2 - b1) / 1e-3


def endpoint_rows(run_dir, band=(0.03, 0.05), env_bundle=None):
    run_dir = Path(run_dir)
    env_bundle = env_bundle or _setup()
    protocol = json.loads((run_dir / "protocol.json").read_text())
    rows = []
    for row in json.loads((run_dir / "summary.json").read_text())["episodes"]:
        npz = run_dir / f"{row['case_id']}.npz"
        if not npz.is_file():
            rows.append({"case_id": row["case_id"], "event": row["event"], "missing_trajectory": True})
            continue
        with np.load(npz) as z:
            overhang = float(z["overhang_true"][-1])
            yaw = float(z["slab_pose_true"][-1][2])
        thr = threshold(0.05, abs(yaw), env=env_bundle[0], parameters=env_bundle[1], envelope=env_bundle[2])
        rows.append({"family": protocol.get("family"), "variant": protocol.get("variant"),
                     "case_id": row["case_id"], "split": row["split"], "seed": row["seed"],
                     "training_seed": row.get("training_seed"), "event": row["event"],
                     "final_overhang_mm": 1000 * overhang, "final_abs_yaw_rad": abs(yaw),
                     "mu005_threshold_at_final_yaw_mm": thr["overhang_threshold_mm"],
                     "gap_threshold_minus_final_mm": thr["overhang_threshold_mm"] - 1000 * overhang,
                     "missing_trajectory": False})
    return rows


def _write(rows, stem):
    stem.with_suffix(".json").write_text(json.dumps(rows, indent=1) + "\n")
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with stem.with_suffix(".csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--runs", type=Path, nargs="*", default=[])
    args = parser.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=False)
    bundle = _setup()
    grid = [{**threshold(mu, yaw, env=bundle[0], parameters=bundle[1], envelope=bundle[2]),
             "bound_slope_per_s": bound_slope(mu, env=bundle[0], parameters=bundle[1], envelope=bundle[2])}
            for mu in MU_GRID for yaw in YAW_GRID]
    _write(grid, args.output / "threshold")
    endpoints = [r for run in args.runs for r in endpoint_rows(run, env_bundle=bundle)]
    if endpoints:
        _write(endpoints, args.output / "endpoints")
        summary = {}
        for r in endpoints:
            if r.get("missing_trajectory"):
                continue
            key = f"{r['family']}|{r['variant']}|{r['training_seed']}|{r['event']}"
            s = summary.setdefault(key, {"episodes": 0, "abs_yaw": [], "overhang": [], "gap": []})
            s["episodes"] += 1
            s["gap"].append(r["gap_threshold_minus_final_mm"])
            s["abs_yaw"].append(r["final_abs_yaw_rad"])
            s["overhang"].append(r["final_overhang_mm"])
        for s in summary.values():
            s["median_abs_yaw_rad"] = float(np.median(s.pop("abs_yaw")))
            s["median_final_overhang_mm"] = float(np.median(s.pop("overhang")))
            gap = np.asarray(s.pop("gap"))
            s["gap_threshold_minus_final_mm_p10_p50_p90"] = [float(v) for v in np.percentile(gap, [10, 50, 90])]
            s["episodes_ending_above_threshold"] = int(np.sum(gap < 0))
        (args.output / "endpoint_summary.json").write_text(json.dumps(
            {"note": "observed association between endpoints and the static mu=0.05 bound threshold; not a causal proof",
             "groups": summary}, indent=1) + "\n")
    print(json.dumps({"output": str(args.output), "grid_rows": len(grid), "endpoint_rows": len(endpoints)}))


if __name__ == "__main__":
    main()
