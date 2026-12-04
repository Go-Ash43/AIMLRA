"""Friction calibration on the fixed launch matrix."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import copy
import math
import statistics
import mujoco
import numpy as np
import yaml
from env.contacts import classify_contacts, refresh_positions
from env.params import NominalParams, SlabParams, apply_params
from env.scene import CONES, REPO_ROOT, SceneIds, build_model, load_env_config, reset_to_start, yaw_quat
DEFAULT_CAL_CONFIG = REPO_ROOT / 'configs/calibration.yaml'

def load_calibration_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load `configs/calibration.yaml`."""
    with open(path or DEFAULT_CAL_CONFIG, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def rel_spread(values: list[float]) -> float:
    """Relative spread (max - min) / mean; NaN for fewer than two values."""
    if len(values) < 2:
        return float("nan")
    return (max(values) - min(values)) / statistics.fmean(values)


def direction_vector(deg: float) -> np.ndarray:
    """Unit planar vector at `deg` from world +x."""
    r = math.radians(deg)
    return np.array([math.cos(r), math.sin(r)])


@dataclass
class CalibSetup:
    """A compiled scene for one cone, with the arm parked and nominal parameters captured."""

    cfg: dict[str, Any]
    fcfg: dict[str, Any]
    cone: str
    model: mujoco.MjModel
    ids: SceneIds
    nominal: NominalParams

    @classmethod
    def build(cls, cfg: dict[str, Any], fcfg: dict[str, Any], cone: str) -> "CalibSetup":
        model, ids = build_model(cfg, float(fcfg["cabinet_height"]))
        model.opt.cone = CONES[cone]
        return cls(cfg, fcfg, cone, model, ids, NominalParams.capture(model, ids))

    @property
    def g(self) -> float:
        return float(np.linalg.norm(self.model.opt.gravity))

    @property
    def dt(self) -> float:
        return float(self.model.opt.timestep)


def preflight(cfg: dict[str, Any], fcfg: dict[str, Any], start_xy: list[float], deg: float,
              speed: float, mu: float, g: float) -> None:
    """Raise ValueError unless the launch has room and clears the robot base.

    With a pessimistic mu_eff = factor * mu, the predicted stop keeps the whole
    (axis-aligned) slab footprint `edge_margin` inside every counter edge, and the swept
    footprint stays outside the base keep-out circle.
    """
    if float(fcfg["slab_yaw"]) != 0.0:
        raise ValueError("calibration assumes slab_yaw = 0 (room table)")
    pf = fcfg["preflight"]
    hx, hy = cfg["slab"]["half_size"][0], cfg["slab"]["half_size"][1]
    c = cfg["counter"]
    m = float(pf["edge_margin"]) - 1e-9  # tolerance for float rounding at exact boundaries
    d_max = speed**2 / (2.0 * float(pf["mu_eff_factor"]) * mu * g)
    start = np.asarray(start_xy, dtype=float)
    end = start + d_max * direction_vector(deg)
    for name, p in (("start", start), ("predicted stop", end)):
        if not (c["x_min"] + hx + m <= p[0] <= c["x_max"] - hx - m
                and -c["y_half"] + hy + m <= p[1] <= c["y_half"] - hy - m):
            raise ValueError(f"{name} {p.round(3).tolist()} leaves the counter margin "
                             f"(deg {deg}, v {speed}, mu {mu}, d_max {d_max:.3f})")
    seg = end - start
    tpar = float(np.clip(-start @ seg / (seg @ seg), 0.0, 1.0)) if seg @ seg > 0 else 0.0
    closest = float(np.linalg.norm(start + tpar * seg))
    if closest < float(pf["base_keepout_radius"]) + math.hypot(hx, hy):
        raise ValueError(f"swept footprint passes within {closest:.3f} m of the base axis (deg {deg})")


def fit_slide(t: np.ndarray, v: np.ndarray, v0: float, dt: float, fit: dict[str, Any], g: float) -> dict[str, Any]:
    """Slope fit v = v_a - a t over the sliding window, plus curvature a = a0 + b v."""
    idx = np.flatnonzero((t >= float(fit["skip_time"])) & (v >= float(fit["stop_speed"])))
    out: dict[str, Any] = {"n_fit": int(len(idx)), "slope_valid": False, "mu_eff_slope": None,
                           "r2": None, "a0": None, "b": None, "curvature_rel": None}
    if len(idx) < int(fit["min_samples"]):
        return out
    coef = np.polyfit(t[idx], v[idx], 1)
    pred = np.polyval(coef, t[idx])
    ss_res = float(np.sum((v[idx] - pred) ** 2))
    ss_tot = float(np.sum((v[idx] - v[idx].mean()) ** 2))
    out.update({
        "slope_valid": True,
        "mu_eff_slope": float(-coef[0] / g),
        "r2": 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0,
    })
    inner = idx[(idx > 0) & (idx < len(v) - 1)]
    if len(inner) >= 2:
        acc = -(v[inner + 1] - v[inner - 1]) / (2.0 * dt)  # deceleration, positive
        b, a0 = np.polyfit(v[inner], acc, 1)
        out.update({"a0": float(a0), "b": float(b),
                    "curvature_rel": float(abs(b) * v0 / a0) if a0 > 0 else None})
    return out


def run_launch(setup: CalibSetup, mu: float, mass: float, speed: float, deg: float,
               start_xy: list[float]) -> dict[str, Any]:
    """Launch the slab once; return measurements, validity flags and the trace."""
    cfg, fcfg, model, ids = setup.cfg, setup.fcfg, setup.model, setup.ids
    preflight(cfg, fcfg, start_xy, deg, speed, mu, setup.g)
    apply_params(model, ids, setup.nominal, SlabParams(mu, mass, (0.0, 0.0)), cfg["params"]["limits"])
    data = mujoco.MjData(model)
    reset_to_start(model, data, ids, cfg, np.array(fcfg["arm_q"], dtype=float))
    adr, dof, b = ids.slab_qpos_adr, ids.slab_dof_adr, ids.slab_body
    hz = float(cfg["slab"]["half_size"][2])
    data.qpos[adr:adr + 3] = [start_xy[0], start_xy[1], hz]
    data.qpos[adr + 3:adr + 7] = yaw_quat(float(fcfg["slab_yaw"]))
    mujoco.mj_forward(model, data)

    sup = fcfg["support"]
    reasons: set[str] = set()
    z_ref = [hz]

    def step_and_check() -> None:
        mujoco.mj_step(model, data)
        refresh_positions(model, data)
        for c in classify_contacts(model, data, ids):
            if c.kind != "slab_counter":
                reasons.add(f"contact:{c.kind}:{c.name1}-{c.name2}")
        if z_ref[0] - float(data.xipos[b][2]) > float(sup["max_z_drop"]):
            reasons.add("support:z_drop")
        if math.acos(max(-1.0, min(1.0, float(data.xmat[b][8])))) > float(sup["max_tilt"]):
            reasons.add("support:tilt")

    for _ in range(int(round(float(fcfg["settle_time"]) / setup.dt))):
        step_and_check()
    z_ref[0] = float(data.xipos[b][2])
    p_launch = data.xipos[b][:2].copy()
    u = direction_vector(deg)
    data.qvel[dof:dof + 6] = 0.0
    data.qvel[dof:dof + 2] = speed * u
    v0 = float(np.linalg.norm(data.qvel[dof:dof + 2]))  # actual launch speed after settling

    hold = int(round(float(fcfg["rest_hold"]) / setup.dt))
    max_steps = int(round(float(fcfg["max_time"]) / setup.dt))
    ts, vs, xs, ys, wzs = [0.0], [v0], [float(p_launch[0])], [float(p_launch[1])], [0.0]
    below, reached_rest = 0, False
    for k in range(1, max_steps + 1):
        step_and_check()
        v = float(np.linalg.norm(data.qvel[dof:dof + 2]))
        ts.append(k * setup.dt)
        vs.append(v)
        xs.append(float(data.xipos[b][0]))
        ys.append(float(data.xipos[b][1]))
        wzs.append(float(data.qvel[dof + 5]))
        below = below + 1 if v < float(fcfg["rest_speed"]) else 0
        if below >= hold:
            reached_rest = True
            break
    if not reached_rest:
        reasons.add("no_rest_within_max_time")
    p_rest = data.xipos[b][:2].copy()
    c = cfg["counter"]
    if not (c["x_min"] <= p_rest[0] <= c["x_max"] and abs(p_rest[1]) <= c["y_half"]):
        reasons.add("support:com_off_counter")

    dist = float(np.linalg.norm(p_rest - p_launch))
    t, v = np.array(ts), np.array(vs)
    fit = fit_slide(t, v, v0, setup.dt, fcfg["fit"], setup.g)
    mu_eff_dist = v0**2 / (2.0 * setup.g * dist) if dist > 0 else None
    agree = None
    if fit["slope_valid"] and mu_eff_dist:
        agree = abs(fit["mu_eff_slope"] - mu_eff_dist) / mu_eff_dist
    return {
        "cone": setup.cone, "mu": mu, "mass": mass, "speed": speed, "direction_deg": deg,
        "start_x": start_xy[0], "start_y": start_xy[1], "v0": v0,
        "distance": dist, "mu_eff_dist": mu_eff_dist, **fit, "slope_vs_dist": agree,
        "duration": float(t[-1]), "max_abs_wz": float(np.max(np.abs(wzs))),
        "low_precision": dist < float(fcfg["low_precision_distance"]),
        "physical_valid": not reasons, "invalid_reasons": ";".join(sorted(reasons)),
        "_trace": {"t": t, "v": v, "x": np.array(xs), "y": np.array(ys), "wz": np.array(wzs)},
    }


def run_plan(cfg: dict[str, Any], fcfg: dict[str, Any]) -> list[dict[str, Any]]:
    """All (mu, mass, speed, direction, start) runs: the main grid + the extra masses."""
    nominal_mass = float(cfg["slab"]["mass"])
    starts = {float(d["deg"]): d["start"] for d in fcfg["directions"]}
    plan = [{"mu": mu, "mass": nominal_mass, "speed": v, "deg": float(d["deg"]), "start": d["start"]}
            for mu in fcfg["mu"] for v in fcfg["speeds"] for d in fcfg["directions"]]
    mg = fcfg["mass_grid"]
    for mu in fcfg["mu"]:
        for mass in mg["masses"]:
            if float(mass) != nominal_mass:
                plan.append({"mu": mu, "mass": float(mass), "speed": float(mg["speed"]),
                             "deg": float(mg["direction_deg"]), "start": starts[float(mg["direction_deg"])]})
    return plan


def group_status(runs: list[dict[str, Any]], tol: float, min_n: int, key: str | None = None) -> dict[str, Any]:
    """Spread gate for one comparison group of runs (mu_eff_dist values).

    - "not_assessed": a run is missing or physically invalid, a value is non-finite, or
      there are fewer than `min_n` precise runs (some precise, some low-precision counts as
      incomplete evidence when `key` names the compared variable).
    - "excluded_low_precision": all runs valid but all below the low-precision distance.
    - "pass" / "fail": spread (max - min) / mean of the precise values vs `tol`.
    """
    out: dict[str, Any] = {"n_runs": len(runs), "n_precise": 0, "spread": None, "mean": None, "values": {}}
    if not runs or not all(r["physical_valid"] for r in runs):
        return {**out, "status": "not_assessed", "why": "missing or physically invalid runs"}
    precise = [r for r in runs if not r["low_precision"]]
    vals = [r["mu_eff_dist"] for r in precise]
    out["n_precise"] = len(precise)
    if key is not None:
        out["values"] = {str(r[key]): r["mu_eff_dist"] for r in precise}
    if not precise:
        return {**out, "status": "excluded_low_precision", "why": "all runs below low_precision_distance"}
    if not all(v is not None and math.isfinite(v) for v in vals):
        return {**out, "status": "not_assessed", "why": "non-finite mu_eff"}
    if len(precise) < min_n:
        return {**out, "status": "not_assessed", "why": f"{len(precise)} precise runs < {min_n}"}
    spread = rel_spread(vals)
    out.update({"spread": spread, "mean": statistics.fmean(vals)})
    return {**out, "status": "pass" if spread <= tol else "fail"}


def summarize(results: list[dict[str, Any]], cfg: dict[str, Any], fcfg: dict[str, Any]) -> dict[str, Any]:
    """Acceptance checks, gates and (only if adoption-eligible) the mu -> mu_eff map for one cone."""
    tol = fcfg["tolerances"]
    nominal_mass = float(cfg["slab"]["mass"])
    valid = [r for r in results if r["physical_valid"]]
    precise = [r for r in valid if not r["low_precision"]]
    mus = sorted(float(m) for m in fcfg["mu"])  # expected values come from config, not results

    # Grid completeness against the planned runs: missing, duplicate and unplanned rows.
    def ident(mu, mass, speed, deg):
        return (float(mu), float(mass), float(speed), float(deg))

    expected = [ident(p["mu"], p["mass"], p["speed"], p["deg"]) for p in run_plan(cfg, fcfg)]
    present = [ident(r["mu"], r["mass"], r["speed"], r["direction_deg"]) for r in results]
    grid = {
        "missing": sorted(set(expected) - set(present)),
        "duplicates": sorted({k for k in present if present.count(k) > 1}),
        "unplanned": sorted(set(present) - set(expected)),
    }
    grid_complete = not any(grid.values())

    monotonic = {}
    for v in fcfg["speeds"]:
        for d in fcfg["directions"]:
            rs = sorted((r for r in results if r["mass"] == nominal_mass and r["speed"] == v
                         and r["direction_deg"] == float(d["deg"])), key=lambda r: r["mu"])
            key = f"v{v}_deg{d['deg']}"
            if not all(r["physical_valid"] for r in rs):
                monotonic[key] = "incomplete"
            else:
                ds = [r["distance"] for r in rs]
                monotonic[key] = all(a > b for a, b in zip(ds, ds[1:]))

    mg = fcfg["mass_grid"]
    pool, mass_dep, dir_spread = {}, {}, {}
    for mu in mus:
        pool_runs = [r for r in results if r["mu"] == mu and r["mass"] == nominal_mass]
        pool[mu] = group_status(pool_runs, tol["pool_spread"], int(tol["min_pool_samples"]))
        mass_runs = [r for r in results if r["mu"] == mu and r["speed"] == float(mg["speed"])
                     and r["direction_deg"] == float(mg["direction_deg"])]
        mass_dep[mu] = group_status(mass_runs, tol["mass_spread"], len(mg["masses"]), key="mass")
        for v in fcfg["speeds"]:
            dir_runs = [r for r in results if r["mu"] == mu and r["speed"] == v and r["mass"] == nominal_mass]
            dir_spread[f"mu{mu}_v{v}"] = group_status(dir_runs, tol["direction_spread_pyramidal"],
                                                      len(fcfg["directions"]), key="direction_deg")

    def over(x, lim):
        return x is None or not math.isfinite(x) or x > lim

    agree_viol = [r for r in precise if r["slope_valid"] and over(r["slope_vs_dist"], tol["slope_vs_dist"])]
    curv_viol = [r for r in precise if r["slope_valid"] and over(r["curvature_rel"], tol["curvature"])]
    pool_ok = all(p["status"] == "pass" for p in pool.values())
    mass_ok = all(m["status"] in ("pass", "excluded_low_precision") for m in mass_dep.values()) \
        and any(m["status"] == "pass" for m in mass_dep.values())
    monotonic_ok = all(v is True for v in monotonic.values())
    # Constant deceleration needs evidence: per mu, at least `min_curvature_runs_per_mu`
    # precise runs with a finite curvature estimate; otherwise inconclusive (not a pass).
    min_curv = int(tol["min_curvature_runs_per_mu"])
    curv_evidence = {
        str(mu): sum(1 for r in precise if r["mu"] == mu and r["slope_valid"]
                     and r["curvature_rel"] is not None and math.isfinite(r["curvature_rel"]))
        for mu in mus
    }
    curvature_assessed = all(n >= min_curv for n in curv_evidence.values())
    curvature_ok = curvature_assessed and not curv_viol
    complete = grid_complete and len(valid) == len(results)
    assessed_dir = [s["spread"] for s in dir_spread.values() if s["status"] in ("pass", "fail")]

    def rid(r):
        return {k: r[k] for k in ("mu", "mass", "speed", "direction_deg")}

    acceptance = {
        "grid_complete": grid_complete,
        "all_runs_physically_valid": complete,
        "monotonic_ok": monotonic_ok,
        "curvature_ok": curvature_ok,          # constant deceleration
        "pool_ok": pool_ok,
        "mass_ok": mass_ok,
    }
    eligible = all(acceptance.values())
    summary = {
        "n_runs": len(results), "n_physical_valid": len(valid), "n_precise": len(precise),
        "invalid_runs": [{**rid(r), "reasons": r["invalid_reasons"]} for r in results if not r["physical_valid"]],
        "slope_invalid_runs": [rid(r) for r in valid if not r["slope_valid"]],
        "low_precision_runs": [rid(r) for r in valid if r["low_precision"]],
        "grid": {k: [list(t) for t in v] for k, v in grid.items()},
        "curvature_evidence_per_mu": curv_evidence,
        "curvature_status": ("not_assessed" if not curvature_assessed
                             else ("fail" if curv_viol else "pass")),
        "monotonic_distance_vs_mu": monotonic,
        "r2_min_valid_fits": min((r["r2"] for r in valid if r["slope_valid"]), default=None),
        "slope_vs_dist_violations": [{**rid(r), "value": r["slope_vs_dist"]} for r in agree_viol],
        "curvature_violations": [{**rid(r), "value": r["curvature_rel"]} for r in curv_viol],
        "pool": {str(k): v for k, v in pool.items()}, "pool_ok": pool_ok,
        "mass_dependence": {str(k): v for k, v in mass_dep.items()}, "mass_ok": mass_ok,
        "direction_spread": dir_spread,
        "direction_spread_max": max(assessed_dir) if assessed_dir else None,
        "direction_groups_not_assessed": [k for k, s in dir_spread.items() if s["status"] == "not_assessed"],
        "acceptance": acceptance,
        "adoption_eligible": eligible,
    }
    if eligible:
        xs = np.array(mus)
        ys = np.array([pool[m]["mean"] for m in mus])
        k, c0 = np.polyfit(xs, ys, 1)
        summary["map"] = {"mu": xs.tolist(), "mu_eff": ys.tolist(), "source": "mu_eff_dist",
                          "linear_fit": {"slope": float(k), "intercept": float(c0)}}
    else:
        summary["map"] = None
        summary["map_withheld_reason"] = [k for k, ok in acceptance.items() if not ok]
        if curv_viol:
            summary["map_withheld_reason"].append("constant-deceleration failure: PLAN M3 fallback needs review")
        elif not curvature_assessed:
            summary["map_withheld_reason"].append("constant deceleration not assessed: too few curvature estimates")
    return summary


