"""Summaries and representative plots for friction-estimator / filter diagnostics.

Usage::

    python -m edgeslide_ext.diag_analysis --runs RUN_DIR [RUN_DIR ...] --output OUT_DIR

Each RUN_DIR is an ablation run directory containing ``protocol.json``, ``summary.json``,
``<case_id>.npz``, ``<case_id>.json`` and optionally ``<case_id>.diag.json.gz`` (written by
``edgeslide_ext.diagnostics``). Nothing is written into the run directories.

Outputs (all in OUT_DIR):

* ``segments.csv`` - one row per estimator candidate segment (accepted, rejected, and the
  counterfactual ``trailing_segment_at_episode_end``), from the diagnostic payloads.
* ``episodes.csv`` - one row per declared case: outcome, estimator and progress metrics, label.
* ``rejection_summary.csv/.json`` - section 1 (``shadow_replay_*`` columns: offline replay counts,
  the only estimator counts available for the fixed variant, whose live estimator is disabled) grouped by family/split/training_seed/variant.
* ``progress_summary.csv/.json`` - section 2 grouped by family/split/training_seed/variant/outcome.
* ``label_rules.json`` - the deterministic label rules below, verbatim.
* ``plots/*.png`` + ``plots/selection.json`` - section 3 representative time series.
* ``shadow_replay_check.json`` - offline replay of the unchanged estimator on the recorded public
  inputs (observation_t, observation_velocity, observation_contact) compared with the live
  diagnostic log (adaptive runs: must agree exactly). For the fixed variant the replay is a
  counterfactual "what the estimator would have classified on this trajectory"; the controller
  never used it.

Sweep-suite cells (friction-ratio sweep) are excluded. Diagnostic files may be either the raw
``diagnostic_payload()`` or the ablation runner's wrapper ``{"case_id", "family", "variant",
"diagnostics": payload}``.

Grouping: PPO rows are reported per training seed and also pooled (``training_seed='pooled'``);
pooled PPO rows reuse the same scenes for every policy and are descriptive only.

Progress metrics (per episode, from the per-step npz records; band [lo, hi] and target from the
frozen episode in the protocol manifest when available, else [0.03, 0.05] / 0.04 m):

* ``final_overhang_error`` = overhang_true[-1] - target (signed, m).
* ``frac_in_band`` = fraction of control steps with lo <= overhang_true <= hi.
* ``t_max_overhang``; ``final_slab_speed`` / ``max_slab_speed`` = |slab_vel_true[:2]|.
* ``last_progress_t``: ratchet rule - level = overhang_true[0]; at each step k, if
  overhang_true[k] > level + 0.001 then level = overhang_true[k] and last_progress_t = t[k]
  (i.e. the last time the overhang made a new net advance of more than 1 mm).
* ``frac_filter_active`` / ``frac_filter_intervened`` / ``frac_separated`` (filter_contact_guard
  False) / ``frac_speed_ball_infeasible`` (filter_feasible_speed_ball False) /
  ``frac_below_margin`` (filter_status in {below_rotation_margin, below_fixed_margin,
  speed_ball_infeasible}) / ``frac_obj_slack`` (qp_slack_obj > 1e-6).
* ``mean_proposal_ux_active`` (u_rate_limited x, the command passed to the filter) and
  ``mean_applied_ux_active`` (u_applied x) over filter-active steps; ``mean_cap_active`` is their
  difference (intervention magnitude, m/s).

Deterministic episode labels (observed associations, NOT causes). W = last 50 control steps
(2.0 s) of the episode. A = fraction of W with filter_active; S = fraction of W with
filter_contact_guard False; G = mean over filter-active steps in W of (proposal u_x - applied
u_x) (0 if none); P = mean proposal u_x over W. For timeouts, first matching rule wins:

1. final overhang > hi                -> ``timeout_beyond_band``
2. lo <= final overhang <= hi         -> ``timeout_in_band_not_held``
3. A >= 0.5 and G > 0.01 m/s          -> ``timeout_short_filter_capped_approach``
   ("timeout short of band with filter-capped approach (observed association)")
4. S >= 0.5                           -> ``timeout_short_separated_no_authority``
5. P <= 0.01 m/s                      -> ``timeout_short_proposal_not_advancing``
6. otherwise                          -> ``timeout_short_other``

Secondary flag (all episodes): ``flag_capped_most_of_episode`` = fraction of all steps with
filter_active, (proposal u_x - applied u_x) > 0.01 m/s and overhang < lo is >= 0.5.

Non-timeout episodes are labelled by their event (``success``, ``fall``, ...).

Plot selection (fixed before looking at outcomes in detail): for each family in (mppi, ppo)
and split in (eval_id, eval_ood), adaptive variant only, PPO training seed = lowest available
(12100 in the declared cohort): the lowest-scene-seed timeout episode and the lowest-scene-seed
success episode. One PNG per family/split (two columns: timeout, success); at most 4 PNGs plus
one segment-duration histogram.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

import edgeslide_ext  # noqa: F401  (locates the unchanged v1 tree)

FAMILY_OF_CONTROLLER = {"N2": "mppi", "N3": "ppo"}
DEFAULT_BAND, DEFAULT_TARGET = (0.03, 0.05), 0.04
SLACK = 1e-6
WINDOW = 50
REJECTION_REASONS = ("insufficient_duration_or_samples", "unresolved_or_out_of_grid_deceleration")
END_REASONS = ("contact", "speed_or_spin", "unknown_contact", "sample_gap", "end_of_stream")
BELOW_MARGIN = {"below_rotation_margin", "below_fixed_margin", "speed_ball_infeasible"}
LABEL_RULES = {
    "window": "W = last 50 control steps (2.0 s) of the episode",
    "definitions": {"A": "fraction of W with filter_active", "S": "fraction of W with filter_contact_guard False",
                    "G": "mean over filter-active steps in W of (u_rate_limited_x - u_applied_x), 0 if none [m/s]",
                    "P": "mean u_rate_limited_x over W [m/s]"},
    "timeout_rules_first_match_wins": [
        ["final_overhang > band_hi", "timeout_beyond_band"],
        ["band_lo <= final_overhang <= band_hi", "timeout_in_band_not_held"],
        ["A >= 0.5 and G > 0.01", "timeout_short_filter_capped_approach"],
        ["S >= 0.5", "timeout_short_separated_no_authority"],
        ["P <= 0.01", "timeout_short_proposal_not_advancing"],
        ["otherwise", "timeout_short_other"]],
    "secondary_flag": ("flag_capped_most_of_episode = frac_capped_short_of_band >= 0.5, where "
                       "frac_capped_short_of_band = fraction of all steps with filter_active and "
                       "(u_rate_limited_x - u_applied_x) > 0.01 m/s and overhang_true < band_lo; reported for every "
                       "episode independently of the primary label"),
    "non_timeout": "label = event (success, fall, link_collision, execution_error, missing)",
    "interpretation": ("Labels describe observed co-occurrence in the recorded trajectory (e.g. 'timeout short of "
                       "band with filter-capped approach (observed association)'); they are not causal attributions."),
}
PLOT_RULE = ("For each family in (mppi, ppo) and split in (eval_id, eval_ood), adaptive variant only (PPO: lowest "
             "available training seed, 12100 in the declared cohort): the lowest-scene-seed timeout episode and the "
             "lowest-scene-seed success episode. Rule fixed before inspecting individual outcomes.")


# ------------------------------------------------------------------------------------------ loading

def _clean(v):
    if isinstance(v, (np.floating, float)):
        v = float(v)
        return v if math.isfinite(v) else None
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.bool_):
        return bool(v)
    if isinstance(v, dict):
        return {str(k): _clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_clean(x) for x in v]
    return v


def _find_key(obj, key, depth=0):
    if depth > 3 or not isinstance(obj, dict):
        return None
    if key in obj and isinstance(obj[key], (str, int)):
        return obj[key]
    for value in obj.values():
        found = _find_key(value, key, depth + 1)
        if found is not None:
            return found
    return None


def _normalize_variant(value):
    text = str(value).lower()
    if "fixed" in text:
        return "fixed005"
    if "adaptive" in text or "learned" in text:
        return "adaptive"
    return None


def load_run(run_dir: Path):
    """Declared cases (protocol manifest) joined with rows, npz records and diagnostic payloads."""
    run_dir = Path(run_dir)
    protocol = json.loads((run_dir / "protocol.json").read_text()) if (run_dir / "protocol.json").exists() else {}
    summary = json.loads((run_dir / "summary.json").read_text()) if (run_dir / "summary.json").exists() else {}
    rows = {r["case_id"]: r for r in summary.get("episodes", []) if "case_id" in r}
    manifest = protocol.get("manifest") or [{"case_id": k} for k in rows]
    run_variant = _normalize_variant(_find_key(protocol, "variant") or "")
    run_family = _find_key(protocol, "family")
    cases = []
    for spec in manifest:
        cid = spec["case_id"]
        path = run_dir / f"{cid}.json"
        row = json.loads(path.read_text()) if path.exists() else rows.get(cid, {})
        diag_path = run_dir / f"{cid}.diag.json.gz"
        diag = json.loads(gzip.open(diag_path, "rt").read()) if diag_path.exists() else None
        if diag is not None and "diagnostics" in diag and "steps" not in diag:  # ablation-runner wrapper
            diag = diag["diagnostics"]
        if spec.get("suite") == "sweep":
            continue  # friction-ratio sweep cells are outside the ablation cohort
        npz_path = run_dir / f"{cid}.npz"
        controller = row.get("controller", spec.get("controller"))
        variant = run_variant
        if variant is None and diag:
            modes = diag["summary"].get("info_modes", [])
            variant = "fixed005" if any("fixed" in m for m in modes) else "adaptive" if modes else None
        variant = variant or _normalize_variant(run_dir.name) or "unknown"
        episode = spec.get("episode") or {}
        band = tuple(episode.get("band", DEFAULT_BAND))
        cases.append({
            "run": str(run_dir), "case_id": cid, "controller": controller,
            "family": FAMILY_OF_CONTROLLER.get(controller, run_family or "unknown"),
            "variant": variant, "split": row.get("split", spec.get("split")),
            "training_seed": row.get("training_seed", spec.get("training_seed")),
            "seed": row.get("seed", spec.get("seed")),
            "event": row.get("event", "missing") if row else "missing",
            "band": band, "target": float(episode.get("band_target", DEFAULT_TARGET)),
            "npz": npz_path if npz_path.exists() else None, "diag": diag,
            "diag_error": (run_dir / f"{cid}.diag_error.json").exists()})
    return cases


def _records(path):
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


# ------------------------------------------------------------------------------- per-episode metrics

def _contact_value(value):
    v = float(value)
    if not math.isfinite(v) or v < 0:
        return None
    return bool(v)


def shadow_replay(rec):
    """Offline replay of the unchanged estimator on recorded public inputs (counterfactual for fixed)."""
    from friction_estimator import FrictionEstimator
    estimator = FrictionEstimator()
    mu, eligible = [], []
    for t, v, c in zip(rec["observation_t"], rec["observation_velocity"], rec["observation_contact"]):
        estimate = estimator.update({"t": float(t), "velocity": np.asarray(v, dtype=float),
                                     "contact": _contact_value(c)})
        mu.append(estimate["mu_hat"])
        eligible.append(bool(estimator._samples) and estimator._samples[-1][0] == float(t))
    live = {"segments": [dict(s) for s in estimator.segments], "rejections": [dict(r) for r in estimator.rejections]}
    for row in live["segments"]:
        row.pop("posterior_after", None)
    trailing = estimator.end_stream()
    return {"mu_hat": mu, "eligible": eligible, **live,
            "trailing": "accepted" if trailing is not None else
                        (f"rejected:{estimator.rejections[-1]['reason']}"
                         if len(estimator.rejections) > len(live["rejections"]) else "no_open_segment")}


def progress_metrics(rec, band, target):
    t = rec["t"].astype(float)
    oh = rec["overhang_true"].astype(float)
    lo, hi = band
    speed = np.linalg.norm(rec["slab_vel_true"][:, :2], axis=1)
    prop = rec["u_rate_limited"][:, 0].astype(float)
    app = rec["u_applied"][:, 0].astype(float)
    active = rec["filter_active"].astype(bool)
    guard = rec["filter_contact_guard"].astype(bool)
    status = rec["filter_status"].astype(str)
    level, last = oh[0], None
    for k in range(len(oh)):
        if oh[k] > level + 0.001:
            level, last = oh[k], float(t[k])
    w = slice(max(0, len(t) - WINDOW), len(t))
    aw = active[w]
    gap = prop[w][aw] - app[w][aw]
    m = {"steps": len(t), "final_t": float(t[-1]), "final_overhang": float(oh[-1]),
         "final_overhang_error": float(oh[-1] - target), "band_lo": lo, "band_hi": hi,
         "frac_in_band": float(np.mean((oh >= lo) & (oh <= hi))), "max_overhang": float(oh.max()),
         "t_max_overhang": float(t[int(np.argmax(oh))]), "final_slab_speed": float(speed[-1]),
         "max_slab_speed": float(speed.max()), "last_progress_t": last,
         "stall_after_last_progress": None if last is None else float(t[-1] - last),
         "frac_filter_active": float(active.mean()),
         "frac_filter_intervened": float(rec["filter_intervened"].astype(bool).mean()),
         "frac_separated": float((~guard).mean()),
         "frac_speed_ball_infeasible": float((~rec["filter_feasible_speed_ball"].astype(bool)).mean()),
         "frac_below_margin": float(np.isin(status, list(BELOW_MARGIN)).mean()),
         "frac_obj_slack": float((rec["qp_slack_obj"] > SLACK).mean()),
         "obj_slack_steps": int((rec["qp_slack_obj"] > SLACK).sum()),
         "frac_contact_true": float(rec["contact_true"].astype(bool).mean()),
         "mean_proposal_ux_active": float(prop[active].mean()) if active.any() else None,
         "mean_applied_ux_active": float(app[active].mean()) if active.any() else None,
         "mean_cap_active": float((prop - app)[active].mean()) if active.any() else None,
         "status_counts": dict(Counter(status.tolist())),
         "frac_capped_short_of_band": float(np.mean(active & (prop - app > .01) & (oh < lo))),
         "W_A": float(aw.mean()), "W_S": float((~guard[w]).mean()),
         "W_G": float(gap.mean()) if len(gap) else 0., "W_P": float(prop[w].mean())}
    return m


def label(event, m):
    if event != "timeout" or m is None:
        return event
    lo, hi, f = m["band_lo"], m["band_hi"], m["final_overhang"]
    if f > hi:
        return "timeout_beyond_band"
    if f >= lo:
        return "timeout_in_band_not_held"
    if m["W_A"] >= .5 and m["W_G"] > .01:
        return "timeout_short_filter_capped_approach"
    if m["W_S"] >= .5:
        return "timeout_short_separated_no_authority"
    if m["W_P"] <= .01:
        return "timeout_short_proposal_not_advancing"
    return "timeout_short_other"


# ------------------------------------------------------------------------------------- aggregation

def _stats(values):
    v = np.asarray([x for x in values if x is not None], dtype=float)
    if not len(v):
        return {"n": 0, "median": None, "p90": None, "max": None}
    return {"n": int(len(v)), "median": float(np.median(v)), "p90": float(np.percentile(v, 90)),
            "max": float(v.max())}


def _group_keys(case):
    keys = [(case["family"], case["split"], str(case["training_seed"]) if case["training_seed"] is not None else "na",
             case["variant"])]
    if case["family"] == "ppo":
        keys.append((case["family"], case["split"], "pooled", case["variant"]))
    return keys


def segment_rows(case):
    diag = case["diag"]
    if not diag:
        return []
    base = {k: case[k] for k in ("family", "variant", "split", "training_seed", "seed", "case_id", "event")}
    out = []
    for kind, rows in (("accepted", diag["segments"]), ("rejected", diag["rejections"])):
        for r in rows:
            out.append({**base, "kind": kind, **{k: r.get(k) for k in (
                "reason", "end_reason", "start", "duration", "samples", "fit_samples", "fit_duration",
                "mu_measurement", "r_squared", "detected_at_t")}})
    tr = diag["trailing_segment_at_episode_end"]
    if tr.get("available") and tr.get("row"):
        r = tr["row"]
        out.append({**base, "kind": "trailing_counterfactual", "reason": tr["classification"], **{k: r.get(k) for k in (
            "end_reason", "start", "duration", "samples", "fit_samples", "fit_duration", "mu_measurement",
            "r_squared")}, "detected_at_t": None})
    return out


def rejection_summary(cases, segments):
    groups = defaultdict(lambda: {"cases": [], "segments": []})
    for c in cases:
        for key in _group_keys(c):
            groups[key]["cases"].append(c)
    for s in segments:
        c = {"family": s["family"], "split": s["split"], "training_seed": s["training_seed"], "variant": s["variant"]}
        for key in _group_keys(c):
            groups[key]["segments"].append(s)
    out = []
    for (family, split, tseed, variant), g in sorted(groups.items(), key=lambda kv: tuple(map(str, kv[0]))):
        with_diag = [c for c in g["cases"] if c["diag"]]
        live = [c for c in with_diag if c["diag"]["summary"]["live_estimator"]]
        acc = [s for s in g["segments"] if s["kind"] == "accepted"]
        rej = [s for s in g["segments"] if s["kind"] == "rejected"]
        trail = [s for s in g["segments"] if s["kind"] == "trailing_counterfactual"]
        cand = acc + rej
        row = {"family": family, "split": split, "training_seed": tseed, "variant": variant,
               "pooled_descriptive": tseed == "pooled", "episodes": len(g["cases"]),
               "episodes_with_diag": len(with_diag), "episodes_live_estimator": len(live),
               "accepted_segments": len(acc), "rejected_segments": len(rej),
               **{f"rejected_{r}": sum(s["reason"] == r for s in rej) for r in REJECTION_REASONS},
               **{f"end_reason_accepted_{e}": sum(s["end_reason"] == e for s in acc) for e in END_REASONS},
               **{f"end_reason_rejected_{e}": sum(s["end_reason"] == e for s in rej) for e in END_REASONS},
               "episodes_with_accepted": sum(c["diag"]["summary"]["accepted_segments"] > 0 for c in with_diag),
               "episodes_mu_hat_not_0p05": sum(bool(c["diag"]["summary"]["mu_hat_ever_not_floor"]) for c in with_diag),
               **{f"trailing_{k}": v for k, v in sorted(Counter(
                   c["diag"]["trailing_segment_at_episode_end"]["classification"] for c in with_diag).items())}}
        for name, key in (("eligible_duration", "duration"), ("fit_duration", "fit_duration"),
                          ("fit_samples", "fit_samples"), ("samples", "samples")):
            for stat, value in _stats([s[key] for s in cand]).items():
                row[f"{name}_{stat}"] = value
        shadow = [c["shadow"] for c in g["cases"] if c.get("shadow")]
        row["shadow_replay_episodes"] = len(shadow)
        row["shadow_replay_accepted_segments"] = sum(x["accepted"] for x in shadow)
        row["shadow_replay_rejected_segments"] = sum(x["rejected"] for x in shadow)
        row["shadow_replay_episodes_with_accepted"] = sum(x["accepted"] > 0 for x in shadow)
        row["shadow_replay_episodes_mu_hat_not_0p05"] = sum(x["mu_not_floor"] for x in shadow)
        row["trailing_eligible_duration_max"] = _stats([s["duration"] for s in trail])["max"]
        out.append(row)
    return out


PROGRESS_FIELDS = ("final_overhang_error", "frac_in_band", "t_max_overhang", "final_slab_speed", "max_slab_speed",
                   "last_progress_t", "stall_after_last_progress", "frac_filter_active", "frac_filter_intervened",
                   "frac_separated", "frac_speed_ball_infeasible", "frac_below_margin", "frac_obj_slack",
                   "mean_proposal_ux_active", "mean_applied_ux_active", "mean_cap_active",
                   "frac_capped_short_of_band")


def progress_summary(cases):
    groups = defaultdict(list)
    for c in cases:
        if c.get("metrics") is None:
            continue
        outcome = c["event"] if c["event"] in ("success", "timeout") else "other"
        for key in _group_keys(c):
            groups[key + (outcome,)].append(c)
    out = []
    for key, cs in sorted(groups.items(), key=lambda kv: tuple(map(str, kv[0]))):
        family, split, tseed, variant, outcome = key
        row = {"family": family, "split": split, "training_seed": tseed, "variant": variant, "outcome": outcome,
               "pooled_descriptive": tseed == "pooled", "episodes": len(cs),
               "episodes_with_obj_slack": sum(c["metrics"]["obj_slack_steps"] > 0 for c in cs)}
        for f in PROGRESS_FIELDS:
            vals = [c["metrics"][f] for c in cs if c["metrics"][f] is not None]
            row[f"{f}_median"] = float(np.median(vals)) if vals else None
            row[f"{f}_mean"] = float(np.mean(vals)) if vals else None
        row["episodes_flag_capped_most_of_episode"] = sum(bool(c["flag_capped_most_of_episode"]) for c in cs)
        for lab, n in sorted(Counter(c["label"] for c in cs).items()):
            row[f"label_{lab}"] = n
        out.append(row)
    return out


def _write_csv(path, rows):
    fields = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: json.dumps(v) if isinstance(v, (dict, list, tuple)) else v for k, v in r.items()})


def _write_json(path, obj):
    Path(path).write_text(json.dumps(_clean(obj), indent=1, allow_nan=False))


# ------------------------------------------------------------------------------------------ plots

BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#666666"


def select_plot_cases(cases):
    chosen = []
    for family in ("mppi", "ppo"):
        for split in ("eval_id", "eval_ood"):
            pool = [c for c in cases if c["family"] == family and c["split"] == split and c["variant"] == "adaptive"
                    and c["npz"] is not None]
            if family == "ppo":
                seeds = sorted({c["training_seed"] for c in pool if c["training_seed"] is not None})
                pool = [c for c in pool if seeds and c["training_seed"] == seeds[0]]
            pair = {}
            for outcome in ("timeout", "success"):
                hits = sorted((c for c in pool if c["event"] == outcome), key=lambda c: c["seed"])
                pair[outcome] = hits[0] if hits else None
            if any(pair.values()):
                chosen.append((family, split, pair))
    return chosen


def _shade(ax, t, mask, color, alpha=.18):
    mask = np.asarray(mask, dtype=bool)
    k = 0
    dt = float(np.median(np.diff(t))) if len(t) > 1 else .04
    while k < len(mask):
        if mask[k]:
            j = k
            while j + 1 < len(mask) and mask[j + 1]:
                j += 1
            ax.axvspan(t[k] - dt / 2, t[j] + dt / 2, color=color, alpha=alpha, lw=0)
            k = j + 1
        else:
            k += 1


def plot_case_pair(family, split, pair, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": .6})
    fig, axes = plt.subplots(5, 2, figsize=(11, 12), sharex="col", squeeze=False)
    sources = set()
    for col, outcome in enumerate(("timeout", "success")):
        c = pair.get(outcome)
        if c is None:
            for ax in axes[:, col]:
                ax.axis("off")
            axes[0, col].set_title(f"no adaptive {outcome} episode in this cell", fontsize=10)
            continue
        rec = _records(c["npz"])
        t = rec["t"].astype(float)
        lo, hi = c["band"]
        ax = axes[0, col]
        ax.axhspan(lo * 1000, hi * 1000, color=AQUA, alpha=.15, lw=0, label="success band")
        ax.axhline(c["target"] * 1000, color=AQUA, lw=1, ls="--", label="target")
        ax.plot(t, rec["overhang_true"] * 1000, color=BLUE, lw=1.6, label="overhang (true)")
        ax.set_ylabel("overhang [mm]")
        tseed = f", policy seed {c['training_seed']}" if c["training_seed"] is not None else ""
        ax.set_title(f"{outcome}: scene {c['seed']}{tseed}\nlabel: {c['label']}", fontsize=9.5)
        ax.legend(loc="lower right", fontsize=8, frameon=False)
        ax = axes[1, col]
        ax.plot(t, np.linalg.norm(rec["slab_vel_true"][:, :2], axis=1), color=BLUE, lw=1.6)
        ax.set_ylabel("slab speed [m/s]")
        ax = axes[2, col]
        ax.plot(t, rec["u_rate_limited"][:, 0], color=GRAY, lw=1.4, label="proposal u_x (rate-limited)")
        ax.plot(t, rec["u_applied"][:, 0], color=BLUE, lw=1.6, label="applied u_x")
        bound = np.where(rec["filter_active"].astype(bool), rec["filter_bound"], np.nan)
        ax.plot(t, bound, color=ORANGE, lw=1.2, ls=":", label="filter bound (when active)")
        ax.set_ylabel("tip command x [m/s]")
        ax.legend(loc="upper right", fontsize=8, frameon=False)
        ax = axes[3, col]
        ax.step(t, rec["filter_active"].astype(float) + 2, where="post", color=ORANGE, lw=1.4)
        ax.step(t, rec["filter_contact_guard"].astype(float), where="post", color=BLUE, lw=1.4)
        ax.set_yticks([0, 1, 2, 3])
        ax.set_yticklabels(["separated", "guard on", "idle", "active"], fontsize=8)
        ax.set_ylim(-.3, 3.3)
        ax.set_ylabel("contact guard (blue)\nfilter (orange)")
        ax.grid(False)
        ax = axes[4, col]
        diag = c["diag"]
        if diag and len(diag["steps"]) == len(t):
            eligible = [s.get("sample_appended", False) for s in diag["steps"]]
            mu = [s.get("mu_hat") for s in diag["steps"]]
            source = "live diagnostic log"
            for s in diag["steps"]:
                for r in s.get("new_rejections", []):
                    ax.axvline(s["t"], color=GRAY, lw=.8, alpha=.6)
                for r in s.get("new_segments", []):
                    ax.axvline(s["t"], color=AQUA, lw=1.5)
        else:
            replay = shadow_replay(rec)
            eligible, mu, source = replay["eligible"], replay["mu_hat"], "offline replay of recorded inputs"
        _shade(ax, t, eligible, ORANGE)
        ax.plot(t, rec["mu_hat"], color=BLUE, lw=1.6)
        ax.set_ylim(0, max(.12, float(np.nanmax(rec["mu_hat"])) * 1.2))
        ax.set_ylabel("mu_hat [-]")
        ax.set_xlabel("time [s]")
        sources.add(source)
    fig.suptitle(f"{family.upper()} adaptive filter, {split}: representative timeout vs success "
                 f"(deterministic selection, see selection.json)", fontsize=11)
    fig.text(.01, .005, "Bottom panels: orange shading = estimator-eligible samples (" + "; ".join(sorted(sources))
             + "); grey lines = rejected candidate segment closed;\ngreen lines = accepted segment. "
             "Overhang from evaluator truth; mu_hat as used by the controller.", fontsize=7.5, color=GRAY)
    fig.tight_layout(rect=(0, .025, 1, .97))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_durations(segments, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = [s for s in segments if s["kind"] in ("accepted", "rejected") and s["variant"] == "adaptive"]
    if not rows:
        return False
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    bins = np.arange(0, 1.2 + 1e-9, .04)
    for ax, family in zip(axes, ("mppi", "ppo")):
        fam = [s for s in rows if s["family"] == family]
        if not fam:
            ax.set_title(f"{family.upper()} adaptive: no candidate segments in these runs", fontsize=9.5)
            ax.spines[["top", "right"]].set_visible(False)
            continue
        rej = [min(s["duration"] or 0., 1.2) for s in fam if s["kind"] == "rejected"]
        acc = [min(s["duration"] or 0., 1.2) for s in fam if s["kind"] == "accepted"]
        ax.hist([rej, acc], bins=bins, stacked=True, color=[GRAY, BLUE], label=[f"rejected (n={len(rej)})",
                f"accepted (n={len(acc)})"], edgecolor="white", linewidth=.6)
        ax.axvline(.12, color=GRAY, lw=1.2, ls=":", label="0.12 s transient exclusion")
        ax.axvline(.32, color=ORANGE, lw=1.4, ls="--", label="implied minimum > 0.32 s")
        ax.set_yscale("log")
        ax.set_title(f"{family.upper()} adaptive: eligible duration per candidate segment", fontsize=9.5)
        ax.set_xlabel("eligible (uninterrupted) duration, first to last sample [s] (clipped at 1.2)")
        ax.legend(fontsize=8, frameon=False)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("candidate segments (log)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return True


# ------------------------------------------------------------------------------------------- main

def analyze(run_dirs, output, plots=True):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    cases = [c for d in run_dirs for c in load_run(d)]
    segments, episodes, replay_checks = [], [], []
    for c in cases:
        rec = _records(c["npz"]) if c["npz"] is not None else None
        c["metrics"] = progress_metrics(rec, c["band"], c["target"]) if rec is not None else None
        c["label"] = label(c["event"], c["metrics"])
        c["flag_capped_most_of_episode"] = (None if c["metrics"] is None
                                            else c["metrics"]["frac_capped_short_of_band"] >= .5)
        segments += segment_rows(c)
        replay = shadow_replay(rec) if rec is not None and "observation_velocity" in rec else None
        check = None
        c["shadow"] = None if replay is None else {
            "accepted": len(replay["segments"]), "rejected": len(replay["rejections"]),
            "mu_not_floor": any(abs(m - .05) > 1e-12 for m in replay["mu_hat"])}
        if replay is not None and c["diag"] and c["diag"]["summary"]["live_estimator"]:
            strip = lambda rows: [{k: r.get(k) for k in ("start", "end", "samples", "reason", "end_reason",
                                                         "fit_samples", "mu_measurement")} for r in rows]
            check = (strip(replay["segments"]) == strip(c["diag"]["segments"])
                     and strip(replay["rejections"]) == strip(c["diag"]["rejections"])
                     and replay["trailing"] == c["diag"]["trailing_segment_at_episode_end"]["classification"])
            replay_checks.append({"case_id": c["case_id"], "variant": c["variant"], "replay_matches_live": check})
        ds = c["diag"]["summary"] if c["diag"] else {}
        m = c["metrics"] or {}
        episodes.append({**{k: c[k] for k in ("family", "variant", "split", "training_seed", "seed", "case_id",
                                              "event", "label", "flag_capped_most_of_episode")},
                         "has_diag": bool(c["diag"]), "live_estimator": ds.get("live_estimator"),
                         "accepted_segments": ds.get("accepted_segments"), "rejected_segments": ds.get("rejected_segments"),
                         "eligible_steps": ds.get("eligible_steps"), "mu_hat_ever_not_0p05": ds.get("mu_hat_ever_not_floor"),
                         "trailing_classification": (c["diag"]["trailing_segment_at_episode_end"]["classification"]
                                                     if c["diag"] else None),
                         "shadow_replay_accepted": len(replay["segments"]) if replay else None,
                         "shadow_replay_rejected": len(replay["rejections"]) if replay else None,
                         "shadow_replay_trailing": replay["trailing"] if replay else None,
                         "shadow_replay_matches_live": check,
                         **{k: v for k, v in m.items() if k != "status_counts"},
                         "status_counts": m.get("status_counts")})
    _write_csv(output / "segments.csv", segments)
    _write_csv(output / "episodes.csv", episodes)
    rej = rejection_summary(cases, segments)
    _write_csv(output / "rejection_summary.csv", rej)
    _write_json(output / "rejection_summary.json", {"note": "Section 1. Candidate segments are the estimator's "
        "contiguous eligible intervals; they are not independent samples. Trailing segments are counterfactual "
        "bookkeeping the controller never saw. Pooled PPO rows are descriptive only.", "rows": rej})
    prog = progress_summary(cases)
    _write_csv(output / "progress_summary.csv", prog)
    _write_json(output / "progress_summary.json", {"note": "Section 2. Observed associations only; see label_rules.json.",
                                                   "rows": prog})
    _write_json(output / "label_rules.json", {**LABEL_RULES, "slack_threshold": SLACK,
                                              "progress_ratchet_mm": 1.0, "window_steps": WINDOW})
    _write_json(output / "shadow_replay_check.json", {
        "note": "Offline replay of the unchanged FrictionEstimator on recorded observation_t/velocity/contact. "
                "For adaptive runs it must equal the live diagnostic log; for fixed runs it is counterfactual.",
        "adaptive_cases_checked": len(replay_checks),
        "all_match": all(r["replay_matches_live"] for r in replay_checks), "cases": replay_checks})
    selection = []
    if plots:
        plot_dir = output / "plots"
        plot_dir.mkdir(exist_ok=True)
        for family, split, pair in select_plot_cases(cases):
            name = f"timeseries_{family}_{split}.png"
            plot_case_pair(family, split, pair, plot_dir / name)
            selection.append({"file": name, "family": family, "split": split,
                              **{o: (None if c is None else {"case_id": c["case_id"], "seed": c["seed"],
                                                             "training_seed": c["training_seed"], "run": c["run"],
                                                             "label": c["label"]})
                                 for o, c in pair.items()}})
        if plot_durations(segments, plot_dir / "segment_eligible_durations.png"):
            selection.append({"file": "segment_eligible_durations.png", "content": "all adaptive candidate segments"})
        _write_json(plot_dir / "selection.json", {"rule": PLOT_RULE, "plots": selection})
    index = {"runs": [str(d) for d in run_dirs], "cases": len(cases),
             "cases_with_diag": sum(bool(c["diag"]) for c in cases),
             "cases_with_diag_error_file": sum(c["diag_error"] for c in cases),
             "cases_missing_npz": sum(c["npz"] is None for c in cases),
             "outputs": sorted(str(p.relative_to(output)) for p in output.rglob("*") if p.is_file())}
    _write_json(output / "index.json", index)
    return index


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args(argv)
    index = analyze(args.runs, args.output, plots=not args.no_plots)
    print(json.dumps({"output": str(args.output), "cases": index["cases"], "cases_with_diag": index["cases_with_diag"]}))


if __name__ == "__main__":
    main()
