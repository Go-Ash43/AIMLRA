"""Matched friction ablation runner for the v1 N2 (MPPI) and N3 (frozen PPO) filters.

    python -m edgeslide_ext.ablation --family {mppi,ppo} --variant {adaptive,fixed005,fixedmu} \
        [--fixed-mu X] --output DIR [--split eval_id|eval_ood] [--seeds ...] [--training-seeds ...] \
        [--workers N] [--max-steps N] [--diagnostics] [--freeze FREEZE_JSON] [--label TEXT]

Both variants reuse the ORIGINAL v1 manifest builders, controller-config loader,
parallel executor, worker initializers and episode runners, so case ids and the
controller codes N2/N3 are unchanged. The only difference is that, for
``fixed005``, the worker process (never the parent, never the v1 files) rebinds
the module attribute ``AdaptiveRotationCoastFilter`` used by the original
factories to ``FixedFrictionRotationFilter``. Variants go to separate output
directories; each episode row carries ``ablation_variant``.

``fixedmu`` (requires ``--fixed-mu X``) is a declared fixed-friction SENSITIVITY
hypothesis (not tuning or selection): the same substitution with
``fixed_friction_filter_class(X)``, rebuilt from X inside each worker.
"""

from __future__ import annotations

import argparse
import datetime as dt
import gzip
import hashlib
import importlib
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import platform
import socket
import sys
import time
import traceback

import edgeslide_ext
from edgeslide_ext.fixed_friction import (FIXED_EFFECTIVE_MU, VARIANT_NAME, FixedFrictionRotationFilter,
                                          fixed_friction_filter_class, mu_tag, validate_fixed_mu)
from edgeslide_ext.freeze import check_freeze, digest_of, extension_hashes

import yaml

from env.scene import REPO_ROOT
from eval import run_eval, trained_ppo
from eval.metrics import summarize
from run_io import run_metadata, sha256_file, source_hashes, write_json

# Captured at import time, before any substitution, in every process.
ORIGINAL_ADAPTIVE_CLASS = run_eval.AdaptiveRotationCoastFilter

FAMILIES = {
    "mppi": {"module": "eval.run_eval", "controller": "N2", "reference": "baseline"},
    "ppo": {"module": "eval.trained_ppo", "controller": "N3", "reference": "ppo"},
}
VARIANTS = {
    "adaptive": "adaptive_posterior_p05_whole_coast_rotation",
    "fixed005": VARIANT_NAME,
    "fixedmu": None,  # label depends on --fixed-mu, see variant_label()
}
DIAGNOSTICS_SUFFIX = ".diag.json.gz"
DIAGNOSTICS_ERROR_SUFFIX = ".diag_error.json"
THREAD_ENV = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
              "VECLIB_MAXIMUM_THREADS", "PYTHONHASHSEED", "PYTHONDONTWRITEBYTECODE", "MUJOCO_GL")

# Worker-process state (set by worker_initializer inside each spawned worker).
_WORKER = {"family": None, "variant": None, "diagnostics": False, "filter_class": None, "fixed_mu": None}


def family_module(family):
    return importlib.import_module(FAMILIES[family]["module"])


def variant_label(variant, fixed_mu=None):
    """Value of ``ablation_variant`` in rows, e.g. 'fixed_mu_0p080' for fixedmu 0.08."""
    if variant == "fixedmu":
        return f"fixed_mu_{mu_tag(fixed_mu)}"
    return VARIANTS[variant]


def variant_filter_class(variant, diagnostics=False, fixed_mu=None):
    """The class bound to ``AdaptiveRotationCoastFilter`` inside the worker."""
    if variant == "adaptive":
        cls = ORIGINAL_ADAPTIVE_CLASS
    elif variant == "fixed005":
        cls = FixedFrictionRotationFilter
    elif variant == "fixedmu":
        if fixed_mu is None:
            raise ValueError("variant fixedmu requires a declared fixed_mu")
        cls = fixed_friction_filter_class(fixed_mu)
    else:
        raise ValueError(f"unknown variant {variant!r}")
    if diagnostics:
        from edgeslide_ext import diagnostics as diag
        cls = diag.instrument(cls)
    return cls


def worker_initializer(family, variant, diagnostics, original_initargs, fixed_mu=None):
    """Spawn-safe initializer: original worker_init, then in-process class substitution.

    For ``fixedmu`` the class is rebuilt here from the scalar ``fixed_mu`` (never pickled)."""
    module = family_module(family)
    module.worker_init(*original_initargs)
    cls = variant_filter_class(variant, diagnostics, fixed_mu)
    setattr(module, "AdaptiveRotationCoastFilter", cls)  # identity rebinding for plain "adaptive"
    if getattr(module, "AdaptiveRotationCoastFilter") is not cls:
        raise RuntimeError("filter substitution failed")
    _WORKER.update(family=family, variant=variant, diagnostics=bool(diagnostics), filter_class=cls,
                   fixed_mu=fixed_mu)


def _write_diagnostics(case_id, output):
    from edgeslide_ext import diagnostics as diag
    out = Path(output)
    try:
        instance = diag.pop_last()
        if instance is None:
            raise RuntimeError("no instrumented filter was constructed for this case")
        payload = {"case_id": case_id, "family": _WORKER["family"], "variant": _WORKER["variant"],
                   "diagnostics": instance.diagnostic_payload()}
        text = json.dumps(payload)
        with gzip.open(out / f"{case_id}{DIAGNOSTICS_SUFFIX}", "xt", encoding="utf-8") as handle:
            handle.write(text)
    except Exception:
        try:
            write_json(out / f"{case_id}{DIAGNOSTICS_ERROR_SUFFIX}",
                       {"case_id": case_id, "diagnostics_error": traceback.format_exc()})
        except Exception:
            pass


def run_case(spec, output):
    """Spawn-safe episode runner: the ORIGINAL run_episode, plus optional diagnostics."""
    module = family_module(_WORKER["family"])
    if _WORKER["diagnostics"]:
        from edgeslide_ext import diagnostics as diag
        diag.pop_last()  # never attribute a stale instance to this case
    row = module.run_episode(spec, output)
    if _WORKER["diagnostics"]:
        _write_diagnostics(spec["case_id"], output)
    return row


# ----------------------------------------------------------------------------- manifests

def build_manifest(family, split=None, seeds=None, training_seeds=None):
    """Return (selected specs, declared specs, original initargs, protocol extras)."""
    if split not in (None, "eval_id", "eval_ood"):
        raise ValueError("split must be eval_id or eval_ood")
    if family == "mppi":
        if training_seeds:
            raise ValueError("--training-seeds applies only to the ppo family")
        cfg = yaml.safe_load(Path(run_eval.CONFIG).read_text())
        model = run_eval.load_controller_config(run_eval.CONTROLLER_CONFIG)
        # select_manifest(cfg, "N2") also returns the 100 friction-ratio sweep cells; the
        # ablation covers only the 80 headline cells (suite "main", nominal friction).
        declared = [s for s in run_eval.select_manifest(cfg, "N2") if s["suite"] == "main"]
        specs = [s for s in run_eval.select_manifest(cfg, "N2", split, seeds) if s["suite"] == "main"]
        if not specs:
            raise ValueError("no predeclared main N2 cells match selection")
        initargs = (model["controller_coast_parameters"], model)
        extras = {"config": cfg, "controller_model": model}
    elif family == "ppo":
        cfg = trained_ppo.load_config(trained_ppo.CONFIG)
        index_path = (REPO_ROOT / "policies" / "index.json").resolve(strict=True)
        raw = json.loads(index_path.read_text())
        index = {"policies": {seed: str((index_path.parent / path).resolve(strict=True))
                              for seed, path in raw["policies"].items()}}
        cfg["policies"] = [{"seed": int(seed)} for seed in sorted(index["policies"], key=int)]
        if len({p["seed"] for p in cfg["policies"]}) != len(cfg["policies"]):
            raise ValueError("policy index contains duplicate training seeds")
        from env.episodes import load_frozen
        cfg["expected_episodes"] = len(cfg["policies"]) * len(cfg["controllers"]) * sum(
            len(load_frozen(name)) for name in cfg["splits"])
        model = run_eval.load_controller_config(REPO_ROOT / cfg["controller_config"])
        declared = [s for s in trained_ppo.make_manifest(cfg, index) if s["controller"] == "N3"]
        specs = list(declared)
        if training_seeds:
            specs = [s for s in specs if s["training_seed"] in training_seeds]
        if split:
            specs = [s for s in specs if s["split"] == split]
        if seeds:
            specs = [s for s in specs if s["seed"] in seeds]
        if not specs:
            raise ValueError("no declared cases match selection")
        selected = {s["training_seed"] for s in specs}
        index_sel = {"policies": {seed: path for seed, path in index["policies"].items() if int(seed) in selected}}
        from ppo_policy import PPOPolicy
        policies = {}
        for seed, path in index_sel["policies"].items():
            with PPOPolicy(path) as policy:
                if policy.metadata.get("policy_seed") != int(seed):
                    raise ValueError("policy training seed differs from index")
                policies[seed] = policy.metadata
        initargs = (model, index_sel)
        extras = {"config": cfg, "controller_model": model, "policy_index_sha256": sha256_file(index_path),
                  "policies": policies}
    else:
        raise ValueError(f"unknown family {family!r}")
    return specs, declared, initargs, extras


# ----------------------------------------------------------------------------- host info

def _cpu_model():
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or None


def _meminfo():
    try:
        values = {}
        for line in Path("/proc/meminfo").read_text().splitlines():
            key, rest = line.split(":", 1)
            if key in ("MemTotal", "MemAvailable"):
                values[key + "_kB"] = int(rest.split()[0])
        return values
    except (OSError, ValueError):
        return None


def host_snapshot():
    try:
        load = list(os.getloadavg())
    except OSError:
        load = None
    return {"utc_time": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "loadavg_1_5_15": load, "memory": _meminfo()}


def host_info():
    try:
        affinity = len(os.sched_getaffinity(0))
    except AttributeError:
        affinity = None
    return {"hostname_sha256": hashlib.sha256(socket.gethostname().encode()).hexdigest(),
            "platform": platform.platform(), "machine": platform.machine(), "cpu_model": _cpu_model(),
            "nproc": os.cpu_count(), "affinity_cpus": affinity}


def package_versions():
    versions = {"python": platform.python_version()}
    for name in ("mujoco", "numpy", "scipy", "gymnasium", "stable-baselines3", "torch", "PyYAML", "pytest"):
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            continue
    return versions


def _mppi_rollout_threads():
    from mppi import load_config as mppi_config
    from filters import load_config as filter_config
    return {"mppi_rollout_threads": mppi_config()["rollout_threads"],
            "filter_rollout_threads_unused_by_coast_mode": filter_config()["rollout_threads"]}


def _torch_threads():
    try:
        import torch
        return {"parent_torch_threads": torch.get_num_threads(),
                "ppo_worker_torch_threads": "set to 1 by original trained_ppo.worker_init"}
    except Exception:  # pragma: no cover
        return None


# ----------------------------------------------------------------------------- run

def run(family, variant, output, *, split=None, seeds=None, training_seeds=None, workers=1,
        max_steps=None, diagnostics=False, freeze=None, label=None, argv=None,
        episode_runner=run_case, fixed_mu=None):
    """Run one family/variant; returns (output dir, summary, exit code). Never raises on episode errors."""
    if family not in FAMILIES or variant not in VARIANTS:
        raise ValueError("unknown family or variant")
    if variant == "fixedmu":
        if fixed_mu is None:
            raise ValueError("--variant fixedmu requires --fixed-mu")
        fixed_mu = validate_fixed_mu(fixed_mu)
    elif fixed_mu is not None:
        raise ValueError("--fixed-mu applies only to --variant fixedmu")
    if type(workers) is not int or workers < 1:
        raise ValueError("positive integer worker count required")
    if max_steps is not None and (type(max_steps) is not int or max_steps < 1):
        raise ValueError("positive integer step limit required")
    out = Path(output).resolve()
    if out.exists():
        raise FileExistsError(f"output must not exist: {out}")
    ext_hashes = extension_hashes()
    freeze_report = None
    if freeze is not None:
        freeze_report = check_freeze(freeze)
        if not freeze_report["matches"]:
            raise RuntimeError("extension files differ from freeze manifest: " + json.dumps(freeze_report))
    if diagnostics:
        from edgeslide_ext import diagnostics as diag
        if not (callable(getattr(diag, "instrument", None)) and callable(getattr(diag, "pop_last", None))):
            raise RuntimeError("edgeslide_ext.diagnostics lacks instrument()/pop_last()")
        variant_filter_class(variant, True, fixed_mu)  # fail early in the parent if instrument() fails
    specs, declared, original_initargs, extras = build_manifest(family, split, seeds, training_seeds)
    variant_name = variant_label(variant, fixed_mu)
    specs = [{**spec, "ablation_variant": variant_name} for spec in specs]
    bound = source_hashes()
    start_snapshot = host_snapshot()
    out.mkdir(parents=True, exist_ok=False)
    protocol = {**run_metadata(), "command": list(sys.argv if argv is None else argv),
        "extension": {"package": "edgeslide_ext", "label": label, "file_hashes": ext_hashes,
                      "digest": digest_of(ext_hashes), "freeze_file": str(freeze) if freeze else None,
                      "freeze_check": freeze_report},
        "family": family, "controller": FAMILIES[family]["controller"], "variant": variant,
        "ablation_variant": variant_name,
        **({"fixed_effective_mu": fixed_mu} if variant == "fixedmu" else {}),
        "variant_definition": ({"filter_class": "eval.run_eval.AdaptiveRotationCoastFilter (original)",
                                "substitution": None} if variant == "adaptive" else
                               {"filter_class": f"edgeslide_ext.fixed_friction.{variant_filter_class(variant, False, fixed_mu).__name__}"
                                                " (factory fixed_friction_filter_class)",
                                "fixed_effective_mu": fixed_mu, "estimation_enabled": False,
                                "declared_as": "fixed-friction sensitivity hypothesis; not tuning or selection",
                                "substitution": f"{FAMILIES[family]['module']}.AdaptiveRotationCoastFilter "
                                                "rebuilt from fixed_mu and rebound inside worker processes only"}
                               if variant == "fixedmu" else
                               {"filter_class": "edgeslide_ext.fixed_friction.FixedFrictionRotationFilter",
                                "fixed_effective_mu": FIXED_EFFECTIVE_MU, "estimation_enabled": False,
                                "substitution": f"{FAMILIES[family]['module']}.AdaptiveRotationCoastFilter "
                                                "rebound inside worker processes only"}),
        "diagnostics": bool(diagnostics), "max_steps": max_steps, "workers": workers,
        "selection": {"split": split, "seeds": seeds, "training_seeds": training_seeds},
        "declared_cases_for_controller": len(declared),
        "manifest_summary": [{"case_id": s["case_id"], "split": s["split"], "seed": s["seed"],
                              "training_seed": s.get("training_seed")} for s in specs],
        "manifest": specs, **extras,
        "source_hashes": bound, "source_digest": digest_of(bound),
        "package_versions": package_versions(), "host": host_info(), "host_start": start_snapshot,
        "thread_environment": {k: os.environ.get(k) for k in THREAD_ENV},
        "threads": {**_mppi_rollout_threads(), "torch": _torch_threads()},
        "edge_slide_v1": str(edgeslide_ext.V1_ROOT), "start_utc": start_snapshot["utc_time"]}
    write_json(out / "protocol.json", protocol)
    started = time.perf_counter()
    initargs = (family, variant, bool(diagnostics), (*original_initargs, max_steps), fixed_mu)
    execution_failure = None
    try:
        rows = run_eval.execute_cases(specs, out, workers=workers, initializer=worker_initializer,
                                      initargs=initargs, episode_runner=episode_runner)
    except Exception:
        # Executor-level failure: keep every declared case in the denominator.
        execution_failure = traceback.format_exc()
        rows = []
        for spec in specs:
            target = out / f"{spec['case_id']}.json"
            if target.exists():
                rows.append(json.loads(target.read_text()))
            else:
                row = {k: v for k, v in spec.items() if k != "episode"}
                row.update(event="execution_error", error=execution_failure, steps=0, success=False, fell=False,
                           placement_error=None, time_to_success=None, controller_times_ms=[],
                           wall_seconds=0., executor_failed=True)
                rows.append(row)
    wall = time.perf_counter() - started
    sources_unchanged = source_hashes() == bound
    extension_unchanged = extension_hashes() == ext_hashes
    end_snapshot = host_snapshot()
    errors = sum(row.get("event") == "execution_error" for row in rows)
    diag_status = None
    if diagnostics:
        diag_status = {s["case_id"]: ("ok" if (out / f"{s['case_id']}{DIAGNOSTICS_SUFFIX}").exists() else
                                      "error" if (out / f"{s['case_id']}{DIAGNOSTICS_ERROR_SUFFIX}").exists()
                                      else "missing") for s in specs}
    summary = {"family": family, "variant": variant, "ablation_variant": variant_name,
               **({"fixed_effective_mu": fixed_mu} if variant == "fixedmu" else {}),
               "coverage_passed": len(rows) == len(specs) and [r["case_id"] for r in rows] == [s["case_id"] for s in specs],
               "expected_episodes": len(specs), "episodes": rows, "tables": summarize(rows),
               "errors": errors, "max_steps": max_steps, "wall_seconds": wall,
               "source_hashes_unchanged": sources_unchanged, "extension_hashes_unchanged": extension_unchanged,
               "executor_failure": execution_failure, "diagnostics_status": diag_status}
    write_json(out / "summary.json", summary)
    write_json(out / "completion.json", {"start_utc": start_snapshot["utc_time"], "end_utc": end_snapshot["utc_time"],
        "wall_seconds": wall, "host_start": start_snapshot, "host_end": end_snapshot,
        "source_hashes_unchanged": sources_unchanged, "extension_hashes_unchanged": extension_unchanged,
        "episodes": len(rows), "errors": errors})
    code = 0
    if errors or not summary["coverage_passed"] or execution_failure:
        code = 1
    if not extension_unchanged and freeze is not None:
        code = 3  # frozen extension changed while running (recorded in summary either way)
    if not sources_unchanged:
        code = 2
    print(json.dumps({"output": str(out), "family": family, "variant": variant, **({"fixed_effective_mu": fixed_mu}
                      if variant == "fixedmu" else {}), "episodes": len(rows),
                      "errors": errors, "sources_unchanged": sources_unchanged,
                      "wall_seconds": round(wall, 2)}), flush=True)
    return out, summary, code


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--family", choices=tuple(FAMILIES), required=True)
    parser.add_argument("--variant", choices=tuple(VARIANTS), required=True)
    parser.add_argument("--output", type=Path, required=True, help="new directory (must not exist)")
    parser.add_argument("--split", choices=("eval_id", "eval_ood"))
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--training-seeds", type=int, nargs="+")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--fixed-mu", type=float, help="declared fixed effective friction (fixedmu only)")
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--diagnostics", action="store_true")
    parser.add_argument("--freeze", type=Path)
    parser.add_argument("--label")
    args = parser.parse_args(argv)
    _, _, code = run(args.family, args.variant, args.output, split=args.split, seeds=args.seeds,
                     training_seeds=args.training_seeds, workers=args.workers, max_steps=args.max_steps,
                     diagnostics=args.diagnostics, freeze=args.freeze, label=args.label, fixed_mu=args.fixed_mu,
                     argv=[sys.executable, "-m", "edgeslide_ext.ablation", *argv])
    return code


if __name__ == "__main__":
    sys.exit(main())
