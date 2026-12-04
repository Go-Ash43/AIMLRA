"""Reproducible episode sampling and read-only loading of frozen evaluation sets.

Reachability rejection uses nominal geometry alone. Physics is drawn once from a
separate stream, so rejected geometric samples cannot select easy object physics.
The returned episode is an environment input, never a controller observation.
"""

from __future__ import annotations

import copy
import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import yaml

from env.contacts import ContactScanner, OverlapMonitor, StepReport
from env.kinematics import hand_target_rotation, solve_tip_ik
from env.params import SlabParams, validate_params
from env.scene import REPO_ROOT, build_model, load_env_config, reset_to_start, start_tip_target

EPISODE_CONFIG = REPO_ROOT / "configs" / "episodes.yaml"
FROZEN_SPLITS = ("val", "eval_id", "eval_ood")


def load_episode_config(path: Path = EPISODE_CONFIG) -> dict[str, Any]:
    """Load the declared ranges and independent seed namespaces."""
    with path.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def episode_rng(seed: int, split: str, stream: str,
                design: dict[str, Any]) -> np.random.Generator:
    """Return a deterministic stream without modifying NumPy's global RNG."""
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("episode seed must be a nonnegative integer")
    if split not in design["splits"]:
        raise ValueError(f"unknown episode split: {split}")
    return np.random.default_rng(np.random.SeedSequence(
        [int(seed), int(design["streams"][split]), int(design["streams"][stream])]))


def scene_config(episode: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    """Copy the public scene configuration with this episode's observable geometry."""
    updated = copy.deepcopy(cfg)
    updated["slab"]["start_xy"] = list(episode["slab_start_pose"][:2])
    updated["slab"]["start_yaw"] = float(episode["slab_start_pose"][2])
    updated["cabinet"]["default_height"] = float(episode["cabinet_height"])
    return updated


class EpisodeSampler:
    """Cache nominal models and reject invalid start/goal configurations."""

    def __init__(self, cfg: dict[str, Any] | None = None,
                 design: dict[str, Any] | None = None) -> None:
        self.cfg = copy.deepcopy(load_env_config() if cfg is None else cfg)
        self.design = copy.deepcopy(load_episode_config() if design is None else design)
        self._models: dict[float, tuple[Any, Any]] = {}
        if float(self.design["start_yaw"]) != 0.0:
            raise ValueError("rear-face reset geometry currently requires zero initial yaw")
        band = np.asarray(self.design["band"], dtype=float)
        if (band.shape != (2,) or not np.all(np.isfinite(band))
                or not 0 <= band[0] <= self.design["band_target"] <= band[1]):
            raise ValueError("invalid placement band")

    def _model(self, height: float) -> tuple[Any, Any]:
        if height not in self._models:
            self._models[height] = build_model(self.cfg, height)
        return self._models[height]

    def reachability(self, episode: dict[str, Any]) -> dict[str, Any]:
        """Check start and both band endpoints without using hidden physics.

        The goal slab is placed behind the fingers' forward face, so allowed
        fingertip contact is accepted while hand/link overlaps remain terminal.
        These static checks do not guarantee a collision-free connecting motion.
        """
        cfg = scene_config(episode, self.cfg)
        model, ids = self._model(float(episode["cabinet_height"]))
        data = mujoco.MjData(model)
        scanner = ContactScanner(model, ids)
        monitor = OverlapMonitor.from_scene(model, ids, cfg)
        posture = np.asarray(cfg["init"]["q_posture"], dtype=float)
        rotation = hand_target_rotation(float(cfg["tip"]["hand_yaw"]))
        start = start_tip_target(cfg)
        half = float(cfg["slab"]["half_size"][0])
        finger = float(cfg["fingers"]["distal_box"]["half_size"][0])
        targets = [("start", start, float(episode["slab_start_pose"][0]))]
        for name, overhang in zip(("goal_low", "goal_high"), self.design["band"]):
            center = float(cfg["counter"]["x_max"]) + float(overhang) - half
            targets.append((name, np.array([center - half - finger, start[1], start[2]]), center))
        rows = []
        seed_q = posture
        for name, target, slab_x in targets:
            result = solve_tip_ik(model, ids, target, rotation, seed_q, posture, cfg["init"]["ik"])
            reset_to_start(model, data, ids, cfg, result.q)
            data.qpos[ids.slab_qpos_adr] = slab_x
            mujoco.mj_forward(model, data)
            monitor.reset()
            monitor.update(model, data)
            minima, events = monitor.flush()
            report = StepReport(scanner.unexpected(data, 0), minima, events)
            distances = np.array([mujoco.mj_geomDistance(model, data, geom, ids.cabinet_geom,
                                                       1.0, None)
                                  for geom in ids.robot_collision_geoms])
            clearance = float(np.min(distances))
            required = float(self.design["start_cabinet_clearance"] if name == "start"
                             else self.design["goal_cabinet_clearance"])
            valid = bool(result.converged and np.isfinite(result.limit_margin)
                         and result.limit_margin >= cfg["init"]["ik"]["min_limit_margin"]
                         and np.all(np.isfinite(distances)) and clearance >= required
                         and not report.link_collision)
            rows.append({"pose": name, "valid": valid, "q": result.q.tolist(),
                         "position_error": result.pos_err, "rotation_error": result.rot_err,
                         "joint_limit_margin": result.limit_margin,
                         "cabinet_clearance": clearance, "link_collision": report.link_collision})
            seed_q = result.q
        return {"valid": all(row["valid"] for row in rows), "poses": rows}

    def make_episode(self, seed: int, split: str) -> dict[str, Any]:
        """Sample physics once and resample only unreachable nominal geometry."""
        d = self.design
        physics = episode_rng(seed, split, "physics", d)
        geometry = episode_rng(seed, split, "geometry", d)
        params = SlabParams(float(physics.uniform(*d["splits"][split]["mu"])),
                            float(physics.uniform(*d["mass"])),
                            tuple(float(v) for v in physics.uniform(-d["com_offset_abs"],
                                                                    d["com_offset_abs"], 2)))
        validate_params(params, self.cfg["params"]["limits"])
        episode = {"seed": int(seed), "split": split, "mu": params.mu, "mass": params.mass,
                   "com_offset": list(params.com_offset), "band": list(d["band"]),
                   "band_target": float(d["band_target"]),
                   "perception_seed": int(episode_rng(seed, split, "perception", d).integers(2**32)),
                   "controller_seed": int(episode_rng(seed, split, "controller", d).integers(2**32))}
        for attempt in range(1, int(d["max_geometry_attempts"]) + 1):
            episode.update({"slab_start_pose": [float(geometry.uniform(*d["start_x"])),
                                                float(geometry.uniform(*d["start_y"])),
                                                float(d["start_yaw"])],
                            "cabinet_height": float(geometry.choice(d["cabinet_heights"]))})
            audit = self.reachability(episode)
            if audit["valid"]:
                episode["reachability"] = {"attempts": attempt, **audit}
                return episode
        raise RuntimeError(f"no reachable geometry for {split} seed {seed}; last check: {audit}")


@lru_cache(maxsize=1)
def _default_sampler() -> EpisodeSampler:
    return EpisodeSampler()


def make_episode(seed: int, split: str) -> dict[str, Any]:
    """Generate one reproducible environment episode, with checked start and goals."""
    return _default_sampler().make_episode(seed, split)


def load_frozen(split: str, directory: Path | None = None) -> list[dict[str, Any]]:
    """Read an existing frozen split; never generate a missing evaluation file."""
    if split not in FROZEN_SPLITS:
        raise ValueError(f"not a frozen split: {split}")
    base = REPO_ROOT / "data" / "episodes" if directory is None else Path(directory)
    with (base / f"{split}.json").open(encoding="utf-8") as handle:
        payload = json.load(handle)
    episodes = payload["episodes"]
    expected = payload["episode_design"]["splits"][split]["count"]
    if (payload["split"] != split or payload["schema_version"] != 1
            or len(episodes) != expected or len({row["seed"] for row in episodes}) != expected):
        raise ValueError("malformed frozen episode manifest")
    limits = load_env_config()["params"]["limits"]
    for row in episodes:
        validate_params(SlabParams(row["mu"], row["mass"], tuple(row["com_offset"])), limits)
        geometry = [*row["slab_start_pose"], row["cabinet_height"], row["band_target"], *row["band"]]
        if (row["split"] != split or not np.all(np.isfinite(geometry))
                or not row["reachability"]["valid"]):
            raise ValueError("invalid frozen episode")
    return episodes
