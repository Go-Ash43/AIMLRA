"""Shared CPU policy configuration and independent worker construction."""

from __future__ import annotations
from pathlib import Path
from typing import Any
import torch
import yaml
from stable_baselines3.common.monitor import Monitor
from env.gym_env import EdgeSlideEnv
from env.history import HistoryWrapper
from env.scene import REPO_ROOT
from run_io import environment_hashes

PPO_CONFIG = REPO_ROOT / 'configs/ppo.yaml'


def load_ppo_config(path: Path = PPO_CONFIG) -> dict[str, Any]:
    """Read all policy, normalization and smoke/benchmark settings."""
    with path.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def make_env(rank: int, seed: int, history: bool = False) -> Monitor:
    """Construct one CPU worker without sharing RNGs or mutable models."""
    torch.set_num_threads(1)
    env = EdgeSlideEnv()
    env.action_space.seed(seed + rank)
    if history:
        env = HistoryWrapper(env)
    return Monitor(env, info_keywords=("contact_fraction", "had_contact", "is_success", "fell"))


