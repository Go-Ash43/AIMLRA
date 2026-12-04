"""Shared fixtures: config, and one compiled scene + start pose per cabinet height."""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np
import pytest

from env.kinematics import IKResult, compute_start_q
from env.scene import SceneIds, build_model, load_env_config

_CFG = load_env_config()
CABINET_HEIGHTS = [float(h) for h in _CFG["cabinet"]["heights"]]


@dataclass(frozen=True)
class Scene:
    """A compiled scene at one cabinet height, plus its IK start pose."""

    model: mujoco.MjModel
    ids: SceneIds
    height: float
    start: IKResult

    @property
    def q0(self) -> np.ndarray:
        return self.start.q


@pytest.fixture(scope="session")
def cfg() -> dict:
    return load_env_config()


@pytest.fixture(scope="session", params=CABINET_HEIGHTS, ids=lambda h: f"H{h:.2f}")
def scene(request: pytest.FixtureRequest, cfg: dict) -> Scene:
    model, ids = build_model(cfg, request.param)
    return Scene(model=model, ids=ids, height=request.param, start=compute_start_q(model, ids, cfg))
