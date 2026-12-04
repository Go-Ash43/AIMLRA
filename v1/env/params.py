"""Per-episode slab physics parameters: friction, mass, COM offset.

Contract:
- Parameters are always applied relative to `NominalParams` captured once from a freshly
  built model, so nothing compounds across episodes.
- `apply_params` validates everything (finite, within `params.limits`) before it changes
  the model. Then it sets:
  - the slab-counter pair friction (sliding coefficients only);
  - the slab mass and the inertia scaled by m/m0 (uniform box);
  - the COM offset in the slab frame via `body_ipos`.
  Finally it runs `mj_setConst` on its own scratch MjData. The caller's MjData is never
  touched; apply parameters first, then reset the episode state (`reset_to_start`).
- Modelling approximation: the principal inertia is not re-derived for the shifted COM.
  No claim is made about the size of that error.
- No controller may read these values; only the env (and the oracle, explicitly) does.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import mujoco
import numpy as np

from env.scene import SceneIds


@dataclass(frozen=True)
class SlabParams:
    """Unknown slab parameters for one episode."""

    mu: float                           # slab-counter friction coefficient (MuJoCo pair value)
    mass: float                         # kg
    com_offset: tuple[float, float]     # (cx, cy) in the slab frame, m


@dataclass(frozen=True)
class NominalParams:
    """Independent copies of the nominal slab parameters of a freshly built model."""

    mass: float
    inertia: np.ndarray        # (3,) principal inertia
    ipos: np.ndarray           # (3,) inertial position in the body frame (zero)
    pair_friction: np.ndarray  # (5,) slab-counter pair friction

    @classmethod
    def capture(cls, model: mujoco.MjModel, ids: SceneIds) -> "NominalParams":
        """Copy the current slab parameters (call right after `build_model`)."""
        b = ids.slab_body
        return cls(
            mass=float(model.body_mass[b]),
            inertia=np.array(model.body_inertia[b], dtype=float, copy=True),
            ipos=np.array(model.body_ipos[b], dtype=float, copy=True),
            pair_friction=np.array(model.pair_friction[ids.slab_counter_pair], dtype=float, copy=True),
        )

    def as_params(self) -> SlabParams:
        """The nominal values as a `SlabParams` (zero COM offset relative to nominal)."""
        return SlabParams(mu=float(self.pair_friction[0]), mass=self.mass, com_offset=(0.0, 0.0))


def validate_params(params: SlabParams, limits: dict[str, Any]) -> None:
    """Raise ValueError if any value is non-finite or outside `params.limits`."""
    values = [params.mu, params.mass, *params.com_offset]
    if len(params.com_offset) != 2 or not all(math.isfinite(float(v)) for v in values):
        raise ValueError(f"non-finite or malformed slab parameters: {params}")
    mu_lo, mu_hi = limits["mu"]
    m_lo, m_hi = limits["mass"]
    c_max = float(limits["com_offset_abs"])
    if not mu_lo <= params.mu <= mu_hi:
        raise ValueError(f"mu={params.mu} outside [{mu_lo}, {mu_hi}]")
    if not m_lo <= params.mass <= m_hi:
        raise ValueError(f"mass={params.mass} outside [{m_lo}, {m_hi}]")
    if any(abs(float(c)) > c_max for c in params.com_offset):
        raise ValueError(f"com_offset={params.com_offset} exceeds +-{c_max} m per axis")


def _write(model: mujoco.MjModel, ids: SceneIds, nominal: NominalParams, params: SlabParams) -> None:
    b, p = ids.slab_body, ids.slab_counter_pair
    friction = nominal.pair_friction.copy()
    friction[0:2] = params.mu  # isotropic sliding friction; torsional/rolling stay nominal
    model.pair_friction[p] = friction
    model.body_mass[b] = params.mass
    model.body_inertia[b] = nominal.inertia * (params.mass / nominal.mass)
    model.body_ipos[b] = nominal.ipos + np.array([params.com_offset[0], params.com_offset[1], 0.0])
    mujoco.mj_setConst(model, mujoco.MjData(model))  # scratch data: caller state untouched


def apply_params(
    model: mujoco.MjModel,
    ids: SceneIds,
    nominal: NominalParams,
    params: SlabParams,
    limits: dict[str, Any],
) -> None:
    """Validate, then set friction, mass (+ scaled inertia) and COM offset from nominal.

    Order of use: `apply_params(...)` then `reset_to_start(...)` for the episode.
    """
    validate_params(params, limits)
    _write(model, ids, nominal, params)


def reset_params(model: mujoco.MjModel, ids: SceneIds, nominal: NominalParams) -> None:
    """Restore the nominal slab parameters exactly."""
    b, p = ids.slab_body, ids.slab_counter_pair
    model.pair_friction[p] = nominal.pair_friction
    model.body_mass[b] = nominal.mass
    model.body_inertia[b] = nominal.inertia
    model.body_ipos[b] = nominal.ipos
    mujoco.mj_setConst(model, mujoco.MjData(model))
