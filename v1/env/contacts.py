"""Contact classification, collision-filter enumeration and geometric overlap checks.

- `classify_contacts`: label every MuJoCo contact (slab_counter, finger_slab, self,
  cabinet, other). `self` and `cabinet` are terminal `link_collision` events.
  They remain distinct so self-collisions do not enter cabinet-conflict counts.
- `ContactScanner`: the same classification, vectorized over `data.contact` arrays;
  builds records only for contacts that are not allowed (fast path).
- `collidable_pairs`: every body/geom pair the compiled model can collide, by either
  route (contype/conaffinity bitmask with weld/parent filtering and excludes, plus
  explicit pairs). Used by the whitelist test.
- `OverlapMonitor`: signed distances (`mj_geomDistance`) for the pairs that are NOT
  physical contacts (hand-slab, link7-slab: terminal; finger-counter: warning),
  latched until flushed. Distances >= distmax are capped at distmax; negative values
  (penetration) are kept; NaN is an `invalid` event and is treated as terminal.
- `step_with_checks`: the substep loop that runs both checks.

State timing inside `mj_step`: poses and contacts are computed from the state at the
start of the step, then qpos/qvel are integrated. So right after step k, qpos/qvel are
state k while poses/contacts in `data` still describe state k-1. `step_with_checks`
therefore recomputes kinematics and collisions after every step, so overlaps, contacts
and `on_substep` callbacks all see the synchronized state k (k = 1..n per control step,
including the final state). A lagged "fast" variant measured only 2.5% faster and was
removed. The state right after a reset is not covered; check it
once at reset.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import mujoco
import numpy as np

from env.scene import SceneIds

ALLOWED_CONTACT_KINDS = frozenset({"slab_counter", "finger_slab"})
LINK_COLLISION_KINDS = frozenset({"self", "cabinet"})


@dataclass(frozen=True)
class ContactRecord:
    """One classified contact."""

    kind: str     # slab_counter | finger_slab | self | cabinet | other
    name1: str    # body names (geom names for scene geoms on the world body)
    name2: str
    dist: float   # penetration is negative
    state_index: int = -1  # substep state this contact describes (0..n within a control step)


def _geom_label(model: mujoco.MjModel, g: int) -> str:
    """Body name, or the geom name for geoms on the world body (counter, cabinet, floor)."""
    bid = int(model.geom_bodyid[g])
    return model.geom(g).name if bid == 0 else model.body(bid).name


def _contact_kind(ids: SceneIds, robot: set[int], fingers: set[int], g1: int, g2: int) -> str:
    pair = {g1, g2}
    if pair == {ids.slab_geom, ids.counter_geom}:
        return "slab_counter"
    if ids.slab_geom in pair and (pair - {ids.slab_geom}) <= fingers:
        return "finger_slab"
    if ids.cabinet_geom in pair and (pair - {ids.cabinet_geom}) <= robot:
        return "cabinet"
    if pair <= robot:
        return "self"
    return "other"


def _contact_arrays(data: mujoco.MjData) -> tuple[np.ndarray, np.ndarray]:
    """(ncon, 2) geom ids and (ncon,) distances of the current contacts."""
    n = int(data.ncon)
    if n == 0:
        return np.zeros((0, 2), dtype=int), np.zeros(0)
    con = data.contact
    geom = getattr(con, "geom", None)
    if geom is not None:
        geoms = np.asarray(geom, dtype=int).reshape(n, 2)
    else:
        geoms = np.stack([np.asarray(con.geom1, dtype=int), np.asarray(con.geom2, dtype=int)], axis=1)
    return geoms, np.asarray(con.dist, dtype=float).reshape(n)


def classify_contacts(
    model: mujoco.MjModel, data: mujoco.MjData, ids: SceneIds, state_index: int = -1
) -> list[ContactRecord]:
    """Classify all current contacts in `data.contact` (reference path)."""
    robot = set(ids.robot_collision_geoms)
    fingers = set(ids.finger_box_geoms)
    geoms, dists = _contact_arrays(data)
    return [
        ContactRecord(_contact_kind(ids, robot, fingers, int(g1), int(g2)),
                      _geom_label(model, int(g1)), _geom_label(model, int(g2)), float(d), state_index)
        for (g1, g2), d in zip(geoms, dists)
    ]


class ContactScanner:
    """Vectorized contact scan: returns records only for contacts that are not allowed."""

    def __init__(self, model: mujoco.MjModel, ids: SceneIds) -> None:
        self.model, self.ids = model, ids
        self._robot = set(ids.robot_collision_geoms)
        self._fingers = set(ids.finger_box_geoms)
        self._is_finger = np.zeros(model.ngeom, dtype=bool)
        self._is_finger[list(ids.finger_box_geoms)] = True

    def unexpected(self, data: mujoco.MjData, state_index: int) -> list[ContactRecord]:
        """Records for current contacts whose kind is not in ALLOWED_CONTACT_KINDS."""
        geoms, dists = _contact_arrays(data)
        if len(geoms) == 0:
            return []
        a, b = geoms[:, 0], geoms[:, 1]
        s, c = self.ids.slab_geom, self.ids.counter_geom
        allowed = ((a == s) & (b == c)) | ((a == c) & (b == s))
        allowed |= ((a == s) & self._is_finger[b]) | ((b == s) & self._is_finger[a])
        out = []
        for i in np.flatnonzero(~allowed):
            g1, g2 = int(a[i]), int(b[i])
            kind = _contact_kind(self.ids, self._robot, self._fingers, g1, g2)
            out.append(ContactRecord(kind, _geom_label(self.model, g1), _geom_label(self.model, g2),
                                     float(dists[i]), state_index))
        return out


def collidable_pairs(model: mujoco.MjModel) -> tuple[set[frozenset[str]], set[frozenset[str]]]:
    """Pairs the compiled model can collide.

    Returns (bitmask_body_pairs, explicit_geom_pairs):
    - bitmask route: geom pairs with (contype1 & conaffinity2) | (contype2 & conaffinity1),
      minus same-weld pairs, minus parent-weld pairs when filterparent is on and neither
      weld is the world, minus excluded body pairs; reported as body-name pairs.
      Uses mjmodel.h body_weldid and body_parentid.
    - explicit route: `<pair>` elements, reported as geom-name pairs.
    """
    filterparent = not (model.opt.disableflags & mujoco.mjtDisableBit.mjDSBL_FILTERPARENT)
    weld, parent = model.body_weldid, model.body_parentid
    # exclude_signature: body1 << 16 + body2 (mjmodel.h).
    excluded = {
        frozenset((int(sig) >> 16, int(sig) & 0xFFFF)) for sig in model.exclude_signature
    }
    ct, ca, gb = model.geom_contype, model.geom_conaffinity, model.geom_bodyid

    bitmask_pairs: set[frozenset[str]] = set()
    for g1 in range(model.ngeom):
        for g2 in range(g1 + 1, model.ngeom):
            if not ((ct[g1] & ca[g2]) or (ct[g2] & ca[g1])):
                continue
            b1, b2 = int(gb[g1]), int(gb[g2])
            w1, w2 = int(weld[b1]), int(weld[b2])
            if w1 == w2:
                continue
            if filterparent and w1 != 0 and w2 != 0:
                if w1 == int(weld[parent[w2]]) or w2 == int(weld[parent[w1]]):
                    continue
            if frozenset((b1, b2)) in excluded:
                continue
            bitmask_pairs.add(frozenset((model.body(b1).name, model.body(b2).name)))

    explicit_pairs = {
        frozenset((model.geom(int(a)).name, model.geom(int(b)).name))
        for a, b in zip(model.pair_geom1, model.pair_geom2)
    }
    return bitmask_pairs, explicit_pairs


@dataclass(frozen=True)
class OverlapPair:
    """A geom pair monitored by signed distance instead of physical contact."""

    name: str
    geom1: int
    geom2: int
    severity: str  # "terminal" (link_collision) or "warning"


@dataclass(frozen=True)
class OverlapEvent:
    """A monitored pair that came closer than the near-miss margin, or measured NaN."""

    name: str
    severity: str     # "terminal" or "warning"; always "terminal" when invalid
    min_dist: float   # NaN when invalid
    overlap: bool     # True if min_dist < 0 (penetration)
    invalid: bool = False  # distance was NaN: fail-safe, treated as terminal


@dataclass
class OverlapMonitor:
    """Latched signed-distance checks for non-physical pairs."""

    pairs: list[OverlapPair]
    distmax: float
    near_miss: float
    _min_dist: dict[str, float] = field(default_factory=dict)
    _invalid: set[str] = field(default_factory=set)
    _fromto: np.ndarray = field(default_factory=lambda: np.zeros(6))

    @classmethod
    def from_scene(cls, model: mujoco.MjModel, ids: SceneIds, cfg: dict[str, Any]) -> "OverlapMonitor":
        """Hand-slab and link7-slab (terminal), finger boxes-counter (warning)."""
        pairs = []
        for g in ids.hand_collision_geoms + ids.link7_collision_geoms:
            pairs.append(OverlapPair(f"{model.geom(g).name}|slab", g, ids.slab_geom, "terminal"))
        for g in ids.finger_box_geoms:
            pairs.append(OverlapPair(f"{model.geom(g).name}|counter", g, ids.counter_geom, "warning"))
        chk = cfg["safety_checks"]
        monitor = cls(pairs=pairs, distmax=float(chk["distmax"]), near_miss=float(chk["near_miss"]))
        monitor.reset()
        return monitor

    def reset(self) -> None:
        """Clear latched minima and invalid flags."""
        self._min_dist = {p.name: self.distmax for p in self.pairs}
        self._invalid = set()

    def _capped(self, dist: float) -> float:
        """Cap far-distance sentinels (MuJoCo may return DBL_MAX) at distmax; keep NaN/negatives."""
        if np.isnan(dist):
            return dist
        return min(dist, self.distmax)

    def distances(self, model: mujoco.MjModel, data: mujoco.MjData) -> dict[str, float]:
        """Current signed distance per pair (capped at `distmax`; NaN passed through)."""
        return {
            p.name: self._capped(float(
                mujoco.mj_geomDistance(model, data, p.geom1, p.geom2, self.distmax, self._fromto)))
            for p in self.pairs
        }

    def record(self, distances: dict[str, float]) -> None:
        """Latch minima; remember pairs that produced NaN."""
        for name, dist in distances.items():
            if np.isnan(dist):
                self._invalid.add(name)
            elif dist < self._min_dist[name]:
                self._min_dist[name] = dist

    def update(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        """Measure all pairs and latch the minimum since the last flush."""
        self.record(self.distances(model, data))

    def flush(self) -> tuple[dict[str, float], list[OverlapEvent]]:
        """Return latched minima and near-miss/overlap/invalid events, then reset."""
        events = []
        for p in self.pairs:
            if p.name in self._invalid:
                events.append(OverlapEvent(p.name, "terminal", float("nan"), False, invalid=True))
            elif self._min_dist[p.name] < self.near_miss:
                d = self._min_dist[p.name]
                events.append(OverlapEvent(p.name, p.severity, d, d < 0.0))
        minima = dict(self._min_dist)
        self.reset()
        return minima, events


@dataclass
class StepReport:
    """What happened during one control step (all substeps)."""

    unexpected_contacts: list[ContactRecord]
    overlap_minima: dict[str, float]
    overlap_events: list[OverlapEvent]

    @property
    def link_collision(self) -> bool:
        """True on any self/cabinet contact, terminal overlap, or invalid distance."""
        return any(c.kind in LINK_COLLISION_KINDS for c in self.unexpected_contacts) or any(
            e.invalid or (e.overlap and e.severity == "terminal") for e in self.overlap_events
        )


def refresh_positions(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    """Recompute poses and contacts for the current qpos (does not change the dynamics)."""
    mujoco.mj_kinematics(model, data)
    mujoco.mj_collision(model, data)


def _add_unique(out: list[ContactRecord], seen: set, records: list[ContactRecord]) -> None:
    for rec in records:
        key = (rec.kind, *sorted((rec.name1, rec.name2)))
        if key not in seen:
            seen.add(key)
            out.append(rec)


def step_with_checks(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    ids: SceneIds,
    nstep: int,
    monitor: OverlapMonitor,
    on_substep: Callable[[mujoco.MjData], None] | None = None,
    scanner: ContactScanner | None = None,
) -> StepReport:
    """Run `nstep` physics steps; after each, refresh poses + contacts and check them.

    `on_substep(data)` is called after every step with poses and contacts synchronized
    to qpos/qvel (state k). This loop (not `mj_step(..., nstep)`) is the behavior that
    ships; the throughput benchmark must measure it.
    """
    scanner = scanner if scanner is not None else ContactScanner(model, ids)
    unexpected: list[ContactRecord] = []
    seen: set = set()
    for k in range(1, nstep + 1):
        mujoco.mj_step(model, data)
        refresh_positions(model, data)
        _add_unique(unexpected, seen, scanner.unexpected(data, state_index=k))
        monitor.update(model, data)
        if on_substep is not None:
            on_substep(data)
    minima, events = monitor.flush()
    return StepReport(unexpected_contacts=unexpected, overlap_minima=minima, overlap_events=events)
