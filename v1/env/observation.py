"""Shared declarative observation contract for CPU, future JAX and policy exports."""

from __future__ import annotations

import copy
import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from env.scene import REPO_ROOT

OBS_SPEC_PATH = REPO_ROOT / "configs/obs_spec.yaml"
_PUBLIC_SOURCES = {"pose": 3, "velocity": 3, "tip_pos": 3, "tip_vel": 3, "q": 7,
                   "overhang": None, "cabinet_height": None, "d": None,
                   "min_link_clearance": None, "slack_flag": None}


class ObservationSpec:
    """Validate and pack a fixed spec without accepting hidden object parameters."""

    def __init__(self, document: dict[str, Any], digest: str = "") -> None:
        self.document = copy.deepcopy(document)
        self.sha256 = digest
        if document.get("schema_version") != 1 or document.get("dtype") != "float32":
            raise ValueError("unsupported observation schema or dtype")
        self.fields = self.document["fields"]
        self.names = tuple(f["name"] for f in self.fields)
        if not self.names or len(set(self.names)) != len(self.names):
            raise ValueError("observation names must be nonempty and unique")
        for field in self.fields:
            source, component = field["source"], field["component"]
            if source not in _PUBLIC_SOURCES:
                raise ValueError("only permitted public sources may enter observations")
            size = _PUBLIC_SOURCES[source]
            if ((size is None and component is not None) or
                    (size is not None and (type(component) is not int or not 0 <= component < size))):
                raise ValueError("invalid observation component")
            if field["transform"] not in ("identity", "sin", "cos", "subtract_edge") or not field["unit"]:
                raise ValueError("invalid observation transform/unit")
            if not np.all(np.isfinite([field["offset"], field["scale"]])) or field["scale"] <= 0:
                raise ValueError("finite offset and positive scale required")
        actions = document["actions"]
        self.action_size = len(actions["fields"])
        if (self.action_size != 2 or actions["low"] != -1 or actions["high"] != 1
                or actions["physical_scale"] != "task.max_tip_speed"):
            raise ValueError("two normalized tip velocity actions required")

    @classmethod
    def load(cls, path: Path = OBS_SPEC_PATH) -> "ObservationSpec":
        """Read once per adapter; retain the exact file digest for export binding."""
        raw = path.read_bytes()
        return cls(yaml.safe_load(raw), hashlib.sha256(raw).hexdigest())

    def pack(self, state: dict[str, Any], edge_x: float) -> np.ndarray:
        """Pack public state in YAML order, applying declared static normalization."""
        values = []
        for field in self.fields:
            value = state[field["source"]]
            if field["component"] is not None:
                value = value[field["component"]]
            value = float(value)
            transform = field["transform"]
            if transform == "subtract_edge":
                value -= edge_x
            elif transform == "sin":
                value = np.sin(value)
            elif transform == "cos":
                value = np.cos(value)
            values.append((value-field["offset"])/field["scale"])
        result = np.asarray(values, dtype=np.float32)
        if not np.all(np.isfinite(result)):
            raise ValueError("non-finite packed observation")
        return result
