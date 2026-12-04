"""Locate the unchanged v1 tree (EDGE_SLIDE_V1) and make it importable.

Spawned worker processes inherit PYTHONPATH, so the path is also exported there.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path


def _locate() -> Path:
    value = os.environ.get("EDGE_SLIDE_V1")
    if not value:
        raise RuntimeError("set EDGE_SLIDE_V1 to the unchanged edge-slide v1 directory")
    root = Path(value).resolve(strict=True)
    if not (root / "env" / "core.py").is_file() or not (root / "project.md").is_file():
        raise RuntimeError(f"EDGE_SLIDE_V1 does not look like the v1 tree: {root}")
    return root


def ensure_v1_on_path() -> Path:
    root = _locate()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    parts = [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
    if str(root) not in parts:
        os.environ["PYTHONPATH"] = os.pathsep.join(parts + [str(root)])
    if not sys.dont_write_bytecode:
        # Never create __pycache__ inside the original tree.
        sys.dont_write_bytecode = True
        os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    return root


V1_ROOT = ensure_v1_on_path()
