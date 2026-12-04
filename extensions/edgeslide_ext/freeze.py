"""Freeze manifest of the extension source (hashes of code, tests and docs).

    python -m edgeslide_ext.freeze --output FILE [--label TEXT]

``ablation.py --freeze FILE`` refuses to run if the current extension files
differ from the frozen manifest.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
import sys

FREEZE_SCHEMA = "edgeslide_ext_freeze_v1"
HASHED_SUFFIXES = (".py", ".ini", ".md")
HASHED_DIRECTORIES = ("edgeslide_ext", "tests")


def package_root() -> Path:
    """The ``publishable`` directory containing ``edgeslide_ext`` and ``tests``."""
    return Path(__file__).resolve().parent.parent


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 16), b""):
            digest.update(chunk)
    return digest.hexdigest()


def extension_hashes(root: str | Path | None = None) -> dict[str, str]:
    """sha256 of every .py/.ini/.md under edgeslide_ext/ and tests/ (plus root-level .ini/.md)."""
    root = package_root() if root is None else Path(root).resolve()
    paths = [p for p in root.iterdir() if p.is_file() and p.suffix in (".ini", ".md")]
    for directory in HASHED_DIRECTORIES:
        base = root / directory
        if base.is_dir():
            paths += [p for p in base.rglob("*") if p.is_file() and p.suffix in HASHED_SUFFIXES
                      and "__pycache__" not in p.parts]
    return {p.relative_to(root).as_posix(): _sha256(p) for p in sorted(paths)}


def digest_of(hashes: dict[str, str]) -> str:
    raw = json.dumps(hashes, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def freeze_manifest(label: str | None = None, root: str | Path | None = None) -> dict:
    hashes = extension_hashes(root)
    return {"schema": FREEZE_SCHEMA, "version_label": label,
            "utc_time": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "hashed_suffixes": list(HASHED_SUFFIXES), "hashed_directories": list(HASHED_DIRECTORIES),
            "files": hashes, "digest": digest_of(hashes)}


def check_freeze(freeze_path: str | Path, root: str | Path | None = None) -> dict:
    """Return a mismatch report; ``matches`` is False if any file was added, removed or changed."""
    frozen = json.loads(Path(freeze_path).read_text())
    if frozen.get("schema") != FREEZE_SCHEMA:
        raise ValueError("not an edgeslide_ext freeze manifest")
    current = extension_hashes(root)
    expected = frozen["files"]
    changed = sorted(k for k in set(current) & set(expected) if current[k] != expected[k])
    added = sorted(set(current) - set(expected))
    removed = sorted(set(expected) - set(current))
    return {"matches": not (changed or added or removed), "changed": changed, "added": added,
            "removed": removed, "frozen_digest": frozen.get("digest"), "current_digest": digest_of(current),
            "version_label": frozen.get("version_label")}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--label", default=None, help="extension version label")
    args = parser.parse_args(argv)
    manifest = freeze_manifest(args.label)
    with args.output.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"output": str(args.output), "files": len(manifest["files"]), "digest": manifest["digest"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
