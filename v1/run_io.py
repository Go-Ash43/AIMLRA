"""Portable input fingerprints and exclusive run artifact creation."""

from __future__ import annotations

import datetime as dt
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import platform
import sys

from env.scene import DEFAULT_ENV_CONFIG, REPO_ROOT, load_env_config


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 16), b''):
            digest.update(chunk)
    return digest.hexdigest()


def environment_hashes() -> dict[str, str]:
    paths = list((REPO_ROOT / 'env').glob('*.py'))
    paths += [REPO_ROOT / 'configs' / name for name in ('env.yaml', 'episodes.yaml', 'obs_spec.yaml', 'history.yaml')]
    paths += list((REPO_ROOT / 'data/calibration').glob('*.json'))
    paths += list((REPO_ROOT / 'data/episodes').glob('*.json'))
    paths += [path for path in (REPO_ROOT / 'assets').rglob('*') if path.is_file()]
    return {str(path.relative_to(REPO_ROOT)): sha256_file(path) for path in sorted(paths)}


def environment_digest() -> str:
    raw = json.dumps(environment_hashes(), sort_keys=True, separators=(',', ':')).encode()
    return hashlib.sha256(raw).hexdigest()


def source_hashes() -> dict[str, str]:
    paths = list(REPO_ROOT.glob('*.py')) + list(REPO_ROOT.glob('requirements*.txt'))
    for directory in ('training', 'eval', 'configs', 'reproduce'):
        paths.extend(path for path in (REPO_ROOT / directory).rglob('*')
                     if path.is_file() and path.suffix in {'.py', '.yaml', '.json'})
    for directory in ('policies', 'data/reference'):
        paths.extend(path for path in (REPO_ROOT / directory).rglob('*') if path.is_file())
    return {**environment_hashes(), **{str(path.relative_to(REPO_ROOT)): sha256_file(path) for path in sorted(paths)}}


def run_metadata(cfg_path: str | Path = DEFAULT_ENV_CONFIG) -> dict:
    cfg_path = Path(cfg_path)
    versions = {'python': platform.python_version()}
    for name in ('mujoco', 'numpy', 'scipy', 'gymnasium', 'stable-baselines3', 'torch'):
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            continue
    return {
        'utc_time': dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds'),
        'command': sys.argv,
        'env_config_sha256': sha256_file(cfg_path),
        'env_config': load_env_config(cfg_path),
        'versions': versions,
    }


def write_json(path: str | Path, value: object) -> None:
    text = json.dumps(value, indent=2, allow_nan=False) + '\n'
    with Path(path).open('x', encoding='utf-8') as handle:
        handle.write(text)
