"""Explicit provenance and resume acknowledgement for training-only repairs."""

from pathlib import Path
import json
import math

import yaml

from env.scene import REPO_ROOT
from run_io import sha256_file

DEFAULT_RUNTIME = REPO_ROOT/'configs/training_runtime.yaml'
RUNTIME_SOURCES = [REPO_ROOT/name for name in
    ('training/runtime.py', 'training/feasible_reset.py', 'training/safe_vec_env.py')]


def runtime_contract(path=DEFAULT_RUNTIME):
    """Bind the corrected reset acceptance, timeouts and implementations."""
    path = Path(path).resolve(strict=True)
    config = yaml.safe_load(path.read_text())
    if config['reset_contract']!='nominal_geometry_runtime_reset_v1':
        raise ValueError('unsupported training reset contract')
    for name in ('worker_timeout_seconds','worker_close_seconds'):
        value = float(config[name])
        if not math.isfinite(value) or value<=0:
            raise ValueError(f'{name} must be finite and positive')
    return config, {'version':1, 'reset_contract':config['reset_contract'],
        'config':config, 'source_hashes':{str(p.relative_to(REPO_ROOT)):sha256_file(p)
                                      for p in [path, *RUNTIME_SOURCES]}}


def check_runtime_resume(checkpoint, current, accepted=False):
    """Never silently describe a repaired continuation as the legacy experiment."""
    if checkpoint is None:
        return False
    previous = json.loads((Path(checkpoint).parent/'protocol.json').read_text()).get('training_runtime')
    changed = previous!=current
    if changed and not accepted:
        raise ValueError('resume changes training reset/runtime validation; review the repair and pass --accept-reset-repair')
    return changed
