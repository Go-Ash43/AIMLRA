"""Scientific reference loading and exact comparisons with separate timing fields."""

from __future__ import annotations
import gzip
import hashlib
import json
from pathlib import Path
import numpy as np
from env.scene import REPO_ROOT

REFERENCE = REPO_ROOT / 'data/reference'


def verify_inputs():
    catalog = json.loads((REFERENCE / 'catalog.json').read_text())
    for relative, record in catalog['files'].items():
        path = REPO_ROOT / relative
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != record['sha256']:
            raise ValueError('scientific input checksum differs: ' + relative)
    return len(catalog['files'])


def read_reference(name):
    path = REFERENCE / (name + '.json.gz')
    catalog = json.loads((REFERENCE / 'catalog.json').read_text())
    relative = 'data/reference/' + path.name
    if relative not in catalog['files']:
        raise ValueError('unlisted scientific reference: ' + name)
    if hashlib.sha256(path.read_bytes()).hexdigest() != catalog['files'][relative]['sha256']:
        raise ValueError('scientific reference checksum differs: ' + name)
    with gzip.open(path, 'rt', encoding='utf-8') as handle:
        return json.load(handle)


def array_digest(array):
    array = np.ascontiguousarray(array)
    h = hashlib.sha256()
    h.update(str(array.dtype).encode())
    h.update(json.dumps(list(array.shape), separators=(',', ':')).encode())
    h.update(array.tobytes())
    return h.hexdigest()


def is_timing(key):
    return key.endswith('_ms') or '_ms_' in key or key in {
        'wall_seconds', 'reset_seconds', 'total_episode_wall_seconds', 'qp_time_ok'}


def differences(actual, expected, prefix=''):
    """Compare recorded scientific fields exactly; timings are measured anew."""
    if isinstance(expected, dict):
        result = []
        if not isinstance(actual, dict):
            return [prefix + ': type differs']
        for key, value in expected.items():
            if is_timing(key) or key in {'npz_sha256', 'policy_bundle'}:
                continue
            if key not in actual:
                result.append(prefix + '/' + key + ': missing')
            else:
                result.extend(differences(actual[key], value, prefix + '/' + key))
        return result
    if isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            return [prefix + ': length differs']
        return [item for index, (a, b) in enumerate(zip(actual, expected))
                for item in differences(a, b, prefix + f'/{index}')]
    return [] if actual == expected else [prefix + f': {actual!r} != {expected!r}']


def compare_evaluation(label, path):
    path = Path(path)
    reference = read_reference(label)
    actual = json.loads((path / 'summary.json').read_text())
    changed = differences(actual['episodes'], reference['episodes'], 'episodes')
    changed += differences(actual['tables'], reference['tables'], 'tables')
    checked = 0
    for case, fields in reference['trajectories'].items():
        file = path / (case + '.npz')
        if not file.is_file():
            changed.append(case + ': missing trajectory')
            continue
        with np.load(file, allow_pickle=False) as arrays:
            scientific = {key for key in arrays.files if not key.endswith('_ms')}
            if scientific != set(fields):
                changed.append(case + ': trajectory field set differs')
            for key, expected in fields.items():
                if key not in arrays or array_digest(arrays[key]) != expected['sha256']:
                    changed.append(case + '/' + key + ': array differs')
                checked += 1
    return {'passed': not changed, 'episodes': len(actual['episodes']),
            'scientific_arrays_compared': checked, 'timings_compared_for_equality': False,
            'differences': changed}


def compare_releases(mode, path):
    path = Path(path)
    reference = read_reference('release_' + mode)
    summary = path / 'summary.json'
    if not summary.exists():
        summary = path / 'measurements.json'
    actual = json.loads(summary.read_text())
    changed = differences(actual['cases'], reference['cases'], 'cases')
    changed += differences(actual['gate'], reference['gate'], 'gate')
    checked = 0
    for file, fields in reference['trajectories'].items():
        if not (path / file).is_file():
            changed.append(file + ': missing trajectory')
            continue
        with np.load(path / file, allow_pickle=False) as arrays:
            if {key for key in arrays.files if not key.endswith('_ms')} != set(fields):
                changed.append(file + ': trajectory field set differs')
            for key, expected in fields.items():
                if key not in arrays or array_digest(arrays[key]) != expected:
                    changed.append(file + '/' + key + ': array differs')
                checked += 1
    return {'passed': not changed, 'cases': len(actual['cases']), 'scientific_arrays_compared': checked,
            'differences': changed, 'fixed_selected_fixtures': True,
            'fixture_selection_repeated': False}
