"""CPU-only deterministic NumPy actor loading for exported policies.

Implements an explicit interchange schema, not a Brax exporter. A trained export
requires a verified 100-observation JAX parity check. Synthetic untrained actors
can exercise the interface without JAX.
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np

from env.observation import OBS_SPEC_PATH
from env.scene import REPO_ROOT
from run_io import environment_digest, sha256_file
from ppo_policy import PublicPolicyInput


class NumpyPolicy(PublicPolicyInput):
    """Tanh MLP with saved affine observation statistics and tanh final action."""

    def __init__(self, path: Path | str):
        self.bundle_path = Path(path)
        with np.load(path, allow_pickle=False) as archive:
            self.metadata = json.loads(str(archive["metadata_json"].item()))
            meta = self.metadata
            if meta.get("schema_version") != 1 or meta.get("backend") != "numpy_tanh_mlp":
                raise ValueError("unsupported NumPy policy export schema")
            if meta.get("observation_spec_sha256") != sha256_file(OBS_SPEC_PATH):
                raise ValueError("NumPy policy observation spec differs")
            if meta.get("history_config_sha256") != sha256_file(REPO_ROOT / "configs/history.yaml"):
                raise ValueError("NumPy policy history contract differs")
            if meta.get("environment_sha256") != environment_digest():
                raise ValueError("NumPy policy environment freeze differs")
            if type(meta.get("untrained")) is not bool or type(meta.get("training_seed")) is not int:
                raise ValueError("NumPy export requires explicit untrained status and training seed")
            if meta.get("variant") not in ("B3", "B3h", "B3f"):
                raise ValueError("unsupported exported policy variant")
            super().__init__(meta["history_length"])
            sizes = meta["network_sizes"]
            if (not isinstance(sizes, list) or len(sizes) < 2 or any(type(n) is not int or n < 1 for n in sizes)
                    or sizes[0] != self.observation_size or sizes[-1] != 2
                    or meta.get("action_scale") != self.action_scale):
                raise ValueError("NumPy policy shape/action scale differs")
            self.mean, self.var = archive["obs_mean"].copy(), archive["obs_var"].copy()
            self.epsilon, self.clip = float(meta["epsilon"]), float(meta["clip_obs"])
            if (self.mean.shape != (self.observation_size,) or self.var.shape != self.mean.shape
                    or not np.all(np.isfinite(self.mean)) or not np.all(np.isfinite(self.var))
                    or np.any(self.var < 0) or not np.isfinite(self.epsilon) or self.epsilon <= 0
                    or not np.isfinite(self.clip) or self.clip <= 0):
                raise ValueError("invalid NumPy observation normalization")
            self.layers = []
            for i, (left, right) in enumerate(zip(sizes[:-1], sizes[1:])):
                w, b = archive[f"w_{i}"].copy(), archive[f"b_{i}"].copy()
                if w.shape != (left, right) or b.shape != (right,) or not np.all(np.isfinite(w)) or not np.all(np.isfinite(b)):
                    raise ValueError("invalid NumPy actor weights")
                self.layers.append((w, b))
        if not meta["untrained"]:
            # A sibling report binds the completed export hash. Embedding the
            # report's own hash inside that export would create a circular hash.
            report_path = self.bundle_path.with_suffix(".parity.json")
            if not report_path.is_file():
                raise ValueError("trained export requires export parity evidence")
            report = json.loads(report_path.read_text())
            if (report.get("export_sha256") != sha256_file(self.bundle_path)
                    or report.get("observations") != 100 or report.get("reference_backend") != "jax"
                    or not report.get("passed") or not np.isfinite(report.get("maximum_absolute_error", np.nan))
                    or not 0 <= report["maximum_absolute_error"] <= 1e-5):
                raise ValueError("trained export has no passing JAX export parity evidence")

    def act(self, observation) -> np.ndarray:
        """Apply fixed normalization then tanh at every actor layer, including output."""
        raw = self.checked_observation(observation)
        value = np.clip((raw - self.mean) / np.sqrt(self.var + self.epsilon), -self.clip, self.clip).astype(np.float32)
        for weights, bias in self.layers:
            value = np.tanh(value @ weights + bias)
        if not np.all(np.isfinite(value)):
            raise ValueError("non-finite NumPy policy action")
        return value.astype(float) * self.action_scale

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
