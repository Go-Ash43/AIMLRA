"""Versioned training geometry acceptance using the frozen runtime reset check."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from stable_baselines3.common.monitor import Monitor

from env.episodes import EpisodeSampler, scene_config
from env.gym_env import EdgeSlideEnv
from env.history import HistoryWrapper
from env.reset import reset_configuration


class ResetFeasibleSampler(EpisodeSampler):
    """Reject nominal geometry the unchanged runtime reset cannot initialize.

    The inherited sampler draws physics once in its independent stream. This
    additional rejection uses only a nominal model and public scene geometry.
    It neither redraws physics nor weakens any reset or clearance requirement.
    """

    def __init__(self, cfg=None, design=None, rejection_path: Path | None = None):
        super().__init__(cfg, design)
        self.rejection_path = rejection_path

    def reachability(self, episode):
        audit = super().reachability(episode)
        if not audit['valid']:
            return audit
        model, ids = self._model(float(episode['cabinet_height']))
        try:
            _, reset_audit = reset_configuration(model, ids, scene_config(episode, self.cfg))
        except ValueError as exc:
            if not str(exc).startswith('no cabinet-feasible reset configuration:'):
                raise
            audit.update(valid=False, runtime_reset_valid=False, runtime_reset_error=str(exc))
            if self.rejection_path is not None:
                # One writer per worker, in a new run only; never alter old logs.
                row = {'episode_seed':episode['seed'], 'split':episode['split'],
                    'slab_start_pose':episode['slab_start_pose'],
                    'cabinet_height':episode['cabinet_height'], 'reason':str(exc)}
                with self.rejection_path.open('a', encoding='utf-8') as handle:
                    handle.write(json.dumps(row, allow_nan=False)+'\n')
        else:
            audit.update(runtime_reset_valid=True, runtime_reset_audit=reset_audit)
        return audit


def make_repaired_env(rank: int, seed: int, history: bool, log_directory: Path) -> Monitor:
    """Construct the reference core with separately declared training sampling."""
    torch.set_num_threads(1)
    env = EdgeSlideEnv()
    env.core.sampler = ResetFeasibleSampler(env.core.cfg,
        rejection_path=log_directory/f'worker_{rank:02d}_reset_rejections.jsonl')
    env.action_space.seed(seed+rank)
    if history:
        env = HistoryWrapper(env)
    return Monitor(env, info_keywords=('contact_fraction', 'had_contact', 'is_success', 'fell'))
