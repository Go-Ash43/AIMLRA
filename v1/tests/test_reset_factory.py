"""Replay actual worker RNG positions through the repaired Gym/Monitor factory."""

import numpy as np
import pytest

from env.episodes import EpisodeSampler
from training.feasible_reset import make_repaired_env


@pytest.mark.parametrize('worker_seed,index,episode_seed',[
    (24101,369,191309139),
    (14103,1033,4235415884),
])
def test_training_factory_initializes_both_actual_failed_rng_positions(tmp_path,worker_seed,index,episode_seed):
    rng=np.random.default_rng(worker_seed)
    rng.integers(2**32,size=index)
    expected=EpisodeSampler().make_episode(episode_seed,'train')
    env=make_repaired_env(0,worker_seed,False,tmp_path)
    try:
        env.unwrapped.np_random=rng
        obs,info=env.reset()
        core=env.unwrapped.core
        assert core.episode['seed']==episode_seed
        assert core.episode['reachability']['runtime_reset_valid']
        assert np.all(np.isfinite(obs)) and info['contact_age']>=0
        for field in ('mu','mass','com_offset'):
            assert core.episode[field]==expected[field]
        assert core.reset_audit['min_sphere_clearance']>=.02-1e-7
        assert (tmp_path/'worker_00_reset_rejections.jsonl').is_file()
    finally:
        env.close()
