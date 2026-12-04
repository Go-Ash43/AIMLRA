"""Real spawned workers must fail visibly and release all owned processes."""

import json
import time
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest

from training.safe_vec_env import SafeSubprocVecEnv, WorkerFailure


class SmallEnv(gym.Env):
    render_mode = None

    def __init__(self, fault=None):
        self.fault = fault
        self.observation_space=gym.spaces.Box(-10,10,(2,),dtype=np.float32)
        self.action_space=gym.spaces.Box(-1,1,(1,),dtype=np.float32)
        self.core=SimpleNamespace(episode={'seed':1234,'split':'test'})

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if self.fault=='reset':
            raise ValueError('intentional reset failure')
        if self.fault=='hang':
            time.sleep(20)
        return np.zeros(2,dtype=np.float32),{}

    def step(self, action):
        if self.fault=='step':
            raise ValueError('intentional step failure')
        return np.ones(2,dtype=np.float32),1.,False,False,{}


@pytest.mark.parametrize('fault',['reset','step'])
def test_worker_exception_is_reported_and_cleanup_is_bounded(tmp_path,fault):
    vec=SafeSubprocVecEnv([lambda:SmallEnv(),lambda:SmallEnv(fault)],
        worker_timeout=15,close_timeout=.2,failure_directory=tmp_path)
    started=time.monotonic()
    try:
        with pytest.raises(WorkerFailure):
            vec.reset()
            vec.step(np.zeros((2,1),dtype=np.float32))
    finally:
        vec.close()
    assert time.monotonic()-started<5
    assert all(not p.is_alive() for p in vec.processes)
    error=json.loads((tmp_path/'worker_01_failure.json').read_text())
    assert f'intentional {fault} failure' in error['traceback']
    assert error['episode']=={'seed':1234,'split':'test'}


def test_nonresponding_worker_times_out_and_is_terminated(tmp_path):
    vec=SafeSubprocVecEnv([lambda:SmallEnv('hang')],worker_timeout=15,
        close_timeout=.2,failure_directory=tmp_path)
    vec.worker_timeout=.2
    started=time.monotonic()
    try:
        with pytest.raises(WorkerFailure,match='timed out'):
            vec.reset()
    finally:
        vec.close()
    assert time.monotonic()-started<3
    assert all(not p.is_alive() for p in vec.processes)


def test_normal_worker_protocol_keeps_seed_reset_and_step_outputs():
    vec=SafeSubprocVecEnv([lambda:SmallEnv(),lambda:SmallEnv()],worker_timeout=15,close_timeout=.2)
    try:
        assert vec.seed(100)==[100,101]
        np.testing.assert_array_equal(vec.reset(),np.zeros((2,2),dtype=np.float32))
        obs,reward,done,infos=vec.step(np.zeros((2,1),dtype=np.float32))
        np.testing.assert_array_equal(obs,np.ones((2,2),dtype=np.float32))
        np.testing.assert_array_equal(reward,[1.,1.])
        assert not np.any(done) and len(infos)==2
    finally:
        vec.close()
