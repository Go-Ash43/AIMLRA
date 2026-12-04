"""Bounded SB3 worker communication and cleanup for the pinned CPU training path.

Uses SB3's existing worker/protocol and vector operations (SB3 2.6.0, MIT).
Process construction follows its SubprocVecEnv interface, adding checked pipes,
worker error records and a close operation that cannot drain a dead pipe forever.
"""

from __future__ import annotations

import json
import multiprocessing as mp
from multiprocessing.connection import wait
from pathlib import Path
import time
import traceback

from stable_baselines3.common.vec_env.base_vec_env import CloudpickleWrapper, VecEnv
from stable_baselines3.common.vec_env.subproc_vec_env import SubprocVecEnv, _worker


class WorkerFailure(RuntimeError):
    """A subprocess exited, failed a command or stopped responding."""


def _recording_worker(remote, parent_remote, wrapped_env, failure_path):
    """Preserve an exception and its failing episode before the worker exits."""
    try:
        _worker(remote, parent_remote, wrapped_env)
    except BaseException as exc:
        episode = None
        tb = exc.__traceback__
        while tb is not None:
            obj = tb.tb_frame.f_locals.get('self')
            core = getattr(obj, 'core', None)
            if core is not None and hasattr(core, 'episode'):
                episode = core.episode
            tb = tb.tb_next
        if failure_path is not None:
            try:
                with Path(failure_path).open('x', encoding='utf-8') as handle:
                    json.dump({'error':repr(exc), 'traceback':traceback.format_exc(),
                               'episode':episode}, handle, indent=2, allow_nan=False)
            except (OSError, TypeError, ValueError):
                traceback.print_exc()
        raise
    finally:
        remote.close()


class _CheckedPipe:
    def __init__(self, connection, owner, index):
        self.connection, self.owner, self.index = connection, owner, index

    def send(self, value):
        try:
            return self.connection.send(value)
        except (BrokenPipeError, EOFError, OSError) as exc:
            raise WorkerFailure(f'worker {self.index} command pipe failed: {exc}') from exc

    def recv(self):
        deadline = time.monotonic()+self.owner.worker_timeout
        while True:
            remaining = deadline-time.monotonic()
            if remaining<=0:
                raise WorkerFailure(f'worker {self.index} timed out after {self.owner.worker_timeout}s')
            sentinels = [p.sentinel for p in self.owner.processes]
            ready = wait([self.connection, *sentinels], timeout=remaining)
            dead = [(i,p.exitcode) for i,p in enumerate(self.owner.processes)
                    if p.sentinel in ready or not p.is_alive()]
            if dead:
                raise WorkerFailure(f'training worker exited: {dead}; inspect worker_*_failure.json')
            if self.connection in ready:
                try:
                    return self.connection.recv()
                except (EOFError, OSError) as exc:
                    raise WorkerFailure(f'worker {self.index} reply pipe closed: {exc}') from exc

    def close(self):
        self.connection.close()


class SafeSubprocVecEnv(SubprocVecEnv):
    """SB3-compatible workers with failure detection from construction onward."""

    def __init__(self, env_fns, start_method='spawn', worker_timeout=60., close_timeout=3., failure_directory=None):
        if not env_fns or worker_timeout<=0 or close_timeout<=0:
            raise ValueError('positive worker count and timeouts required')
        self.waiting, self.closed = False, False
        self.worker_timeout, self.close_timeout = worker_timeout, close_timeout
        self.processes, self.remotes, self.work_remotes = [], [], []
        context = mp.get_context(start_method)
        try:
            for index, fn in enumerate(env_fns):
                parent, child = context.Pipe()
                error = Path(failure_directory)/f'worker_{index:02d}_failure.json' if failure_directory else None
                process = context.Process(target=_recording_worker,
                    args=(child, parent, CloudpickleWrapper(fn), error), daemon=True)
                process.start()
                self.processes.append(process)
                self.remotes.append(_CheckedPipe(parent, self, index))
                child.close()
            self.remotes[0].send(('get_spaces',None))
            obs, action = self.remotes[0].recv()
            VecEnv.__init__(self, len(env_fns), obs, action)
        except BaseException:
            self.close()
            raise

    def step_wait(self):
        try:
            return super().step_wait()
        finally:
            self.waiting = False

    def close(self):
        """Close only owned workers without draining outstanding replies."""
        if self.closed:
            return
        self.closed, self.waiting = True, False
        for remote, process in zip(self.remotes, self.processes):
            if process.is_alive():
                try:
                    remote.connection.send(('close',None))
                except (BrokenPipeError, EOFError, OSError):
                    pass
            remote.close()
        deadline = time.monotonic()+self.close_timeout
        for process in self.processes:
            process.join(timeout=max(0., deadline-time.monotonic()))
        for process in self.processes:
            if process.is_alive():
                process.terminate()
        deadline = time.monotonic()+self.close_timeout
        for process in self.processes:
            process.join(timeout=max(0.,deadline-time.monotonic()))
        for process in self.processes:
            if process.is_alive():
                process.kill()
                process.join(timeout=1.)
