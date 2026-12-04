"""Run a bounded CPU rollout without creating output files."""

from __future__ import annotations

import argparse
import json

import numpy as np

from env.gym_env import EdgeSlideEnv


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=921)
    parser.add_argument('--steps', type=int, default=10)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error('--steps must be positive')

    environment = EdgeSlideEnv()
    try:
        observation, _ = environment.reset(seed=args.seed)
        total_reward = 0.0
        terminated = truncated = False
        for step in range(1, args.steps + 1):
            observation, reward, terminated, truncated, info = environment.step(
                np.zeros(environment.action_space.shape, dtype=np.float32)
            )
            total_reward += reward
            if terminated or truncated:
                break
        print(json.dumps({
            'seed': args.seed,
            'steps': step,
            'observation_shape': list(observation.shape),
            'finite': bool(np.isfinite(observation).all() and np.isfinite(total_reward)),
            'reward': total_reward,
            'terminated': bool(terminated),
            'truncated': bool(truncated),
            'event': info['event'],
        }, sort_keys=True))
    finally:
        environment.close()


if __name__ == '__main__':
    main()
