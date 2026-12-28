"""Flat observation stacking: memory without recurrence.

Why this exists
---------------
The manuscript claims that the recurrent policy loses to the feed-forward one because
of an *optimization* cost rather than because history is worthless. Comparing
RecurrentPPO against MLP-PPO cannot separate those two explanations, since the agents
differ in architecture *and* in optimizer dynamics simultaneously.

Stacking the last ``k`` observations gives an MLP policy access to history while
keeping backpropagation purely feed-forward. This makes the ablation decisive:

* flat in ``k``                  -> history carries no usable signal (task is near-myopic)
* rises with ``k``, still > RPPO -> history is useful and *recurrence* is the problem

``gymnasium.wrappers.FrameStack`` is deliberately not used: on gymnasium 0.29 it
returns ``LazyFrames`` with shape ``(k, n)``, which Stable-Baselines3's observation
checks handle inconsistently. A flat concatenation is explicit and cannot surprise us.
"""

from __future__ import annotations

import collections

import gymnasium as gym
import numpy as np


class FlatFrameStack(gym.ObservationWrapper):
    """Concatenate the most recent ``k`` observations into one flat vector.

    The deque is pre-filled with the reset observation, so the very first step already
    sees a full window and the observation dimension never changes.
    """

    def __init__(self, env: gym.Env, k: int):
        super().__init__(env)
        if k < 1:
            raise ValueError("k must be >= 1, got %r" % (k,))
        self.k = int(k)
        self._frames: collections.deque = collections.deque(maxlen=self.k)

        low = np.asarray(env.observation_space.low, dtype=np.float32)
        high = np.asarray(env.observation_space.high, dtype=np.float32)
        self.observation_space = gym.spaces.Box(
            low=np.tile(low, self.k),
            high=np.tile(high, self.k),
            dtype=np.float32,
        )

    def observation(self, obs):
        self._frames.append(np.asarray(obs, dtype=np.float32))
        while len(self._frames) < self.k:          # only on the first observation
            self._frames.appendleft(self._frames[0])
        return np.concatenate(list(self._frames)).astype(np.float32)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._frames.clear()
        return self.observation(obs), info


def demo() -> None:
    """Self-check: window is full immediately, dimension is stable, order is recent-last."""
    from environment import SchoolIRSEnv

    base = SchoolIRSEnv()
    n = base.observation_space.shape[0]
    for k in (1, 2, 4):
        env = FlatFrameStack(SchoolIRSEnv(), k)
        assert env.observation_space.shape == (n * k,), env.observation_space.shape
        obs, _ = env.reset(seed=0)
        assert obs.shape == (n * k,), obs.shape
        # On reset the window is filled with copies of the same frame.
        assert np.allclose(obs[:n], obs[-n:]), "reset window should be uniform"
        prev_last = obs[-n:].copy()
        obs, _, _, _, _ = env.step(env.action_space.sample())
        assert obs.shape == (n * k,)
        if k > 1:
            # The previous newest frame must have shifted one slot left.
            assert np.allclose(obs[-2 * n:-n], prev_last), "stack order is wrong"
        print("  k=%d  obs dim %d -> %d  OK" % (k, n, n * k))
    print("[OK] FlatFrameStack self-check passed")


if __name__ == "__main__":
    demo()
