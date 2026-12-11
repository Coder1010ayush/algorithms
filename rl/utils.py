"""Shared RL metrics, replay and Gymnasium environment helpers."""
from __future__ import annotations

import copy
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import gymnasium as gym
import numpy as np


@dataclass
class EpisodeMetrics:
    returns: list[float] = field(default_factory=list)
    lengths: list[int] = field(default_factory=list)

    @property
    def mean_return(self) -> float:
        return float(np.mean(self.returns)) if self.returns else 0.0

    @property
    def mean_length(self) -> float:
        return float(np.mean(self.lengths)) if self.lengths else 0.0


@dataclass
class TrainingStats(EpisodeMetrics):
    losses: list[float] = field(default_factory=list)


class ReplayBuffer:
    """Bounded experience replay; observations are copied on insertion."""

    def __init__(self, capacity: int):
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self._items = deque(maxlen=capacity)

    def __len__(self) -> int:
        return len(self._items)

    def push(self, obs, action, reward, next_obs, terminated):
        self._items.append((np.array(obs, copy=True), int(action), float(reward),
                            np.array(next_obs, copy=True), bool(terminated)))

    def sample(self, batch_size: int, rng: np.random.Generator):
        if not 0 < batch_size <= len(self):
            raise ValueError("batch_size must be between 1 and buffer size")
        samples = [self._items[int(i)] for i in rng.choice(len(self), batch_size, replace=False)]
        obs, actions, rewards, next_obs, terminated = zip(*samples)
        return (np.asarray(obs, dtype=float), np.asarray(actions, dtype=int),
                np.asarray(rewards, dtype=float), np.asarray(next_obs, dtype=float),
                np.asarray(terminated, dtype=bool))


def compute_returns(rewards, gamma: float) -> np.ndarray:
    if not 0 <= gamma <= 1:
        raise ValueError("gamma must be in [0, 1]")
    result = np.empty(len(rewards), dtype=float)
    running = 0.0
    for i in range(len(rewards) - 1, -1, -1):
        running = float(rewards[i]) + gamma * running
        result[i] = running
    return result


def clip_grad_norm_(parameters, max_norm: float) -> float:
    """Clip in-place and return the original global L2 norm."""
    if max_norm <= 0:
        raise ValueError("max_norm must be positive")
    grads = [p.grad for p in parameters if p.grad is not None]
    norm = float(np.sqrt(sum(np.sum(g * g) for g in grads)))
    if norm > max_norm:
        for grad in grads:
            grad *= max_norm / (norm + 1e-12)
    return norm


@contextmanager
def open_env(env_id_or_env):
    owned = isinstance(env_id_or_env, str)
    env = gym.make(env_id_or_env) if owned else env_id_or_env
    try:
        yield env
    finally:
        if owned:
            env.close()


@runtime_checkable
class MCTSEnv(Protocol):
    """Cloneable game; step returns (reward from root player's view, done)."""

    def clone(self) -> MCTSEnv: ...
    def legal_actions(self) -> list[int]: ...
    def step(self, action: int) -> tuple[float, bool]: ...


class GymMCTSAdapter:
    """Deep-copy adapter for deterministic Gymnasium discrete environments.

    The adapter represents the *current* state of an already-reset env. Deepcopy
    requires cloneable Python/NumPy state; not every Gymnasium env supports it.
    """

    def __init__(self, env):
        if not isinstance(env.action_space, gym.spaces.Discrete):
            raise TypeError("MCTS requires a discrete action space")
        self.env = env
        self.done = False

    def clone(self):
        return copy.deepcopy(self)

    def legal_actions(self):
        return [] if self.done else list(range(self.env.action_space.n))

    def step(self, action):
        _, reward, terminated, truncated, _ = self.env.step(action)
        self.done = bool(terminated or truncated)
        return float(reward), self.done
