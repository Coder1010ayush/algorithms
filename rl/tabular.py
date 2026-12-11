"""Tabular temporal-difference control for discrete Gymnasium environments."""
from __future__ import annotations

import numpy as np

from rl.utils import EpisodeMetrics, TrainingStats, open_env


class _TabularAgent:
    def __init__(self, n_states: int, n_actions: int, *, alpha=0.1, gamma=0.99,
                 epsilon=1.0, epsilon_min=0.05, epsilon_decay=0.995, seed=None):
        if n_states < 1 or n_actions < 1:
            raise ValueError("state and action counts must be positive")
        if not 0 < alpha <= 1 or not 0 <= gamma <= 1:
            raise ValueError("alpha must be in (0, 1], gamma in [0, 1]")
        if not 0 <= epsilon_min <= epsilon <= 1 or not 0 < epsilon_decay <= 1:
            raise ValueError("invalid epsilon schedule")
        self.q = np.zeros((n_states, n_actions), dtype=float)
        self.alpha, self.gamma = alpha, gamma
        self.epsilon, self.epsilon_min, self.epsilon_decay = epsilon, epsilon_min, epsilon_decay
        self.rng = np.random.default_rng(seed)
        self.seed = seed

    def select_action(self, obs, training=True):
        state = int(obs)
        if training and self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.q.shape[1]))
        return int(np.argmax(self.q[state]))

    def _check_env(self, env):
        from gymnasium.spaces import Discrete
        if not isinstance(env.observation_space, Discrete) or not isinstance(env.action_space, Discrete):
            raise TypeError("Tabular agents require discrete observations and actions")
        if (env.observation_space.n, env.action_space.n) != self.q.shape:
            raise ValueError("environment dimensions differ from the Q table")

    def train(self, env_id_or_env, episodes: int, *, max_steps=500, seed=None):
        stats = TrainingStats()
        with open_env(env_id_or_env) as env:
            self._check_env(env)
            base_seed = self.seed if seed is None else seed
            for ep in range(episodes):
                obs, _ = env.reset(seed=None if base_seed is None else base_seed + ep)
                action = self.select_action(obs)
                total = 0.0
                for length in range(1, max_steps + 1):
                    next_obs, reward, terminated, truncated, _ = env.step(action)
                    done = terminated or truncated or length == max_steps
                    # Truncation is an episode boundary but not an MDP terminal.
                    next_action = self.select_action(next_obs) if not terminated else None
                    self.update(obs, action, reward, next_obs, terminated,
                                next_action=next_action)
                    total += reward
                    if done:
                        break
                    obs, action = next_obs, next_action
                stats.returns.append(float(total))
                stats.lengths.append(length)
                self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
        return stats

    def evaluate(self, env_id_or_env, episodes: int, *, max_steps=500, seed=None):
        metrics = EpisodeMetrics()
        with open_env(env_id_or_env) as env:
            self._check_env(env)
            for ep in range(episodes):
                obs, _ = env.reset(seed=None if seed is None else seed + ep)
                total = 0.0
                for length in range(1, max_steps + 1):
                    obs, reward, terminated, truncated, _ = env.step(self.select_action(obs, training=False))
                    total += reward
                    if terminated or truncated:
                        break
                metrics.returns.append(float(total))
                metrics.lengths.append(length)
        return metrics


class QLearning(_TabularAgent):
    """Off-policy one-step Q-learning."""

    def update(self, obs, action, reward, next_obs, terminated, *, next_action=None):
        bootstrap = 0.0 if terminated else np.max(self.q[int(next_obs)])
        td = reward + self.gamma * bootstrap - self.q[int(obs), int(action)]
        self.q[int(obs), int(action)] += self.alpha * td
        return float(td)


class SARSA(_TabularAgent):
    """On-policy one-step SARSA (the next exploratory action is reused)."""

    def update(self, obs, action, reward, next_obs, terminated, *, next_action=None):
        bootstrap = 0.0 if terminated or next_action is None else self.q[int(next_obs), int(next_action)]
        td = reward + self.gamma * bootstrap - self.q[int(obs), int(action)]
        self.q[int(obs), int(action)] += self.alpha * td
        return float(td)
