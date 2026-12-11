"""Episodic REINFORCE for discrete actions and vector observations."""
from __future__ import annotations

import gymnasium as gym
import numpy as np

from network_nn import nn, optim
from network_nn.autograd import functional as F
from network_nn.tensor import Tensor, no_grad
from rl.utils import EpisodeMetrics, TrainingStats, clip_grad_norm_, compute_returns, open_env


class REINFORCE:
    def __init__(self, obs_dim: int, n_actions: int, *, hidden_size=32, gamma=0.99,
                 lr=1e-3, baseline=True, entropy_coef=0.0, seed=None):
        if obs_dim < 1 or n_actions < 1 or not 0 <= gamma <= 1 or entropy_coef < 0:
            raise ValueError("invalid policy parameters")
        self.seed, self.rng = seed, np.random.default_rng(seed)
        nn.init.seed(seed)
        self.policy = nn.Sequential(nn.Linear(obs_dim, hidden_size), nn.Tanh(),
                                    nn.Linear(hidden_size, n_actions))
        self.optimizer = optim.Adam(self.policy.parameters(), lr=lr)
        self.obs_dim, self.n_actions, self.gamma = obs_dim, n_actions, gamma
        self.baseline, self.entropy_coef = baseline, entropy_coef
        self._running_baseline = 0.0
        self._baseline_updates = 0

    def select_action(self, obs, training=True):
        with no_grad():
            logits = self.policy(Tensor(np.asarray(obs, dtype=float).reshape(1, -1)))
            log_probs = F.log_softmax(logits).data[0]
        if not training:
            return int(np.argmax(log_probs))
        return int(self.rng.choice(self.n_actions, p=np.exp(log_probs)))

    def update(self, observations, actions, rewards):
        """One policy update from an entire episode; returns the loss value."""
        returns = compute_returns(rewards, self.gamma)
        if not len(returns):
            raise ValueError("episode must contain at least one transition")
        if self.baseline:
            advantages = returns - self._running_baseline
            self._baseline_updates += 1
            self._running_baseline += (float(np.mean(returns)) - self._running_baseline) / self._baseline_updates
        else:
            advantages = returns
        self.optimizer.zero_grad()
        logits = self.policy(Tensor(np.asarray(observations, dtype=float).reshape(len(actions), -1)))
        log_probs = F.log_softmax(logits)
        selected = log_probs[np.arange(len(actions)), np.asarray(actions, dtype=int)]
        loss = -F.mean(selected * Tensor(advantages))
        if self.entropy_coef:
            entropy = -F.mean(F.sum(F.exp(log_probs) * log_probs, axis=1))
            loss = loss - self.entropy_coef * entropy
        loss.backward()
        clip_grad_norm_(self.policy.parameters(), 10.0)
        self.optimizer.step()
        return float(loss.item())

    def _check_env(self, env):
        if (not isinstance(env.observation_space, gym.spaces.Box)
                or not isinstance(env.action_space, gym.spaces.Discrete)
                or int(np.prod(env.observation_space.shape)) != self.obs_dim
                or env.action_space.n != self.n_actions):
            raise ValueError("REINFORCE requires matching Box observations and Discrete actions")

    def train(self, env_id_or_env, episodes: int, *, max_steps=500, seed=None):
        stats = TrainingStats()
        with open_env(env_id_or_env) as env:
            self._check_env(env)
            base_seed = self.seed if seed is None else seed
            for ep in range(episodes):
                obs, _ = env.reset(seed=None if base_seed is None else base_seed + ep)
                observations, actions, rewards = [], [], []
                for length in range(1, max_steps + 1):
                    action = self.select_action(obs)
                    observations.append(np.array(obs, copy=True))
                    actions.append(action)
                    obs, reward, terminated, truncated, _ = env.step(action)
                    rewards.append(float(reward))
                    if terminated or truncated:
                        break
                stats.losses.append(self.update(observations, actions, rewards))
                stats.returns.append(float(sum(rewards)))
                stats.lengths.append(length)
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
