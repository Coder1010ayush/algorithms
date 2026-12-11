"""DQN with experience replay and a periodically synchronized target network."""
from __future__ import annotations

import gymnasium as gym
import numpy as np

from network_nn import nn, optim
from network_nn.autograd import functional as F
from network_nn.tensor import Tensor, no_grad
from rl.utils import EpisodeMetrics, ReplayBuffer, TrainingStats, clip_grad_norm_, open_env


class DQN:
    def __init__(self, obs_dim: int, n_actions: int, *, hidden_size=32, gamma=0.99,
                 lr=1e-3, batch_size=32, buffer_size=10000, warmup=100,
                 target_sync=100, epsilon=1.0, epsilon_min=0.05,
                 epsilon_decay=0.995, loss="huber", seed=None):
        if obs_dim < 1 or n_actions < 1 or batch_size < 1 or warmup < 0 or target_sync < 1:
            raise ValueError("invalid network or update dimensions")
        if not 0 <= gamma <= 1 or not 0 <= epsilon_min <= epsilon <= 1 or not 0 < epsilon_decay <= 1:
            raise ValueError("invalid discount or epsilon schedule")
        if loss not in ("huber", "mse"):
            raise ValueError("loss must be 'huber' or 'mse'")
        self.seed, self.rng = seed, np.random.default_rng(seed)
        # network_nn's module initializers use their own seeded generator.
        nn.init.seed(seed)
        self.network = nn.Sequential(nn.Linear(obs_dim, hidden_size), nn.ReLU(),
                                     nn.Linear(hidden_size, n_actions))
        self.target = nn.Sequential(nn.Linear(obs_dim, hidden_size), nn.ReLU(),
                                    nn.Linear(hidden_size, n_actions))
        self.sync_target()
        self.optimizer = optim.Adam(self.network.parameters(), lr=lr)
        self.buffer = ReplayBuffer(buffer_size)
        self.obs_dim, self.n_actions = obs_dim, n_actions
        self.batch_size, self.warmup, self.target_sync = batch_size, warmup, target_sync
        self.gamma, self.epsilon, self.epsilon_min, self.epsilon_decay = gamma, epsilon, epsilon_min, epsilon_decay
        self.loss_kind = loss
        self.updates = 0

    def sync_target(self):
        self.target.load_state_dict(self.network.state_dict())

    def select_action(self, obs, training=True):
        if training and self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.n_actions))
        with no_grad():
            values = self.network(Tensor(np.asarray(obs, dtype=float).reshape(1, -1))).data
        return int(np.argmax(values[0]))

    def learn(self):
        if len(self.buffer) < max(self.batch_size, self.warmup):
            return None
        obs, actions, rewards, next_obs, terminated = self.buffer.sample(self.batch_size, self.rng)
        with no_grad():
            next_q = self.target(Tensor(next_obs)).data.max(axis=1)
        targets = Tensor(rewards + self.gamma * (1 - terminated) * next_q)
        self.optimizer.zero_grad()
        q = self.network(Tensor(obs))[np.arange(self.batch_size), actions]
        loss = (F.huber_loss(q, targets) if self.loss_kind == "huber"
                else F.mse_loss(q, targets))
        loss.backward()
        clip_grad_norm_(self.network.parameters(), 10.0)
        self.optimizer.step()
        self.updates += 1
        if self.updates % self.target_sync == 0:
            self.sync_target()
        return float(loss.item())

    def _check_env(self, env):
        if (not isinstance(env.observation_space, gym.spaces.Box)
                or not isinstance(env.action_space, gym.spaces.Discrete)
                or int(np.prod(env.observation_space.shape)) != self.obs_dim
                or env.action_space.n != self.n_actions):
            raise ValueError("DQN requires matching Box observations and Discrete actions")

    def train(self, env_id_or_env, episodes: int, *, max_steps=500, seed=None):
        stats = TrainingStats()
        with open_env(env_id_or_env) as env:
            self._check_env(env)
            base_seed = self.seed if seed is None else seed
            for ep in range(episodes):
                obs, _ = env.reset(seed=None if base_seed is None else base_seed + ep)
                total = 0.0
                for length in range(1, max_steps + 1):
                    action = self.select_action(obs)
                    next_obs, reward, terminated, truncated, _ = env.step(action)
                    self.buffer.push(obs, action, reward, next_obs, terminated)
                    loss = self.learn()
                    if loss is not None:
                        stats.losses.append(loss)
                    total += reward
                    obs = next_obs
                    if terminated or truncated:
                        break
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
                    action = self.select_action(obs, training=False)
                    obs, reward, terminated, truncated, _ = env.step(action)
                    total += reward
                    if terminated or truncated:
                        break
                metrics.returns.append(float(total))
                metrics.lengths.append(length)
        return metrics
