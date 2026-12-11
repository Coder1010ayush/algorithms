"""Reproducible multi-seed training and greedy evaluation for episodic agents."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from time import perf_counter

import gymnasium as gym
import numpy as np

from rl.dqn import DQN
from rl.policy_gradient import REINFORCE
from rl.tabular import QLearning, SARSA
from rl.utils import EpisodeMetrics, TrainingStats

AGENTS = {"q_learning": QLearning, "sarsa": SARSA, "dqn": DQN, "reinforce": REINFORCE}
DEFAULT_ENVS = {"q_learning": "FrozenLake-v1", "sarsa": "FrozenLake-v1",
                "dqn": "CartPole-v1", "reinforce": "CartPole-v1"}


@dataclass
class SeedResult:
    seed: int
    training: TrainingStats
    evaluation: EpisodeMetrics
    elapsed_seconds: float


@dataclass
class BenchmarkResult:
    algorithm: str
    env_id: str
    runs: list[SeedResult]

    @property
    def aggregate(self):
        """Per-seed evaluation means, summarized as mean and population std."""
        values = {"return": [r.evaluation.mean_return for r in self.runs],
                  "length": [r.evaluation.mean_length for r in self.runs],
                  "seconds": [r.elapsed_seconds for r in self.runs]}
        return {name: {"mean": float(np.mean(series)), "std": float(np.std(series))}
                for name, series in values.items()}


def run_benchmark(algorithm: str, *, env_id=None, episodes=200, seeds=(0, 1),
                  eval_episodes=20, agent_kwargs=None):
    if algorithm not in AGENTS:
        raise ValueError(f"unknown benchmark algorithm: {algorithm}")
    if episodes <= 0 or eval_episodes <= 0 or not seeds:
        raise ValueError("episodes, eval_episodes, and seeds must be nonempty and positive")
    env_id = env_id or DEFAULT_ENVS[algorithm]
    with gym.make(env_id) as env:
        if algorithm in ("q_learning", "sarsa"):
            if not isinstance(env.observation_space, gym.spaces.Discrete):
                raise TypeError("tabular agents need discrete observations")
            dimensions = (env.observation_space.n, env.action_space.n)
        else:
            if not isinstance(env.observation_space, gym.spaces.Box):
                raise TypeError("neural agents need Box observations")
            dimensions = (int(np.prod(env.observation_space.shape)), env.action_space.n)
    runs = []
    for seed in seeds:
        agent = AGENTS[algorithm](*dimensions, seed=int(seed), **(agent_kwargs or {}))
        start = perf_counter()
        training = agent.train(env_id, episodes, seed=int(seed))
        evaluation = agent.evaluate(env_id, eval_episodes, seed=int(seed) + 100_000)
        runs.append(SeedResult(int(seed), training, evaluation, perf_counter() - start))
    return BenchmarkResult(algorithm, env_id, runs)


def format_report(results):
    lines = ["algorithm | environment | seed | eval return | eval length | seconds",
             "--- | --- | ---: | ---: | ---: | ---:"]
    for result in results:
        for run in result.runs:
            lines.append(f"{result.algorithm} | {result.env_id} | {run.seed} | "
                         f"{run.evaluation.mean_return:.3f} | {run.evaluation.mean_length:.2f} | "
                         f"{run.elapsed_seconds:.2f}")
        agg = result.aggregate
        lines.append(f"{result.algorithm} | {result.env_id} | mean ± std | "
                     f"{agg['return']['mean']:.3f} ± {agg['return']['std']:.3f} | "
                     f"{agg['length']['mean']:.2f} ± {agg['length']['std']:.2f} | "
                     f"{agg['seconds']['mean']:.2f} ± {agg['seconds']['std']:.2f}")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algos", nargs="+", choices=tuple(AGENTS), default=["q_learning", "sarsa"])
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    parser.add_argument("--eval-episodes", type=int, default=20)
    args = parser.parse_args(argv)
    print(format_report([run_benchmark(name, episodes=args.episodes, seeds=args.seeds,
                                       eval_episodes=args.eval_episodes) for name in args.algos]))


if __name__ == "__main__":
    main()
