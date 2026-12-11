"""Educational reinforcement learning algorithms (Slice 1)."""


def __getattr__(name):
    # Keep `python -m rl.benchmark` free of runpy's already-imported warning.
    if name in {"BenchmarkResult", "SeedResult", "format_report", "run_benchmark"}:
        from rl import benchmark
        return getattr(benchmark, name)
    raise AttributeError(name)

from rl.dqn import DQN
from rl.mcts import MCTS
from rl.policy_gradient import REINFORCE
from rl.tabular import QLearning, SARSA
from rl.utils import (EpisodeMetrics, GymMCTSAdapter, MCTSEnv, ReplayBuffer,
                      TrainingStats, clip_grad_norm_, compute_returns)

__all__ = ["QLearning", "SARSA", "DQN", "REINFORCE", "MCTS", "ReplayBuffer",
           "EpisodeMetrics", "TrainingStats", "MCTSEnv", "GymMCTSAdapter",
           "compute_returns", "clip_grad_norm_", "BenchmarkResult", "SeedResult",
           "run_benchmark", "format_report"]
