# Reinforcement learning (Slice 1)

Five educational reference algorithms: tabular Q-learning and SARSA, replay-based
DQN, episodic REINFORCE, and clone-based Monte Carlo tree search. DQN and
REINFORCE use this repository's NumPy `network_nn` autograd, not PyTorch.
Actor-Critic, PPO, TRPO, DDPG and SAC are **not yet implemented**.

Install using `uv venv .venv && uv pip install --python .venv/bin/python -e ".[dev]"`
from the repository root. Gymnasium is a runtime dependency. Use discrete
actions throughout; tabular agents require discrete observations and DQN/
REINFORCE require vector (`Box`) observations. Training returns `TrainingStats`
with episode returns, lengths and (where applicable) losses. Evaluation is
greedy (epsilon=0 or max-probability policy) and returns `EpisodeMetrics`.

```python
from rl import QLearning, SARSA, DQN, REINFORCE, MCTS

q = QLearning(16, 4, seed=7)
print(q.train("FrozenLake-v1", episodes=5000).mean_return)
print(q.evaluate("FrozenLake-v1", episodes=100, seed=100).mean_return)

sarsa = SARSA(16, 4, seed=7)
print(sarsa.train("FrozenLake-v1", episodes=500).mean_return)

dqn = DQN(4, 2, seed=7)
print(dqn.train("CartPole-v1", episodes=100).mean_return)

policy = REINFORCE(4, 2, seed=7, baseline=True)
print(policy.train("CartPole-v1", episodes=100).mean_return)
```

The Gymnasium reset/step API is used (`obs, info = reset(seed=...)` and
`obs, reward, terminated, truncated, info = step(action)`). Value learners
bootstrap on truncation, but not termination. A supplied environment belongs to
the caller and is not closed; environments created from IDs are closed.
`seed` seeds agent sampling and training resets; explicit evaluation seeds make
results repeatable. Neural agents also seed `network_nn.nn.init`'s shared weight
initializer at construction.

MCTS accepts a cloneable state with `clone()`, `legal_actions()` and
`step(action) -> (reward, done)`; rewards must be from the root player's
perspective (in two-player games expose `current_player` to choose minimizing
opponent moves). `GymMCTSAdapter` deep-copies a *reset*, deterministic,
cloneable, discrete-action Gymnasium environment, and is not suitable for
C-backed or stochastic environments. For example:

```python
import gymnasium as gym
from rl import GymMCTSAdapter, MCTS

with gym.make("FrozenLake-v1", is_slippery=False) as env:
    env.reset(seed=7)
    state = GymMCTSAdapter(env)
    action = MCTS(simulations=50, seed=7).select_action(state)
    print(action)
```

Benchmark separate seeded runs (train time includes evaluation) and print
per-seed scores and across-seed population mean and standard deviation:

```bash
.venv/bin/python -m rl.benchmark --algos q_learning sarsa --episodes 200 --seeds 0 1 --eval-episodes 20
```

From Python: `run_benchmark("dqn", episodes=20, seeds=(0, 1),
agent_kwargs={"warmup": 16, "batch_size": 16})`. The default tabular
benchmark environment is slippery FrozenLake, which can require far more
than 200 episodes for learning; the CLI example exercises the runner, not a
convergence guarantee. MCTS is evaluated with `MCTS.evaluate(env_factory,
episodes)` rather than the episodic learner benchmark.
