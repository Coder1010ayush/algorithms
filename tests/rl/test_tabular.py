import gymnasium as gym
import numpy as np

from rl import QLearning, SARSA


def test_q_learning_and_sarsa_update_rules():
    q = QLearning(3, 2, alpha=0.5, gamma=0.9, epsilon=0, epsilon_min=0, seed=1)
    s = SARSA(3, 2, alpha=0.5, gamma=0.9, epsilon=0, epsilon_min=0, seed=1)
    for agent in (q, s):
        agent.q[1] = [2.0, 8.0]
    assert np.isclose(q.update(0, 0, 1, 1, False), 8.2)
    assert np.isclose(s.update(0, 0, 1, 1, False, next_action=0), 2.8)
    assert np.isclose(q.q[0, 0], 4.1)
    assert np.isclose(s.q[0, 0], 1.4)
    assert q.update(0, 1, 3, 1, True) == 3
    assert s.update(0, 1, 3, 1, True, next_action=1) == 3


def test_q_learning_frozen_lake_learns_and_greedy_eval_does_not_decay():
    with gym.make("FrozenLake-v1", is_slippery=False) as env:
        agent = QLearning(16, 4, alpha=0.5, epsilon_decay=0.996, seed=3)
        stats = agent.train(env, 1800)
        assert len(stats.returns) == len(stats.lengths) == 1800
        epsilon = agent.epsilon
        evaluation = agent.evaluate(env, 20, seed=45)
        assert evaluation.mean_return >= 0.9
        assert agent.epsilon == epsilon


def test_sarsa_cliff_walking_episode_and_on_policy_action():
    cliff_id = "CliffWalking-v1" if "CliffWalking-v1" in gym.envs.registry else "CliffWalking-v0"
    with gym.make(cliff_id) as env:
        agent = SARSA(48, 4, alpha=0.4, epsilon_decay=0.99, seed=2)
        stats = agent.train(env, 80, max_steps=200)
        assert len(stats.returns) == 80
        assert all(1 <= length <= 200 for length in stats.lengths)
        assert np.any(agent.q != 0)
        assert len(agent.evaluate(env, 2, max_steps=200).returns) == 2
