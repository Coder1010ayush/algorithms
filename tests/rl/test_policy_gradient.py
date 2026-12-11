import gymnasium as gym
import numpy as np

from rl import REINFORCE, compute_returns


def test_discounted_returns_and_policy_gradient_update():
    np.testing.assert_allclose(compute_returns([1, 2, 3], 0.5), [2.75, 3.5, 3])
    agent = REINFORCE(4, 2, hidden_size=8, lr=0.01, baseline=False,
                      entropy_coef=0.01, seed=2)
    before = [p.data.copy() for p in agent.policy.parameters()]
    loss = agent.update([np.ones(4), np.ones(4) * 2], [0, 1], [1, 2])
    assert np.isfinite(loss)
    assert any(not np.array_equal(a, p.data) for a, p in zip(before, agent.policy.parameters()))


def test_reinforce_cartpole_training_and_greedy_evaluation():
    agent = REINFORCE(4, 2, seed=0, baseline=True)
    with gym.make("CartPole-v1") as env:
        stats = agent.train(env, 3, max_steps=40)
        evaluation = agent.evaluate(env, 2, max_steps=40, seed=10)
    assert len(stats.returns) == len(stats.losses) == 3
    assert len(evaluation.returns) == 2
    assert 1 <= agent.select_action(np.zeros(4), training=False) + 1 <= 2
