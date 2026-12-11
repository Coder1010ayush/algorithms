import gymnasium as gym
import numpy as np

from rl import DQN, ReplayBuffer


def test_replay_samples_are_copied_and_bounded():
    buffer = ReplayBuffer(2)
    obs = np.array([1.0, 2.0])
    buffer.push(obs, 1, 2, obs, False)
    obs[:] = 9
    buffer.push(obs, 0, 0, obs, True)
    buffer.push(obs, 0, 0, obs, True)
    assert len(buffer) == 2
    assert buffer.sample(2, np.random.default_rng(1))[0].shape == (2, 2)


def test_dqn_learning_target_sync_and_cartpole_flow():
    agent = DQN(4, 2, hidden_size=8, batch_size=4, warmup=4,
                target_sync=2, epsilon=0.2, seed=9)
    before = [p.data.copy() for p in agent.network.parameters()]
    for _ in range(4):
        agent.buffer.push(np.ones(4), 1, 1, np.ones(4) * 2, False)
    assert agent.learn() is not None
    assert agent.updates == 1
    assert any(not np.array_equal(a, p.data) for a, p in zip(before, agent.network.parameters()))
    agent.learn()
    assert all(np.array_equal(a.data, b.data) for a, b in
               zip(agent.network.parameters(), agent.target.parameters()))
    with gym.make("CartPole-v1") as env:
        stats = agent.train(env, 2, max_steps=30)
        evaluation = agent.evaluate(env, 2, seed=5, max_steps=30)
    assert len(stats.returns) == len(evaluation.lengths) == 2
    assert all(length > 0 for length in stats.lengths)
