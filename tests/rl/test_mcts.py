import copy

import gymnasium as gym

from rl import GymMCTSAdapter, MCTS


class TinyGame:
    """Root chooses guaranteed win (1) or a trap opponent can refute (0)."""
    def __init__(self):
        self.stage = 0
        self.current_player = 1

    def clone(self):
        return copy.deepcopy(self)

    def legal_actions(self):
        return [0, 1] if self.stage < 2 else []

    def step(self, action):
        if self.stage == 0:
            self.stage = 2 if action == 0 else 1
            self.current_player = -1
            return (1.0 if action == 0 else 0.0), self.stage == 2
        self.stage = 2
        return (-1.0 if action == 0 else 2.0), True


def test_mcts_prefers_win_over_refutable_branch_and_evaluates():
    search = MCTS(simulations=200, seed=1)
    game = TinyGame()
    assert search.search(game) == 0
    assert game.stage == 0  # search does not mutate caller state
    metrics = search.evaluate(TinyGame, 3)
    assert metrics.returns == [1.0] * 3
    assert metrics.lengths == [1] * 3


def test_gym_adapter_clone_is_independent():
    with gym.make("FrozenLake-v1", is_slippery=False) as env:
        env.reset(seed=5)
        state = GymMCTSAdapter(env)
        copy_state = state.clone()
        assert len(copy_state.legal_actions()) == env.action_space.n
        copy_state.step(1)
        assert env.unwrapped.s == 0
        assert MCTS(simulations=5, seed=0).select_action(state) in state.legal_actions()
