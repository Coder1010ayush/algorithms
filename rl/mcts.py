"""Monte Carlo tree search with UCT and a cloneable game protocol."""
from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np

from rl.utils import EpisodeMetrics, MCTSEnv


@dataclass
class _Node:
    env: MCTSEnv
    action: int | None = None
    visits: int = 0
    total: float = 0.0
    children: list[_Node] = field(default_factory=list)
    untried: list[int] = field(default_factory=list)

    def __post_init__(self):
        self.untried = list(self.env.legal_actions())


class MCTS:
    """UCT for additive rewards reported from the root player's perspective.

    For adversarial games expose ``current_player`` on states; opponent nodes
    minimize the root player's expected reward. For single-agent states it is
    unnecessary. Rollout rewards follow MCTSEnv.step(action)->(reward, done).
    """

    def __init__(self, simulations=100, exploration=math.sqrt(2), max_depth=200, seed=None):
        if simulations < 1 or exploration < 0 or max_depth < 1:
            raise ValueError("invalid search parameters")
        self.simulations, self.exploration, self.max_depth = simulations, exploration, max_depth
        self.rng = np.random.default_rng(seed)

    def search(self, env: MCTSEnv):
        root = _Node(env.clone())
        if not root.untried:
            raise ValueError("no legal actions from root state")
        root_player = getattr(root.env, "current_player", None)
        for _ in range(self.simulations):
            node, path, reward, depth, done = root, [root], 0.0, 0, False
            while not node.untried and node.children and depth < self.max_depth:
                direction = (-1 if root_player is not None
                             and getattr(node.env, "current_player", root_player) != root_player else 1)
                node = max(node.children, key=lambda child: direction * child.total / child.visits
                           + self.exploration * math.sqrt(math.log(path[-1].visits + 1) / child.visits))
                reward_delta, done = self._edge_reward(path[-1].env, node.action)
                reward += reward_delta
                path.append(node)
                depth += 1
                if done:
                    break
            if not done and node.untried and depth < self.max_depth:
                index = int(self.rng.integers(len(node.untried)))
                action = node.untried.pop(index)
                state = node.env.clone()
                gain, done = state.step(action)
                reward += gain
                child = _Node(state, action=action)
                node.children.append(child)
                node = child
                path.append(node)
                depth += 1
            state = node.env.clone()
            while not done and depth < self.max_depth:
                actions = state.legal_actions()
                if not actions:
                    break
                gain, done = state.step(int(self.rng.choice(actions)))
                reward += gain
                depth += 1
            for visited in path:
                visited.visits += 1
                visited.total += reward
        return max(root.children, key=lambda child: (child.visits, child.total / child.visits)).action

    @staticmethod
    def _edge_reward(state, action):
        edge = state.clone()
        return edge.step(action)

    def select_action(self, env: MCTSEnv, training=True):
        return self.search(env)

    def evaluate(self, env_factory, episodes: int, *, max_steps=200):
        """Evaluate search using a callable that returns a fresh MCTSEnv."""
        metrics = EpisodeMetrics()
        for _ in range(episodes):
            state, total = env_factory(), 0.0
            for length in range(1, max_steps + 1):
                if not state.legal_actions():
                    length -= 1
                    break
                reward, done = state.step(self.select_action(state, training=False))
                total += reward
                if done:
                    break
            metrics.returns.append(total)
            metrics.lengths.append(length)
        return metrics
