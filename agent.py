"""Tabular Q-learning with epsilon-greedy action selection."""

import numpy as np


class QLearningAgent:
    def __init__(self, n_states, n_actions, alpha=0.1, gamma=0.95, seed=0,
                 initial_q=0.0):
        self.n_states = n_states
        self.n_actions = n_actions
        self.alpha = alpha
        self.gamma = gamma
        self.rng = np.random.default_rng(seed)
        self.initial_q = initial_q

        # TODO 1: Initialize one Q value per state-action pair to initial_q.
        # An array or a dictionary works here.
        self.q = np.full((n_states, n_actions), initial_q, dtype=float)

    def select_action(self, state, epsilon):
        """Return an integer action using epsilon-greedy exploration.

        Explore uniformly among all actions with probability epsilon.
        Otherwise, select a maximal-Q action. Choose and document either
        deterministic or seeded-random tie breaking.
        Use self.rng for all random choices so that runs are reproducible.
        """
        # TODO 2: Implement epsilon-greedy action selection.
        if self.rng.random() < epsilon:
            return int(self.rng.integers(self.n_actions))
        
        return int(np.argmax(self.q[state]))

    def update(self, state, action, reward, next_state, terminated):
        """Update only Q[state, action] using the sampled transition.

        A true terminal state has no future reward.
        """
        # TODO 3: Implement the Q-learning update without an RL library.
        if terminated:
            target = reward
        else:
            target = reward + self.gamma * np.max(self.q[next_state])
            
        self.q[state, action] += self.alpha * (target - self.q[state, action])

    def export_q(self):
        """Return a dense (states, actions) copy of the Q values.

        This default adapter works for an array-backed self.q. Adapt it if using a
        dictionary.
        """
        return np.array(self.q, dtype=float, copy=True)
