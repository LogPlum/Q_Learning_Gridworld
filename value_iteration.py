"""Value iteration for a GridWorld with a known transition model."""

import numpy as np


def value_iteration(model, gamma, tolerance=1e-8, max_sweeps=10_000):
    """Compute optimal state values and action values for a known model.

    model is the list returned by GridWorld.transition_model():
        model[s][a] is a list of (probability, next_state, reward, terminated)
    Goal and hole cells are terminal: model[s] is an empty list and V(s) = 0.

    Return (V, Q, sweeps):
        V       float array, shape (n_states,)
        Q       float array, shape (n_states, n_actions); rows of terminal
                states are zero
        sweeps  number of full sweeps performed

    Stop when the largest change in V during one sweep is below tolerance,
    or raise RuntimeError if max_sweeps is reached first. Do not modify model.
    """
    # TODO 5: Implement value iteration with the Bellman optimality update
    #   Q(s, a) = sum over outcomes of probability * (reward + gamma * V(next))
    #   where V(next) is replaced by 0 when the outcome is terminal, and
    #   V(s) = max over a of Q(s, a).
    n_states = len(model)
    n_actions = max(len(actions) for actions in model)
    V = np.zeros(n_states, dtype=float)
    Q = np.zeros((n_states, n_actions), dtype=float)
    for sweeps in range(1, max_sweeps + 1):
        new_V = np.zeros(n_states, dtype=float)
        for state in range(n_states):
            if not model[state]:
                continue
            for action in range(n_actions):
                q_value = 0.0
                for probability, next_state, reward, terminated in model[state][action]:
                    future_value = 0.0 if terminated else V[next_state]
                    q_value += probability * (reward + gamma * future_value)
                Q[state, action] = q_value
            new_V[state] = np.max(Q[state])
        change_v = np.max(np.abs(new_V - V))
        V = new_V
        if  change_v < tolerance:
            for state in range(n_states):
                if not model[state]:
                    continue
                for action in range(n_actions):
                    Q[state, action] = sum(
                        probability * (reward + gamma * (0.0 if terminated else V[next_state]))
                        for probability, next_state, reward, terminated
                        in model[state][action]
                        )
            return V, Q, sweeps
    raise RuntimeError("Value iteration failed to converge")
