"""Train a Q-learning agent and record checkpoints."""

from time import perf_counter

import numpy as np


def train(env, agent, total_steps, epsilon_at, checkpoints, on_checkpoint):
    """Train for exactly total_steps environment transitions.

    epsilon_at(step) supplies the exploration rate for a zero-based step.
    The runner calls its evaluation routine through
    on_checkpoint(step, q_copy, visits_copy), using a separate environment.
    """
    state, _ = env.reset()
    visits = np.zeros(env.n_states, dtype=np.int64)
    checkpoint_steps = set(checkpoints)
    training_seconds = 0.0

    if 0 in checkpoint_steps:
        on_checkpoint(0, agent.export_q(), visits.copy())

    for step in range(total_steps):
        started = perf_counter()
        visits[state] += 1
        epsilon = epsilon_at(step)

        # TODO 4: Complete one interaction with the environment.
        #   1. Select an action using the current state and epsilon.
        #   2. Execute the action using env.step(action).
        #   3. Update the agent using the returned transition. Pass only
        #      terminated, not truncated, to the Q-learning update.
        #   4. Continue from the returned state. If terminated OR truncated,
        #      reset the environment before the next interaction.
        action = agent.select_action(state, epsilon)
        next_state, reward, terminated, truncated, _ = env.step(action)
        agent.update(state, action, reward, next_state, terminated)
        state = next_state
        if terminated or truncated:
            state, _ = env.reset()
        training_seconds += perf_counter() - started
        if step + 1 in checkpoint_steps:
            on_checkpoint(step + 1, agent.export_q(), visits.copy())

    return {"training_seconds": training_seconds, "transitions": total_steps}
