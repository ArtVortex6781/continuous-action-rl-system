"""Regression tests for TD3 graph reuse under stable input contracts."""

import keras
import numpy as np
import pytest
import tensorflow as tf

from rl_system.agents.td3.agent import TD3Agent
from rl_system.agents.td3.config import MLPConfig, TD3Config
from rl_system.environment import EnvironmentSpec


@pytest.mark.parametrize("mode", ["strict", "basic"])
def test_agent_reuses_graphs_after_initial_tracing(mode):
    assert not tf.config.functions_run_eagerly(), "This test requires graph execution"
    keras.utils.set_random_seed(42)
    spec = EnvironmentSpec(
        3, 2, np.array([-2., 1.], dtype = np.float32),
        np.array([4., 5.], dtype = np.float32),
    )
    mlp = MLPConfig(hidden_units = [8, 8], hidden_activations = ["relu", "relu"])
    config = TD3Config(
        replay_capacity = 16, batch_size = 4, gamma = 0.9, tau = 0.005,
        actor_learning_rate = 0.001, critic_learning_rate = 0.002,
        policy_delay = 2, exploration_noise_std = 0.1,
        target_policy_noise_std = 0.2, target_noise_clip = 0.5,
        actor_output_init_limit = 0.003, numerical_validation = mode,
        actor = mlp, critic = mlp,
    )
    agent = TD3Agent(spec, config, seed = 42)
    # The outer error-handling decorator preserves the underlying tf.function.
    graphs = {
        name: getattr(agent, name).__wrapped__
        for name in ("_compute_action", "_train_critics", "_train_policy")
    }

    def tracing_counts():
        # The outer decorator calls the original tf.function with self as an
        # explicit argument; descriptor binding would inspect a different cache.
        return {
            name: graph.experimental_get_tracing_count()
            for name, graph in graphs.items()
        }

    for step in range(8):
        obs = np.array([0.1 * step, 0.5, -0.25], dtype = np.float32)
        agent.store_transition(obs, np.array([1., 3.], dtype = np.float32),
                               -0.1, obs + 0.01, False, False)

    def exercise(step):
        obs = np.array([0.02 * step, 0.5, -0.25], dtype = np.float32)
        agent.select_action(obs, explore = False)
        action = agent.select_action(obs, explore = True)
        agent.store_transition(obs, action, -0.1, obs + 0.01, False, False)
        metrics = agent.update()
        assert metrics is not None
        assert ("actor_loss" in metrics) == ((step + 1) % config.policy_delay == 0)

    # Counts may include traces from other agents. Verify that warming up
    # this agent creates new traces for every monitored graph.
    before_warmup = tracing_counts()
    for step in range(4):
        exercise(step)
    baseline = tracing_counts()
    assert all(baseline[name] > before_warmup[name] for name in graphs), (
        f"Expected new traces during warm-up: {before_warmup} -> {baseline}"
    )

    # Vary actual observations, sampled batches, noise and network weights
    # without changing the graph input shapes or dtypes.
    for step in range(4, 24):
        exercise(step)
        current = tracing_counts()
        assert current == baseline, (
            f"Unexpected retracing at update {step + 1}: {baseline} -> {current}"
        )
