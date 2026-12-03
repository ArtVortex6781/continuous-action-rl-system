"""Mathematical and component tests for TD3 learning operations."""

import keras
import numpy as np
import pytest
import tensorflow as tf

from rl_system.agents.td3.agent import TD3Agent
from rl_system.agents.td3.config import MLPConfig, TD3Config
from rl_system.environment import EnvironmentSpec
from rl_system.exceptions import AgentNumericalError, AgentUpdateError


@pytest.fixture
def agent():
    keras.utils.set_random_seed(42)
    spec = EnvironmentSpec(3, 2, np.array([-2., 1.], np.float32),
                           np.array([4., 5.], np.float32))
    mlp = MLPConfig(hidden_units = [8, 8], hidden_activations = ["relu", "relu"])
    config = TD3Config(
        replay_capacity = 16, batch_size = 4, gamma = 0.9, tau = 0.005,
        actor_learning_rate = 0.001, critic_learning_rate = 0.002,
        policy_delay = 2, exploration_noise_std = 0.1,
        target_policy_noise_std = 0.2, target_noise_clip = 0.5,
        actor_output_init_limit = 0.003, numerical_validation = "strict", actor = mlp, critic = mlp,
    )
    return TD3Agent(spec, config, seed = 42)


@pytest.fixture
def batch():
    return (tf.constant([[1., 2., 3.], [4., 5., 6.], [7., 8., 9.], [0., 1., 2.]]),
            tf.constant([[1., 3.], [-1., 4.], [2., 2.], [4., 5.]]),
            tf.constant([[1.], [2.], [-1.], [3.]]))


def _constant_output(model, value):
    weights = [np.zeros_like(w) for w in model.get_weights()]
    weights[-1].fill(value)
    model.set_weights(weights)


def _snapshot(variables):
    return [v.numpy().copy() for v in variables]


def _unchanged(variables, before):
    for variable, expected in zip(variables, before, strict = True):
        np.testing.assert_array_equal(variable.numpy(), expected)


def _main_critic_state(agent):
    return [*agent._critic_1.weights, *agent._critic_2.weights,
            *agent._critic_1_optimizer.variables, *agent._critic_2_optimizer.variables]


def _critic_graph(agent, batch):
    """Use a terminal batch so the supplied rewards are the exact targets."""
    obs, actions, rewards = batch
    return agent._train_critics(obs, actions, rewards, obs,
                                tf.ones((4, 1)), tf.zeros((4, 2)))


def test_bellman_target_smoothing_minimum_and_terminal_mask(agent, batch, monkeypatch):
    obs, _, rewards = batch
    terminated = tf.constant([[0.], [1.], [0.], [1.]])
    normalized = tf.constant([[0.8, -0.8], [0., 0.], [-0.9, 0.9], [0.2, -0.2]])
    noise = tf.constant([[2., -2.], [0.25, -0.25], [-2., 2.], [-0.1, 0.1]])
    expected_actions = [[4., 1.], [1.75, 2.5], [-2., 5.], [1.3, 2.8]]

    def actor(inputs, *, training):
        assert training is False
        assert inputs is obs
        return normalized

    def critic(values):
        def forward(inputs, *, training):
            assert training is False
            assert inputs[0] is obs
            np.testing.assert_allclose(inputs[1].numpy(), expected_actions, atol = 1e-6)
            return tf.constant(values, tf.float32)

        return forward

    monkeypatch.setattr(agent, "_target_actor", actor)
    monkeypatch.setattr(agent, "_target_critic_1", critic([[5.], [8.], [-2.], [4.]]))
    monkeypatch.setattr(agent, "_target_critic_2", critic([[3.], [6.], [4.], [-3.]]))
    result = agent._compute_bellman_target(obs, rewards, terminated, noise)
    assert result.shape == (4, 1)
    assert result.dtype == tf.float32
    np.testing.assert_allclose(result.numpy(), [[3.7], [2.], [-2.8], [3.]], atol = 1e-6)


def test_bellman_target_bootstraps_truncated_transitions(agent, batch):
    obs, actions, _ = batch
    for index, (terminated, truncated) in enumerate([(False, False), (False, True),
                                                     (True, False), (True, True)]):
        agent.store_transition(obs[index].numpy(), actions[index].numpy(), 1.,
                               obs[index].numpy(), terminated, truncated)
    replay = agent._replay_buffer.sample(4)
    _constant_output(agent._target_critic_1, 2.)
    _constant_output(agent._target_critic_2, 3.)
    result = agent._compute_bellman_target(tf.constant(replay.next_obs),
                                           tf.constant(replay.rewards),
                                           tf.cast(replay.terminated, tf.float32),
                                           tf.zeros((4, 2)))
    expected = np.where(replay.terminated, 1., 2.8)
    np.testing.assert_allclose(result.numpy(), expected, atol = 1e-6)
    assert np.any(replay.truncated & ~replay.terminated)


def test_bellman_target_is_detached_and_does_not_consume_rng(agent, batch):
    obs, _, rewards = batch
    before = _rng_states(agent)
    with tf.GradientTape() as tape:
        result = agent._compute_bellman_target(obs, rewards, tf.zeros((4, 1)),
                                               tf.zeros((4, 2)))
        loss = tf.reduce_sum(result)
    variables = [v for model in (agent._target_actor, agent._target_critic_1,
                                 agent._target_critic_2) for v in model.trainable_variables]
    assert all(g is None for g in tape.gradient(loss, variables))
    assert _rng_states(agent) == before


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("point,label", [("actor", "Target Actor output"),
                                         ("critic_1", "Target Critic 1 output"),
                                         ("critic_2", "Target Critic 2 output")])
def test_bellman_target_rejects_nonfinite_before_masking(agent, batch, monkeypatch, point, label, value):
    shape = (4, 2) if point == "actor" else (4, 1)
    monkeypatch.setattr(agent, "_target_" + point,
                        lambda *a, **k: tf.fill(shape, tf.constant(value, tf.float32)))
    state = _main_critic_state(agent)
    before = _snapshot(state)
    with pytest.raises(AgentNumericalError, match = label) as error:
        _critic_graph(agent, batch)
    assert isinstance(error.value.__cause__, tf.errors.InvalidArgumentError)
    _unchanged(state, before)


def test_bellman_target_rejects_overflow_of_finite_operands(agent, batch):
    obs, actions, _ = batch
    limit = np.finfo(np.float32).max
    _constant_output(agent._target_critic_1, limit)
    _constant_output(agent._target_critic_2, limit)
    state = _main_critic_state(agent)
    before = _snapshot(state)
    with pytest.raises(AgentNumericalError, match = "Bellman target"):
        agent._train_critics(obs, actions, tf.fill((4, 1), tf.constant(limit)),
                             obs, tf.zeros((4, 1)), tf.zeros((4, 2)))
    _unchanged(state, before)


@pytest.mark.parametrize("index,bias", [(1, 2.), (2, -1.)])
def test_critic_mse_and_known_gradients(agent, batch, index, bias):
    obs, actions, target = batch
    critic = getattr(agent, f"_critic_{index}")
    _constant_output(critic, bias)
    before = _snapshot(critic.weights)
    loss, gradients = agent._compute_critic_gradients(critic, obs, actions, target, name = f"Critic {index}")
    residual = bias - target.numpy()
    assert loss.shape == ()
    assert float(loss.numpy()) == pytest.approx(np.mean(residual ** 2))
    for gradient, variable in zip(gradients, critic.trainable_variables, strict = True):
        assert gradient is not None
        assert gradient.shape == variable.shape
        assert np.all(np.isfinite(gradient.numpy()))
    for gradient in gradients[:-1]:
        np.testing.assert_array_equal(gradient.numpy(), np.zeros(gradient.shape))
    np.testing.assert_allclose(gradients[-1].numpy(), [2 * np.mean(residual)])
    _unchanged(critic.weights, before)


def test_critic_receives_actual_actions_and_training_flag(agent, batch, monkeypatch):
    obs, actions, target = batch
    critic = agent._critic_1
    original_call = critic.call
    calls = []

    def call(inputs, training = None, **kwargs):
        assert training is True
        np.testing.assert_array_equal(inputs[0].numpy(), obs.numpy())
        np.testing.assert_array_equal(inputs[1].numpy(), actions.numpy())
        calls.append(True)
        return original_call(inputs, training = training, **kwargs)

    monkeypatch.setattr(critic, "call", call)
    agent._compute_critic_gradients(critic, obs, actions, target, name = "Critic 1")
    assert calls


def test_update_critics_updates_only_own_networks_and_adam(agent, batch):
    _, _, target = batch
    _constant_output(agent._critic_1, 2.)
    _constant_output(agent._critic_2, -1.)
    untouched = [*agent._actor.weights, *agent._actor_optimizer.variables,
                 *agent._target_actor.weights, *agent._target_critic_1.weights,
                 *agent._target_critic_2.weights]
    before = _snapshot(untouched)
    biases = [model.weights[-1].numpy().copy() for model in (agent._critic_1, agent._critic_2)]
    losses = _critic_graph(agent, batch)
    np.testing.assert_allclose([float(loss.numpy()) for loss in losses],
                               [np.mean((2. - target.numpy()) ** 2),
                                np.mean((-1. - target.numpy()) ** 2)])
    for model, optimizer, bias in zip((agent._critic_1, agent._critic_2),
                                      (agent._critic_1_optimizer, agent._critic_2_optimizer), biases, strict = True):
        assert int(optimizer.iterations.numpy()) == 1
        assert not np.array_equal(model.weights[-1].numpy(), bias)
        assert all(np.all(np.isfinite(v.numpy())) for v in [*model.weights, *optimizer.variables])
    _unchanged(untouched, before)
    assert agent._update_count == 0


@pytest.mark.parametrize("mode", ["strict", "basic"])
@pytest.mark.parametrize("index", [1, 2])
def test_nonfinite_critic_loss_prevents_both_updates(agent, batch, monkeypatch, index, mode):
    monkeypatch.setattr(agent, "_config", agent._config.model_copy(update = {"numerical_validation": mode}))
    # Overflow the squared residual, without also overflowing its gradient.
    _constant_output(getattr(agent, f"_critic_{index}"), 1e20)
    state = _main_critic_state(agent)
    before = _snapshot(state)
    with pytest.raises(AgentNumericalError, match = f"Critic {index} loss") as error:
        _critic_graph(agent, batch)
    assert isinstance(error.value.__cause__, tf.errors.InvalidArgumentError)
    _unchanged(state, before)


@pytest.mark.parametrize("mode", ["strict", "basic"])
@pytest.mark.parametrize("index", [1, 2])
@pytest.mark.parametrize("value", [None, np.nan, np.inf, -np.inf])
def test_invalid_gradient_prevents_both_updates(agent, batch, monkeypatch, index, value, mode):
    monkeypatch.setattr(agent, "_config", agent._config.model_copy(update = {"numerical_validation": mode}))
    original = agent._compute_critic_gradients

    def compute(critic, *args, name):
        loss, gradients = original(critic, *args, name = name)
        if name == f"Critic {index}":
            gradients[-1] = None if value is None else tf.fill(gradients[-1].shape, tf.constant(value, tf.float32))
        return loss, gradients

    monkeypatch.setattr(agent, "_compute_critic_gradients", compute)
    state = _main_critic_state(agent)
    before = _snapshot(state)
    error = AgentUpdateError if value is None else AgentNumericalError
    with pytest.raises(error, match = f"Critic {index} gradient") as caught:
        _critic_graph(agent, batch)
    if value is not None:
        assert isinstance(caught.value.__cause__, tf.errors.InvalidArgumentError)
    _unchanged(state, before)


@pytest.mark.parametrize("index", [1, 2])
@pytest.mark.parametrize("component", ["weight", "adam"])
def test_nonfinite_post_update_state_is_fatal(agent, batch, monkeypatch, index, component):
    critic = getattr(agent, f"_critic_{index}")
    optimizer = getattr(agent, f"_critic_{index}_optimizer")
    original = optimizer.apply_gradients
    second_state = [*agent._critic_2.weights, *agent._critic_2_optimizer.variables]
    second_before = _snapshot(second_state)
    untouched = [*_actor_state(agent), *_target_state(agent)]
    untouched_before = _snapshot(untouched)
    variable = critic.weights[-1] if component == "weight" else optimizer.variables[-1]

    def apply(gradients):
        result = original(gradients)
        variable.assign(tf.fill(variable.shape, tf.constant(np.inf, tf.float32)))
        return result

    monkeypatch.setattr(optimizer, "apply_gradients", apply)
    label = "weight" if component == "weight" else "Adam state"
    with pytest.raises(AgentNumericalError, match = f"Critic {index} {label}") as error:
        _critic_graph(agent, batch)
    assert isinstance(error.value.__cause__, tf.errors.InvalidArgumentError)
    assert int(agent._critic_1_optimizer.iterations.numpy()) == 1
    assert int(agent._critic_2_optimizer.iterations.numpy()) == (index == 2)
    assert np.all(np.isinf(variable.numpy()))
    if index == 1:
        _unchanged(second_state, second_before)
    _unchanged(untouched, untouched_before)
    assert agent._update_count == 0


@pytest.mark.parametrize("component", ["weight", "adam"])
def test_basic_skips_post_adam_validation(agent, batch, monkeypatch, component):
    monkeypatch.setattr(agent, "_config", agent._config.model_copy(update = {"numerical_validation": "basic"}))
    optimizer = agent._critic_1_optimizer
    variable = agent._critic_1.weights[-1] if component == "weight" else optimizer.variables[-1]
    original = optimizer.apply_gradients

    def apply(gradients):
        result = original(gradients)
        variable.assign(tf.fill(variable.shape, tf.constant(np.inf, tf.float32)))
        return result

    monkeypatch.setattr(optimizer, "apply_gradients", apply)
    losses = _critic_graph(agent, batch)
    assert all(np.isfinite(float(loss.numpy())) for loss in losses)
    assert np.all(np.isinf(variable.numpy()))
    assert int(optimizer.iterations.numpy()) == 1
    assert int(agent._critic_2_optimizer.iterations.numpy()) == 1


def test_training_graphs_strict_and_basic_match_on_finite_data(agent, batch):
    keras.utils.set_random_seed(42)
    basic = TD3Agent(agent._spec, agent._config.model_copy(update = {"numerical_validation": "basic"}), seed = 42)
    obs, actions, rewards = batch
    terminated = tf.constant([[0.], [1.], [0.], [1.]])
    noise = tf.fill((4, 2), 0.25)
    args = (obs, actions, rewards, obs + 0.5, terminated, noise)
    for _ in range(2):
        strict_losses = agent._train_critics(*args)
        basic_losses = basic._train_critics(*args)
        np.testing.assert_allclose([x.numpy() for x in strict_losses],
                                   [x.numpy() for x in basic_losses], rtol = 1e-6, atol = 1e-7)
        strict_policy = agent._train_policy(obs)
        basic_policy = basic._train_policy(obs)
        np.testing.assert_allclose(strict_policy.numpy(), basic_policy.numpy(), rtol = 1e-6, atol = 1e-7)
        for left, right in zip(_learning_state(agent), _learning_state(basic), strict = True):
            np.testing.assert_allclose(left.numpy(), right.numpy(), rtol = 1e-6, atol = 1e-7)


def test_critic_graph_uses_current_batch_noise_and_weights(agent, batch):
    # Use real networks with a simple positive linear path through the ReLU layers.
    # Main Q = obs[0] + action[0] + bias; target Q depends on next obs and smoothed action.
    def linear_critic(model):
        weights = [np.zeros_like(w) for w in model.get_weights()]
        weights[0][0, 0] = 1.
        weights[0][3, 0] = 1.
        weights[2][0, 0] = 1.
        weights[4][0, 0] = 1.
        model.set_weights(weights)

    _constant_output(agent._target_actor, 0.)
    for model in (agent._critic_1, agent._critic_2, agent._target_critic_1, agent._target_critic_2):
        linear_critic(model)
    obs, actions, rewards = batch
    actions = tf.abs(actions) * 0.5 + tf.constant([[0., 1.]])
    terminated = tf.zeros((4, 1))
    next_obs = obs + 1.
    noise = tf.zeros((4, 2))

    def check():
        # Compute the expected losses using current weights outside the graph.
        target_action = agent._scale_action(tf.clip_by_value(
            agent._target_actor(next_obs, training = False) + tf.clip_by_value(noise, -0.5, 0.5), -1., 1.))
        target = rewards + agent._config.gamma * (1. - terminated) * tf.minimum(
            agent._target_critic_1([next_obs, target_action], training = False),
            agent._target_critic_2([next_obs, target_action], training = False))
        expected = [float(tf.reduce_mean(tf.square(model([obs, actions], training = True) - target)).numpy())
                    for model in (agent._critic_1, agent._critic_2)]
        losses = agent._train_critics(obs, actions, rewards, next_obs, terminated, noise)
        np.testing.assert_allclose([x.numpy() for x in losses], expected, rtol = 1e-5, atol = 1e-6)

    check()
    obs = obs + 0.5
    actions = actions + tf.constant([[0.25, 0.]])
    rewards = rewards + 1.
    next_obs = next_obs + 0.75
    check()
    noise = tf.fill((4, 2), 0.25)
    check()
    agent._critic_1.weights[-1].assign_add(tf.constant([0.75]))
    agent._target_critic_1.weights[-1].assign_sub(tf.constant([0.5]))
    check()
    assert int(agent._critic_1_optimizer.iterations.numpy()) == 4
    assert int(agent._critic_2_optimizer.iterations.numpy()) == 4


def test_actor_loss_and_gradient_through_scaling(agent, batch, monkeypatch):
    obs, _, _ = batch
    # Zero Actor parameters give u=(0, 0), hence actions=(1, 3).
    _constant_output(agent._actor, 0.)
    untouched = [*_main_critic_state(agent), *agent._target_actor.weights,
                 *agent._target_critic_1.weights, *agent._target_critic_2.weights]
    before = _snapshot(untouched)
    # Q = 2*a_1 - 3*a_2 + s_1. At u=0, da/du=(3, 2).
    # d(-mean(Q))/d(actor output bias)=(-6, 6), since tanh'(0)=1.
    calls = []

    def critic(inputs, *, training):
        assert training is False
        assert inputs[0] is obs
        np.testing.assert_allclose(inputs[1].numpy(), [[1., 3.]] * 4)
        calls.append(True)
        return 2. * inputs[1][:, :1] - 3. * inputs[1][:, 1:] + obs[:, :1]

    monkeypatch.setattr(agent, "_critic_1", critic)
    original = agent._actor_optimizer.apply_gradients

    def apply(pairs):
        pairs = list(pairs)
        for (gradient, variable), expected in zip(pairs, agent._actor.trainable_variables, strict = True):
            assert variable is expected
            assert gradient is not None
        for gradient, _ in pairs[:-1]:
            np.testing.assert_array_equal(gradient.numpy(), np.zeros(gradient.shape))
        np.testing.assert_allclose(pairs[-1][0].numpy(), [-6., 6.], atol = 1e-6)
        return original(pairs)

    monkeypatch.setattr(agent._actor_optimizer, "apply_gradients", apply)
    loss = agent._update_actor(obs)
    assert loss.shape == ()
    assert float(loss.numpy()) == pytest.approx(7. - np.mean(obs.numpy()[:, 0]))
    assert len(calls) == 1
    assert int(agent._actor_optimizer.iterations.numpy()) == 1
    assert np.all(agent._actor.weights[-1].numpy() * np.array([1., -1.]) > 0)
    _unchanged(untouched, before)
    assert agent._update_count == 0


def test_policy_graph_uses_current_observations_and_weights(agent, batch):
    obs, _, _ = batch
    _constant_output(agent._actor, 0.)
    # Real Critic with Q = obs[0] + action[0] through positive ReLU units.
    weights = [np.zeros_like(w) for w in agent._critic_1.get_weights()]
    weights[0][0, 0] = 1.
    weights[0][3, 0] = 1.
    weights[2][0, 0] = 1.
    weights[4][0, 0] = 1.
    agent._critic_1.set_weights(weights)
    _constant_output(agent._critic_2, -1.)

    def check_policy(observations, step):
        expected = -float(tf.reduce_mean(agent._critic_1(
            [observations, agent._scale_action(agent._actor(observations, training = False))],
            training = False)).numpy())
        critic_state = _main_critic_state(agent)
        critics_before = _snapshot(critic_state)
        actor_before = _snapshot(agent._actor.weights)
        pairs = [(agent._actor, agent._target_actor),
                 (agent._critic_1, agent._target_critic_1),
                 (agent._critic_2, agent._target_critic_2)]
        targets_before = [_snapshot(target.weights) for _, target in pairs]
        loss = agent._train_policy(observations)
        assert loss.shape == ()
        assert float(loss.numpy()) == pytest.approx(expected, rel = 1e-6, abs = 1e-6)
        assert int(agent._actor_optimizer.iterations.numpy()) == step
        assert any(not np.array_equal(v.numpy(), old) for v, old in
                   zip(agent._actor.weights, actor_before, strict = True))
        _unchanged(critic_state, critics_before)
        # The target Actor must use weights AFTER Adam, not its old weights.
        tau = agent._config.tau
        for (source, target), old in zip(pairs, targets_before, strict = True):
            for source_weight, target_weight, previous in zip(source.weights, target.weights, old, strict = True):
                np.testing.assert_allclose(target_weight.numpy(),
                                           (1. - tau) * previous + tau * source_weight.numpy(),
                                           rtol = 1e-6, atol = 1e-7)
        assert agent._update_count == 0

    check_policy(obs, 1)
    check_policy(obs + 0.5, 2)
    # Execute a real Critic update after policy tracing, then reuse the policy graph.
    _critic_graph(agent, batch)
    agent._actor.weights[-1].assign_add(tf.constant([0.25, -0.25]))
    check_policy(obs + 0.5, 3)


def test_scaling_clips_and_preserves_interior_gradient(agent):
    normalized = tf.Variable([[-2., 2.], [0., 0.], [2., -2.]], dtype = tf.float32)
    with tf.GradientTape() as tape:
        scaled = agent._scale_action(normalized)
        loss = tf.reduce_sum(scaled)
    np.testing.assert_allclose(scaled.numpy(), [[-2., 5.], [1., 3.], [4., 1.]])
    np.testing.assert_allclose(tape.gradient(loss, normalized).numpy(),
                               [[0., 0.], [3., 2.], [0., 0.]])


@pytest.mark.parametrize("mode", ["strict", "basic"])
@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("point", ["output", "loss"])
def test_actor_nonfinite_forward_prevents_update(agent, batch, monkeypatch, point, value, mode):
    monkeypatch.setattr(agent, "_config", agent._config.model_copy(update = {"numerical_validation": mode}))
    obs, _, _ = batch
    state = _learning_state(agent)
    before = _snapshot(state)

    # Inject a bad forward value with a finite derivative. Otherwise a disconnected
    # Actor could fail at tracing (missing gradient), never exercising CheckNumerics.
    @tf.custom_gradient
    def nonfinite_forward(tensor):
        return tf.fill(tf.shape(tensor), tf.constant(value, tf.float32)), lambda dy: dy

    if point == "output":
        original = agent._actor.call

        def actor(inputs, training = None, **kwargs):
            return nonfinite_forward(original(inputs, training = training, **kwargs))

        monkeypatch.setattr(agent._actor, "call", actor)

        def critic(inputs, *, training, **kwargs):
            # Keep Q finite so only the Actor output check can reject the update.
            actions = inputs[1]
            safe = tf.where(tf.math.is_finite(actions), actions, tf.zeros_like(actions))
            return tf.reduce_sum(safe, axis = 1, keepdims = True)
    else:
        def critic(inputs, *, training, **kwargs):
            return nonfinite_forward(tf.reduce_sum(inputs[1], axis = 1, keepdims = True))

    # Preserve the real Critic model and its weights for the policy graph.
    monkeypatch.setattr(agent._critic_1, "call", critic)
    with pytest.raises(AgentNumericalError, match = f"Actor {point}") as error:
        agent._train_policy(obs)
    assert isinstance(error.value.__cause__, tf.errors.InvalidArgumentError)
    _unchanged(state, before)


@pytest.mark.parametrize("mode", ["strict", "basic"])
@pytest.mark.parametrize("value", [None, np.nan, np.inf, -np.inf])
def test_actor_invalid_gradient_prevents_update(agent, batch, monkeypatch, value, mode):
    monkeypatch.setattr(agent, "_config", agent._config.model_copy(update = {"numerical_validation": mode}))
    obs, _, _ = batch
    state = _learning_state(agent)
    before = _snapshot(state)
    if value is None:
        def critic(inputs, *, training, **kwargs):
            return tf.stop_gradient(tf.reduce_sum(inputs[1], axis = 1, keepdims = True))
    else:
        @tf.custom_gradient
        def bad_gradient(actions):
            def backward(dy):
                return tf.fill(tf.shape(actions), tf.constant(value, tf.float32))

            return tf.reduce_sum(actions, axis = 1, keepdims = True), backward

        def critic(inputs, *, training, **kwargs):
            return bad_gradient(inputs[1])

    monkeypatch.setattr(agent._critic_1, "call", critic)
    error = AgentUpdateError if value is None else AgentNumericalError
    with pytest.raises(error, match = "Actor gradient") as caught:
        agent._train_policy(obs)
    if value is not None:
        assert isinstance(caught.value.__cause__, tf.errors.InvalidArgumentError)
    _unchanged(state, before)


@pytest.mark.parametrize("component", ["weight", "adam"])
def test_actor_nonfinite_post_update_state_is_fatal(agent, batch, monkeypatch, component):
    obs, _, _ = batch
    optimizer = agent._actor_optimizer
    original = optimizer.apply_gradients
    untouched = [*_main_critic_state(agent), *_target_state(agent)]
    before = _snapshot(untouched)
    variable = agent._actor.weights[-1] if component == "weight" else optimizer.variables[-1]

    def apply(pairs):
        result = original(pairs)
        variable.assign(tf.fill(variable.shape, tf.constant(np.inf, tf.float32)))
        return result

    monkeypatch.setattr(optimizer, "apply_gradients", apply)
    label = "weight" if component == "weight" else "Adam state"
    with pytest.raises(AgentNumericalError, match = f"Actor {label}") as error:
        agent._train_policy(obs)
    assert isinstance(error.value.__cause__, tf.errors.InvalidArgumentError)
    assert int(optimizer.iterations.numpy()) == 1
    assert np.all(np.isinf(variable.numpy()))
    _unchanged(untouched, before)


def test_policy_basic_skips_post_adam_validation(agent, batch, monkeypatch):
    monkeypatch.setattr(agent, "_config", agent._config.model_copy(update = {"numerical_validation": "basic"}))
    obs, _, _ = batch
    _constant_output(agent._actor, 0.)
    _constant_output(agent._critic_1, 2.)
    optimizer = agent._actor_optimizer
    original = optimizer.apply_gradients
    variable = optimizer.variables[-1]
    targets_before = _snapshot(_target_state(agent))
    critic_before = _snapshot(_main_critic_state(agent))

    def apply(pairs):
        result = original(pairs)
        variable.assign(tf.fill(variable.shape, tf.constant(np.inf, tf.float32)))
        return result

    monkeypatch.setattr(optimizer, "apply_gradients", apply)
    loss = agent._train_policy(obs)
    assert float(loss.numpy()) == pytest.approx(-2.)
    assert int(optimizer.iterations.numpy()) == 1
    assert np.all(np.isinf(variable.numpy()))
    _unchanged(_main_critic_state(agent), critic_before)
    sources = [*agent._actor.weights, *agent._critic_1.weights, *agent._critic_2.weights]
    tau = agent._config.tau
    for source, target, previous in zip(sources, _target_state(agent), targets_before, strict = True):
        np.testing.assert_allclose(target.numpy(), (1. - tau) * previous + tau * source.numpy(),
                                   rtol = 1e-6, atol = 1e-7)


@pytest.mark.parametrize("tau", [1e-6, 0.005, 0.25, 1.])
def test_soft_updates_all_targets(agent, tau, monkeypatch):
    monkeypatch.setattr(agent, "_config", agent._config.model_copy(update = {"tau": tau}))
    pairs = [(agent._actor, agent._target_actor),
             (agent._critic_1, agent._target_critic_1),
             (agent._critic_2, agent._target_critic_2)]
    expected = []
    for index, (source, target) in enumerate(pairs, start = 1):
        for j, (s, t) in enumerate(zip(source.weights, target.weights, strict = True)):
            s.assign(tf.fill(s.shape, tf.constant(float(index + j), tf.float32)))
            t.assign(tf.fill(t.shape, tf.constant(float(-index - j), tf.float32)))
            assert s is not t
        expected.append([(1. - tau) * t + tau * s for s, t in
                         zip(_snapshot(source.weights), _snapshot(target.weights), strict = True)])
    untouched = [v for source, _ in pairs for v in source.weights]
    untouched += [*agent._actor_optimizer.variables, *agent._critic_1_optimizer.variables,
                  *agent._critic_2_optimizer.variables]
    before = _snapshot(untouched)
    agent._update_target_networks()
    for (source, target), values in zip(pairs, expected, strict = True):
        for s, t, value in zip(source.weights, target.weights, values, strict = True):
            np.testing.assert_allclose(t.numpy(), value, rtol = 1e-6, atol = 1e-7)
            if tau == 1.:
                np.testing.assert_array_equal(t.numpy(), s.numpy())
            assert t is not s
    _unchanged(untouched, before)
    assert agent._update_count == 0


# Public update coordination.


def _fill_replay(agent, count = 4):
    for i in range(count):
        obs = np.array([i + 1., 0.5, -0.25], dtype = np.float32)
        action = np.array([1., 3.], dtype = np.float32)
        agent.store_transition(obs, action, float(i + 1), obs + 0.5,
                               i % 4 in (2, 3), i % 4 in (1, 3))


def _target_state(agent):
    return [*agent._target_actor.weights, *agent._target_critic_1.weights,
            *agent._target_critic_2.weights]


def _actor_state(agent):
    return [*agent._actor.weights, *agent._actor_optimizer.variables]


def _learning_state(agent):
    return [*_main_critic_state(agent), *_actor_state(agent), *_target_state(agent)]


def _rng_states(agent):
    return [rng.bit_generator.state for rng in
            (agent._replay_buffer._rng, agent._exploration_rng, agent._target_noise_rng)]


def _replay_state(agent):
    buffer = agent._replay_buffer
    return (buffer.ptr, buffer.size, [getattr(buffer, name)[:buffer.size].copy()
                                      for name in ('obs', 'actions', 'rewards', 'next_obs', 'terminated', 'truncated')])


def _assert_replay_unchanged(agent, before):
    after = _replay_state(agent)
    assert after[:2] == before[:2]
    for actual, expected in zip(after[2], before[2], strict = True):
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize('count', [0, 3])
def test_update_not_ready_is_noop(agent, monkeypatch, count):
    _fill_replay(agent, count)
    state = _learning_state(agent)
    before = _snapshot(state)
    rng_before = _rng_states(agent)
    replay_before = _replay_state(agent)

    def unexpected(*args, **kwargs):
        pytest.fail('An unready update must not sample or compute')

    monkeypatch.setattr(agent._replay_buffer, 'sample', unexpected)
    monkeypatch.setattr(agent, '_train_critics', unexpected)
    monkeypatch.setattr(agent, '_train_policy', unexpected)
    for _ in range(2):
        assert agent.update() is None
    assert agent._update_count == 0
    _unchanged(state, before)
    assert _rng_states(agent) == rng_before
    _assert_replay_unchanged(agent, replay_before)


@pytest.mark.parametrize('delay', [1, 2])
def test_update_schedule_and_metrics(agent, monkeypatch, delay):
    monkeypatch.setattr(agent, '_config', agent._config.model_copy(update = {'policy_delay': delay}))
    _fill_replay(agent)  # Exactly batch_size: first update must be ready.
    # Ensure the Critics have nonzero bias gradients on the first update.
    for model in (agent._critic_1, agent._critic_2, agent._target_critic_1, agent._target_critic_2):
        _constant_output(model, 0.)
    original_sample = agent._replay_buffer.sample
    original_critics = agent._train_critics
    original_policy = agent._train_policy
    reference_noise = np.random.default_rng(np.random.SeedSequence(42).spawn(3)[2])
    calls = []
    captured = {}

    def sample(size):
        calls.append('sample')
        assert size == agent._config.batch_size
        captured['batch'] = original_sample(size)
        return captured['batch']

    def critics(obs, actions, rewards, next_obs, terminated, noise):
        calls.append('critics')
        assert agent._update_count == step - 1
        replay = captured['batch']
        expected_noise = reference_noise.normal(0., 0.2, size = (4, 2)).astype(np.float32)
        for tensor, expected in ((obs, replay.obs), (actions, replay.actions),
                                 (rewards, replay.rewards), (next_obs, replay.next_obs),
                                 (terminated, replay.terminated.astype(np.float32)),
                                 (noise, expected_noise)):
            assert tensor.dtype == tf.float32
            np.testing.assert_array_equal(tensor.numpy(), expected)
        captured['obs'] = obs
        losses = original_critics(obs, actions, rewards, next_obs, terminated, noise)
        captured['losses'] = {'critic_1_loss': float(losses[0].numpy()),
                              'critic_2_loss': float(losses[1].numpy())}
        return losses

    def policy(obs):
        calls.append('policy')
        assert obs is captured['obs']
        assert agent._update_count == step
        assert int(agent._critic_1_optimizer.iterations.numpy()) == step
        assert int(agent._critic_2_optimizer.iterations.numpy()) == step
        loss = original_policy(obs)
        assert int(agent._actor_optimizer.iterations.numpy()) == step // delay
        captured['losses']['actor_loss'] = float(loss.numpy())
        return loss

    monkeypatch.setattr(agent._replay_buffer, 'sample', sample)
    monkeypatch.setattr(agent, '_train_critics', critics)
    monkeypatch.setattr(agent, '_train_policy', policy)
    replay_before = _replay_state(agent)
    exploration_before = agent._exploration_rng.bit_generator.state
    for step in range(1, 5):
        calls.clear()
        actor_before = _snapshot(_actor_state(agent))
        targets_before = _snapshot(_target_state(agent))
        metrics = agent.update()
        due = step % delay == 0
        assert calls == ['sample', 'critics'] + (['policy'] if due else [])
        assert metrics == captured['losses']
        assert set(metrics) == {'critic_1_loss', 'critic_2_loss'} | ({'actor_loss'} if due else set())
        assert all(type(v) is float and np.isfinite(v) for v in metrics.values())
        assert agent._update_count == step
        assert int(agent._critic_1_optimizer.iterations.numpy()) == step
        assert int(agent._critic_2_optimizer.iterations.numpy()) == step
        assert int(agent._actor_optimizer.iterations.numpy()) == step // delay
        if due:
            assert any(not np.array_equal(v.numpy(), old) for v, old in
                       zip(_target_state(agent), targets_before, strict = True))
        else:
            _unchanged(_actor_state(agent), actor_before)
            _unchanged(_target_state(agent), targets_before)
        assert agent._exploration_rng.bit_generator.state == exploration_before
        _assert_replay_unchanged(agent, replay_before)


def test_update_reproducible_with_independent_equal_seeds(agent):
    keras.utils.set_random_seed(42)
    other = TD3Agent(agent._spec, agent._config, seed = 42)
    _fill_replay(agent, 8)
    _fill_replay(other, 8)
    for _ in range(4):
        a = agent.update()
        b = other.update()
        assert a.keys() == b.keys()
        assert a == pytest.approx(b, rel = 1e-6, abs = 1e-7)
        for left, right in zip(_learning_state(agent), _learning_state(other), strict = True):
            np.testing.assert_allclose(left.numpy(), right.numpy(), rtol = 1e-6, atol = 1e-7)
        assert _rng_states(agent) == _rng_states(other)
        assert agent._update_count == other._update_count


def test_update_samples_and_draws_noise_once(agent):
    _fill_replay(agent, 8)
    reference = np.random.SeedSequence(42).spawn(3)
    buffer_rng = np.random.default_rng(int(reference[0].generate_state(1)[0]))
    noise_rng = np.random.default_rng(reference[2])
    exploration_before = agent._exploration_rng.bit_generator.state
    for _ in range(4):
        buffer_rng.choice(8, size = 4, replace = False)
        noise_rng.normal(0., 0.2, size = (4, 2))
        assert agent.update() is not None
        assert agent._replay_buffer._rng.bit_generator.state == buffer_rng.bit_generator.state
        assert agent._target_noise_rng.bit_generator.state == noise_rng.bit_generator.state
        assert agent._exploration_rng.bit_generator.state == exploration_before


@pytest.mark.parametrize('stage', ['target', 'critic_1', 'critic_2', 'actor'])
def test_update_failure_is_fatal_and_preserves_completed_work(agent, monkeypatch, stage):
    monkeypatch.setattr(agent, '_config', agent._config.model_copy(update = {'policy_delay': 1}))
    _fill_replay(agent)
    if stage == 'target':
        _constant_output(agent._target_critic_1, np.inf)
    else:
        # Inject a runtime state failure after Adam, not a tracing-time exception.
        optimizer = getattr(agent, f'_{stage}_optimizer')
        original = optimizer.apply_gradients
        variable = optimizer.variables[-1]

        def apply(pairs):
            result = original(pairs)
            variable.assign(tf.fill(variable.shape, tf.constant(np.inf, tf.float32)))
            return result

        monkeypatch.setattr(optimizer, 'apply_gradients', apply)
    targets_before = _snapshot(_target_state(agent))
    actor_before = _snapshot(_actor_state(agent))
    critics_before = _snapshot(_main_critic_state(agent))

    with pytest.raises(AgentNumericalError) as caught:
        agent.update()
    assert isinstance(caught.value.__cause__, tf.errors.InvalidArgumentError)
    label = ('Target Critic 1 output' if stage == 'target' else
             'Actor Adam state' if stage == 'actor' else f'Critic {stage[-1]} Adam state')
    assert label in str(caught.value)
    assert agent._update_count == int(stage == 'actor')
    assert int(agent._critic_1_optimizer.iterations.numpy()) == int(stage != 'target')
    assert int(agent._critic_2_optimizer.iterations.numpy()) == int(stage in ('critic_2', 'actor'))
    assert int(agent._actor_optimizer.iterations.numpy()) == int(stage == 'actor')
    _unchanged(_target_state(agent), targets_before)
    if stage != 'actor':
        _unchanged(_actor_state(agent), actor_before)
    if stage == 'target':
        _unchanged(_main_critic_state(agent), critics_before)


def test_update_propagates_unexpected_exception(agent, monkeypatch):
    _fill_replay(agent)
    error = RuntimeError('unexpected sampling failure')

    def fail(size):
        raise error

    monkeypatch.setattr(agent._replay_buffer, 'sample', fail)
    with pytest.raises(RuntimeError) as caught:
        agent.update()
    assert caught.value is error
    assert agent._update_count == 0
