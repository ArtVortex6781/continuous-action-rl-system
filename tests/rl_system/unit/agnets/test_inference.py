"""Unit tests for independent single-observation Actor and Critic inference."""

import keras
import numpy as np
import pytest
import tensorflow as tf

from rl_system.agents.action_scaler import ActionScaler
from rl_system.agents.inference import actor_inference, critic_inference
from rl_system.agents.td3.agent import TD3Agent
from rl_system.agents.td3.config import MLPConfig, TD3Config
from rl_system.environment import EnvironmentSpec
from rl_system.exceptions import AgentInputError


@pytest.fixture
def scaler():
    return ActionScaler(
        np.array([-2., 1.], dtype = np.float32),
        np.array([4., 5.], dtype = np.float32),
    )


@pytest.fixture
def actor():
    observation = keras.Input(shape = (3,))
    x = keras.layers.Dropout(0.5)(observation)
    output = keras.layers.Dense(2, activation = "tanh", use_bias = False)(x)
    model = keras.Model(observation, output)
    model.set_weights([np.array([[1., 0.], [0., -1.], [0.5, 0.5]], np.float32)])
    return model


@pytest.fixture
def critic():
    observation = keras.Input(shape = (3,))
    action = keras.Input(shape = (2,))
    x = keras.layers.Concatenate()([observation, action])
    x = keras.layers.Dropout(0.5)(x)
    output = keras.layers.Dense(1)(x)
    model = keras.Model([observation, action], output)
    model.set_weights([np.array([[1.], [-2.], [3.], [4.], [-5.]], np.float32),
                       np.array([0.5], np.float32)])
    return model


@pytest.mark.parametrize("observation", [
    [1, 2, 0], np.array([1., 2., 0.], dtype = np.float64),
    np.array([1., 2., 0.], dtype = np.float32),
])
def test_actor_inference_is_deterministic_and_scaled(actor, scaler, observation):
    expected = np.array([1., 3.]) + np.array([3., 2.]) * np.tanh([1., -2.])
    first = actor_inference(actor, observation, observation_dim = 3, action_scaler = scaler)
    second = actor_inference(actor, observation, observation_dim = 3, action_scaler = scaler)
    assert isinstance(first, np.ndarray)
    assert first.shape == (2,)
    assert first.dtype == np.float32
    np.testing.assert_allclose(first, expected, rtol = 1e-6, atol = 1e-6)
    np.testing.assert_array_equal(second, first)


@pytest.mark.parametrize("action", [[2., 3.], [10., -7.], np.array([-2., 5.], np.float64)])
def test_critic_inference_uses_actual_actions(critic, action):
    observation = np.array([1., 2., 3.], np.float64)
    expected = 1. - 4. + 9. + 4. * action[0] - 5. * action[1] + 0.5
    result = critic_inference(critic, observation, action, observation_dim = 3, action_dim = 2)
    assert type(result) is float
    assert result == pytest.approx(expected)


@pytest.mark.parametrize("observation", [[1., 2.], [1., np.nan, 3.], ["1", "2", "3"]])
def test_actor_inference_rejects_invalid_observation(actor, scaler, observation):
    with pytest.raises(AgentInputError, match = "observation"):
        actor_inference(actor, observation, observation_dim = 3, action_scaler = scaler)


@pytest.mark.parametrize("observation,action,field", [
    ([1., 2.], [2., 3.], "observation"),
    ([1., np.inf, 3.], [2., 3.], "observation"),
    ([1., 2., 3.], [2.], "action"),
    ([1., 2., 3.], [True, False], "action"),
    ([1., 2., 3.], [2., np.inf], "action"),
])
def test_critic_inference_rejects_invalid_inputs(critic, observation, action, field):
    with pytest.raises(AgentInputError, match = field):
        critic_inference(critic, observation, action, observation_dim = 3, action_dim = 2)


@pytest.mark.parametrize("kind", ["actor", "critic"])
def test_inference_preserves_unexpected_model_error(kind, scaler):
    error = RuntimeError("unexpected model failure")

    def fail(inputs, *, training):
        assert training is False
        raise error

    with pytest.raises(RuntimeError) as caught:
        if kind == "actor":
            actor_inference(fail, [1., 2., 3.], observation_dim = 3, action_scaler = scaler)
        else:
            critic_inference(fail, [1., 2., 3.], [2., 3.], observation_dim = 3, action_dim = 2)
    assert caught.value is error


def test_independent_inference_matches_current_td3_models(scaler):
    spec = EnvironmentSpec(3, 2, np.array([-2., 1.], np.float32),
                           np.array([4., 5.], np.float32))
    mlp = MLPConfig(hidden_units = [8, 8], hidden_activations = ["relu", "relu"])
    config = TD3Config(
        replay_capacity = 16, batch_size = 4, gamma = 0.99, tau = 0.005,
        actor_learning_rate = 0.001, critic_learning_rate = 0.001,
        policy_delay = 2, exploration_noise_std = 0.1,
        target_policy_noise_std = 0.2, target_noise_clip = 0.5,
        actor_output_init_limit = 0.003, numerical_validation = "strict",
        actor = mlp, critic = mlp,
    )
    keras.utils.set_random_seed(42)
    agent = TD3Agent(spec, config, seed = 42)
    models = agent.get_checkpoint_models()
    # Set nonzero, observation-dependent Actor weights so the scaling comparison
    # is not restricted to the initial near-zero output.
    weights = models["actor"].get_weights()
    for weight in weights:
        weight.fill(0.1)
    models["actor"].set_weights(weights)

    for observation in (np.array([1., 2., 3.], np.float32),
                        np.array([-1., 0., 2.], np.float32)):
        action = actor_inference(models["actor"], observation,
                                 observation_dim = spec.observation_dim, action_scaler = scaler)
        np.testing.assert_allclose(action, agent.select_action(observation, explore = False),
                                   rtol = 1e-6, atol = 1e-6)
        expected_q = models["critic_1"]([
            tf.constant(observation[None, :]), tf.constant(action[None, :]),
        ], training = False).numpy()[0, 0]
        assert critic_inference(models["critic_1"], observation, action,
                                observation_dim = 3, action_dim = 2) == pytest.approx(float(expected_q))
