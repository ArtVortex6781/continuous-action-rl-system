"""Unit tests for off-policy agent selection and configuration boundaries."""

import json
from copy import deepcopy
from unittest.mock import Mock

import numpy as np
import pytest
from pydantic import ValidationError

from rl_system.agents import factory
from rl_system.agents.td3.config import TD3Config
from rl_system.config import AlgorithmConfig
from rl_system.environment import EnvironmentSpec
from rl_system.exceptions import (
    InvalidConfigError,
    UnsupportedAlgorithmError,
    UnsupportedConfigError,
    UnsupportedSpaceError,
)


@pytest.fixture
def params() -> dict:
    return {
        "replay_capacity": 32,
        "batch_size": 4,
        "gamma": 0.99,
        "tau": 0.005,
        "actor_learning_rate": 0.001,
        "critic_learning_rate": 0.002,
        "policy_delay": 2,
        "exploration_noise_std": 0.1,
        "target_policy_noise_std": 0.2,
        "target_noise_clip": 0.5,
        "actor_output_init_limit": 0.003,
        "numerical_validation": "basic",
        "actor": {"hidden_units": [8, 4], "hidden_activations": ["relu", "tanh"]},
        "critic": {"hidden_units": [16], "hidden_activations": ["elu"]},
    }


@pytest.fixture
def spec() -> EnvironmentSpec:
    return EnvironmentSpec(
        observation_dim = 3,
        action_dim = 2,
        action_low = np.array([-2.0, 1.0], dtype = np.float32),
        action_high = np.array([4.0, 5.0], dtype = np.float32),
    )


@pytest.fixture
def constructor(monkeypatch) -> Mock:
    constructor = Mock()
    monkeypatch.setattr(factory, "TD3Agent", constructor)
    return constructor


def test_make_td3_agent(params, spec, constructor):
    config = AlgorithmConfig(name = "td3", params = params)
    before = deepcopy(config.model_dump(mode = "json"))

    agent, snapshot = factory.make_agent(config, spec, seed = 123)

    constructor.assert_called_once()
    args, kwargs = constructor.call_args
    assert len(args) == 2
    assert args[0] is spec
    assert isinstance(args[1], TD3Config)
    assert args[1] == TD3Config.model_validate(before["params"])
    assert kwargs == {"seed": 123}
    assert agent is constructor.return_value
    assert snapshot == before["params"]
    assert json.loads(json.dumps(snapshot, allow_nan = False)) == snapshot
    assert config.model_dump(mode = "json") == before

    # The returned snapshot must be independent of the input configuration.
    snapshot["actor"]["hidden_units"][0] = 64
    assert config.model_dump(mode = "json") == before


@pytest.mark.parametrize("name", ["sac", "TD3", "Td3", "td3 "])
def test_unsupported_algorithm(name, spec, constructor):
    config = AlgorithmConfig(name = name, params = {})

    with pytest.raises(UnsupportedAlgorithmError) as exc_info:
        factory.make_agent(config, spec, seed = 42)

    assert isinstance(exc_info.value, UnsupportedConfigError)
    assert name.strip() in str(exc_info.value)
    constructor.assert_not_called()


@pytest.mark.parametrize("violation", ["missing_field", "replay_capacity", "layer_counts"])
def test_invalid_specialized_config(params, spec, constructor, violation):
    if violation == "missing_field":
        del params["gamma"]
    elif violation == "replay_capacity":
        params["replay_capacity"] = 2
    else:
        params["actor"]["hidden_activations"] = ["relu"]
    config = AlgorithmConfig(name = "td3", params = params)
    before = deepcopy(config.model_dump(mode = "json"))

    with pytest.raises(InvalidConfigError) as exc_info:
        factory.make_agent(config, spec, seed = 42)

    assert isinstance(exc_info.value.__cause__, ValidationError)
    constructor.assert_not_called()
    assert config.model_dump(mode = "json") == before


@pytest.mark.parametrize("error_type", [UnsupportedSpaceError, RuntimeError])
def test_constructor_error_propagates(params, spec, constructor, error_type):
    config = AlgorithmConfig(name = "td3", params = params)
    error = error_type("Agent construction failed")
    constructor.side_effect = error

    with pytest.raises(error_type) as exc_info:
        factory.make_agent(config, spec, seed = 42)

    assert exc_info.value is error
    constructor.assert_called_once()


def test_constructor_validation_error_is_not_reclassified(params, spec, constructor):
    config = AlgorithmConfig(name = "td3", params = params)
    with pytest.raises(ValidationError) as original:
        TD3Config.model_validate({})
    constructor.side_effect = original.value

    with pytest.raises(ValidationError) as exc_info:
        factory.make_agent(config, spec, seed = 42)

    assert exc_info.value is original.value
    constructor.assert_called_once()
