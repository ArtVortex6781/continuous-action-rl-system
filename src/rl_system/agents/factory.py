"""Create off-policy agents from validated general algorithm configurations."""

from typing import Any, TYPE_CHECKING

from pydantic import ValidationError

from rl_system.agents.base import OffPolicyAgent
from rl_system.agents.td3.agent import TD3Agent
from rl_system.agents.td3.config import TD3Config
from rl_system.config import AlgorithmConfig
from rl_system.exceptions import InvalidConfigError, UnsupportedAlgorithmError

if TYPE_CHECKING:
    from rl_system.environment import EnvironmentSpec

__all__ = ["make_agent"]


def make_agent(
        config: AlgorithmConfig,
        spec: "EnvironmentSpec",
        *,
        seed: int,
) -> tuple[OffPolicyAgent, dict[str, Any]]:
    """Validate algorithm-specific parameters and create the selected agent.

    :param config: validated general algorithm configuration.
    :param spec: validated environment dimensions and action bounds.
    :param seed: seed for the agent's local random streams.
    :return: initialized agent and JSON-compatible algorithm-specific parameters.
    :raises UnsupportedAlgorithmError: if the algorithm name is not supported.
    :raises InvalidConfigError: if algorithm-specific parameter validation fails.
    """
    if config.name != "td3":
        raise UnsupportedAlgorithmError(f"Unsupported algorithm: {config.name!r}")

    try:
        td3_config = TD3Config.model_validate(config.params)
    except ValidationError as exc:
        raise InvalidConfigError(f"Invalid TD3 configuration: {exc}") from exc

    agent = TD3Agent(spec, td3_config, seed = seed)
    return agent, td3_config.model_dump(mode = "json")
