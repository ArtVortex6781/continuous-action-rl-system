"""Preallocated NumPy replay storage for an off-policy TD3 agent."""

from dataclasses import dataclass
from typing import Any

import numpy as np

from rl_system.agents.validation import as_float32_array
from rl_system.exceptions import AgentInputError

__all__ = [
    "ReplayBatch",
    "ReplayBuffer",
]


@dataclass(frozen = True, slots = True, eq = False)
class ReplayBatch:
    """Container for a sampled minibatch of aligned transitions.

    :param obs: observation vectors of the sampled transitions.
    :param actions: action vectors of the sampled transitions.
    :param rewards: rewards as a column vector.
    :param next_obs: successor observation vectors.
    :param terminated: environment termination flags as a column vector.
    :param truncated: episode truncation flags as a column vector.
    """

    obs: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    next_obs: np.ndarray
    terminated: np.ndarray
    truncated: np.ndarray


def _as_boolean_flag(value: Any, name: str) -> bool:
    """Validate an actual boolean, without accepting numeric zero or one.

    :param value: transition termination or truncation flag.
    :param name: flag name used in validation errors.
    :return: the flag as a Python boolean.
    :raises AgentInputError: if the flag is not ``bool`` or ``numpy.bool_``.
    """
    if not isinstance(value, (bool, np.bool_)):
        raise AgentInputError(f"{name} must be a boolean")
    return bool(value)


class ReplayBuffer:
    """Fixed-capacity ring buffer with six aligned NumPy storage arrays.

    :param capacity: maximum number of stored transitions.
    :param obs_dim: positive length of the observation vector.
    :param act_dim: positive length of the action vector.
    :param seed: nonnegative seed reserved for the buffer's local RNG.
    :raises TypeError: if a constructor argument is not an ordinary integer.
    :raises ValueError: if capacity or dimensions are nonpositive, or seed is negative.
    """

    def __init__(self, capacity: int, obs_dim: int, act_dim: int, seed: int) -> None:
        for name, value in (
                ("capacity", capacity),
                ("obs_dim", obs_dim),
                ("act_dim", act_dim),
                ("seed", seed),
        ):
            if type(value) is not int:
                raise TypeError(f"{name} must be an integer (not bool)")
            minimum = 0 if name == "seed" else 1
            if value < minimum:
                raise ValueError(f"{name} must be >= {minimum}")

        self.capacity = capacity
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.ptr = 0
        self.size = 0

        self.obs = np.empty((capacity, obs_dim), dtype = np.float32)
        self.actions = np.empty((capacity, act_dim), dtype = np.float32)
        self.rewards = np.empty((capacity, 1), dtype = np.float32)
        self.next_obs = np.empty((capacity, obs_dim), dtype = np.float32)
        self.terminated = np.empty((capacity, 1), dtype = np.bool_)
        self.truncated = np.empty((capacity, 1), dtype = np.bool_)

        self._rng = np.random.default_rng(seed)

    def add(
            self,
            obs: np.ndarray,
            action: np.ndarray,
            reward: float,
            next_obs: np.ndarray,
            terminated: bool,
            truncated: bool,
    ) -> None:
        """Validate and store one complete transition at the ring write position.

        All fields are validated and converted before modifying any stored row.
        The oldest transition is overwritten once the buffer becomes full.

        :param obs: observation vector of shape ``(obs_dim,)``.
        :param action: action vector of shape ``(act_dim,)``.
        :param reward: finite real numeric scalar.
        :param next_obs: successor observation vector of shape ``(obs_dim,)``.
        :param terminated: true environment termination flag.
        :param truncated: time-limit or other episode truncation flag.
        :return: None.
        :raises AgentInputError: if a transition field violates its input contract.
        """
        obs_value = as_float32_array(
            obs, (self.obs_dim,), "obs", error_cls = AgentInputError,
        )
        action_value = as_float32_array(
            action, (self.act_dim,), "action", error_cls = AgentInputError,
        )
        reward_value = as_float32_array(
            reward, (), "reward", error_cls = AgentInputError, copy = False,
        )[()]
        next_obs_value = as_float32_array(
            next_obs, (self.obs_dim,), "next_obs", error_cls = AgentInputError,
        )
        terminated_value = _as_boolean_flag(terminated, "terminated")
        truncated_value = _as_boolean_flag(truncated, "truncated")

        index = self.ptr
        self.obs[index] = obs_value
        self.actions[index] = action_value
        self.rewards[index, 0] = reward_value
        self.next_obs[index] = next_obs_value
        self.terminated[index, 0] = terminated_value
        self.truncated[index, 0] = truncated_value

        self.ptr = (index + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def __len__(self) -> int:
        """Return the number of currently stored transitions.

        :return: count between zero and the configured capacity.
        """
        return self.size

    def sample(self, batch_size: int) -> ReplayBatch:
        """Sample aligned transitions uniformly without replacement.

        Uses the buffer's own random generator and returns independent NumPy
        arrays so changes to a sampled batch cannot modify stored transitions.

        :param batch_size: positive number of distinct stored transitions to sample.
        :return: batch of six arrays indexed by the same sampled positions.
        :raises TypeError: if batch_size is not an ordinary integer.
        :raises ValueError: if batch_size is nonpositive or exceeds stored size.
        """
        if type(batch_size) is not int:
            raise TypeError("batch_size must be an integer (not bool)")
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if batch_size > self.size:
            raise ValueError(
                f"batch_size ({batch_size}) exceeds stored transitions ({self.size})"
            )

        indices = self._rng.choice(self.size, size = batch_size, replace = False)
        return ReplayBatch(
            obs = self.obs[indices],
            actions = self.actions[indices],
            rewards = self.rewards[indices],
            next_obs = self.next_obs[indices],
            terminated = self.terminated[indices],
            truncated = self.truncated[indices],
        )
