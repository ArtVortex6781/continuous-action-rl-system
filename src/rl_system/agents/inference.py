"""Independent single-observation inference using saved RL models."""

from typing import TYPE_CHECKING

import numpy as np
import tensorflow as tf

from rl_system.agents.action_scaler import ActionScaler
from rl_system.agents.validation import as_float32_array
from rl_system.exceptions import AgentInputError

if TYPE_CHECKING:
    import keras

__all__ = ["actor_inference", "critic_inference"]


def actor_inference(
        actor: "keras.Model",
        observation: np.ndarray,
        *,
        observation_dim: int,
        action_scaler: ActionScaler,
) -> np.ndarray:
    """Compute one deterministic action in the environment's action units.

    :param actor: compatible Actor model with normalized output.
    :param observation: current observation vector.
    :param observation_dim: expected observation dimension from run metadata.
    :param action_scaler: prepared scaler for the original action bounds.
    :return: float32 action vector of shape (action_dim,).
    :raises AgentInputError: if the observation violates the input contract.
    """
    obs = as_float32_array(
        observation, (observation_dim,), "observation",
        error_cls = AgentInputError, copy = False,
    )
    obs_batch = tf.convert_to_tensor(obs[None, :], dtype = tf.float32)
    normalized = actor(obs_batch, training = False)
    return action_scaler.scale(normalized).numpy()[0]


def critic_inference(
        critic: "keras.Model",
        observation: np.ndarray,
        action: np.ndarray,
        *,
        observation_dim: int,
        action_dim: int,
) -> float:
    """Compute one Q estimate for an observation and actual action.

    :param critic: compatible Critic model accepting observation and action.
    :param observation: observation vector.
    :param action: action vector in environment units (not restricted to bounds).
    :param observation_dim: expected observation dimension from run metadata.
    :param action_dim: expected action dimension from run metadata.
    :return: scalar Q estimate as a Python float.
    :raises AgentInputError: if observation or action violates the input contract.
    """
    obs = as_float32_array(
        observation, (observation_dim,), "observation",
        error_cls = AgentInputError, copy = False,
    )
    act = as_float32_array(
        action, (action_dim,), "action",
        error_cls = AgentInputError, copy = False,
    )
    obs_batch = tf.convert_to_tensor(obs[None, :], dtype = tf.float32)
    action_batch = tf.convert_to_tensor(act[None, :], dtype = tf.float32)
    return float(critic([obs_batch, action_batch], training = False).numpy()[0, 0])
