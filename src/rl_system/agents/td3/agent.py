"""TD3 agent and its owned learning components."""

import re
from collections.abc import Callable
from functools import wraps
from typing import TYPE_CHECKING

import keras
import numpy as np
import tensorflow as tf

from rl_system.agents.base import OffPolicyAgent
from rl_system.agents.td3.config import TD3Config
from rl_system.agents.td3.networks import (
    build_actor,
    build_critic,
    create_target_network,
)
from rl_system.agents.td3.replay_buffer import ReplayBuffer
from rl_system.exceptions import (
    AgentInputError,
    AgentNumericalError,
    AgentUpdateError,
    UnsupportedSpaceError,
)

if TYPE_CHECKING:
    from rl_system.environment import EnvironmentSpec

__all__ = ["TD3Agent"]

_NUMERICAL_MARKER = "[TD3_NUMERICAL]"
_NUMERICAL_ERROR_PATTERN = re.compile(
    rf"^[ \t]*(?:\{{\{{function_node [^\r\n]*?\}}\}}[ \t]*)?"
    rf"{re.escape(_NUMERICAL_MARKER)} (?P<name>[^\r\n]+?) must be finite"
    r"[ \t]*:[ \t]*Tensor had (?:Inf and NaN|Inf|NaN) values"
    r"(?=[ \t]*(?:$|\r|\[Op:|\[\[))",
    re.MULTILINE,
)


def _handle_graph_errors[**P, R](function: Callable[P, R]) -> Callable[P, R]:
    """Translate only TD3-owned CheckNumerics failures at a Python boundary.

    :param function: callable whose TensorFlow execution errors are handled.
    :return: wrapped callable preserving its arguments and result.
    :raises AgentNumericalError: if an owned numerical check fails.
    """

    @wraps(function)
    def wrapped(*args: P.args, **kwargs: P.kwargs) -> R:
        try:
            return function(*args, **kwargs)
        except tf.errors.InvalidArgumentError as exc:
            # Match the actual CheckNumerics diagnostic line, not a marker
            # appearing in the embedded graph-definition traceback.
            match = _NUMERICAL_ERROR_PATTERN.search(exc.message)
            if match is None:
                raise
            raise AgentNumericalError(
                f"Nonfinite values in {match.group('name')}"
            ) from exc

    return wrapped


class TD3Agent(OffPolicyAgent):
    """Off-policy TD3 agent owning its networks, optimizers and replay storage.

    :param spec: validated environment dimensions and action bounds.
    :param config: validated TD3 hyperparameters and network configurations.
    :param seed: validated run seed for independent local random streams.
    :raises UnsupportedSpaceError: if action scaling is incompatible with float32.
    """

    def __init__(
            self,
            spec: "EnvironmentSpec",
            config: TD3Config,
            *,
            seed: int,
    ) -> None:
        self._spec = spec
        self._config = config
        self._initialize_action_scaling()

        self._actor = build_actor(
            spec, config.actor, output_init_limit = config.actor_output_init_limit
        )
        self._critic_1 = build_critic(spec, config.critic)
        self._critic_2 = build_critic(spec, config.critic)
        self._target_actor = create_target_network(self._actor)
        self._target_critic_1 = create_target_network(self._critic_1)
        self._target_critic_2 = create_target_network(self._critic_2)

        self._actor_optimizer = keras.optimizers.Adam(
            learning_rate = config.actor_learning_rate
        )
        self._critic_1_optimizer = keras.optimizers.Adam(
            learning_rate = config.critic_learning_rate
        )
        self._critic_2_optimizer = keras.optimizers.Adam(
            learning_rate = config.critic_learning_rate
        )
        self._actor_optimizer.build(self._actor.trainable_variables)
        self._critic_1_optimizer.build(self._critic_1.trainable_variables)
        self._critic_2_optimizer.build(self._critic_2.trainable_variables)

        buffer_seed, exploration_seed, target_noise_seed = (
            np.random.SeedSequence(seed).spawn(3)
        )
        self._replay_buffer = ReplayBuffer(
            capacity = config.replay_capacity,
            obs_dim = spec.observation_dim,
            act_dim = spec.action_dim,
            seed = int(buffer_seed.generate_state(1)[0]),
        )
        self._exploration_rng = np.random.default_rng(exploration_seed)
        self._target_noise_rng = np.random.default_rng(target_noise_seed)
        self._update_count = 0

    def _initialize_action_scaling(self) -> None:
        """Prepare float32 affine scaling constants and action bounds.

        :raises UnsupportedSpaceError: if scaling cannot retain a finite,
            nondegenerate action range in float32.
        """
        low = self._spec.action_low
        high = self._spec.action_high
        low64 = low.astype(np.float64)
        high64 = high.astype(np.float64)
        midpoint = ((high64 + low64) / 2.0).astype(np.float32)
        half_range = ((high64 - low64) / 2.0).astype(np.float32)

        if np.any(half_range <= 0):
            raise UnsupportedSpaceError("Action scaling requires a positive float32 half range")

        self._action_midpoint = tf.convert_to_tensor(midpoint, dtype = tf.float32)
        self._action_half_range = tf.convert_to_tensor(half_range, dtype = tf.float32)
        self._action_low = tf.convert_to_tensor(low, dtype = tf.float32)
        self._action_high = tf.convert_to_tensor(high, dtype = tf.float32)

        scaled_low = self._action_midpoint - self._action_half_range
        scaled_high = self._action_midpoint + self._action_half_range
        if (
                not np.all(np.isfinite(scaled_low.numpy()))
                or not np.all(np.isfinite(scaled_high.numpy()))
        ):
            raise UnsupportedSpaceError("Action scaling endpoints must be finite in float32")

        clipped_low = tf.clip_by_value(scaled_low, self._action_low, self._action_high)
        clipped_high = tf.clip_by_value(scaled_high, self._action_low, self._action_high)
        if np.any(clipped_low.numpy() >= clipped_high.numpy()):
            raise UnsupportedSpaceError("Action scaling must retain a nonzero float32 range")

    def _scale_action(self, action: tf.Tensor) -> tf.Tensor:
        """Map normalized actions to the environment's action units with clipping.

        :param action: normalized action tensor with action_dim on its last axis.
        :return: scaled action tensor, preserving the gradient path.
        """
        return tf.clip_by_value(
            self._action_midpoint + self._action_half_range * action,
            self._action_low,
            self._action_high,
        )

    @staticmethod
    def _assert_finite(value: tf.Tensor, name: str) -> tf.Tensor:
        """Create a marked numerical check and return its checked tensor.

        :param value: tensor to check.
        :param name: operation or value name used in the error message.
        :return: checked tensor, also usable as a control dependency.
        """
        return tf.debugging.assert_all_finite(
            value, f"{_NUMERICAL_MARKER} {name} must be finite"
        )

    def select_action(
            self, observation: np.ndarray, *, explore: bool
    ) -> np.ndarray:
        """Choose an action in the environment's actual action range.

        :param observation: current observation vector.
        :param explore: whether to apply exploration noise.
        :return: finite float32 action vector in the original action bounds.
        :raises AgentInputError: if observation or explore is invalid.
        :raises AgentNumericalError: if action computation produces nonfinite values.
        """
        if not isinstance(explore, (bool, np.bool_)):
            raise AgentInputError("explore must be a boolean")

        try:
            obs = np.asarray(observation)
            if obs.shape != (self._spec.observation_dim,):
                raise ValueError(
                    f"observation must have shape ({self._spec.observation_dim},), "
                    f"got {obs.shape}"
                )
            if obs.dtype.kind not in ("i", "u", "f"):
                raise TypeError("observation must contain real numeric values")
            with np.errstate(over = "ignore", invalid = "ignore"):
                obs = obs.astype(np.float32)
            if not np.all(np.isfinite(obs)):
                raise ValueError("observation must contain finite float32 values")
        except (TypeError, ValueError, OverflowError) as exc:
            raise AgentInputError(f"Invalid observation: {exc}") from exc

        obs_batch = tf.convert_to_tensor(obs[None, :], dtype = tf.float32)
        noise: tf.Tensor | None = None
        if explore:
            noise_array = self._exploration_rng.normal(
                loc = 0.0,
                scale = self._config.exploration_noise_std,
                size = (1, self._spec.action_dim),
            ).astype(np.float32)
            noise = tf.convert_to_tensor(noise_array, dtype = tf.float32)

        return self._compute_action(obs_batch, noise).numpy()[0]

    @_handle_graph_errors
    @tf.function
    def _compute_action(
            self,
            obs_batch: tf.Tensor,
            noise: tf.Tensor | None,
    ) -> tf.Tensor:
        """Compute a batched action using the current Actor weights.

        :param obs_batch: float32 observation of shape (1, observation_dim).
        :param noise: float32 exploration noise of shape (1, action_dim),
            or None when exploration is disabled.
        :return: scaled float32 action tensor of shape (1, action_dim).
        :raises AgentNumericalError: if action computation produces nonfinite values.
        """
        normalized = self._assert_finite(
            self._actor(obs_batch, training = False), "Actor output"
        )
        if noise is not None:
            normalized = tf.clip_by_value(normalized + noise, -1.0, 1.0)

        return self._scale_action(normalized)

    def store_transition(
            self,
            obs: np.ndarray,
            action: np.ndarray,
            reward: float,
            next_obs: np.ndarray,
            terminated: bool,
            truncated: bool,
    ) -> None:
        """Store the actual transition observed in the environment.

        :param obs: observation before the environment step.
        :param action: action performed in the environment.
        :param reward: reward received from the environment.
        :param next_obs: observation returned by the environment step.
        :param terminated: whether the environment reached a terminal state.
        :param truncated: whether the episode was truncated.
        :raises AgentInputError: if the transition violates the input contract.
        """
        try:
            action_array = np.asarray(action)
        except (TypeError, ValueError) as exc:
            raise AgentInputError(f"Invalid transition action: {exc}") from exc

        # Shape, dtype and finiteness validation belong to ReplayBuffer.
        # Only compare bounds when the input supports a coordinatewise comparison.
        if (
                action_array.shape == (self._spec.action_dim,)
                and action_array.dtype.kind in ("i", "u", "f")
                and (
                np.any(action_array < self._spec.action_low)
                or np.any(action_array > self._spec.action_high)
        )
        ):
            raise AgentInputError("Transition action is outside the environment bounds")

        try:
            self._replay_buffer.add(
                obs, action_array, reward, next_obs, terminated, truncated
            )
        except (TypeError, ValueError) as exc:
            raise AgentInputError(f"Invalid transition: {exc}") from exc

    def _compute_bellman_target(
            self,
            next_obs: tf.Tensor,
            rewards: tf.Tensor,
            terminated: tf.Tensor,
            noise: tf.Tensor,
    ) -> tf.Tensor:
        """Compute the shared, detached TD3 Bellman target for both Critics.

        :param next_obs: float32 next observations of shape (batch, observation_dim).
        :param rewards: float32 rewards of shape (batch, 1).
        :param terminated: float32 terminal flags (0 or 1) of shape (batch, 1).
        :param noise: float32 target policy noise of shape (batch, action_dim).
        :return: detached float32 Bellman targets of shape (batch, 1).
        """
        normalized = self._assert_finite(
            self._target_actor(next_obs, training = False), "Target Actor output"
        )

        noise_clip = self._config.target_noise_clip
        noise = tf.clip_by_value(noise, -noise_clip, noise_clip)
        normalized = tf.clip_by_value(normalized + noise, -1.0, 1.0)
        target_action = self._scale_action(normalized)

        q1 = self._target_critic_1([next_obs, target_action], training = False)
        q2 = self._target_critic_2([next_obs, target_action], training = False)
        q1 = self._assert_finite(q1, "Target Critic 1 output")
        q2 = self._assert_finite(q2, "Target Critic 2 output")

        target = rewards + self._config.gamma * (1.0 - terminated) * tf.minimum(q1, q2)
        return tf.stop_gradient(self._assert_finite(target, "Bellman target"))

    def _compute_critic_gradients(
            self,
            critic: keras.Model,
            obs: tf.Tensor,
            actions: tf.Tensor,
            target: tf.Tensor,
            *,
            name: str,
    ) -> tuple[tf.Tensor, list[tf.Tensor | None]]:
        """Compute one Critic's MSE and gradients without applying an optimizer.

        :param critic: main Critic to differentiate.
        :param obs: batch of observations.
        :param actions: actual actions sampled from the replay buffer.
        :param target: detached Bellman targets of shape (batch, 1).
        :param name: Critic identifier for error messages.
        :return: checked scalar MSE and gradients in trainable-variable order.
        """
        with tf.GradientTape() as tape:
            q = critic([obs, actions], training = True)
            loss = tf.reduce_mean(tf.square(q - target))
        checked_loss = self._assert_finite(loss, f"{name} loss")
        gradients = tape.gradient(loss, critic.trainable_variables)
        return checked_loss, gradients

    def _validate_gradients(
            self,
            gradients: list[tf.Tensor | None],
            variables: list[keras.Variable],
            *,
            name: str,
    ) -> list[tf.Tensor]:
        """Check gradient presence and finiteness before an optimizer update.

        :param gradients: gradients in trainable-variable order.
        :param variables: corresponding trainable variables.
        :param name: network identifier for error messages.
        :return: checked tensors for control dependencies.
        :raises AgentUpdateError: if a gradient is missing.
        :raises ValueError: if gradient and variable counts do not match.
        """
        checks = []
        for gradient, variable in zip(gradients, variables, strict = True):
            label = f"{name} gradient for {variable.path}"
            if gradient is None:
                raise AgentUpdateError(f"Missing {label}")
            checks.append(self._assert_finite(gradient, label))
        return checks

    def _validate_optimization_state(
            self,
            model: keras.Model,
            optimizer: keras.optimizers.Optimizer,
            *,
            name: str,
    ) -> list[tf.Tensor]:
        """Check post-update model and floating-point Adam state in Strict mode.

        :param model: updated main network.
        :param optimizer: optimizer owning the corresponding update state.
        :param name: network identifier for error messages.
        :return: checked tensors for control dependencies; empty in Basic mode.
        """
        if self._config.numerical_validation == "basic":
            return []

        checks = []
        for variable in model.weights:
            checks.append(self._assert_finite(
                tf.convert_to_tensor(variable), f"{name} weight {variable.path}"
            ))
        for variable in optimizer.variables:
            if tf.as_dtype(variable.dtype).is_floating:
                checks.append(self._assert_finite(
                    tf.convert_to_tensor(variable), f"{name} Adam state {variable.path}"
                ))
        return checks

    def _apply_optimizer_update(
            self,
            model: keras.Model,
            optimizer: keras.optimizers.Optimizer,
            gradients: list[tf.Tensor | None],
            *,
            name: str,
    ) -> list[tf.Tensor]:
        """Apply prevalidated gradients and expose completion dependencies.

        :param model: main network to update.
        :param optimizer: optimizer owning the corresponding update state.
        :param gradients: prevalidated gradients in trainable-variable order.
        :param name: network identifier for error messages.
        :return: dependencies covering the update and any Strict state checks.
        """
        optimizer.apply_gradients(zip(gradients, model.trainable_variables, strict = True))

        # Resource reads are ordered after writes to their respective variables
        # by tf.function. Together they cover all model and Adam state, without
        # relying on apply_gradients() returning a completion token.
        completion = [
            tf.convert_to_tensor(variable)
            for variable in (*model.weights, *optimizer.variables)
        ]
        with tf.control_dependencies(completion):
            checks = self._validate_optimization_state(model, optimizer, name = name)
        return completion + checks

    def _update_critics(
            self,
            obs: tf.Tensor,
            actions: tf.Tensor,
            target: tf.Tensor,
    ) -> tuple[tf.Tensor, tf.Tensor]:
        """Update both main Critics against the same Bellman target.

        Both losses and gradient sets are checked before either Adam is applied.
        In Strict mode a failed post-update check is fatal; optimizer changes
        are not rolled back.

        :param obs: batch of observations.
        :param actions: actual actions sampled from the replay buffer.
        :param target: detached Bellman targets.
        :return: the two scalar losses used for optimization, in Critic order.
        :raises AgentUpdateError: if a gradient is missing.
        """
        loss_1, gradients_1 = self._compute_critic_gradients(
            self._critic_1, obs, actions, target, name = "Critic 1"
        )
        loss_2, gradients_2 = self._compute_critic_gradients(
            self._critic_2, obs, actions, target, name = "Critic 2"
        )

        checks = [
            target, loss_1, loss_2,
            *self._validate_gradients(
                gradients_1, self._critic_1.trainable_variables, name = "Critic 1"
            ),
            *self._validate_gradients(
                gradients_2, self._critic_2.trainable_variables, name = "Critic 2"
            ),
        ]
        with tf.control_dependencies(checks):
            completion_1 = self._apply_optimizer_update(
                self._critic_1, self._critic_1_optimizer, gradients_1, name = "Critic 1"
            )
        with tf.control_dependencies(completion_1):
            completion_2 = self._apply_optimizer_update(
                self._critic_2, self._critic_2_optimizer, gradients_2, name = "Critic 2"
            )
        with tf.control_dependencies(completion_2):
            return tf.identity(loss_1), tf.identity(loss_2)

    @_handle_graph_errors
    @tf.function
    def _train_critics(
            self,
            obs: tf.Tensor,
            actions: tf.Tensor,
            rewards: tf.Tensor,
            next_obs: tf.Tensor,
            terminated: tf.Tensor,
            noise: tf.Tensor,
    ) -> tuple[tf.Tensor, tf.Tensor]:
        """Compute the Bellman target and complete both Critic updates.

        :param obs: float32 observations of shape (batch, observation_dim).
        :param actions: float32 actual actions of shape (batch, action_dim).
        :param rewards: float32 rewards of shape (batch, 1).
        :param next_obs: float32 next observations of shape (batch, observation_dim).
        :param terminated: float32 terminal flags of shape (batch, 1).
        :param noise: float32 target policy noise of shape (batch, action_dim).
        :return: scalar Critic losses after successful completion of both updates.
        :raises AgentUpdateError: if a required gradient is missing.
        :raises AgentNumericalError: if a numerical check fails.
        """
        target = self._compute_bellman_target(next_obs, rewards, terminated, noise)
        return self._update_critics(obs, actions, target)

    def _update_actor(self, obs: tf.Tensor) -> tf.Tensor:
        """Update the main Actor using the first main Critic.

        :param obs: observations from the same batch used for Critic updates.
        :return: checked scalar Actor loss after the update and any Strict checks.
        :raises AgentUpdateError: if a required gradient is missing.
        """
        with tf.GradientTape() as tape:
            normalized = self._actor(obs, training = True)
            actions = self._scale_action(normalized)
            q = self._critic_1([obs, actions], training = False)
            loss = -tf.reduce_mean(q)

        # Keep CheckNumerics outside the differentiable path, but require
        # both forward checks and all gradient checks before Adam can run.
        checked_output = self._assert_finite(normalized, "Actor output")
        checked_loss = self._assert_finite(loss, "Actor loss")
        variables = self._actor.trainable_variables
        gradients = tape.gradient(loss, variables)
        checks = [
            checked_output, checked_loss,
            *self._validate_gradients(gradients, variables, name = "Actor"),
        ]
        with tf.control_dependencies(checks):
            completion = self._apply_optimizer_update(
                self._actor, self._actor_optimizer, gradients, name = "Actor"
            )
        with tf.control_dependencies(completion):
            return tf.identity(checked_loss)

    def _soft_update(
            self,
            source: keras.Model,
            target: keras.Model,
    ) -> None:
        """Move target weights toward their corresponding source weights.

        :param source: main network whose weights remain unchanged.
        :param target: corresponding target network to update.
        """
        tau = self._config.tau
        for source_weight, target_weight in zip(source.weights, target.weights, strict = True):
            target_weight.assign((1.0 - tau) * target_weight + tau * source_weight)

    def _update_target_networks(self) -> None:
        """Soft-update all three target networks after a successful Actor update."""
        self._soft_update(self._actor, self._target_actor)
        self._soft_update(self._critic_1, self._target_critic_1)
        self._soft_update(self._critic_2, self._target_critic_2)

    @_handle_graph_errors
    @tf.function
    def _train_policy(self, obs: tf.Tensor) -> tf.Tensor:
        """Complete the delayed Actor update followed by all target updates.

        :param obs: observations from the same batch used for Critic updates.
        :return: scalar Actor loss after successful completion of the policy update.
        :raises AgentUpdateError: if a required gradient is missing.
        :raises AgentNumericalError: if a numerical check fails.
        """
        loss = self._update_actor(obs)
        with tf.control_dependencies([loss]):
            self._update_target_networks()
        # tf.function orders its stateful target assignments before returning.
        return loss

    def update(self) -> dict[str, float] | None:
        """Perform a TD3 update if sufficient experience is available.

        Sample one batch, update both Critics, and update the Actor and target
        networks when the number of successful Critic pairs reaches a multiple
        of policy_delay. Insufficient experience leaves all state unchanged.
        Failed updates are fatal and are not rolled back.

        :return: Critic losses and, on delayed updates, Actor loss as Python
            floats, or None if the replay buffer is not ready.
        :raises AgentUpdateError: if a required gradient is missing.
        :raises AgentNumericalError: if a checked computation or optimizer
            state is nonfinite.
        """
        if len(self._replay_buffer) < self._config.batch_size:
            return None

        batch = self._replay_buffer.sample(self._config.batch_size)
        obs = tf.convert_to_tensor(batch.obs, dtype = tf.float32)
        actions = tf.convert_to_tensor(batch.actions, dtype = tf.float32)
        rewards = tf.convert_to_tensor(batch.rewards, dtype = tf.float32)
        next_obs = tf.convert_to_tensor(batch.next_obs, dtype = tf.float32)
        terminated = tf.convert_to_tensor(batch.terminated, dtype = tf.float32)

        noise_array = self._target_noise_rng.normal(
            loc = 0.0,
            scale = self._config.target_policy_noise_std,
            size = (self._config.batch_size, self._spec.action_dim),
        ).astype(np.float32)
        noise = tf.convert_to_tensor(noise_array, dtype = tf.float32)

        loss_1, loss_2 = self._train_critics(obs, actions, rewards, next_obs, terminated, noise)
        self._update_count += 1

        metrics = {
            "critic_1_loss": float(loss_1.numpy()),
            "critic_2_loss": float(loss_2.numpy()),
        }
        if self._update_count % self._config.policy_delay == 0:
            actor_loss = self._train_policy(obs)
            metrics["actor_loss"] = float(actor_loss.numpy())

        return metrics
