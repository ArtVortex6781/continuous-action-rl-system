"""Differentiable affine scaling of normalized continuous actions."""

import numpy as np
import tensorflow as tf

from rl_system.exceptions import UnsupportedSpaceError

__all__ = ["ActionScaler"]


class ActionScaler:
    """Prepare float32 affine scaling constants from validated action bounds.

    :param action_low: validated lower float32 action bounds.
    :param action_high: validated upper float32 action bounds.
    :raises UnsupportedSpaceError: if scaling cannot retain a finite,
        nondegenerate action range in float32.
    """

    def __init__(self, action_low: np.ndarray, action_high: np.ndarray) -> None:
        low64 = action_low.astype(np.float64)
        high64 = action_high.astype(np.float64)
        midpoint = ((high64 + low64) / 2.0).astype(np.float32)
        half_range = ((high64 - low64) / 2.0).astype(np.float32)

        if np.any(half_range <= 0):
            raise UnsupportedSpaceError("Action scaling requires a positive float32 half range")

        self._action_midpoint = tf.convert_to_tensor(midpoint, dtype = tf.float32)
        self._action_half_range = tf.convert_to_tensor(half_range, dtype = tf.float32)
        self._action_low = tf.convert_to_tensor(action_low, dtype = tf.float32)
        self._action_high = tf.convert_to_tensor(action_high, dtype = tf.float32)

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

    def scale(self, action: tf.Tensor) -> tf.Tensor:
        """Map normalized actions to environment units with clipping.

        :param action: normalized float32 tensor with action_dim on its last axis.
        :return: scaled action tensor, preserving the gradient path.
        """
        return tf.clip_by_value(
            self._action_midpoint + self._action_half_range * action,
            self._action_low,
            self._action_high,
        )
