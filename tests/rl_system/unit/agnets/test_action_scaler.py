"""Tests for the shared differentiable action scaling contract."""

import numpy as np
import pytest
import tensorflow as tf

from rl_system.agents.action_scaler import ActionScaler
from rl_system.exceptions import UnsupportedSpaceError


def _scaler(low, high):
    return ActionScaler(np.asarray(low, dtype = np.float32),
                        np.asarray(high, dtype = np.float32))


@pytest.mark.parametrize("low,high,midpoint,half_range", [
    ([-2.], [2.], [0.], [2.]),
    ([-2., 1.], [4., 5.], [1., 3.], [3., 2.]),
    ([-8., 2., -5.], [-2., 6., 7.], [-5., 4., 1.], [3., 2., 6.]),
])
def test_affine_scaling(low, high, midpoint, half_range):
    scaler = _scaler(low, high)
    normalized = np.broadcast_to(np.array([[-1.], [-0.5], [0.], [0.5], [1.]],
                                          dtype = np.float32), (5, len(low)))
    result = scaler.scale(tf.constant(normalized))
    expected = np.asarray(midpoint) + np.asarray(half_range) * normalized
    assert tf.is_tensor(result)
    assert result.dtype == tf.float32
    assert tuple(result.shape) == normalized.shape
    np.testing.assert_array_equal(result.numpy(), expected)


@pytest.mark.parametrize("shape", [(2,), (1, 2), (3, 2), (2, 3, 2)])
def test_scaling_preserves_leading_dimensions(shape):
    result = _scaler([-2., 1.], [4., 5.]).scale(tf.zeros(shape, tf.float32))
    assert tuple(result.shape) == shape
    np.testing.assert_array_equal(result.numpy(), np.broadcast_to([1., 3.], shape))


def test_scaling_clips_to_original_bounds():
    scaler = _scaler([-2., 1.], [4., 5.])
    result = scaler.scale(tf.constant([[-2., 2.], [2., -2.]], tf.float32))
    np.testing.assert_array_equal(result.numpy(), [[-2., 5.], [4., 1.]])


def test_scaling_corrects_float32_rounding():
    low = np.array([0.1, -0.2], dtype = np.float32)
    high = np.array([0.3, 0.2], dtype = np.float32)
    scaler = ActionScaler(low, high)
    result = scaler.scale(tf.constant([[-1., -1.], [1., 1.]], tf.float32)).numpy()
    assert np.all(result >= low)
    assert np.all(result <= high)
    np.testing.assert_allclose(result, [low, high], rtol = 1e-6, atol = 0.)


@pytest.mark.parametrize("low,high", [
    ([0.], [np.nextafter(np.float32(0), np.float32(1))]),
    ([1.], [np.nextafter(np.float32(1), np.float32(2))]),
    ([0., 1.], [2., np.nextafter(np.float32(1), np.float32(2))]),
])
def test_rejects_incompatible_float32_range(low, high):
    with pytest.raises(UnsupportedSpaceError):
        _scaler(low, high)


def test_rejects_nonfinite_scaled_endpoint():
    # Both original bounds are finite and ordered. Rounding the midpoint
    # and half-range separately makes their float32 sum overflow.
    low = np.array([-2.7618857e38], dtype = np.float32)
    high = np.array([np.finfo(np.float32).max], dtype = np.float32)
    with pytest.raises(UnsupportedSpaceError, match = "endpoints must be finite"):
        ActionScaler(low, high)


def test_supports_large_finite_symmetric_bounds():
    limit = np.finfo(np.float32).max
    scaler = _scaler([-limit], [limit])
    result = scaler.scale(tf.constant([[-1.], [0.], [1.]], tf.float32))
    np.testing.assert_array_equal(result.numpy(), [[-limit], [0.], [limit]])


@pytest.mark.parametrize("graph", [False, True], ids = ["eager", "graph"])
def test_scaling_preserves_interior_gradient_and_clips_outside(graph):
    scaler = _scaler([-2., 1.], [4., 5.])

    def compute(normalized):
        with tf.GradientTape() as tape:
            tape.watch(normalized)
            scaled = scaler.scale(normalized)
            loss = tf.reduce_sum(scaled)
        return scaled, tape.gradient(loss, normalized)

    execute = tf.function(compute) if graph else compute
    normalized = tf.constant([[-2., 2.], [0., 0.], [2., -2.]], tf.float32)
    scaled, gradient = execute(normalized)
    np.testing.assert_array_equal(scaled.numpy(), [[-2., 5.], [1., 3.], [4., 1.]])
    np.testing.assert_array_equal(gradient.numpy(), [[0., 0.], [3., 2.], [0., 0.]])
