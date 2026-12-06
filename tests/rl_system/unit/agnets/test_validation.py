"""Tests for the shared float32 input contract."""

import numpy as np
import pytest

from rl_system.agents.validation import as_float32_array
from rl_system.exceptions import AgentInputError, RLSystemError


@pytest.mark.parametrize("value,shape,expected", [
    ([1, 2], (2,), [1., 2.]),
    ((1.5, -2.), (2,), [1.5, -2.]),
    (np.array([1, 2], dtype = np.int16), (2,), [1., 2.]),
    (np.array([1, 2], dtype = np.uint32), (2,), [1., 2.]),
    (np.array([1.5, -2.], dtype = np.float64), (2,), [1.5, -2.]),
    (np.array([1.5, -2.], dtype = np.float32), (2,), [1.5, -2.]),
    (3, (), 3.),
    (np.float64(-0.5), (), -0.5),
    (np.array(2., dtype = np.float32), (), 2.),
    ([[1, 2], [3, 4]], (2, 2), [[1., 2.], [3., 4.]]),
])
def test_valid_numeric_input(value, shape, expected):
    result = as_float32_array(value, shape, "input", error_cls = AgentInputError)
    assert isinstance(result, np.ndarray)
    assert result.dtype == np.float32
    assert result.shape == shape
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("value,shape", [
    (1., (1,)), ([1.], ()), ([1., 2.], (3,)),
    ([[1., 2.]], (2,)), ([[1.], [2.]], (2,)),
    ([[1.], [2., 3.]], (2,)),
])
def test_invalid_shape(value, shape):
    with pytest.raises(AgentInputError, match = "observation") as caught:
        as_float32_array(value, shape, "observation", error_cls = AgentInputError)
    assert isinstance(caught.value.__cause__, ValueError)


@pytest.mark.parametrize("value,shape", [
    (["1", "2"], (2,)), ([1j, 2j], (2,)), ([True, False], (2,)),
    (np.array([1, 2], dtype = object), (2,)), (True, ()),
    ("1", ()), (None, ()), (1j, ()),
])
def test_invalid_dtype(value, shape):
    with pytest.raises(AgentInputError, match = "input") as caught:
        as_float32_array(value, shape, "input", error_cls = AgentInputError)
    assert isinstance(caught.value.__cause__, TypeError)


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf, 1e40, -1e40])
@pytest.mark.parametrize("shape", [(), (2,)])
def test_nonfinite_float32_rejected(value, shape):
    data = value if shape == () else [0., value]
    with np.errstate(over = "raise", invalid = "raise"):
        with pytest.raises(AgentInputError, match = "finite float32") as caught:
            as_float32_array(data, shape, "input", error_cls = AgentInputError)
    assert isinstance(caught.value.__cause__, ValueError)


def test_default_copy_is_independent():
    source = np.array([1., 2.], dtype = np.float32)
    result = as_float32_array(source, (2,), "input", error_cls = AgentInputError)
    assert not np.shares_memory(source, result)
    source[0] = 9.
    np.testing.assert_array_equal(result, [1., 2.])


def test_copy_false_reuses_compatible_array():
    source = np.array([1., 2.], dtype = np.float32)
    result = as_float32_array(source, (2,), "input", error_cls = AgentInputError, copy = False)
    assert result is source


def test_copy_false_allows_conversion_copy():
    source = np.array([1., 2.], dtype = np.float64)
    result = as_float32_array(source, (2,), "input", error_cls = AgentInputError, copy = False)
    assert result.dtype == np.float32
    assert not np.shares_memory(source, result)
    np.testing.assert_array_equal(result, source)


@pytest.mark.parametrize("cause_type", [TypeError, ValueError, OverflowError])
def test_supplied_exception_class_preserves_conversion_cause(cause_type):
    class InputError(RLSystemError):
        pass

    cause = cause_type("conversion failed")

    class BrokenArray:
        def __array__(self, dtype = None, copy = None):
            raise cause

    with pytest.raises(InputError, match = "reward.*conversion failed") as caught:
        as_float32_array(BrokenArray(), (), "reward", error_cls = InputError)
    assert type(caught.value) is InputError
    assert caught.value.__cause__ is cause
