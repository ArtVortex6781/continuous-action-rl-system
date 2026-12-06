"""Shared validation and conversion of numeric agent inputs."""

from typing import Any

import numpy as np

from rl_system.exceptions import RLSystemError

__all__ = ["as_float32_array"]


def as_float32_array(
        value: Any,
        shape: tuple[int, ...],
        name: str,
        *,
        error_cls: type[RLSystemError],
        copy: bool = True,
) -> np.ndarray:
    """Convert a real numeric input to a finite float32 array of the required shape.

    :param value: numeric scalar or array-like input.
    :param shape: exact expected shape, including () for a scalar.
    :param name: input name used in diagnostics.
    :param error_cls: exception class used for input contract violations.
    :param copy: whether to force an independent copy; False permits reuse.
    :return: validated float32 array.
    :raises RLSystemError: an instance of error_cls if the input is invalid.
    """
    try:
        array = np.asarray(value)
        if array.shape != shape:
            raise ValueError(f"{name} must have shape {shape}, got {array.shape}")
        if array.dtype.kind not in ("i", "u", "f"):
            raise TypeError(f"{name} must contain real numeric values")
        with np.errstate(over = "ignore", invalid = "ignore"):
            array = array.astype(np.float32, copy = copy)
        if not np.all(np.isfinite(array)):
            raise ValueError(f"{name} must contain finite float32 values")
    except (TypeError, ValueError, OverflowError) as exc:
        raise error_cls(f"Invalid {name}: {exc}") from exc

    return array
