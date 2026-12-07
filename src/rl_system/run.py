"""Shared contracts for local RL runs and their metadata."""

from typing import TYPE_CHECKING, Any, Literal, TypedDict

if TYPE_CHECKING:
    from rl_system.training import TrainingResult

__all__ = [
    "RunStatus",
    "EnvironmentMetadata",
    "ErrorInfo",
    "CheckpointResult",
    "RunResult",
]

RunStatus = Literal["created", "running", "completed", "stopped", "failed"]


class EnvironmentMetadata(TypedDict):
    """Effective environment characteristics needed to interpret run results.

    :param observation_dim: number of observation coordinates.
    :param action_dim: number of action coordinates.
    :param action_low: lower action bounds in environment units.
    :param action_high: upper action bounds in environment units.
    :param max_episode_steps: episode time limit, or None if unavailable.
    """

    observation_dim: int
    action_dim: int
    action_low: list[float]
    action_high: list[float]
    max_episode_steps: int | None


class ErrorInfo(TypedDict):
    """Serializable diagnostic information about an exception.

    :param type: exception class name.
    :param message: exception message.
    :param traceback: formatted traceback, including exception chaining and notes.
    """

    type: str
    message: str
    traceback: str


class CheckpointResult(TypedDict):
    """Result of a completed checkpoint saving attempt.

    :param global_step: confirmed environment step of the attempt.
    :param success: whether all checkpoint models were saved successfully.
    :param error: saving error, or None on success.
    """

    global_step: int
    success: bool
    error: ErrorInfo | None


class RunResult(TypedDict):
    """Local run snapshot with available training results and diagnostics.

    :param run_id: independent UUID4 identifier of the run.
    :param status: current run lifecycle status.
    :param created_at: UTC ISO 8601 registration timestamp.
    :param config: complete effective configuration snapshot.
    :param environment_metadata: actual environment characteristics.
    :param training_result: complete or partial result, or None if unavailable.
    :param error: primary execution error or interruption, if any.
    :param cleanup_error: environment close error, if any.
    :param checkpoint_results: history of completed checkpoint saving attempts.
    """

    run_id: str
    status: RunStatus
    created_at: str
    config: dict[str, Any]
    environment_metadata: EnvironmentMetadata
    training_result: "TrainingResult | None"
    error: ErrorInfo | None
    cleanup_error: ErrorInfo | None
    checkpoint_results: list[CheckpointResult]
