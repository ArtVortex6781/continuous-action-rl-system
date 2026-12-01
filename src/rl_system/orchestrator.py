"""Compose local RL runs, manage their lifecycle and export results."""

import json
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, TypedDict
from uuid import uuid4

import keras

from rl_system.agents.factory import make_agent
from rl_system.config import load_config
from rl_system.environment import make_environment
from rl_system.exceptions import (
    RunFinalizationError,
    TrainingError,
    TrainingInterruptedError,
)
from rl_system.training import Trainer, TrainingResult

__all__ = [
    "Orchestrator",
    "RunStatus",
    "EnvironmentMetadata",
    "ErrorInfo",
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
    """

    run_id: str
    status: RunStatus
    created_at: str
    config: dict[str, Any]
    environment_metadata: EnvironmentMetadata
    training_result: TrainingResult | None
    error: ErrorInfo | None
    cleanup_error: ErrorInfo | None


class Orchestrator:
    """Prepare, execute and finalize independent sequential local runs.

    Each invocation creates its own environment, agent, trainer and run directory.
    Concurrent invocations are not supported because seeding is process-global.

    :param runs_dir: root directory for local runs; relative paths use the CWD.
    """

    def __init__(self, *, runs_dir: str | Path = "runs") -> None:
        self._runs_dir = Path(runs_dir)

    @staticmethod
    def _build_error_info(exc: Exception | KeyboardInterrupt) -> ErrorInfo:
        """Serialize an exception without discarding its original traceback."""
        return {
            "type": type(exc).__name__,
            "message": str(exc),
            "traceback": "".join(traceback.format_exception(exc)),
        }

    @staticmethod
    def _write_run_result(path: Path, result: RunResult) -> None:
        """Replace a result file only after successful strict JSON serialization.

        :param path: destination in an existing run directory.
        :param result: current run snapshot.
        :raises OSError: if writing or replacing the result file fails.
        :raises ValueError: if the snapshot contains nonfinite numbers.
        """
        temp_path = path.with_suffix(path.suffix + ".tmp")
        try:
            with temp_path.open("w", encoding = "utf-8") as stream:
                json.dump(result, stream, ensure_ascii = False, indent = 2, allow_nan = False)
            temp_path.replace(path)
        except Exception as exc:
            try:
                temp_path.unlink(missing_ok = True)
            except Exception as cleanup_exc:
                exc.add_note(f"Temporary file cleanup also failed: {cleanup_exc!r}")
            raise

    def run(self, config_path: str | Path) -> Path:
        """Execute a local run and persist its available results.

        Preparation failures do not register a run. Once registered, an initial
        snapshot must be saved before training starts. The environment is closed
        before final export, and ordinary secondary failures do not replace a
        primary execution error.

        :param config_path: path to the user YAML configuration.
        :return: path to the final JSON result after successful training and finalization.
        :raises RunFinalizationError: if training succeeds but closing or exporting fails.
        :raises TrainingError: if training fails or is interrupted with a partial result.
        :raises KeyboardInterrupt: if execution is interrupted outside the trainer.
        Other preparation and execution exceptions propagate with their original causes.
        """
        env = None
        result: RunResult | None = None
        primary_error: Exception | KeyboardInterrupt | None = None
        cleanup_error: Exception | None = None
        export_error: Exception | None = None

        try:
            config = load_config(config_path)
            keras.utils.set_random_seed(config.training.seed)
            env, spec = make_environment(config.environment)
            agent, algorithm_params = make_agent(
                config.algorithm, spec, seed = config.training.seed,
            )
            trainer = Trainer(env, agent, config.training)

            effective_config = config.model_dump(mode = "json")
            effective_config["algorithm"]["params"] = algorithm_params
            environment_metadata: EnvironmentMetadata = {
                "observation_dim": spec.observation_dim,
                "action_dim": spec.action_dim,
                "action_low": spec.action_low.tolist(),
                "action_high": spec.action_high.tolist(),
                "max_episode_steps": getattr(env.spec, "max_episode_steps", None),
            }

            run_id = str(uuid4())
            run_dir = self._runs_dir / run_id
            result_path = run_dir / "training_result.json"
            run_dir.mkdir(parents = True, exist_ok = False)
            result = {
                "run_id": run_id,
                "status": "created",
                "created_at": datetime.now(timezone.utc).isoformat(),
                "config": effective_config,
                "environment_metadata": environment_metadata,
                "training_result": None,
                "error": None,
                "cleanup_error": None,
            }

            result["status"] = "running"
            self._write_run_result(result_path, result)
            result["training_result"] = trainer.train()
            result["status"] = "completed"

        except (Exception, KeyboardInterrupt) as exc:
            primary_error = exc
            if result is not None:
                if isinstance(exc, (TrainingInterruptedError, KeyboardInterrupt)):
                    result["status"] = "stopped"
                else:
                    result["status"] = "failed"
                if isinstance(exc, TrainingError):
                    result["training_result"] = exc.result

        finally:
            if env is not None:
                try:
                    env.close()
                except Exception as exc:
                    cleanup_error = exc

        if primary_error is not None and cleanup_error is not None:
            primary_error.add_note(f"Environment cleanup also failed: {cleanup_error!r}")

        # A failed preparation has no registered run and therefore no result file.
        if result is not None:
            if primary_error is not None:
                result["error"] = self._build_error_info(primary_error)
            if cleanup_error is not None:
                result["cleanup_error"] = self._build_error_info(cleanup_error)

            try:
                self._write_run_result(result_path, result)
            except Exception as exc:
                export_error = exc

            if primary_error is not None:
                if export_error is not None:
                    primary_error.add_note(f"Final result export also failed: {export_error!r}")
                else:
                    primary_error.add_note(f"Run result saved to: {result_path}")
            elif cleanup_error is not None or export_error is not None:
                first_error = cleanup_error if cleanup_error is not None else export_error
                finalization_error = RunFinalizationError(
                    f"Run finalization failed: {first_error}", result,
                )
                if cleanup_error is not None and export_error is not None:
                    finalization_error.add_note(f"Final result export also failed: {export_error!r}")
                if export_error is None:
                    finalization_error.add_note(f"Run result saved to: {result_path}")
                raise finalization_error from first_error

        if primary_error is not None:
            raise primary_error

        return result_path
