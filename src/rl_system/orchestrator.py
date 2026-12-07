"""Compose local RL runs and coordinate their lifecycle and finalization."""

import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import keras

from rl_system.agents.factory import make_agent
from rl_system.config import load_config
from rl_system.environment import make_environment
from rl_system.exceptions import (
    RunFinalizationError,
    StorageCheckpointWriteError,
    TrainingError,
    TrainingInterruptedError,
)
from rl_system.run import CheckpointResult, EnvironmentMetadata, ErrorInfo, RunResult
from rl_system.storage import LocalRunStorage
from rl_system.training import Trainer

__all__ = ["Orchestrator"]


class Orchestrator:
    """Prepare, execute and finalize independent sequential local runs.

    Each invocation creates its own environment, agent, trainer and run directory.
    Concurrent invocations are not supported because seeding is process-global.

    :param runs_dir: root directory for local runs; relative paths use the CWD
        at construction.
    :raises StorageInitializationError: if the storage root cannot be initialized.
    """

    def __init__(self, *, runs_dir: str | Path = "runs") -> None:
        self._storage = LocalRunStorage(runs_dir)

    @staticmethod
    def _build_error_info(exc: Exception | KeyboardInterrupt) -> ErrorInfo:
        """Serialize an exception without discarding its original traceback."""
        return {
            "type": type(exc).__name__,
            "message": str(exc),
            "traceback": "".join(traceback.format_exception(exc)),
        }

    def run(self, config_path: str | Path) -> Path:
        """Execute a local run and persist its available results.

        Preparation failures do not register a run. Once registered, an initial
        snapshot must be saved before training starts. The environment is closed
        before final export, and ordinary secondary failures do not replace a
        primary execution error. Expected checkpoint write failures are recorded
        without stopping training.

        :param config_path: path to the user YAML configuration.
        :return: absolute path to the final JSON result after successful training
            and finalization.
        :raises RunFinalizationError: if training succeeds but closing or exporting fails.
        :raises TrainingError: if training fails or is interrupted with a partial result.
        :raises StorageCreationError: if a new run directory cannot be registered.
        :raises StorageWriteError: if the initial result cannot be saved after registration.
        :raises KeyboardInterrupt: if execution is interrupted outside the trainer.
        Other preparation and execution exceptions propagate with their original causes.
        """
        env = None
        result: RunResult | None = None
        registered = False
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
            created_at = datetime.now(timezone.utc).isoformat()
            checkpoint_results: list[CheckpointResult] = []

            def _save_checkpoint(global_step: int) -> None:
                models = agent.get_checkpoint_models()
                try:
                    self._storage.save_checkpoint(run_id, global_step, models)
                except StorageCheckpointWriteError as exc:
                    checkpoint_results.append({
                        "global_step": global_step,
                        "success": False,
                        "error": self._build_error_info(exc),
                    })
                    print(
                        f"Checkpoint saving failed for run {run_id} at step {global_step}: {exc}",
                        file = sys.stderr,
                        flush = True,
                    )
                else:
                    checkpoint_results.append({
                        "global_step": global_step,
                        "success": True,
                        "error": None,
                    })

            trainer = Trainer(
                env, agent, config.training, checkpoint_callback = _save_checkpoint,
            )

            self._storage.create_run(run_id)
            registered = True
            result = {
                "run_id": run_id,
                "status": "running",
                "created_at": created_at,
                "config": effective_config,
                "environment_metadata": environment_metadata,
                "training_result": None,
                "error": None,
                "cleanup_error": None,
                "checkpoint_results": checkpoint_results,
            }

            self._storage.save_run_result(result)

            result["training_result"] = trainer.train()
            result["status"] = "completed"

        except (Exception, KeyboardInterrupt) as exc:
            primary_error = exc
            if registered and result is not None:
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

        # Only a known registration permits final export into an existing directory.
        if registered and result is not None:
            if primary_error is not None:
                result["error"] = self._build_error_info(primary_error)
            if cleanup_error is not None:
                result["cleanup_error"] = self._build_error_info(cleanup_error)

            try:
                result_path = self._storage.save_run_result(result)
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
