"""Test local run composition, storage delegation and error precedence."""

from copy import deepcopy
from datetime import datetime, timedelta
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import UUID

import numpy as np
import pytest

from rl_system import orchestrator as module
from rl_system.config import RunConfig
from rl_system.environment import EnvironmentSpec
from rl_system.exceptions import (
    InvalidConfigError,
    RunFinalizationError,
    StorageCheckpointWriteError,
    StorageInitializationError,
    StorageJSONWriteError,
    StorageRunCreationError,
    TrainingError,
    TrainingInterruptedError,
)
from rl_system.orchestrator import Orchestrator
from rl_system.run import RunResult


@pytest.fixture
def setup(monkeypatch, tmp_path):
    config = RunConfig.model_validate({
        "environment": {"id": "Pendulum-v1", "kwargs": {"max_episode_steps": 2}},
        "algorithm": {"name": "td3", "params": {"example": [1, 2]}},
        "training": {
            "total_steps": 3, "seed": 42, "warmup_steps": 1,
            "learning_starts": 1, "train_frequency": 1, "gradient_steps": 1,
            "checkpoint_interval": 2,
            "progress": {
                "step_interval": 0, "episode_interval": 0, "episode_start": 1,
                "reward_window": 0, "show_update_count": False,
                "show_update_metrics": False, "show_metric_counts": False,
                "show_throughput": False,
            },
        },
    })
    spec = EnvironmentSpec(3, 1, np.array([-2], dtype = np.float32),
                           np.array([2], dtype = np.float32))
    env = Mock()
    env.spec = SimpleNamespace(max_episode_steps = 2)
    agent = Mock()
    agent.get_checkpoint_models.return_value = {"actor": object(), "critic_1": object()}
    params = {"example": [1.0, 2.0], "normalized": True}
    training = {
        "environment_steps": 3, "update_count": 1, "episode_count": 1,
        "duration_seconds": 1.0, "steps_per_second": 3.0,
        "updates_per_second": 1.0,
        "episode_metrics": [{"episode": 1, "global_step": 2,
                             "episode_reward": -2.0, "episode_length": 2,
                             "initial_observation": [1.0, 0.0, 0.5],
                             "terminated": False, "truncated": True}],
        "update_metrics": [{"global_step": 2, "update": 1,
                            "metrics": {"critic_1_loss": 0.5}}],
        "partial_episode": {"episode": 2, "global_step": 3,
                            "episode_reward": -1.0, "episode_length": 1,
                            "initial_observation": [0.0, 1.0, -0.5],
                            "terminated": False, "truncated": False},
    }
    runs = tmp_path / "runs"
    calls = Mock()
    calls.load.return_value = config
    calls.environment.return_value = (env, spec)
    calls.agent.return_value = (agent, params)
    calls.trainer.return_value.train.return_value = training
    calls.attach_mock(env.close, "close")
    storage = Mock(spec = module.LocalRunStorage)
    calls.storage.return_value = storage
    calls.attach_mock(storage.create_run, "create")
    calls.attach_mock(storage.save_run_result, "save")
    calls.attach_mock(storage.save_checkpoint, "checkpoint")
    calls.attach_mock(agent.get_checkpoint_models, "models")
    snapshots: list[RunResult] = []
    failures = {}

    def save(result):
        # Orchestrator mutates the same result dictionary between saves.
        # Capture its value at the boundary, rather than Mock's live reference.
        snapshots.append(deepcopy(result))
        error = failures.get("initial" if result["status"] == "running" else "final")
        if error is not None:
            raise error
        return runs / result["run_id"] / "training_result.json"

    calls.save.side_effect = save
    monkeypatch.setattr(module, "LocalRunStorage", calls.storage)
    monkeypatch.setattr(module, "load_config", calls.load)
    monkeypatch.setattr(module.keras.utils, "set_random_seed", calls.seed)
    monkeypatch.setattr(module, "make_environment", calls.environment)
    monkeypatch.setattr(module, "make_agent", calls.agent)
    monkeypatch.setattr(module, "Trainer", calls.trainer)
    orchestrator = Orchestrator(runs_dir = runs)
    calls.storage.assert_called_once_with(runs)
    return SimpleNamespace(
        config = config, spec = spec, env = env, agent = agent, params = params,
        training = training, calls = calls, train = calls.trainer.return_value.train,
        runs = runs, config_path = tmp_path / "config.yaml",
        orchestrator = orchestrator, snapshots = snapshots, failures = failures,
    )


def assert_saved_note(error, path):
    assert any("saved" in note.lower() and str(path) in note
               for note in getattr(error, "__notes__", []))


def assert_no_saved_note(error):
    assert not any("saved to" in note.lower()
                   for note in getattr(error, "__notes__", []))


def assert_finalization(setup, status, *, training_started = True):
    assert [result["status"] for result in setup.snapshots] == ["running", status]
    names = [call[0] for call in setup.calls.mock_calls
             if call[0] in ("create", "save", "trainer().train", "close")]
    expected = ["create", "save"]
    if training_started:
        expected.append("trainer().train")
    expected.extend(["close", "save"])
    assert names == expected
    setup.calls.create.assert_called_once_with(setup.snapshots[0]["run_id"])
    setup.env.close.assert_called_once_with()
    result = setup.snapshots[-1]
    return setup.runs / result["run_id"] / "training_result.json", result


def test_storage_initialization_failure(monkeypatch, tmp_path):
    error = StorageInitializationError("root initialization failed")
    storage = Mock(side_effect = error)
    monkeypatch.setattr(module, "LocalRunStorage", storage)
    with pytest.raises(StorageInitializationError) as caught:
        Orchestrator(runs_dir = tmp_path / "runs")
    assert caught.value is error
    storage.assert_called_once_with(tmp_path / "runs")


def test_successful_run(setup):
    before = setup.config.model_dump(mode = "json")

    def train():
        assert len(setup.snapshots) == 1
        snapshot = setup.snapshots[0]
        assert snapshot["checkpoint_results"] == []
        assert snapshot["status"] == "running"
        assert snapshot["training_result"] is None
        assert snapshot["error"] is None
        assert snapshot["cleanup_error"] is None
        setup.env.close.assert_not_called()
        return setup.training

    setup.train.side_effect = train
    path = setup.orchestrator.run(setup.config_path)
    saved_path, result = assert_finalization(setup, "completed")
    initial = setup.snapshots[0]
    assert path == saved_path
    assert UUID(result["run_id"]).version == 4
    assert path.parent.name == result["run_id"]
    assert datetime.fromisoformat(result["created_at"]).utcoffset() == timedelta(0)
    assert result["training_result"] == setup.training
    assert result["error"] is None
    assert result["cleanup_error"] is None
    expected = setup.config.model_dump(mode = "json")
    expected["algorithm"]["params"] = setup.params
    assert result["config"] == expected
    assert setup.config.model_dump(mode = "json") == before
    assert result["environment_metadata"] == {
        "observation_dim": 3, "action_dim": 1, "action_low": [-2.0],
        "action_high": [2.0], "max_episode_steps": 2,
    }
    for key in ("run_id", "created_at", "config", "environment_metadata"):
        assert result[key] == initial[key]
    assert [call[0] for call in setup.calls.mock_calls] == [
        "storage", "load", "seed", "environment", "agent", "trainer",
        "create", "save", "trainer().train", "close", "save",
    ]
    setup.calls.load.assert_called_once_with(setup.config_path)
    setup.calls.seed.assert_called_once_with(42)
    setup.calls.environment.assert_called_once_with(setup.config.environment)
    setup.calls.agent.assert_called_once_with(setup.config.algorithm, setup.spec, seed = 42)
    callback = setup.calls.trainer.call_args.kwargs["checkpoint_callback"]
    assert callable(callback)
    setup.calls.trainer.assert_called_once_with(
        setup.env, setup.agent, setup.config.training, checkpoint_callback = callback,
    )
    assert result["checkpoint_results"] == []


def test_missing_environment_time_limit(setup):
    setup.env.spec = None
    setup.orchestrator.run(setup.config_path)
    _, result = assert_finalization(setup, "completed")
    assert result["environment_metadata"]["max_episode_steps"] is None


def test_sequential_runs_are_independent(setup):
    other_env = Mock()
    other_env.spec = None
    other_agent = Mock()
    other_agent.get_checkpoint_models.return_value = {"actor": object(), "critic_1": object()}
    other_trainer = Mock()
    other_trainer.train.side_effect = lambda: _train_with_checkpoints(setup, [3])
    setup.train.side_effect = lambda: _train_with_checkpoints(setup, [2, 3])
    setup.calls.environment.side_effect = [(setup.env, setup.spec), (other_env, setup.spec)]
    setup.calls.agent.side_effect = [(setup.agent, setup.params), (other_agent, setup.params)]
    setup.calls.trainer.side_effect = [setup.calls.trainer.return_value, other_trainer]
    first = setup.orchestrator.run(setup.config_path)
    second = setup.orchestrator.run(setup.config_path)
    assert first != second
    assert [result["status"] for result in setup.snapshots] == [
        "running", "completed", "running", "completed",
    ]
    ids = [result["run_id"] for result in setup.snapshots]
    assert [result["checkpoint_results"] for result in setup.snapshots] == [
        [], [_checkpoint_success(2), _checkpoint_success(3)], [], [_checkpoint_success(3)],
    ]
    assert [call.args[:2] for call in setup.calls.checkpoint.call_args_list] == [
        (ids[0], 2), (ids[0], 3), (ids[2], 3),
    ]
    assert ids[0] == ids[1] == first.parent.name
    assert ids[2] == ids[3] == second.parent.name
    assert ids[0] != ids[2]
    assert setup.calls.storage.call_count == 1
    assert setup.calls.seed.call_count == 2
    setup.env.close.assert_called_once_with()
    other_env.close.assert_called_once_with()
    setup.train.assert_called_once_with()
    other_trainer.train.assert_called_once_with()
    assert setup.calls.trainer.call_args.args[:2] == (other_env, other_agent)


@pytest.mark.parametrize("stage,owns_env", [
    ("load", False), ("seed", False), ("environment", False),
    ("agent", True), ("trainer", True),
])
def test_preparation_failure(setup, stage, owns_env):
    error = InvalidConfigError("preparation failed") if stage == "load" else RuntimeError(stage)
    getattr(setup.calls, stage).side_effect = error
    with pytest.raises(type(error)) as caught:
        setup.orchestrator.run(setup.config_path)
    assert caught.value is error
    setup.calls.create.assert_not_called()
    setup.calls.save.assert_not_called()
    assert setup.env.close.call_count == int(owns_env)
    setup.train.assert_not_called()


def test_registration_failure(setup):
    error = StorageRunCreationError("registration failed")
    cause = OSError("directory creation failed")
    error.__cause__ = cause
    setup.calls.create.side_effect = error
    with pytest.raises(StorageRunCreationError) as caught:
        setup.orchestrator.run(setup.config_path)
    assert caught.value is error
    assert caught.value.__cause__ is cause
    assert setup.snapshots == []
    setup.calls.create.assert_called_once()
    setup.calls.save.assert_not_called()
    setup.calls.checkpoint.assert_not_called()
    setup.env.close.assert_called_once_with()
    setup.train.assert_not_called()
    assert_no_saved_note(error)


def test_preparation_error_has_priority_over_close(setup):
    error = RuntimeError("agent failed")
    setup.calls.agent.side_effect = error
    setup.env.close.side_effect = OSError("close failed")
    with pytest.raises(RuntimeError) as caught:
        setup.orchestrator.run(setup.config_path)
    assert caught.value is error
    assert any("close failed" in note for note in error.__notes__)
    setup.calls.save.assert_not_called()
    setup.env.close.assert_called_once_with()


@pytest.mark.parametrize("close_fails,export_fails", [
    (False, False), (True, False), (False, True), (True, True),
])
def test_initial_write_failure(setup, close_fails, export_fails):
    error = StorageJSONWriteError("initial export failed")
    cause = OSError("initial write cause")
    error.__cause__ = cause
    setup.failures["initial"] = error
    if export_fails:
        setup.failures["final"] = StorageJSONWriteError("final export failed")
    if close_fails:
        setup.env.close.side_effect = OSError("close failed")
    with pytest.raises(StorageJSONWriteError) as caught:
        setup.orchestrator.run(setup.config_path)
    assert caught.value is error
    assert error.__cause__ is cause
    setup.train.assert_not_called()
    path, result = assert_finalization(setup, "failed", training_started = False)
    assert result["training_result"] is None
    assert result["error"]["type"] == "StorageJSONWriteError"
    assert result["error"]["message"] == "initial export failed"
    assert "initial write cause" in result["error"]["traceback"]
    if close_fails:
        assert result["cleanup_error"]["message"] == "close failed"
        assert any("close failed" in note for note in error.__notes__)
    else:
        assert result["cleanup_error"] is None
    if export_fails:
        assert any("final export failed" in note for note in error.__notes__)
        assert_no_saved_note(error)
    else:
        assert_saved_note(error, path)


@pytest.mark.parametrize("error_type,status,partial", [
    (TrainingError, "failed", True),
    (TrainingInterruptedError, "stopped", True),
    (RuntimeError, "failed", False),
    (KeyboardInterrupt, "stopped", False),
])
def test_training_failure(setup, error_type, status, partial):
    def train():
        try:
            raise ValueError("original cause")
        except ValueError as cause:
            error = error_type("training failed", setup.training) if partial else error_type("training failed")
            raise error from cause

    setup.train.side_effect = train
    with pytest.raises(error_type) as caught:
        setup.orchestrator.run(setup.config_path)
    path, result = assert_finalization(setup, status)
    assert result["training_result"] == (setup.training if partial else None)
    assert result["cleanup_error"] is None
    assert result["error"]["type"] == error_type.__name__
    assert result["error"]["message"] == "training failed"
    assert "original cause" in result["error"]["traceback"]
    assert isinstance(caught.value.__cause__, ValueError)
    if partial:
        assert caught.value.result is setup.training
    assert_saved_note(caught.value, path)


@pytest.mark.parametrize("close_fails,export_fails", [(True, False), (False, True), (True, True)])
def test_success_with_finalization_failure(setup, close_fails, export_fails):
    close_error = OSError("close failed") if close_fails else None
    export_error = StorageJSONWriteError("final export failed") if export_fails else None
    setup.env.close.side_effect = close_error
    setup.failures["final"] = export_error
    with pytest.raises(RunFinalizationError) as caught:
        setup.orchestrator.run(setup.config_path)
    error = caught.value
    assert error.__cause__ is (close_error if close_fails else export_error)
    assert error.result["status"] == "completed"
    assert error.result["training_result"] is setup.training
    assert error.result["error"] is None
    path, result = assert_finalization(setup, "completed")
    assert result == error.result
    if close_fails:
        assert error.result["cleanup_error"]["message"] == "close failed"
    else:
        assert error.result["cleanup_error"] is None
    if export_fails:
        assert_no_saved_note(error)
    else:
        assert_saved_note(error, path)
    if close_fails and export_fails:
        assert any("final export failed" in note for note in error.__notes__)


@pytest.mark.parametrize("error_type,close_fails,export_fails", [
    (TrainingError, True, False), (TrainingError, False, True),
    (TrainingInterruptedError, True, False), (TrainingError, True, True),
    (TrainingInterruptedError, False, True), (TrainingInterruptedError, True, True),
])
def test_primary_training_error_has_priority(setup, error_type, close_fails, export_fails):
    primary = error_type("primary training error", setup.training)
    cause = ValueError("original cause")
    primary.__cause__ = cause
    setup.train.side_effect = primary
    setup.env.close.side_effect = OSError("close failed") if close_fails else None
    setup.failures["final"] = StorageJSONWriteError("export failed") if export_fails else None
    with pytest.raises(error_type) as caught:
        setup.orchestrator.run(setup.config_path)
    assert caught.value is primary
    assert primary.__cause__ is cause
    assert primary.result is setup.training
    notes = "\n".join(primary.__notes__)
    assert ("close failed" in notes) == close_fails
    assert ("export failed" in notes) == export_fails
    status = "stopped" if error_type is TrainingInterruptedError else "failed"
    path, result = assert_finalization(setup, status)
    assert result["training_result"] == setup.training
    assert result["error"]["message"] == str(primary)
    if close_fails:
        assert result["cleanup_error"]["message"] == "close failed"
    else:
        assert result["cleanup_error"] is None
    if export_fails:
        assert_no_saved_note(primary)
    else:
        assert_saved_note(primary, path)


# Checkpoint lifecycle (subphase 2.2).


def _checkpoint_success(step):
    return {"global_step": step, "success": True, "error": None}


def _train_with_checkpoints(setup, steps):
    callback = setup.calls.trainer.call_args.kwargs["checkpoint_callback"]
    for step in steps:
        callback(step)
    return setup.training


@pytest.mark.parametrize("failed_step", [None, 2, 3])
def test_checkpoint_history_and_expected_failure(setup, capsys, failed_step):
    first_models = {"actor": object(), "critic_1": object()}
    final_models = {"actor": object(), "critic_1": object()}
    setup.agent.get_checkpoint_models.side_effect = [first_models, final_models]
    error = StorageCheckpointWriteError("checkpoint write failed")
    error.__cause__ = OSError("disk write failed")

    def save_checkpoint(run_id, step, models):
        if step == failed_step:
            raise error
        return setup.runs / run_id / "checkpoints" / str(step)

    setup.calls.checkpoint.side_effect = save_checkpoint
    setup.train.side_effect = lambda: _train_with_checkpoints(setup, [2, 3])

    path = setup.orchestrator.run(setup.config_path)

    saved_path, result = assert_finalization(setup, "completed")
    assert path == saved_path
    assert result["training_result"] == setup.training
    assert result["error"] is None
    assert result["cleanup_error"] is None
    assert setup.snapshots[0]["checkpoint_results"] == []
    history = result["checkpoint_results"]
    assert [entry["global_step"] for entry in history] == [2, 3]
    assert setup.agent.get_checkpoint_models.call_count == 2
    calls = setup.calls.checkpoint.call_args_list
    assert len(calls) == 2
    for call, step, models in zip(calls, [2, 3], [first_models, final_models], strict = True):
        assert call.args[:2] == (result["run_id"], step)
        assert call.args[2] is models
    for step, entry in zip([2, 3], history, strict = True):
        if step == failed_step:
            assert entry["success"] is False
            assert entry["error"]["type"] == "StorageCheckpointWriteError"
            assert entry["error"]["message"] == str(error)
            assert "disk write failed" in entry["error"]["traceback"]
        else:
            assert entry == _checkpoint_success(step)
    stderr = capsys.readouterr().err
    if failed_step is None:
        assert stderr == ""
    else:
        assert result["run_id"] in stderr
        assert f"step {failed_step}" in stderr
        assert str(error) in stderr


@pytest.mark.parametrize("source,error_type,wrapper,status", [
    ("checkpoint", RuntimeError, TrainingError, "failed"),
    ("checkpoint", KeyboardInterrupt, TrainingInterruptedError, "stopped"),
    ("models", StorageCheckpointWriteError, TrainingError, "failed"),
])
def test_unexpected_callback_error_preserves_history(setup, source, error_type, wrapper, status):
    cause = error_type("callback failed unexpectedly")
    models = setup.agent.get_checkpoint_models.return_value
    if source == "models":
        setup.agent.get_checkpoint_models.side_effect = [models, cause]
    else:
        setup.calls.checkpoint.side_effect = [None, cause]

    def train():
        # Simulate the real Trainer's public error contract, not its internals.
        try:
            _train_with_checkpoints(setup, [2, 3])
        except (Exception, KeyboardInterrupt) as exc:
            raise wrapper("training callback failed", setup.training) from exc
        pytest.fail("unexpected callback failure was swallowed")

    setup.train.side_effect = train
    with pytest.raises(wrapper) as caught:
        setup.orchestrator.run(setup.config_path)

    assert type(caught.value) is wrapper
    assert caught.value.__cause__ is cause
    _, result = assert_finalization(setup, status)
    assert result["training_result"] == setup.training
    assert result["checkpoint_results"] == [_checkpoint_success(2)]
    assert result["error"]["type"] == wrapper.__name__
    assert str(cause) in result["error"]["traceback"]
    assert setup.calls.checkpoint.call_count == (1 if source == "models" else 2)


def test_training_interruption_after_checkpoint_preserves_history(setup):
    error = TrainingInterruptedError("training interrupted", setup.training)

    def train():
        _train_with_checkpoints(setup, [2])
        raise error

    setup.train.side_effect = train
    with pytest.raises(TrainingInterruptedError) as caught:
        setup.orchestrator.run(setup.config_path)

    assert caught.value is error
    _, result = assert_finalization(setup, "stopped")
    assert result["checkpoint_results"] == [_checkpoint_success(2)]
    setup.calls.checkpoint.assert_called_once()
