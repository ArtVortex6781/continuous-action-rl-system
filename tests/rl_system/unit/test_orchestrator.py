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
    agent = object()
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
    calls.attach_mock(storage.save_run_result, "save")
    snapshots: list[tuple[RunResult, bool]] = []
    failures = {}

    def save(result, *, overwrite = False):
        # Orchestrator mutates the same result dictionary between saves.
        # Capture its value at the boundary, rather than Mock's live reference.
        snapshots.append((deepcopy(result), overwrite))
        error = failures.get(overwrite)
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
    assert [(result["status"], overwrite) for result, overwrite in setup.snapshots] == [
        ("running", False), (status, True),
    ]
    names = [call[0] for call in setup.calls.mock_calls]
    expected = ["save"]
    if training_started:
        expected.append("trainer().train")
    expected.extend(["close", "save"])
    assert names[names.index("save"):] == expected
    setup.env.close.assert_called_once_with()
    result = setup.snapshots[-1][0]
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
        snapshot, overwrite = setup.snapshots[0]
        assert overwrite is False
        assert snapshot["status"] == "running"
        assert snapshot["training_result"] is None
        assert snapshot["error"] is None
        assert snapshot["cleanup_error"] is None
        setup.env.close.assert_not_called()
        return setup.training

    setup.train.side_effect = train
    path = setup.orchestrator.run(setup.config_path)
    saved_path, result = assert_finalization(setup, "completed")
    initial = setup.snapshots[0][0]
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
        "save", "trainer().train", "close", "save",
    ]
    setup.calls.load.assert_called_once_with(setup.config_path)
    setup.calls.seed.assert_called_once_with(42)
    setup.calls.environment.assert_called_once_with(setup.config.environment)
    setup.calls.agent.assert_called_once_with(setup.config.algorithm, setup.spec, seed = 42)
    setup.calls.trainer.assert_called_once_with(setup.env, setup.agent, setup.config.training)


def test_missing_environment_time_limit(setup):
    setup.env.spec = None
    setup.orchestrator.run(setup.config_path)
    _, result = assert_finalization(setup, "completed")
    assert result["environment_metadata"]["max_episode_steps"] is None


def test_sequential_runs_are_independent(setup):
    other_env = Mock()
    other_env.spec = None
    other_agent = object()
    other_trainer = Mock()
    other_trainer.train.return_value = setup.training
    setup.calls.environment.side_effect = [(setup.env, setup.spec), (other_env, setup.spec)]
    setup.calls.agent.side_effect = [(setup.agent, setup.params), (other_agent, setup.params)]
    setup.calls.trainer.side_effect = [setup.calls.trainer.return_value, other_trainer]
    first = setup.orchestrator.run(setup.config_path)
    second = setup.orchestrator.run(setup.config_path)
    assert first != second
    assert [(result["status"], overwrite) for result, overwrite in setup.snapshots] == [
        ("running", False), ("completed", True), ("running", False), ("completed", True),
    ]
    ids = [result["run_id"] for result, _ in setup.snapshots]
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
    setup.calls.save.assert_not_called()
    assert setup.env.close.call_count == int(owns_env)
    setup.train.assert_not_called()


def test_registration_failure(setup):
    error = StorageRunCreationError("registration failed")
    cause = OSError("directory creation failed")
    error.__cause__ = cause
    setup.failures[False] = error
    with pytest.raises(StorageRunCreationError) as caught:
        setup.orchestrator.run(setup.config_path)
    assert caught.value is error
    assert caught.value.__cause__ is cause
    assert [(result["status"], overwrite) for result, overwrite in setup.snapshots] == [
        ("running", False),
    ]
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
    setup.failures[False] = error
    if export_fails:
        setup.failures[True] = StorageJSONWriteError("final export failed")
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
    setup.failures[True] = export_error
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
    setup.failures[True] = StorageJSONWriteError("export failed") if export_fails else None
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
