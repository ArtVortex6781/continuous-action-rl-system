"""Test local run composition, persistence and error precedence."""

import json
from datetime import datetime, timedelta
from pathlib import Path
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
    TrainingError,
    TrainingInterruptedError,
)
from rl_system.orchestrator import Orchestrator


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
                             "terminated": False, "truncated": True}],
        "update_metrics": [{"global_step": 2, "update": 1,
                            "metrics": {"critic_1_loss": 0.5}}],
        "partial_episode": {"episode": 2, "global_step": 3,
                            "episode_reward": -1.0, "episode_length": 1,
                            "terminated": False, "truncated": False},
    }
    calls = Mock()
    calls.load.return_value = config
    calls.environment.return_value = (env, spec)
    calls.agent.return_value = (agent, params)
    calls.trainer.return_value.train.return_value = training
    calls.attach_mock(env.close, "close")
    monkeypatch.setattr(module, "load_config", calls.load)
    monkeypatch.setattr(module.keras.utils, "set_random_seed", calls.seed)
    monkeypatch.setattr(module, "make_environment", calls.environment)
    monkeypatch.setattr(module, "make_agent", calls.agent)
    monkeypatch.setattr(module, "Trainer", calls.trainer)
    return SimpleNamespace(
        config = config, spec = spec, env = env, agent = agent, params = params,
        training = training, calls = calls, train = calls.trainer.return_value.train,
        runs = tmp_path / "runs", config_path = tmp_path / "config.yaml",
        orchestrator = Orchestrator(runs_dir = tmp_path / "runs"),
    )


def read_result(setup):
    paths = list(setup.runs.glob("*/training_result.json"))
    assert len(paths) == 1
    return paths[0], json.loads(paths[0].read_text(encoding = "utf-8"))


def assert_saved_note(error, path):
    assert any("saved" in note.lower() and str(path) in note
               for note in getattr(error, "__notes__", []))


def intercept_writes(monkeypatch, *, first = None, final = None):
    original = Orchestrator._write_run_result
    statuses = []

    def write(path, result):
        statuses.append(result["status"])
        error = first if len(statuses) == 1 else final
        if error is not None:
            raise error
        original(path, result)

    monkeypatch.setattr(Orchestrator, "_write_run_result", staticmethod(write))
    return statuses


def test_successful_run(setup):
    before = setup.config.model_dump(mode = "json")
    initial = {}

    def train():
        path, snapshot = read_result(setup)
        initial.update(snapshot)
        assert snapshot["status"] == "running"
        assert snapshot["training_result"] is None
        assert snapshot["error"] is None
        assert snapshot["cleanup_error"] is None
        setup.env.close.assert_not_called()
        return setup.training

    setup.train.side_effect = train
    path = setup.orchestrator.run(setup.config_path)
    saved_path, result = read_result(setup)
    assert path == saved_path
    assert path.parent.parent == setup.runs
    assert UUID(result["run_id"]).version == 4
    assert path.parent.name == result["run_id"]
    assert datetime.fromisoformat(result["created_at"]).utcoffset() == timedelta(0)
    assert result["status"] == "completed"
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
        "load", "seed", "environment", "agent", "trainer", "trainer().train", "close",
    ]
    setup.calls.load.assert_called_once_with(setup.config_path)
    setup.calls.seed.assert_called_once_with(42)
    setup.calls.environment.assert_called_once_with(setup.config.environment)
    setup.calls.agent.assert_called_once_with(setup.config.algorithm, setup.spec, seed = 42)
    setup.calls.trainer.assert_called_once_with(setup.env, setup.agent, setup.config.training)
    assert not path.with_suffix(".json.tmp").exists()


def test_missing_environment_time_limit(setup):
    setup.env.spec = None
    setup.orchestrator.run(setup.config_path)
    assert read_result(setup)[1]["environment_metadata"]["max_episode_steps"] is None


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
    assert first.is_file() and second.is_file()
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
    assert not setup.runs.exists()
    assert setup.env.close.call_count == int(owns_env)
    setup.train.assert_not_called()


def test_registration_failure(setup):
    # A file at the root prevents creation of the run directory.
    setup.runs.write_text("occupied", encoding = "utf-8")
    with pytest.raises(OSError):
        setup.orchestrator.run(setup.config_path)
    assert setup.runs.read_text(encoding = "utf-8") == "occupied"
    setup.env.close.assert_called_once_with()
    setup.train.assert_not_called()


def test_preparation_error_has_priority_over_close(setup):
    error = RuntimeError("agent failed")
    setup.calls.agent.side_effect = error
    setup.env.close.side_effect = OSError("close failed")
    with pytest.raises(RuntimeError) as caught:
        setup.orchestrator.run(setup.config_path)
    assert caught.value is error
    assert any("close failed" in note for note in error.__notes__)
    assert not setup.runs.exists()
    setup.env.close.assert_called_once_with()


@pytest.mark.parametrize("error_type,status", [(OSError, "failed"), (KeyboardInterrupt, "stopped")])
def test_initial_write_failure(setup, monkeypatch, error_type, status):
    error = error_type("initial export failed")
    statuses = intercept_writes(monkeypatch, first = error)
    with pytest.raises(error_type) as caught:
        setup.orchestrator.run(setup.config_path)
    assert caught.value is error
    setup.train.assert_not_called()
    setup.env.close.assert_called_once_with()
    path, result = read_result(setup)
    assert statuses == ["running", status]
    assert result["status"] == status
    assert result["training_result"] is None
    assert result["error"]["type"] == error_type.__name__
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
    path, result = read_result(setup)
    assert result["status"] == status
    assert result["training_result"] == (setup.training if partial else None)
    assert result["cleanup_error"] is None
    assert result["error"]["type"] == error_type.__name__
    assert result["error"]["message"] == "training failed"
    assert "original cause" in result["error"]["traceback"]
    assert isinstance(caught.value.__cause__, ValueError)
    if partial:
        assert caught.value.result is setup.training
    assert_saved_note(caught.value, path)
    setup.env.close.assert_called_once_with()


@pytest.mark.parametrize("close_fails,export_fails", [(True, False), (False, True), (True, True)])
def test_success_with_finalization_failure(setup, monkeypatch, close_fails, export_fails):
    close_error = OSError("close failed") if close_fails else None
    export_error = OSError("final export failed") if export_fails else None
    setup.env.close.side_effect = close_error
    statuses = intercept_writes(monkeypatch, final = export_error)
    with pytest.raises(RunFinalizationError) as caught:
        setup.orchestrator.run(setup.config_path)
    error = caught.value
    assert error.__cause__ is (close_error if close_fails else export_error)
    assert error.result["status"] == "completed"
    assert error.result["training_result"] is setup.training
    assert error.result["error"] is None
    assert statuses == ["running", "completed"]
    setup.env.close.assert_called_once_with()
    path, saved = read_result(setup)
    assert saved["status"] == ("running" if export_fails else "completed")
    if close_fails:
        assert error.result["cleanup_error"]["message"] == "close failed"
    else:
        assert error.result["cleanup_error"] is None
    if not export_fails:
        assert saved == error.result
        assert_saved_note(error, path)
    else:
        assert not any("saved to" in note for note in getattr(error, "__notes__", []))
    if close_fails and export_fails:
        assert any("final export failed" in note for note in error.__notes__)


@pytest.mark.parametrize("error_type,close_fails,export_fails", [
    (TrainingError, True, False), (TrainingError, False, True),
    (TrainingInterruptedError, True, False), (TrainingError, True, True),
])
def test_primary_training_error_has_priority(setup, monkeypatch, error_type, close_fails, export_fails):
    primary = error_type("primary training error", setup.training)
    cause = ValueError("original cause")
    primary.__cause__ = cause
    setup.train.side_effect = primary
    setup.env.close.side_effect = OSError("close failed") if close_fails else None
    statuses = intercept_writes(monkeypatch, final = OSError("export failed") if export_fails else None)
    with pytest.raises(error_type) as caught:
        setup.orchestrator.run(setup.config_path)
    assert caught.value is primary
    assert primary.__cause__ is cause
    assert primary.result is setup.training
    notes = "\n".join(primary.__notes__)
    assert ("close failed" in notes) == close_fails
    assert ("export failed" in notes) == export_fails
    status = "stopped" if error_type is TrainingInterruptedError else "failed"
    assert statuses == ["running", status]
    path, result = read_result(setup)
    setup.env.close.assert_called_once_with()
    if export_fails:
        assert result["status"] == "running"
        assert "saved to" not in notes
    else:
        assert result["status"] == status
        assert result["training_result"] == setup.training
        assert result["error"]["message"] == str(primary)
        assert result["cleanup_error"]["message"] == "close failed"
        assert_saved_note(primary, path)


@pytest.mark.parametrize("failure", ["serialization", "replace"])
def test_failed_final_write_preserves_initial_snapshot(setup, monkeypatch, failure):
    initial_bytes = None
    path = None

    def train():
        nonlocal initial_bytes, path
        path, _ = read_result(setup)
        initial_bytes = path.read_bytes()
        if failure == "serialization":
            setup.training["update_metrics"][0]["metrics"]["critic_1_loss"] = float("nan")
        return setup.training

    setup.train.side_effect = train
    if failure == "replace":
        original = Path.replace

        def replace(source, target):
            if initial_bytes is not None:
                raise OSError("replacement failed")
            return original(source, target)

        monkeypatch.setattr(Path, "replace", replace)
    with pytest.raises(RunFinalizationError) as caught:
        setup.orchestrator.run(setup.config_path)
    assert isinstance(caught.value.__cause__, ValueError if failure == "serialization" else OSError)
    assert caught.value.result["status"] == "completed"
    assert path.read_bytes() == initial_bytes
    assert not path.with_suffix(".json.tmp").exists()
    setup.env.close.assert_called_once_with()
