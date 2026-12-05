"""Tests for the public contracts of local run storage."""

import json
from copy import deepcopy
from pathlib import Path
from uuid import uuid1, uuid4

import pytest

from rl_system.exceptions import (
    StorageInitializationError,
    StorageInvalidRunIdError,
    StorageJSONReadError,
    StorageJSONWriteError,
    StorageRunCreationError,
)
from rl_system.run import RunResult
from rl_system.storage import LocalRunStorage


@pytest.fixture
def result() -> RunResult:
    return {
        "run_id": str(uuid4()),
        "status": "running",
        "created_at": "2026-12-05T12:00:00+00:00",
        "config": {"environment": {"id": "Pendulum-v1", "kwargs": {}},
                   "training": {"seed": 42}},
        "environment_metadata": {
            "observation_dim": 3, "action_dim": 1,
            "action_low": [-2.0], "action_high": [2.0],
            "max_episode_steps": 200,
        },
        "training_result": None,
        "error": None,
        "cleanup_error": None,
    }


@pytest.fixture
def completed_result(result: RunResult) -> RunResult:
    completed = deepcopy(result)
    completed["status"] = "completed"
    completed["training_result"] = {
        "environment_steps": 200,
        "update_count": 1,
        "episode_count": 1,
        "duration_seconds": 2.0,
        "steps_per_second": 100.0,
        "updates_per_second": 0.5,
        "episode_metrics": [{
            "episode": 1, "global_step": 200, "episode_reward": -120.5,
            "episode_length": 200, "terminated": False, "truncated": True,
        }],
        "update_metrics": [{
            "global_step": 200, "update": 1,
            "metrics": {"critic_1_loss": 0.5, "critic_2_loss": 0.4},
        }],
        "partial_episode": None,
    }
    return completed


@pytest.mark.parametrize("nested", [False, True])
def test_initialization_creates_root(tmp_path, nested):
    root = tmp_path / "runs"
    if nested:
        root = root / "nested"
    LocalRunStorage(root)
    assert root.is_dir()
    assert not list(root.iterdir())


def test_initialization_preserves_existing_root(tmp_path):
    existing = tmp_path / "existing.txt"
    existing.write_text("keep", encoding = "utf-8")
    LocalRunStorage(tmp_path)
    assert existing.read_text(encoding = "utf-8") == "keep"


def test_initialization_rejects_file_as_root(tmp_path):
    root = tmp_path / "runs"
    root.write_text("keep", encoding = "utf-8")
    with pytest.raises(StorageInitializationError) as caught:
        LocalRunStorage(root)
    assert isinstance(caught.value.__cause__, OSError)
    assert root.read_text(encoding = "utf-8") == "keep"


def test_relative_root_is_fixed_at_initialization(tmp_path, monkeypatch, result):
    monkeypatch.chdir(tmp_path)
    storage = LocalRunStorage("runs")
    other = tmp_path / "other"
    other.mkdir()
    monkeypatch.chdir(other)
    path = storage.save_run_result(result)
    assert path == tmp_path / "runs" / result["run_id"] / "training_result.json"
    assert path.is_absolute()
    assert storage.load_run_result(result["run_id"]) == result
    assert not (other / "runs").exists()


@pytest.mark.parametrize("state,overwrite,error", [
    ("absent", False, None),
    ("absent", True, StorageJSONWriteError),
    ("directory", False, StorageRunCreationError),
    ("directory", True, None),
    ("file", False, StorageRunCreationError),
    ("file", True, None),
])
def test_save_modes(tmp_path, result, completed_result, state, overwrite, error):
    storage = LocalRunStorage(tmp_path)
    run_dir = tmp_path / result["run_id"]
    path = run_dir / "training_result.json"
    if state == "directory":
        run_dir.mkdir()
    elif state == "file":
        storage.save_run_result(result)
    previous = path.read_bytes() if state == "file" else None

    if error is None:
        saved = storage.save_run_result(completed_result, overwrite = overwrite)
        assert saved == path
        assert saved.is_absolute()
        assert json.loads(path.read_text(encoding = "utf-8")) == completed_result
        assert set(run_dir.iterdir()) == {path}
    else:
        with pytest.raises(error) as caught:
            storage.save_run_result(completed_result, overwrite = overwrite)
        assert isinstance(caught.value.__cause__, OSError)
        if state == "file":
            assert path.read_bytes() == previous
            assert set(run_dir.iterdir()) == {path}
        elif state == "directory":
            assert not list(run_dir.iterdir())
        else:
            assert not run_dir.exists()


def test_independent_load_round_trip(tmp_path, completed_result):
    LocalRunStorage(tmp_path).save_run_result(completed_result)
    assert LocalRunStorage(tmp_path).load_run_result(completed_result["run_id"]) == completed_result


def test_creation_failure_does_not_attempt_write(tmp_path, monkeypatch, result):
    storage = LocalRunStorage(tmp_path)
    run_dir = tmp_path / result["run_id"]
    failure = PermissionError("creation denied")
    original_mkdir = Path.mkdir
    original_open = Path.open

    def mkdir(path, *args, **kwargs):
        if path == run_dir:
            raise failure
        return original_mkdir(path, *args, **kwargs)

    def open_file(path, *args, **kwargs):
        if path.parent == run_dir:
            pytest.fail("Writing attempted after failed registration")
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "mkdir", mkdir)
    monkeypatch.setattr(Path, "open", open_file)
    with pytest.raises(StorageRunCreationError) as caught:
        storage.save_run_result(result)
    assert caught.value.__cause__ is failure
    assert not run_dir.exists()


def test_initial_write_failure_preserves_registration(tmp_path, result):
    storage = LocalRunStorage(tmp_path)
    invalid = deepcopy(result)
    invalid["config"]["invalid"] = float("nan")
    with pytest.raises(StorageJSONWriteError) as caught:
        storage.save_run_result(invalid)
    assert isinstance(caught.value.__cause__, ValueError)
    run_dir = tmp_path / result["run_id"]
    assert run_dir.is_dir()
    assert not list(run_dir.iterdir())

    failed = deepcopy(result)
    failed["status"] = "failed"
    failed["error"] = {"type": "StorageJSONWriteError", "message": "Ошибка записи", "traceback": "trace"}
    path = storage.save_run_result(failed, overwrite = True)
    assert storage.load_run_result(result["run_id"]) == failed
    assert "Ошибка записи" in path.read_text(encoding = "utf-8")


@pytest.mark.parametrize("invalid,cause", [
    (float("nan"), ValueError),
    (float("inf"), ValueError),
    (float("-inf"), ValueError),
    (object(), TypeError),
], ids = ["nan", "positive-inf", "negative-inf", "not-serializable"])
def test_serialization_failure_preserves_previous_file(tmp_path, result, invalid, cause):
    storage = LocalRunStorage(tmp_path)
    path = storage.save_run_result(result)
    previous = path.read_bytes()
    changed = deepcopy(result)
    changed["config"]["invalid"] = invalid
    with pytest.raises(StorageJSONWriteError) as caught:
        storage.save_run_result(changed, overwrite = True)
    assert isinstance(caught.value.__cause__, cause)
    assert path.read_bytes() == previous
    assert set(path.parent.iterdir()) == {path}


def test_replace_failure_preserves_previous_file(tmp_path, monkeypatch, result, completed_result):
    storage = LocalRunStorage(tmp_path)
    path = storage.save_run_result(result)
    previous = path.read_bytes()
    temp = path.with_suffix(".json.tmp")
    failure = OSError("replace failed")

    def replace(source, target):
        assert source == temp
        assert target == path
        assert json.loads(source.read_text(encoding = "utf-8")) == completed_result
        raise failure

    monkeypatch.setattr(Path, "replace", replace)
    with pytest.raises(StorageJSONWriteError) as caught:
        storage.save_run_result(completed_result, overwrite = True)
    assert caught.value.__cause__ is failure
    assert path.read_bytes() == previous
    assert not temp.exists()


def test_cleanup_failure_does_not_mask_write_failure(tmp_path, monkeypatch, result, completed_result):
    storage = LocalRunStorage(tmp_path)
    path = storage.save_run_result(result)
    previous = path.read_bytes()
    temp = path.with_suffix(".json.tmp")
    failure = OSError("replace failed")
    original_unlink = Path.unlink

    def replace(source, target):
        raise failure

    def unlink(source, *args, **kwargs):
        if source == temp:
            raise PermissionError("cleanup denied")
        return original_unlink(source, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", replace)
        patch.setattr(Path, "unlink", unlink)
        with pytest.raises(StorageJSONWriteError) as caught:
            storage.save_run_result(completed_result, overwrite = True)
    assert caught.value.__cause__ is failure
    assert any("cleanup denied" in note for note in getattr(failure, "__notes__", ()))
    assert path.read_bytes() == previous
    assert temp.is_file()


@pytest.mark.parametrize("run_id", [
    None, 123, "", "not-a-uuid", "../runs", "C:/runs",
    str(uuid1()),
    "12345678-1234-4234-1234-123456789abc",  # Non-RFC variant.
    "12345678-1234-4234-8234-123456789ABC",
    "12345678123442348234123456789abc",
    "{12345678-1234-4234-8234-123456789abc}",
    "urn:uuid:12345678-1234-4234-8234-123456789abc",
])
def test_load_rejects_invalid_run_id_before_read(tmp_path, monkeypatch, run_id):
    storage = LocalRunStorage(tmp_path)

    def open_file(*args, **kwargs):
        pytest.fail("File opened for an invalid run ID")

    monkeypatch.setattr(Path, "open", open_file)
    with pytest.raises(StorageInvalidRunIdError):
        storage.load_run_result(run_id)


@pytest.mark.parametrize("directory_exists", [False, True])
def test_load_missing_result(tmp_path, result, directory_exists):
    storage = LocalRunStorage(tmp_path)
    if directory_exists:
        (tmp_path / result["run_id"]).mkdir()
    with pytest.raises(StorageJSONReadError) as caught:
        storage.load_run_result(result["run_id"])
    assert isinstance(caught.value.__cause__, FileNotFoundError)


@pytest.mark.parametrize("content,cause", [
    (b'{"status":', json.JSONDecodeError),
    (b'"\xff"', UnicodeDecodeError),
    (b'{"value": NaN}', ValueError),
    (b'{"value": Infinity}', ValueError),
    (b'{"value": -Infinity}', ValueError),
], ids = ["invalid-json", "invalid-utf8", "nan", "positive-inf", "negative-inf"])
def test_load_rejects_invalid_json(tmp_path, result, content, cause):
    storage = LocalRunStorage(tmp_path)
    path = storage.save_run_result(result)
    path.write_bytes(content)
    with pytest.raises(StorageJSONReadError) as caught:
        storage.load_run_result(result["run_id"])
    assert isinstance(caught.value.__cause__, cause)
