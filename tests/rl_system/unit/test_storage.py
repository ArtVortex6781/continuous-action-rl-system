"""Tests for the public contracts of local run storage."""

import json
from copy import deepcopy
from pathlib import Path
from uuid import uuid1, uuid4

import pytest
import numpy as np
from zipfile import BadZipFile
from unittest.mock import Mock

from rl_system.exceptions import (
    StorageCheckpointReadError,
    StorageCheckpointWriteError,
    StorageInputError,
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
                   "training": {"seed": 42, "checkpoint_interval": 200}},
        "environment_metadata": {
            "observation_dim": 3, "action_dim": 1,
            "action_low": [-2.0], "action_high": [2.0],
            "max_episode_steps": 200,
        },
        "training_result": None,
        "error": None,
        "cleanup_error": None,
        "checkpoint_results": [],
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
            "initial_observation": [1.0, 0.0, 0.0],
        }],
        "update_metrics": [{
            "global_step": 200, "update": 1,
            "metrics": {"critic_1_loss": 0.5, "critic_2_loss": 0.4},
        }],
        "partial_episode": None,
    }
    completed["checkpoint_results"] = [
        {"global_step": 200, "success": True, "error": None},
    ]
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
    storage.create_run(result["run_id"])
    path = storage.save_run_result(result)
    assert path == tmp_path / "runs" / result["run_id"] / "training_result.json"
    assert path.is_absolute()
    assert storage.load_run_result(result["run_id"]) == result
    assert not (other / "runs").exists()


def test_create_run_registers_structure(tmp_path, result):
    storage = LocalRunStorage(tmp_path)
    run_dir = storage.create_run(result["run_id"])
    assert run_dir == tmp_path / result["run_id"]
    assert run_dir.is_absolute()
    assert set(run_dir.iterdir()) == {run_dir / "checkpoints"}
    assert (run_dir / "checkpoints").is_dir()
    assert not list((run_dir / "checkpoints").iterdir())


@pytest.mark.parametrize("existing", ["empty", "registered", "file"])
def test_create_run_collision_preserves_existing_data(tmp_path, result, existing):
    storage = LocalRunStorage(tmp_path)
    run_dir = tmp_path / result["run_id"]
    if existing == "file":
        run_dir.write_bytes(b"keep")
    elif existing == "empty":
        run_dir.mkdir()
    else:
        storage.create_run(result["run_id"])
        storage.save_run_result(result)
    before = {p.relative_to(tmp_path): p.read_bytes() if p.is_file() else None
              for p in tmp_path.rglob("*")}
    with pytest.raises(StorageRunCreationError) as caught:
        storage.create_run(result["run_id"])
    assert isinstance(caught.value.__cause__, FileExistsError)
    assert before == {p.relative_to(tmp_path): p.read_bytes() if p.is_file() else None
                      for p in tmp_path.rglob("*")}


def test_save_requires_registered_directory(tmp_path, result):
    storage = LocalRunStorage(tmp_path)
    with pytest.raises(StorageJSONWriteError) as caught:
        storage.save_run_result(result)
    assert isinstance(caught.value.__cause__, OSError)
    assert not (tmp_path / result["run_id"]).exists()


def test_first_and_repeated_json_write(tmp_path, result, completed_result):
    storage = LocalRunStorage(tmp_path)
    run_dir = storage.create_run(result["run_id"])
    path = storage.save_run_result(result)
    assert path == run_dir / "training_result.json"
    assert json.loads(path.read_text(encoding = "utf-8")) == result
    assert storage.save_run_result(completed_result) == path
    assert json.loads(path.read_text(encoding = "utf-8")) == completed_result
    assert set(run_dir.iterdir()) == {path, run_dir / "checkpoints"}


def test_independent_load_round_trip(tmp_path, completed_result):
    storage = LocalRunStorage(tmp_path)
    storage.create_run(completed_result["run_id"])
    storage.save_run_result(completed_result)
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
        storage.create_run(result["run_id"])
    assert caught.value.__cause__ is failure
    assert not run_dir.exists()


def test_initial_write_failure_preserves_registration(tmp_path, result):
    storage = LocalRunStorage(tmp_path)
    storage.create_run(result["run_id"])
    invalid = deepcopy(result)
    invalid["config"]["invalid"] = float("nan")
    with pytest.raises(StorageJSONWriteError) as caught:
        storage.save_run_result(invalid)
    assert isinstance(caught.value.__cause__, ValueError)
    run_dir = tmp_path / result["run_id"]
    assert run_dir.is_dir()
    assert set(run_dir.iterdir()) == {run_dir / "checkpoints"}

    failed = deepcopy(result)
    failed["status"] = "failed"
    failed["error"] = {"type": "StorageJSONWriteError", "message": "Ошибка записи", "traceback": "trace"}
    path = storage.save_run_result(failed)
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
    storage.create_run(result["run_id"])
    path = storage.save_run_result(result)
    previous = path.read_bytes()
    changed = deepcopy(result)
    changed["config"]["invalid"] = invalid
    with pytest.raises(StorageJSONWriteError) as caught:
        storage.save_run_result(changed)
    assert isinstance(caught.value.__cause__, cause)
    assert path.read_bytes() == previous
    assert set(path.parent.iterdir()) == {path, path.parent / "checkpoints"}


def test_replace_failure_preserves_previous_file(tmp_path, monkeypatch, result, completed_result):
    storage = LocalRunStorage(tmp_path)
    storage.create_run(result["run_id"])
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
        storage.save_run_result(completed_result)
    assert caught.value.__cause__ is failure
    assert path.read_bytes() == previous
    assert not temp.exists()


def test_cleanup_failure_does_not_mask_write_failure(tmp_path, monkeypatch, result, completed_result):
    storage = LocalRunStorage(tmp_path)
    storage.create_run(result["run_id"])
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
            storage.save_run_result(completed_result)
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
    storage.create_run(result["run_id"])
    path = storage.save_run_result(result)
    path.write_bytes(content)
    with pytest.raises(StorageJSONReadError) as caught:
        storage.load_run_result(result["run_id"])
    assert isinstance(caught.value.__cause__, cause)


@pytest.mark.parametrize("cleanup_fails", [False, True])
def test_partial_registration_failure(tmp_path, result, monkeypatch, cleanup_fails):
    storage = LocalRunStorage(tmp_path)
    run_dir = tmp_path / result["run_id"]
    failure = PermissionError("checkpoint directory denied")
    mkdir = Path.mkdir
    rmdir = Path.rmdir

    def fail_mkdir(path, *args, **kwargs):
        if path == run_dir / "checkpoints":
            raise failure
        return mkdir(path, *args, **kwargs)

    def fail_rmdir(path):
        if path == run_dir and cleanup_fails:
            raise PermissionError("cleanup denied")
        return rmdir(path)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "mkdir", fail_mkdir)
        patch.setattr(Path, "rmdir", fail_rmdir)
        with pytest.raises(StorageRunCreationError) as caught:
            storage.create_run(result["run_id"])
    assert caught.value.__cause__ is failure
    assert run_dir.exists() == cleanup_fails
    if cleanup_fails:
        assert not list(run_dir.iterdir())
        assert any("cleanup denied" in note for note in failure.__notes__)


@pytest.fixture
def registered(tmp_path, result):
    storage = LocalRunStorage(tmp_path)
    run_id = result["run_id"]
    run_dir = storage.create_run(run_id)
    return storage, run_id, run_dir


@pytest.fixture
def models():
    import keras

    obs = keras.Input(shape = (3,))
    action = keras.Input(shape = (1,))
    actor = keras.Model(obs, keras.layers.Dense(1, activation = "tanh",
                                                kernel_initializer = "ones")(obs))
    joined = keras.layers.Concatenate()([obs, action])
    critic = keras.Model([obs, action], keras.layers.Dense(1,
                                                           kernel_initializer = "ones")(joined))
    return {"actor": actor, "critic_1": critic}


def test_checkpoint_round_trip(registered, models):
    storage, run_id, run_dir = registered
    path = storage.save_checkpoint(run_id, 10, models)
    assert path == run_dir / "checkpoints" / "10"
    assert path.is_absolute()
    assert {p.name for p in path.iterdir()} == {"actor.keras", "critic_1.keras"}
    reader = LocalRunStorage(run_dir.parent)
    obs = np.array([[0.2, -0.5, 0.7]], dtype = np.float32)
    action = np.array([[0.3]], dtype = np.float32)
    for name, inputs in [("actor", obs), ("critic_1", [obs, action])]:
        loaded = reader.load_checkpoint_model(run_id, 10, name)
        assert loaded is not models[name]
        np.testing.assert_allclose(loaded(inputs, training = False).numpy(),
                                   models[name](inputs, training = False).numpy(),
                                   rtol = 1e-6, atol = 1e-6)
    assert not (run_dir / "training_result.json").exists()


def _file_model(content = b"model"):
    model = Mock()
    model.save.side_effect = lambda path: path.write_bytes(content)
    return model


@pytest.mark.parametrize("existing", ["empty", "partial", "complete"])
def test_checkpoint_collision(registered, existing):
    storage, run_id, run_dir = registered
    path = run_dir / "checkpoints" / "10"
    path.mkdir()
    if existing != "empty":
        (path / "actor.keras").write_bytes(b"actor")
    if existing == "complete":
        (path / "critic_1.keras").write_bytes(b"critic")
    before = {p.name: p.read_bytes() for p in path.iterdir()}
    actor, critic = Mock(), Mock()
    with pytest.raises(StorageCheckpointWriteError) as caught:
        storage.save_checkpoint(run_id, 10, {"actor": actor, "critic_1": critic})
    assert isinstance(caught.value.__cause__, FileExistsError)
    actor.save.assert_not_called()
    critic.save.assert_not_called()
    assert {p.name: p.read_bytes() for p in path.iterdir()} == before


@pytest.mark.parametrize("registered_run", [False, True])
def test_checkpoint_does_not_create_parents(tmp_path, result, registered_run):
    storage = LocalRunStorage(tmp_path)
    run_id = result["run_id"]
    if registered_run:
        (tmp_path / run_id).mkdir()
    actor = Mock()
    with pytest.raises(StorageCheckpointWriteError) as caught:
        storage.save_checkpoint(run_id, 10, {"actor": actor})
    assert isinstance(caught.value.__cause__, OSError)
    actor.save.assert_not_called()
    assert not (tmp_path / run_id / "checkpoints").exists()


@pytest.mark.parametrize("error_type", [OSError, ValueError, TypeError, BadZipFile])
@pytest.mark.parametrize("failed_model", ["actor", "critic_1"])
def test_checkpoint_serialization_failure(registered, error_type, failed_model):
    storage, run_id, run_dir = registered
    models = {"actor": _file_model(b"actor"), "critic_1": _file_model(b"critic")}
    failure = error_type("save failed")

    def fail(path):
        path.write_bytes(b"partial")
        raise failure

    models[failed_model].save.side_effect = fail
    with pytest.raises(StorageCheckpointWriteError) as caught:
        storage.save_checkpoint(run_id, 10, models)
    assert caught.value.__cause__ is failure
    path = run_dir / "checkpoints" / "10"
    if failed_model == "actor":
        models["critic_1"].save.assert_not_called()
        assert not list(path.iterdir())
    else:
        assert set(p.name for p in path.iterdir()) == {"actor.keras"}
        assert (path / "actor.keras").read_bytes() == b"actor"


@pytest.mark.parametrize("cleanup_fails", [False, True])
def test_checkpoint_publication_failure(registered, monkeypatch, cleanup_fails):
    storage, run_id, run_dir = registered
    path = run_dir / "checkpoints" / "10"
    temp = path / "critic_1.tmp.keras"
    failure = OSError("publication failed")
    replace = Path.replace
    unlink = Path.unlink

    def fail_replace(source, target):
        if source == temp:
            raise failure
        return replace(source, target)

    def fail_unlink(source, *args, **kwargs):
        if source == temp and cleanup_fails:
            raise PermissionError("cleanup denied")
        return unlink(source, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", fail_replace)
        patch.setattr(Path, "unlink", fail_unlink)
        with pytest.raises(StorageCheckpointWriteError) as caught:
            storage.save_checkpoint(run_id, 10, {"actor": _file_model(), "critic_1": _file_model()})
    assert caught.value.__cause__ is failure
    assert (path / "actor.keras").is_file()
    assert not (path / "critic_1.keras").exists()
    assert temp.exists() == cleanup_fails
    if cleanup_fails:
        assert any("cleanup denied" in note for note in failure.__notes__)


@pytest.mark.parametrize("failure", [RuntimeError("unexpected"), KeyboardInterrupt()])
def test_checkpoint_unexpected_failure_propagates(registered, failure):
    storage, run_id, _ = registered
    actor = Mock()
    actor.save.side_effect = failure
    critic = Mock()
    with pytest.raises(type(failure)) as caught:
        storage.save_checkpoint(run_id, 10, {"actor": actor, "critic_1": critic})
    assert caught.value is failure
    critic.save.assert_not_called()


@pytest.mark.parametrize("run_id", [None, "../run", str(uuid1()),
                                    "12345678-1234-4234-8234-123456789ABC"])
def test_checkpoint_load_invalid_uuid(tmp_path, run_id):
    with pytest.raises(StorageInvalidRunIdError):
        LocalRunStorage(tmp_path).load_checkpoint_model(run_id, 10, "actor")


@pytest.mark.parametrize("step", [True, False, 1.0, "1", None, np.int64(1)])
def test_checkpoint_load_invalid_step(registered, step):
    storage, run_id, _ = registered
    with pytest.raises(StorageInputError):
        storage.load_checkpoint_model(run_id, step, "actor")


@pytest.mark.parametrize("name", [None, 1, "", "Actor", "1actor", "_actor", "actor.keras",
                                  "../actor", "a/b", "a\\b", "a-b", "a b", "a\n", "con",
                                  "prn", "aux", "nul", "com1", "com9", "lpt1", "lpt9"])
def test_checkpoint_load_invalid_name(registered, name):
    storage, run_id, _ = registered
    with pytest.raises(StorageInputError):
        storage.load_checkpoint_model(run_id, 10, name)


@pytest.mark.parametrize("step", [0, -1, 10])
@pytest.mark.parametrize("corrupt", [False, True])
def test_checkpoint_load_missing_or_corrupt(registered, step, corrupt):
    storage, run_id, run_dir = registered
    if corrupt:
        path = run_dir / "checkpoints" / str(step)
        path.mkdir()
        (path / "actor.keras").write_bytes(b"not a keras archive")
    with pytest.raises(StorageCheckpointReadError) as caught:
        storage.load_checkpoint_model(run_id, step, "actor")
    assert caught.value.__cause__ is not None


def test_partial_checkpoint_actor_is_loadable(registered, models):
    storage, run_id, run_dir = registered
    critic = Mock()
    critic.save.side_effect = OSError("critic failed")
    with pytest.raises(StorageCheckpointWriteError):
        storage.save_checkpoint(run_id, 10, {"actor": models["actor"], "critic_1": critic})
    reader = LocalRunStorage(run_dir.parent)
    obs = np.array([[0.2, -0.5, 0.7]], dtype = np.float32)
    loaded = reader.load_checkpoint_model(run_id, 10, "actor")
    np.testing.assert_allclose(loaded(obs, training = False).numpy(),
                               models["actor"](obs, training = False).numpy(),
                               rtol = 1e-6, atol = 1e-6)
    with pytest.raises(StorageCheckpointReadError):
        reader.load_checkpoint_model(run_id, 10, "critic_1")


@pytest.mark.parametrize("error_type", [OSError, TypeError, ValueError, KeyError, BadZipFile])
def test_checkpoint_load_expected_errors(registered, monkeypatch, error_type):
    import keras

    storage, run_id, run_dir = registered
    failure = error_type("load failed")
    loader = Mock(side_effect = failure)
    monkeypatch.setattr(keras.saving, "load_model", loader)
    with pytest.raises(StorageCheckpointReadError) as caught:
        storage.load_checkpoint_model(run_id, 10, "actor")
    assert caught.value.__cause__ is failure
    loader.assert_called_once_with(run_dir / "checkpoints" / "10" / "actor.keras",
                                   compile = False, safe_mode = True)


@pytest.mark.parametrize("failure", [RuntimeError("unexpected"), KeyboardInterrupt()])
def test_checkpoint_load_unexpected_error_propagates(registered, monkeypatch, failure):
    import keras

    storage, run_id, _ = registered
    monkeypatch.setattr(keras.saving, "load_model", Mock(side_effect = failure))
    with pytest.raises(type(failure)) as caught:
        storage.load_checkpoint_model(run_id, 10, "actor")
    assert caught.value is failure
