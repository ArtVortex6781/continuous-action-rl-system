"""Test CLI delegation, diagnostics and exit codes without the ML runtime."""

import sys
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock

import pytest

from rl_system.__main__ import main
from rl_system.exceptions import InvalidConfigError, TrainingInterruptedError


@pytest.fixture
def orchestrator(monkeypatch):
    # main imports Orchestrator locally, after argument parsing.
    module = ModuleType("rl_system.orchestrator")
    constructor = Mock()
    module.Orchestrator = constructor
    monkeypatch.setitem(sys.modules, module.__name__, module)
    return constructor


def test_main_success(orchestrator, capsys):
    config_path = "configs/example config.yaml"
    result_path = Path("runs/example/training_result.json")
    orchestrator.return_value.run.return_value = result_path

    assert main(["--config", config_path]) == 0

    orchestrator.assert_called_once_with()
    orchestrator.return_value.run.assert_called_once_with(config_path)
    output = capsys.readouterr()
    assert config_path in output.out
    assert str(result_path) in output.out
    assert not output.err


@pytest.mark.parametrize("error_type", [InvalidConfigError, RuntimeError])
def test_main_error_preserves_traceback_and_notes(orchestrator, capsys, error_type):
    def fail(_config_path):
        try:
            raise ValueError("original cause")
        except ValueError as cause:
            error = error_type("run failure")
            error.add_note("secondary diagnostic")
            raise error from cause

    orchestrator.return_value.run.side_effect = fail

    assert main(["--config", "config.yaml"]) == 1

    output = capsys.readouterr()
    assert "config.yaml" in output.out
    assert "Traceback" in output.err
    assert error_type.__name__ in output.err
    assert "run failure" in output.err
    assert "ValueError: original cause" in output.err
    assert "secondary diagnostic" in output.err
    assert "Results saved to:" not in output.out


@pytest.mark.parametrize("error", [
    TrainingInterruptedError("training interrupted", {}),
    KeyboardInterrupt(),
], ids = ["training-interrupted", "keyboard-interrupt"])
def test_main_interruption(orchestrator, capsys, error):
    error.add_note("Saved partial result: runs/example/training_result.json")
    error.add_note("Cleanup failed: example error")
    orchestrator.return_value.run.side_effect = error

    assert main(["--config", "config.yaml"]) == 130

    output = capsys.readouterr()
    assert "config.yaml" in output.out
    assert "interrupt" in output.err.lower()
    assert "Saved partial result: runs/example/training_result.json" in output.err
    assert "Cleanup failed: example error" in output.err
    assert "Traceback" not in output.err
    assert "Results saved to:" not in output.out


def test_main_requires_config(orchestrator, capsys):
    with pytest.raises(SystemExit) as caught:
        main([])

    assert caught.value.code == 2
    orchestrator.assert_not_called()
    assert "--config" in capsys.readouterr().err
