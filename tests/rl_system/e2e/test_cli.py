"""End-to-end tests of the installed RL command-line entry point."""

import json
import math
import subprocess
import sys

import yaml


def _run_cli(config_path, cwd):
    return subprocess.run(
        [sys.executable, "-m", "rl_system", "--config", str(config_path)],
        cwd = cwd,
        capture_output = True,
        text = True,
        encoding = "utf-8",
        errors = "replace",
        timeout = 120,
        check = False,
    )


def test_cli_completes_local_run(tmp_path):
    config_path = tmp_path / "td3_pendulum.yaml"
    data = {
        "environment": {
            "id": "Pendulum-v1",
            "kwargs": {"max_episode_steps": 6},
        },
        "algorithm": {
            "name": "td3",
            "params": {
                "replay_capacity": 32,
                "batch_size": 4,
                "gamma": 0.99,
                "tau": 0.005,
                "actor_learning_rate": 0.001,
                "critic_learning_rate": 0.001,
                "policy_delay": 2,
                "exploration_noise_std": 0.1,
                "target_policy_noise_std": 0.2,
                "target_noise_clip": 0.5,
                "actor_output_init_limit": 0.003,
                "numerical_validation": "basic",
                "actor": {
                    "hidden_units": [8, 8],
                    "hidden_activations": ["relu", "relu"],
                },
                "critic": {
                    "hidden_units": [8, 8],
                    "hidden_activations": ["relu", "relu"],
                },
            },
        },
        "training": {
            "total_steps": 8,
            "seed": 42,
            "warmup_steps": 4,
            "learning_starts": 4,
            "train_frequency": 2,
            "gradient_steps": 2,
            "checkpoint_interval": 3,
            "progress": {
                "step_interval": 0,
                "episode_interval": 0,
                "episode_start": 1,
                "reward_window": 0,
                "show_update_count": False,
                "show_update_metrics": False,
                "show_metric_counts": False,
                "show_throughput": False,
            },
        },
    }
    config_path.write_text(yaml.safe_dump(data), encoding = "utf-8")

    process = _run_cli(config_path, tmp_path)

    assert process.returncode == 0, process.stdout + "\n" + process.stderr
    paths = list((tmp_path / "runs").glob("*/training_result.json"))
    assert len(paths) == 1
    result_path = paths[0]
    result = json.loads(result_path.read_text(encoding = "utf-8"))
    assert result_path.parent.name == result["run_id"]
    assert result["status"] == "completed"
    assert result["config"] == data
    assert result["error"] is None
    assert result["cleanup_error"] is None
    assert result["checkpoint_results"] == [
        {"global_step": step, "success": True, "error": None}
        for step in (3, 6, 8)
    ]
    checkpoints_dir = result_path.parent / "checkpoints"
    assert checkpoints_dir.is_dir()
    assert {path.name for path in checkpoints_dir.iterdir()} == {"3", "6", "8"}
    for step in (3, 6, 8):
        checkpoint_dir = checkpoints_dir / str(step)
        assert checkpoint_dir.is_dir()
        assert {path.name for path in checkpoint_dir.iterdir()} == {
            "actor.keras", "critic_1.keras",
        }
        for model_name in ("actor.keras", "critic_1.keras"):
            model_path = checkpoint_dir / model_name
            assert model_path.is_file()
            assert model_path.stat().st_size > 0
    training = result["training_result"]
    assert training["environment_steps"] == 8
    assert training["update_count"] == len(training["update_metrics"]) == 6
    assert training["episode_count"] == len(training["episode_metrics"]) == 1
    assert training["partial_episode"]["episode_length"] == 2
    for episode in (*training["episode_metrics"], training["partial_episode"]):
        initial_observation = episode["initial_observation"]
        assert isinstance(initial_observation, list)
        assert len(initial_observation) == result["environment_metadata"]["observation_dim"]
        assert all(type(value) is float and math.isfinite(value) for value in initial_observation)
    assert str(result_path) in process.stdout


def test_cli_rejects_invalid_configuration(tmp_path):
    config_path = tmp_path / "invalid.yaml"
    config_path.write_text("{}\n", encoding = "utf-8")

    process = _run_cli(config_path, tmp_path)

    assert process.returncode == 1, process.stdout + "\n" + process.stderr
    assert "InvalidConfigError" in process.stderr
    runs_dir = tmp_path / "runs"
    assert runs_dir.is_dir()
    assert not list(runs_dir.iterdir())
