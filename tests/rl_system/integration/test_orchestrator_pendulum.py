"""Integration test of a local RL run, checkpoint export and independent inference."""

import math
from datetime import datetime, timedelta
from uuid import UUID

import numpy as np
import yaml

from rl_system.agents.action_scaler import ActionScaler
from rl_system.agents.inference import actor_inference, critic_inference
from rl_system.orchestrator import Orchestrator
from rl_system.storage import LocalRunStorage


def test_orchestrator_pendulum(tmp_path):
    config_path = tmp_path / "td3_pendulum.yaml"
    data = {
        "environment": {
            "id": "Pendulum-v1",
            "kwargs": {"max_episode_steps": 10},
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
            "total_steps": 24,
            "seed": 42,
            "warmup_steps": 4,
            "learning_starts": 4,
            "train_frequency": 2,
            "gradient_steps": 2,
            "checkpoint_interval": 10,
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
    runs_dir = tmp_path / "runs"

    result_path = Orchestrator(runs_dir = runs_dir).run(config_path)

    storage = LocalRunStorage(runs_dir)
    result = storage.load_run_result(result_path.parent.name)
    assert UUID(result["run_id"]).version == 4
    assert result_path == runs_dir / result["run_id"] / "training_result.json"
    assert list(runs_dir.iterdir()) == [result_path.parent]
    checkpoints_dir = result_path.parent / "checkpoints"
    assert checkpoints_dir.is_dir()
    assert set(result_path.parent.iterdir()) == {result_path, checkpoints_dir}
    assert result["status"] == "completed"
    assert datetime.fromisoformat(result["created_at"]).utcoffset() == timedelta(0)
    assert result["config"] == data
    assert result["environment_metadata"] == {
        "observation_dim": 3,
        "action_dim": 1,
        "action_low": [-2.0],
        "action_high": [2.0],
        "max_episode_steps": 10,
    }
    assert result["error"] is None
    assert result["cleanup_error"] is None

    expected_steps = [10, 20, 24]
    assert result["checkpoint_results"] == [
        {"global_step": step, "success": True, "error": None}
        for step in expected_steps
    ]
    assert {path.name for path in checkpoints_dir.iterdir()} == {
        str(step) for step in expected_steps
    }
    for step in expected_steps:
        checkpoint_dir = checkpoints_dir / str(step)
        assert checkpoint_dir.is_dir()
        assert {path.name for path in checkpoint_dir.iterdir()} == {
            "actor.keras", "critic_1.keras",
        }
        assert (checkpoint_dir / "actor.keras").is_file()
        assert (checkpoint_dir / "critic_1.keras").is_file()

    training = result["training_result"]
    assert training["environment_steps"] == 24
    assert training["update_count"] == len(training["update_metrics"]) == 22
    assert training["episode_count"] == len(training["episode_metrics"]) == 2
    assert training["partial_episode"]["episode_length"] == 4
    assert all(record["metrics"] for record in training["update_metrics"])

    for episode in (*training["episode_metrics"], training["partial_episode"]):
        initial_observation = episode["initial_observation"]
        assert isinstance(initial_observation, list)
        assert len(initial_observation) == result["environment_metadata"]["observation_dim"]
        assert all(type(value) is float and math.isfinite(value) for value in initial_observation)

    # Use only persisted metadata and models, without reconstructing the Agent.
    metadata = result["environment_metadata"]
    action_low = np.asarray(metadata["action_low"], dtype = np.float32)
    action_high = np.asarray(metadata["action_high"], dtype = np.float32)
    scaler = ActionScaler(action_low, action_high)
    observation = np.asarray(
        training["episode_metrics"][0]["initial_observation"], dtype = np.float32,
    )

    for step in expected_steps:
        actor = storage.load_checkpoint_model(result["run_id"], step, "actor")
        critic = storage.load_checkpoint_model(result["run_id"], step, "critic_1")
        action = actor_inference(
            actor, observation,
            observation_dim = metadata["observation_dim"], action_scaler = scaler,
        )
        assert isinstance(action, np.ndarray)
        assert action.shape == (metadata["action_dim"],)
        assert action.dtype == np.float32
        assert np.all(np.isfinite(action))
        assert np.all(action >= action_low)
        assert np.all(action <= action_high)

        q_value = critic_inference(
            critic, observation, action,
            observation_dim = metadata["observation_dim"],
            action_dim = metadata["action_dim"],
        )
        assert type(q_value) is float
        assert math.isfinite(q_value)
