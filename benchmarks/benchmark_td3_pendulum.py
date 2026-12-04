"""Temporary end-to-end TD3 Pendulum benchmark (Graph Strict vs Basic)."""

import json
import platform
import re
import subprocess
import sys
import time
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

import yaml


ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "configs" / "td3_pendulum.yaml"
TOTAL_STEPS = 7000
STEADY_START = 2000
EAGER_STEPS_PER_SECOND = 7.35359
EAGER_UPDATES_PER_SECOND = 7.00837


def _parse_progress(output: str) -> list[dict[str, Any]]:
    """Extract Trainer progress snapshots without modifying its reporting."""
    reports = []
    blocks = re.split(r"(?m)^Steps: (\d+) / (\d+) \([^\n]*\)\s*$", output)
    for i in range(1, len(blocks), 3):
        step, total, body = blocks[i:i + 3]
        elapsed = re.search(r"(?m)^Elapsed: ([\d.]+) s$", body)
        updates = re.search(r"(?m)^Updates: (\d+)$", body)
        interval = re.search(
            r"(?m)^  interval: ([\d.]+) steps/s \| ([\d.]+) updates/s$", body
        )
        if elapsed is None or updates is None or interval is None:
            raise ValueError(f"Incomplete progress report at step {step}")
        reports.append({
            "step": int(step), "total_steps": int(total),
            "elapsed_seconds": float(elapsed[1]), "updates": int(updates[1]),
            "interval_steps_per_second": float(interval[1]),
            "interval_updates_per_second": float(interval[2]),
        })
    return reports


def _write_summary(path: Path, summary: dict[str, Any]) -> None:
    path.write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf-8")


def _run(mode: str, config: dict[str, Any], directory: Path) -> dict[str, Any]:
    config = deepcopy(config)
    config["training"]["total_steps"] = TOTAL_STEPS
    config["algorithm"]["params"]["numerical_validation"] = mode
    config_path = directory / f"{mode}.yaml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    log_path = directory / f"{mode}.log"
    print(f"Starting Graph + {mode}: {TOTAL_STEPS} steps. Log: {log_path}", flush=True)
    start = time.perf_counter()
    # Redirect directly to a persistent file: no pipe buffering or extra training loop.
    with log_path.open("w", encoding="utf-8") as log:
        result = subprocess.run(
            [sys.executable, "-X", "utf8", "-u", "-m", "rl_system", "--config", str(config_path)],
            cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=False,
        )
    wall_time = time.perf_counter() - start
    if result.returncode:
        raise RuntimeError(f"{mode} exited with code {result.returncode}; see {log_path}")
    output = log_path.read_text(encoding="utf-8", errors="replace")
    paths = re.findall(r"(?m)^Run completed\. Results saved to: (.+)$", output)
    if len(paths) != 1:
        raise RuntimeError(f"Expected one completed Run path in {log_path}")
    result_path = (ROOT / paths[0].strip()).resolve()
    run = json.loads(result_path.read_text(encoding="utf-8"))
    training = run["training_result"]
    if (run["status"] != "completed" or training is None
            or training["environment_steps"] != TOTAL_STEPS
            or run["config"]["algorithm"]["params"]["numerical_validation"] != mode):
        raise RuntimeError(f"Unexpected Run result: {result_path}")
    reports = _parse_progress(output)
    by_step = {report["step"]: report for report in reports}
    if STEADY_START not in by_step or TOTAL_STEPS not in by_step:
        raise RuntimeError(f"Missing steady-state endpoints in {log_path}")
    first, last = by_step[STEADY_START], by_step[TOTAL_STEPS]
    duration = last["elapsed_seconds"] - first["elapsed_seconds"]
    if duration <= 0:
        raise RuntimeError("Invalid steady-state duration")
    record = {
        "mode": mode, "run_id": run["run_id"], "result_path": str(result_path),
        "log_path": str(log_path), "process_wall_seconds": wall_time,
        "training_duration_seconds": training["duration_seconds"],
        "environment_steps": training["environment_steps"],
        "critic_update_pairs": training["update_count"],
        "actor_updates": sum("actor_loss" in item["metrics"] for item in training["update_metrics"]),
        "overall_steps_per_second": training["steps_per_second"],
        "overall_updates_per_second": training["updates_per_second"],
        "steady_duration_seconds": duration,
        "steady_steps_per_second": (TOTAL_STEPS - STEADY_START) / duration,
        "steady_updates_per_second": (last["updates"] - first["updates"]) / duration,
        "progress": reports,
    }
    print(f"{mode}: overall {record['overall_steps_per_second']:.2f} steps/s; "
          f"steady {record['steady_steps_per_second']:.2f} steps/s; "
          f"training {record['training_duration_seconds']:.2f} s", flush=True)
    return record


def main() -> None:
    config = yaml.safe_load(BASELINE.read_text(encoding="utf-8"))
    training = config["training"]
    progress = training["progress"]
    if (config["environment"]["id"] != "Pendulum-v1" or config["algorithm"]["name"] != "td3"
            or training["seed"] != 42 or training["warmup_steps"] != 1000
            or training["learning_starts"] != 1000 or progress["step_interval"] != 1000
            or not progress["show_throughput"] or not progress["show_update_count"]):
        raise ValueError("Baseline configuration differs from the agreed benchmark conditions")
    directory = ROOT / "runs" / f"benchmark_td3_pendulum_{uuid4().hex[:12]}"
    directory.mkdir(parents=True, exist_ok=False)
    summary_path = directory / "benchmark_summary.json"
    summary = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "python": sys.version, "executable": sys.executable,
        "platform": platform.platform(), "processor": platform.processor(),
        "baseline_path": str(BASELINE), "baseline_config": config,
        "execution": "graph", "total_steps": TOTAL_STEPS,
        "steady_interval": [STEADY_START, TOTAL_STEPS],
        "historical_eager": {"steps_per_second": EAGER_STEPS_PER_SECOND,
                             "updates_per_second": EAGER_UPDATES_PER_SECOND,
                             "environment_steps": 21301,
                             "note": "Historical overall rates; not a matched graph-only comparison."},
        "runs": [], "status": "running",
    }
    _write_summary(summary_path, summary)
    try:
        for mode in ("strict", "basic"):
            record = _run(mode, config, directory)
            summary["runs"].append(record)
            _write_summary(summary_path, summary)
        strict, basic = summary["runs"]
        summary["comparison"] = {
            "basic_vs_strict_steady_steps_speedup": basic["steady_steps_per_second"] / strict["steady_steps_per_second"],
            "graph_vs_historical_eager_overall_steps_speedup": {
                r["mode"]: r["overall_steps_per_second"] / EAGER_STEPS_PER_SECOND for r in summary["runs"]
            },
            "graph_vs_historical_eager_overall_updates_speedup": {
                r["mode"]: r["overall_updates_per_second"] / EAGER_UPDATES_PER_SECOND for r in summary["runs"]
            },
        }
        summary["status"] = "completed"
        print(json.dumps(summary["comparison"], indent=2), flush=True)
    except (Exception, KeyboardInterrupt) as exc:
        summary["status"] = "stopped" if isinstance(exc, KeyboardInterrupt) else "failed"
        summary["error"] = {"type": type(exc).__name__, "message": str(exc)}
        raise
    finally:
        _write_summary(summary_path, summary)
        # Config snapshots are already recorded in successful RunResults and the
        # summary; retain temporary YAML files only until the benchmark exits.
        for mode in ("strict", "basic"):
            (directory / f"{mode}.yaml").unlink(missing_ok=True)
        print(f"Benchmark summary: {summary_path}", flush=True)


if __name__ == "__main__":
    main()
