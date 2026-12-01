"""Command-line entry point for local RL runs."""

import argparse
import sys
import traceback

from rl_system import __version__
from rl_system.exceptions import TrainingInterruptedError


def main(argv: list[str] | None = None) -> int:
    """Parse command-line arguments and execute a local RL run.

    :param argv: command-line arguments, or None to use sys.argv[1:].
    :return: exit code: 0 on success, 1 on error, 130 on interruption.
    :raises SystemExit: when argparse handles help, version or invalid arguments.
    """
    parser = argparse.ArgumentParser(description = "Run a local RL experiment.")
    parser.add_argument(
        "--config", required = True, help = "Path to the YAML configuration file."
    )
    parser.add_argument("--version", action = "version", version = __version__)
    args = parser.parse_args(argv)

    try:
        print(f"Starting RL run with configuration: {args.config}", flush = True)

        # Keep argument parsing, help and version independent of the ML runtime.
        from rl_system.orchestrator import Orchestrator

        result_path = Orchestrator().run(args.config)
    except (TrainingInterruptedError, KeyboardInterrupt) as exc:
        print("Run interrupted by the user.", file = sys.stderr)
        for note in getattr(exc, "__notes__", ()):
            print(note, file = sys.stderr)
        return 130
    except Exception:
        traceback.print_exc(file = sys.stderr)
        return 1

    print(f"Run completed. Results saved to: {result_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
