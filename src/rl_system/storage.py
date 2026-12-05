"""Local filesystem storage for RL run results."""

import json
from pathlib import Path
from typing import Never
from uuid import RFC_4122, UUID

from rl_system.exceptions import (
    StorageInitializationError,
    StorageInvalidRunIdError,
    StorageJSONReadError,
    StorageJSONWriteError,
    StorageRunCreationError,
)
from rl_system.run import RunResult

__all__ = ["LocalRunStorage"]


class LocalRunStorage:
    """Store and independently load run results in a local directory.

    :param runs_dir: storage root, relative to the CWD at construction if not absolute.
    :raises StorageInitializationError: if the storage root cannot be initialized.
    """

    def __init__(self, runs_dir: str | Path = "runs") -> None:
        try:
            self._runs_dir = Path(runs_dir).absolute()
            self._runs_dir.mkdir(parents = True, exist_ok = True)
        except OSError as exc:
            raise StorageInitializationError(
                f"Cannot initialize run storage at {runs_dir}: {exc}"
            ) from exc

    @staticmethod
    def _validate_run_id(run_id: str) -> None:
        """Require a canonical RFC UUID4 string before resolving a read path."""
        if not isinstance(run_id, str):
            raise StorageInvalidRunIdError(f"Expected a canonical UUID4 string, got {run_id!r}")

        try:
            identifier = UUID(run_id)
        except ValueError as exc:
            raise StorageInvalidRunIdError(f"Invalid run ID: {run_id!r}") from exc

        if (
                identifier.variant != RFC_4122
                or identifier.version != 4
                or str(identifier) != run_id
        ):
            raise StorageInvalidRunIdError(f"Expected a canonical UUID4 run ID, got {run_id!r}")

    @staticmethod
    def _reject_json_constant(value: str) -> Never:
        """Reject nonstandard JSON numeric literals during decoding."""
        raise ValueError(f"Nonstandard JSON constant: {value}")

    @staticmethod
    def _write_run_result(path: Path, result: RunResult) -> None:
        """Write a strict JSON snapshot and replace the destination after closing it."""
        temp_path = path.with_suffix(path.suffix + ".tmp")
        try:
            with temp_path.open("w", encoding = "utf-8") as stream:
                try:
                    json.dump(result, stream, ensure_ascii = False, indent = 2, allow_nan = False)
                except (TypeError, ValueError) as exc:
                    raise StorageJSONWriteError(
                        f"Cannot serialize run {result['run_id']} to {path}: {exc}"
                    ) from exc
            temp_path.replace(path)
        except (OSError, StorageJSONWriteError) as exc:
            try:
                temp_path.unlink(missing_ok = True)
            except OSError as cleanup_exc:
                exc.add_note(f"Temporary file cleanup also failed: {cleanup_exc!r}")

            if isinstance(exc, StorageJSONWriteError):
                raise
            raise StorageJSONWriteError(
                f"Cannot write run {result['run_id']} to {path}: {exc}"
            ) from exc

    def save_run_result(self, result: RunResult, *, overwrite: bool = False) -> Path:
        """Save a trusted run snapshot, registering a new directory unless overwriting.

        :param result: trusted run result with a canonical UUID4 identifier.
        :param overwrite: write into an existing run directory instead of creating one.
        :return: absolute path to the saved training_result.json file.
        :raises StorageRunCreationError: if a new run directory cannot be created.
        :raises StorageJSONWriteError: if serialization or file writing fails.
        """
        run_id = result["run_id"]
        run_dir = self._runs_dir / run_id
        if not overwrite:
            try:
                run_dir.mkdir(exist_ok = False)
            except OSError as exc:
                raise StorageRunCreationError(
                    f"Cannot create directory for run {run_id} at {run_dir}: {exc}"
                ) from exc

        path = run_dir / "training_result.json"
        self._write_run_result(path, result)
        return path

    def load_run_result(self, run_id: str) -> RunResult:
        """Load a local JSON result without validating its domain schema.

        :param run_id: canonical UUID4 string identifying the run.
        :return: deserialized run result, trusted to conform to the local format.
        :raises StorageInvalidRunIdError: if the identifier is not canonical UUID4.
        :raises StorageJSONReadError: if the file cannot be read or decoded.
        """
        self._validate_run_id(run_id)
        path = self._runs_dir / run_id / "training_result.json"
        try:
            with path.open("r", encoding = "utf-8") as stream:
                return json.load(stream, parse_constant = self._reject_json_constant)
        except (OSError, UnicodeDecodeError, ValueError) as exc:
            raise StorageJSONReadError(
                f"Cannot read run {run_id} from {path}: {exc}"
            ) from exc
