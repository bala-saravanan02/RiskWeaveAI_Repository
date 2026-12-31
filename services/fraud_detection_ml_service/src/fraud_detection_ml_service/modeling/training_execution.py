
from __future__ import annotations

import json
import logging
import os
import tempfile
import traceback
import uuid

from dataclasses import asdict, dataclass, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping


class TrainingExecutionError(RuntimeError):
    """Raised when training execution management fails."""


@dataclass(frozen=True, slots=True)
class TrainingExecutionPaths:
    """Canonical paths for one model training execution."""

    root: Path
    logs: Path
    checkpoints: Path
    matrices: Path
    model: Path
    metrics: Path

    def __post_init__(self) -> None:
        for path in (
            self.root,
            self.logs,
            self.checkpoints,
            self.matrices,
            self.model,
            self.metrics,
        ):
            if not isinstance(path, Path) or not path.is_absolute():
                raise ValueError("Execution paths must be absolute.")


class TrainingExecutionManager:
    """Manage logging, manifests and artifacts for one training run."""

    VALID_STATUSES = {
        "initialized",
        "preparing_data",
        "training",
        "evaluating",
        "completed",
        "failed",
    }

    VALID_STAGES = {
        "initialization",
        "matrix_preparation",
        "dataset_initialization",
        "training",
        "evaluation",
        "artifact_persistence",
        "completion",
        "failure",
    }

    def __init__(
        self,
        output_root: Path,
        configuration: Mapping[str, Any],
        source_etl_execution_id: str,
        *,
        execution_id: str | None = None,
    ) -> None:
        if not isinstance(output_root, Path):
            raise TypeError("output_root must be pathlib.Path.")

        if not output_root.is_absolute():
            raise ValueError("output_root must be absolute.")

        try:
            source_id = uuid.UUID(source_etl_execution_id)
        except (ValueError, TypeError, AttributeError) as exc:
            raise ValueError(
                "source_etl_execution_id must be a valid UUID."
            ) from exc

        if str(source_id) != source_etl_execution_id:
            raise ValueError("Source execution UUID must be canonical.")

        if execution_id is None:
            execution_id = str(uuid.uuid4())

        try:
            parsed_execution_id = uuid.UUID(execution_id)
        except (ValueError, TypeError, AttributeError) as exc:
            raise ValueError("execution_id must be a valid UUID.") from exc

        if str(parsed_execution_id) != execution_id:
            raise ValueError("Execution UUID must be canonical.")

        if not isinstance(configuration, Mapping):
            raise TypeError("configuration must be a mapping.")

        self.execution_id = execution_id
        self.source_etl_execution_id = source_etl_execution_id
        self.configuration = self._normalize(configuration)

        root = output_root / execution_id

        self.paths = TrainingExecutionPaths(
            root=root,
            logs=root / "logs",
            checkpoints=root / "checkpoints",
            matrices=root / "matrices",
            model=root / "model",
            metrics=root / "metrics",
        )

        self.manifest_path = root / "execution_manifest.json"

        self._logger = logging.getLogger(
            f"fraud_detection_ml_service.training.{execution_id}"
        )
        self._logger.setLevel(logging.INFO)
        self._logger.propagate = False

        self._initialized = False

    @staticmethod
    def _normalize(value: Any) -> Any:
        """Convert supported configuration values into JSON-safe values."""

        if isinstance(value, Path):
            return str(value)

        if is_dataclass(value) and not isinstance(value, type):
            return TrainingExecutionManager._normalize(asdict(value))

        if isinstance(value, Mapping):
            return {
                str(key): TrainingExecutionManager._normalize(item)
                for key, item in value.items()
            }

        if isinstance(value, (tuple, list)):
            return [
                TrainingExecutionManager._normalize(item)
                for item in value
            ]

        if isinstance(value, (str, int, float, bool)) or value is None:
            if isinstance(value, float):
                import math

                if not math.isfinite(value):
                    raise ValueError("Non-finite configuration value.")

            return value

        raise TypeError(
            f"Unsupported configuration value: {type(value).__name__}"
        )

    @staticmethod
    def _timestamp() -> str:
        return datetime.now(timezone.utc).isoformat()

    def initialize(self) -> None:
        """Create execution directories, logger and initial manifest."""

        if self._initialized:
            raise TrainingExecutionError(
                "Execution manager is already initialized."
            )

        self.paths.root.mkdir(parents=True, exist_ok=False)

        for directory in (
            self.paths.logs,
            self.paths.checkpoints,
            self.paths.matrices,
            self.paths.model,
            self.paths.metrics,
        ):
            directory.mkdir(parents=True, exist_ok=False)

        formatter = logging.Formatter(
            fmt=(
                "%(asctime)s | %(levelname)s | "
                f"{self.execution_id} | %(name)s | %(message)s"
            ),
            datefmt="%Y-%m-%dT%H:%M:%S",
        )

        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)

        file_handler = logging.FileHandler(
            self.paths.logs / "training.log",
            encoding="utf-8",
        )
        file_handler.setFormatter(formatter)

        self._logger.addHandler(console_handler)
        self._logger.addHandler(file_handler)

        self._initialized = True

        self.update_manifest(
            status="initialized",
            stage="initialization",
            details={"message": "Training execution initialized."},
        )

        self.log(logging.INFO, "Training execution initialized.")

    def log(
        self,
        level: int,
        message: str,
        *args: Any,
    ) -> None:
        if not self._initialized:
            raise TrainingExecutionError(
                "Initialize execution manager before logging."
            )

        self._logger.log(level, message, *args)

    def update_manifest(
        self,
        *,
        status: str,
        stage: str,
        details: Mapping[str, Any] | None = None,
    ) -> None:
        """Atomically update execution state."""

        if status not in self.VALID_STATUSES:
            raise ValueError(f"Unsupported execution status: {status}")

        if stage not in self.VALID_STAGES:
            raise ValueError(f"Unsupported execution stage: {stage}")

        if details is not None and not isinstance(details, Mapping):
            raise TypeError("details must be a mapping.")

        now = self._timestamp()

        existing: dict[str, Any] = {}

        if self.manifest_path.is_file():
            try:
                with self.manifest_path.open(
                    "r",
                    encoding="utf-8",
                ) as file:
                    existing = json.load(file)
            except (OSError, json.JSONDecodeError) as exc:
                raise TrainingExecutionError(
                    "Existing execution manifest is unreadable."
                ) from exc

        if existing.get("status") in {"completed", "failed"}:
            raise TrainingExecutionError(
                "Terminal execution state cannot be modified."
            )

        if not existing:
            existing = {
                "execution_id": self.execution_id,
                "source_etl_execution_id": (
                    self.source_etl_execution_id
                ),
                "created_at": now,
                "configuration": self.configuration,
                "history": [],
            }

        normalized_details = self._normalize(details or {})

        existing["status"] = status
        existing["current_stage"] = stage
        existing["updated_at"] = now
        existing["details"] = normalized_details

        existing["history"].append(
            {
                "timestamp": now,
                "status": status,
                "stage": stage,
                "details": normalized_details,
            }
        )

        self._atomic_write_json(self.manifest_path, existing)

    def write_json(
        self,
        relative_path: Path,
        payload: Mapping[str, Any],
    ) -> Path:
        """Persist a JSON artifact atomically inside execution root."""

        if not self._initialized:
            raise TrainingExecutionError(
                "Execution manager is not initialized."
            )

        if not isinstance(relative_path, Path):
            raise TypeError("relative_path must be pathlib.Path.")

        if relative_path.is_absolute():
            raise ValueError("Artifact path must be relative.")

        if ".." in relative_path.parts:
            raise ValueError("Artifact path cannot escape execution root.")

        if not isinstance(payload, Mapping):
            raise TypeError("JSON payload must be a mapping.")

        destination = self.paths.root / relative_path

        normalized_payload = self._normalize(payload)

        self._atomic_write_json(destination, normalized_payload)

        self.log(
            logging.INFO,
            "JSON artifact persisted: %s",
            destination,
        )

        return destination

    @staticmethod
    def _atomic_write_json(
        destination: Path,
        payload: Mapping[str, Any],
    ) -> None:
        destination.parent.mkdir(parents=True, exist_ok=True)

        temporary_path: Path | None = None

        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=destination.parent,
                prefix=f".{destination.name}.",
                suffix=".tmp",
                delete=False,
            ) as file:
                temporary_path = Path(file.name)

                json.dump(
                    payload,
                    file,
                    indent=2,
                    sort_keys=True,
                    allow_nan=False,
                )

                file.write("\n")
                file.flush()
                os.fsync(file.fileno())

            os.replace(temporary_path, destination)

        except Exception as exc:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)

            raise TrainingExecutionError(
                f"Atomic JSON persistence failed: {destination}"
            ) from exc

    def record_failure(self, exc: BaseException) -> None:
        """Persist failure details and traceback."""

        if not self._initialized:
            raise TrainingExecutionError(
                "Cannot record failure before initialization."
            )

        formatted_traceback = "".join(
            traceback.format_exception(
                type(exc),
                exc,
                exc.__traceback__,
            )
        )

        self.log(
            logging.ERROR,
            "Training execution failed: %s\n%s",
            exc,
            formatted_traceback,
        )

        self.update_manifest(
            status="failed",
            stage="failure",
            details={
                "exception_type": type(exc).__name__,
                "exception_message": str(exc),
                "traceback": formatted_traceback,
            },
        )

    def close(self) -> None:
        """Flush and release logger handlers."""

        for handler in self._logger.handlers[:]:
            handler.flush()
            handler.close()
            self._logger.removeHandler(handler)
