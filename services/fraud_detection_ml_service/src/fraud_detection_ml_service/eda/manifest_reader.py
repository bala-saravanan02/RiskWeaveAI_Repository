
from __future__ import annotations

import hashlib
import json
import re
import stat
import uuid

from pathlib import Path
from typing import Final

from fraud_detection_ml_service.etl.models import ETLArtifact
from fraud_detection_ml_service.eda.models import EDAInputArtifacts


class ETLManifestReadError(RuntimeError):
    """Raised when an ETL execution manifest is invalid or unreadable."""


class ETLManifestReader:
    """Read and verify immutable ETL execution manifests for EDA."""

    _SCHEMA_VERSION: Final[str] = "1.0"
    _EXECUTIONS_DIRECTORY: Final[str] = "_executions"
    _EXPECTED_ARTIFACTS: Final[frozenset[str]] = frozenset(
        {
            "train_features",
            "train_labels",
            "test_features",
            "sample_submission",
        }
    )
    _SHA256_PATTERN: Final[re.Pattern[str]] = re.compile(
        r"^[0-9a-f]{64}$"
    )
    _HASH_BUFFER_SIZE: Final[int] = 1024 * 1024

    _LEGACY_RECORD_SCHEMA_VERSION: Final[str] = (
        "legacy-artifact-record-1.0"
    )
    _LEGACY_RECORD_TYPE: Final[str] = (
        "verified_legacy_etl_artifacts"
    )
    _LEGACY_ARTIFACTS_DIRECTORY: Final[str] = "_legacy_artifacts"

    def read(
        self,
        manifest_path: Path,
        expected_execution_id: str,
        expected_dataset_id: str,
    ) -> EDAInputArtifacts:
        """Load a manifest and verify all referenced Parquet artifacts."""

        if not isinstance(manifest_path, Path):
            raise TypeError("manifest_path must be a pathlib.Path.")

        if not isinstance(expected_execution_id, str):
            raise TypeError("expected_execution_id must be a string.")

        if not isinstance(expected_dataset_id, str):
            raise TypeError("expected_dataset_id must be a string.")

        if not manifest_path.is_absolute():
            raise ValueError("manifest_path must be absolute.")

        if not expected_dataset_id.strip():
            raise ValueError("expected_dataset_id cannot be empty.")

        self._validate_execution_id(expected_execution_id)

        try:
            self._validate_manifest_location(
                manifest_path,
                expected_execution_id,
            )

            payload = self._load_json(manifest_path)

            self._validate_schema_version(payload)

            execution = self._require_mapping(
                payload.get("execution"),
                "execution",
            )

            self._validate_execution(
                execution=execution,
                expected_execution_id=expected_execution_id,
                expected_dataset_id=expected_dataset_id,
            )

            stages = payload.get("stages")
            if not isinstance(stages, list):
                raise ETLManifestReadError(
                    "Manifest stages must be a JSON array."
                )

            artifacts = self._read_artifacts(
                payload.get("artifacts"),
                output_directory=manifest_path.parent.parent,
            )

            return EDAInputArtifacts(
                train_features=artifacts["train_features"],
                train_labels=artifacts["train_labels"],
                test_features=artifacts["test_features"],
                sample_submission=artifacts["sample_submission"],
            )

        except ETLManifestReadError:
            raise

        except (OSError, ValueError, TypeError, KeyError) as exc:
            raise ETLManifestReadError(
                f"Unable to read ETL manifest {manifest_path}: {exc}"
            ) from exc

    def read_legacy_artifact_record(
        self,
        record_path: Path,
        expected_execution_id: str,
        expected_dataset_id: str,
    ) -> EDAInputArtifacts:
        """Read a verified legacy artifact record without claiming
        that an ETL execution report exists.
        """

        if not isinstance(record_path, Path):
            raise TypeError("record_path must be a pathlib.Path.")

        if not record_path.is_absolute():
            raise ValueError("record_path must be absolute.")

        if not isinstance(expected_execution_id, str):
            raise TypeError("expected_execution_id must be a string.")

        if not isinstance(expected_dataset_id, str):
            raise TypeError("expected_dataset_id must be a string.")

        if not expected_dataset_id.strip():
            raise ValueError("expected_dataset_id cannot be empty.")

        self._validate_execution_id(expected_execution_id)

        try:
            self._validate_legacy_record_location(
                record_path,
                expected_execution_id,
            )

            payload = self._load_json(record_path)

            if payload.get("schema_version") != (
                self._LEGACY_RECORD_SCHEMA_VERSION
            ):
                raise ETLManifestReadError(
                    "Unsupported legacy artifact record schema."
                )

            if payload.get("record_type") != self._LEGACY_RECORD_TYPE:
                raise ETLManifestReadError(
                    "Invalid legacy artifact record type."
                )

            source_execution = self._require_mapping(
                payload.get("source_execution"),
                "source_execution",
            )

            if source_execution.get("execution_id") != (
                expected_execution_id
            ):
                raise ETLManifestReadError(
                    "Legacy record execution ID mismatch."
                )

            if source_execution.get("dataset_id") != (
                expected_dataset_id
            ):
                raise ETLManifestReadError(
                    "Legacy record dataset ID mismatch."
                )

            if source_execution.get("execution_report_available") is not False:
                raise ETLManifestReadError(
                    "Legacy record must explicitly declare that "
                    "the ETL execution report is unavailable."
                )

            artifacts = self._read_artifacts(
                payload.get("artifacts"),
                output_directory=record_path.parent.parent,
            )

            return EDAInputArtifacts(
                train_features=artifacts["train_features"],
                train_labels=artifacts["train_labels"],
                test_features=artifacts["test_features"],
                sample_submission=artifacts["sample_submission"],
            )

        except ETLManifestReadError:
            raise

        except (OSError, ValueError, TypeError, KeyError, RuntimeError) as exc:
            raise ETLManifestReadError(
                f"Unable to read legacy artifact record "
                f"{record_path}: {exc}"
            ) from exc
    @classmethod
    def _load_json(
        cls,
        manifest_path: Path,
    ) -> dict[str, object]:
        try:
            manifest_stat = manifest_path.lstat()
        except OSError as exc:
            raise ETLManifestReadError(
                f"Cannot inspect ETL manifest: {manifest_path}"
            ) from exc

        if stat.S_ISLNK(manifest_stat.st_mode):
            raise ETLManifestReadError(
                "Symbolic-link manifests are not permitted."
            )

        if not stat.S_ISREG(manifest_stat.st_mode):
            raise ETLManifestReadError(
                "ETL manifest must be a regular file."
            )

        try:
            with manifest_path.open(
                "r",
                encoding="utf-8",
            ) as stream:
                payload = json.load(
                    stream,
                    object_pairs_hook=cls._reject_duplicate_keys,
                    parse_constant=cls._reject_nonstandard_constant,
                )
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise ETLManifestReadError(
                f"ETL manifest contains invalid JSON: {exc}"
            ) from exc

        return cls._require_mapping(payload, "manifest")

    @staticmethod
    def _reject_duplicate_keys(
        pairs: list[tuple[str, object]],
    ) -> dict[str, object]:
        result: dict[str, object] = {}

        for key, value in pairs:
            if key in result:
                raise ETLManifestReadError(
                    f"Duplicate JSON key detected: {key}"
                )
            result[key] = value

        return result

    @staticmethod
    def _reject_nonstandard_constant(value: str) -> None:
        raise ETLManifestReadError(
            f"Non-standard JSON numeric constant is forbidden: {value}"
        )

    @classmethod
    def _validate_schema_version(
        cls,
        payload: dict[str, object],
    ) -> None:
        version = payload.get("schema_version")

        if version != cls._SCHEMA_VERSION:
            raise ETLManifestReadError(
                f"Unsupported ETL manifest schema version: {version!r}. "
                f"Expected {cls._SCHEMA_VERSION!r}."
            )

    @classmethod
    def _validate_execution(
        cls,
        execution: dict[str, object],
        expected_execution_id: str,
        expected_dataset_id: str,
    ) -> None:
        execution_id = execution.get("execution_id")
        dataset_id = execution.get("dataset_id")
        status = execution.get("status")

        if execution_id != expected_execution_id:
            raise ETLManifestReadError(
                "Manifest execution ID does not match the requested ID."
            )

        if dataset_id != expected_dataset_id:
            raise ETLManifestReadError(
                "Manifest dataset ID does not match the configured dataset."
            )

        if status != "success":
            raise ETLManifestReadError(
                f"EDA requires a successful ETL execution; received "
                f"status {status!r}."
            )

    @classmethod
    def _read_artifacts(
        cls,
        raw_artifacts: object,
        output_directory: Path,
    ) -> dict[str, ETLArtifact]:
        if not isinstance(raw_artifacts, list):
            raise ETLManifestReadError(
                "Manifest artifacts must be a JSON array."
            )

        if len(raw_artifacts) != len(cls._EXPECTED_ARTIFACTS):
            raise ETLManifestReadError(
                "Manifest must contain exactly four ETL artifacts."
            )


        try:
            output_directory_stat = output_directory.lstat()
        except OSError as exc:
            raise ETLManifestReadError(
                f"Cannot inspect ETL output directory: {output_directory}"
            ) from exc

        if stat.S_ISLNK(output_directory_stat.st_mode):
            raise ETLManifestReadError(
                "ETL output directory cannot be a symbolic link."
            )

        if not stat.S_ISDIR(output_directory_stat.st_mode):
            raise ETLManifestReadError(
                "ETL output path must be a directory."
            )

        resolved_output_directory = output_directory.resolve(strict=True)


        artifact_map: dict[str, ETLArtifact] = {}

        for index, raw_artifact in enumerate(raw_artifacts):
            metadata = cls._require_mapping(
                raw_artifact,
                f"artifacts[{index}]",
            )

            artifact = cls._build_artifact(
                metadata,
                resolved_output_directory,
            )

            if artifact.artifact_name in artifact_map:
                raise ETLManifestReadError(
                    f"Duplicate artifact name: {artifact.artifact_name}"
                )

            artifact_map[artifact.artifact_name] = artifact

        actual_names = frozenset(artifact_map)

        if actual_names != cls._EXPECTED_ARTIFACTS:
            missing = cls._EXPECTED_ARTIFACTS - actual_names
            unexpected = actual_names - cls._EXPECTED_ARTIFACTS

            raise ETLManifestReadError(
                f"ETL artifact set mismatch. "
                f"Missing={sorted(missing)}, "
                f"unexpected={sorted(unexpected)}."
            )

        return artifact_map

    @classmethod
    def _build_artifact(
        cls,
        metadata: dict[str, object],
        output_directory: Path,
    ) -> ETLArtifact:
        artifact_name = cls._require_string(
            metadata.get("artifact_name"),
            "artifact_name",
        )

        raw_path = cls._require_string(
            metadata.get("path"),
            f"{artifact_name}.path",
        )

        artifact_path = Path(raw_path)

        if not artifact_path.is_absolute():
            wsl_parts = raw_path.replace("\\", "/").split("/")
            if (
                len(wsl_parts) >= 4
                and wsl_parts[1].casefold() == "mnt"
                and len(wsl_parts[2]) == 1
                and wsl_parts[2].isalpha()
            ):
                artifact_path = Path(
                    f"{wsl_parts[2].upper()}:/{'/'.join(wsl_parts[3:])}"
                )
            else:
                raise ETLManifestReadError(
                    f"{artifact_name} path must be absolute."
                )

        # Manifests may be moved between Windows and WSL. Preserve the
        # recorded path when it exists; otherwise resolve the artifact by
        # its filename under this execution directory and verify it below.
        if not artifact_path.is_file():
            portable_path = output_directory / artifact_path.name
            if portable_path.is_file():
                artifact_path = portable_path

        artifact_format = cls._require_string(
            metadata.get("format"),
            f"{artifact_name}.format",
        )

        if artifact_format.lower() != "parquet":
            raise ETLManifestReadError(
                f"{artifact_name} must use Parquet format."
            )

        row_count = cls._require_nonnegative_integer(
            metadata.get("row_count"),
            f"{artifact_name}.row_count",
        )

        column_count = cls._require_nonnegative_integer(
            metadata.get("column_count"),
            f"{artifact_name}.column_count",
        )

        size_bytes = cls._require_nonnegative_integer(
            metadata.get("size_bytes"),
            f"{artifact_name}.size_bytes",
        )

        sha256 = cls._require_string(
            metadata.get("sha256"),
            f"{artifact_name}.sha256",
        )

        if not cls._SHA256_PATTERN.fullmatch(sha256):
            raise ETLManifestReadError(
                f"{artifact_name} has an invalid SHA-256 digest."
            )

        try:
            file_stat = artifact_path.lstat()
        except OSError as exc:
            raise ETLManifestReadError(
                f"Cannot inspect artifact {artifact_name}: "
                f"{artifact_path}"
            ) from exc

        if stat.S_ISLNK(file_stat.st_mode):
            raise ETLManifestReadError(
                f"Symbolic-link artifact is not permitted: {artifact_path}"
            )

        if not stat.S_ISREG(file_stat.st_mode):
            raise ETLManifestReadError(
                f"Artifact is not a regular file: {artifact_path}"
            )

        resolved_artifact_path = artifact_path.resolve(strict=True)

        if not resolved_artifact_path.is_relative_to(
            output_directory
        ):
            raise ETLManifestReadError(
                f"Artifact {artifact_name} is outside the ETL output "
                "directory."
            )

        if file_stat.st_size != size_bytes:
            raise ETLManifestReadError(
                f"Artifact size mismatch for {artifact_name}: "
                f"expected {size_bytes}, found {file_stat.st_size}."
            )

        actual_sha256 = cls._calculate_sha256(
            resolved_artifact_path
        )

        if actual_sha256 != sha256:
            raise ETLManifestReadError(
                f"SHA-256 mismatch for artifact {artifact_name}."
            )

        return ETLArtifact(
            artifact_name=artifact_name,
            path=resolved_artifact_path,
            format=artifact_format,
            row_count=row_count,
            column_count=column_count,
            size_bytes=size_bytes,
            sha256=sha256,
        )

    @classmethod
    def _calculate_sha256(
        cls,
        path: Path,
    ) -> str:
        digest = hashlib.sha256()

        with path.open("rb") as stream:
            while chunk := stream.read(cls._HASH_BUFFER_SIZE):
                digest.update(chunk)

        return digest.hexdigest()

    @staticmethod
    def _validate_manifest_location(
        manifest_path: Path,
        expected_execution_id: str,
    ) -> None:
        if manifest_path.name != f"{expected_execution_id}.json":
            raise ETLManifestReadError(
                "Manifest filename does not match the execution ID."
            )

        executions_directory = manifest_path.parent

        if executions_directory.name != "_executions":
            raise ETLManifestReadError(
                "Manifest must be inside the _executions directory."
            )

        try:
            directory_stat = executions_directory.lstat()
        except OSError as exc:
            raise ETLManifestReadError(
                f"Cannot inspect manifest directory: {executions_directory}"
            ) from exc

        if stat.S_ISLNK(directory_stat.st_mode):
            raise ETLManifestReadError(
                "Manifest directory cannot be a symbolic link."
            )

        if not stat.S_ISDIR(directory_stat.st_mode):
            raise ETLManifestReadError(
                "Manifest parent must be a directory."
            )

    @staticmethod
    def _validate_legacy_record_location(
        record_path: Path,
        expected_execution_id: str,
    ) -> None:
        if record_path.name != f"{expected_execution_id}.json":
            raise ETLManifestReadError(
                "Legacy record filename does not match execution ID."
            )

        directory = record_path.parent

        if directory.name != "_legacy_artifacts":
            raise ETLManifestReadError(
                "Legacy record must be inside _legacy_artifacts."
            )

        try:
            directory_stat = directory.lstat()
        except OSError as exc:
            raise ETLManifestReadError(
                f"Cannot inspect legacy record directory: {directory}"
            ) from exc

        if stat.S_ISLNK(directory_stat.st_mode):
            raise ETLManifestReadError(
                "Legacy record directory cannot be a symbolic link."
            )

        if not stat.S_ISDIR(directory_stat.st_mode):
            raise ETLManifestReadError(
                "Legacy record parent must be a directory."
            )
    @staticmethod
    def _validate_execution_id(execution_id: str) -> None:
        try:
            parsed = uuid.UUID(execution_id)
        except (ValueError, AttributeError) as exc:
            raise ETLManifestReadError(
                "Expected execution ID must be a valid UUID."
            ) from exc

        if str(parsed) != execution_id:
            raise ETLManifestReadError(
                "Expected execution ID must use canonical UUID format."
            )

    @staticmethod
    def _require_mapping(
        value: object,
        field_name: str,
    ) -> dict[str, object]:
        if not isinstance(value, dict):
            raise ETLManifestReadError(
                f"{field_name} must be a JSON object."
            )

        if not all(isinstance(key, str) for key in value):
            raise ETLManifestReadError(
                f"{field_name} contains a non-string key."
            )

        return value

    @staticmethod
    def _require_string(
        value: object,
        field_name: str,
    ) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ETLManifestReadError(
                f"{field_name} must be a non-empty string."
            )

        return value

    @staticmethod
    def _require_nonnegative_integer(
        value: object,
        field_name: str,
    ) -> int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ETLManifestReadError(
                f"{field_name} must be an integer."
            )

        if value < 0:
            raise ETLManifestReadError(
                f"{field_name} cannot be negative."
            )

        return value
