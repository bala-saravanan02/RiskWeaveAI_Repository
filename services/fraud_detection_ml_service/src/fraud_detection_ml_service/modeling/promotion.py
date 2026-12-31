
from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import numpy as np


class ModelPromotionError(RuntimeError):
    """Raised when model promotion evaluation cannot be completed."""


@dataclass(frozen=True, slots=True)
class PromotionDecision:
    """Immutable technical promotion assessment."""

    decision: str
    champion_execution_id: str
    challenger_execution_id: str
    champion_evaluation_id: str
    challenger_evaluation_id: str
    comparison_timestamp: str
    evaluation_population: Mapping[str, Any]
    metric_comparisons: Mapping[str, Mapping[str, Any]]
    compatibility_checks: Mapping[str, bool]
    artifact_sha256: Mapping[str, str]
    reasons: tuple[str, ...]
    independent_evaluation: bool
    deployment_authorized: bool = False


class ModelPromotionGate:
    """Validate model compatibility and compare champion/challenger metrics."""

    METRICS = (
        "roc_auc",
        "average_precision",
        "precision",
        "recall",
        "f1_score",
    )

    def __init__(self, metric_tolerance: float = 1e-12) -> None:
        if (
            isinstance(metric_tolerance, bool)
            or not isinstance(metric_tolerance, (int, float))
            or not math.isfinite(metric_tolerance)
            or metric_tolerance < 0
        ):
            raise ValueError(
                "metric_tolerance must be finite and non-negative."
            )

        self.metric_tolerance = float(metric_tolerance)

    @staticmethod
    def _read_json(path: Path) -> dict[str, Any]:
        if not path.is_file():
            raise ModelPromotionError(
                f"Required artifact does not exist: {path}"
            )

        try:
            with path.open("r", encoding="utf-8") as file:
                payload = json.load(file)
        except (OSError, json.JSONDecodeError) as exc:
            raise ModelPromotionError(
                f"Unable to read JSON artifact: {path}"
            ) from exc

        if not isinstance(payload, dict):
            raise ModelPromotionError(
                f"Expected JSON object: {path}"
            )

        return payload

    @staticmethod
    def _sha256(path: Path) -> str:
        if not path.is_file():
            raise ModelPromotionError(
                f"Cannot fingerprint missing artifact: {path}"
            )

        digest = hashlib.sha256()

        try:
            with path.open("rb") as file:
                while chunk := file.read(1024 * 1024):
                    digest.update(chunk)
        except OSError as exc:
            raise ModelPromotionError(
                f"Unable to fingerprint artifact: {path}"
            ) from exc

        return digest.hexdigest()

    @staticmethod
    def _fingerprint_transaction_ids(path: Path) -> tuple[str, int]:
        if not path.is_absolute() or not path.is_file():
            raise ModelPromotionError(
                "Validation transaction-ID artifact is missing or invalid."
            )

        try:
            transaction_ids = np.load(
                path,
                mmap_mode="r",
                allow_pickle=False,
            )
        except (OSError, ValueError) as exc:
            raise ModelPromotionError(
                "Unable to load validation transaction IDs."
            ) from exc

        if (
            transaction_ids.ndim != 1
            or transaction_ids.dtype != np.int64
            or transaction_ids.size == 0
        ):
            raise ModelPromotionError(
                "Validation transaction IDs must be a non-empty "
                "one-dimensional int64 array."
            )

        sorted_ids = np.sort(transaction_ids)

        if np.any(sorted_ids[1:] == sorted_ids[:-1]):
            raise ModelPromotionError(
                "Validation transaction IDs contain duplicates."
            )

        canonical_bytes = sorted_ids.astype(
            "<i8",
            copy=False,
        ).tobytes()

        return hashlib.sha256(canonical_bytes).hexdigest(), int(
            sorted_ids.size
        )

    @staticmethod
    def _require(
        condition: bool,
        message: str,
    ) -> None:
        if not condition:
            raise ModelPromotionError(message)

    def _load_version(
        self,
        training_root: Path,
        evaluation_root: Path,
        validation_transaction_ids_path: Path,
        require_recorded_fingerprint: bool,
    ) -> dict[str, Any]:
        if not training_root.is_absolute() or not evaluation_root.is_absolute():
            raise ValueError("Version directories must be absolute paths.")

        training_manifest_path = (
            training_root / "execution_manifest.json"
        )
        evaluation_manifest_path = (
            evaluation_root / "execution_manifest.json"
        )
        schema_path = training_root / "feature_schema.json"
        metrics_path = evaluation_root / "metrics" / "validation_metrics.json"

        training = self._read_json(training_manifest_path)
        evaluation = self._read_json(evaluation_manifest_path)
        schema = self._read_json(schema_path)
        metrics = self._read_json(metrics_path)

        self._require(
            training.get("status") == "completed",
            "Training execution is not completed.",
        )
        self._require(
            evaluation.get("status") == "completed",
            "Evaluation execution is not completed.",
        )

        training_id = training.get("execution_id")
        evaluation_id = evaluation.get("execution_id")

        self._require(
            isinstance(training_id, str) and bool(training_id),
            "Training execution ID is missing.",
        )
        self._require(
            isinstance(evaluation_id, str) and bool(evaluation_id),
            "Evaluation execution ID is missing.",
        )

        training_configuration = training.get("configuration", {})
        evaluation_configuration = evaluation.get("configuration", {})

        self._require(
            isinstance(training_configuration, dict)
            and isinstance(evaluation_configuration, dict),
            "Invalid execution configuration.",
        )

        self._require(
            evaluation_configuration.get("evaluation_type")
            == "chronological_validation",
            "Evaluation is not chronological validation.",
        )
        self._require(
            evaluation_configuration.get("holdout_evaluated") is False,
            "Holdout evaluation is prohibited in promotion comparison.",
        )
        self._require(
            evaluation.get("source_etl_execution_id")
            == training.get("source_etl_execution_id"),
            "Training and evaluation ETL lineage mismatch.",
        )
        self._require(
            evaluation_configuration.get("source_etl_execution_id")
            == training.get("source_etl_execution_id"),
            "Evaluation configuration ETL lineage mismatch.",
        )
        self._require(
            evaluation_configuration.get("training_execution_id")
            == training_id,
            "Evaluation references a different training execution.",
        )

        actual_fingerprint, transaction_id_count = (
            self._fingerprint_transaction_ids(
                validation_transaction_ids_path
            )
        )

        recorded_fingerprint = evaluation_configuration.get(
            "validation_transaction_ids_sha256"
        )

        if require_recorded_fingerprint:
            self._require(
                isinstance(recorded_fingerprint, str)
                and len(recorded_fingerprint) == 64,
                "Challenger evaluation is missing its recorded "
                "validation transaction-ID fingerprint.",
            )

        if recorded_fingerprint is not None:
            self._require(
                isinstance(recorded_fingerprint, str)
                and recorded_fingerprint == actual_fingerprint,
                "Recorded validation transaction-ID fingerprint mismatch.",
            )

        fingerprint_source = (
            "evaluation_manifest"
            if recorded_fingerprint is not None
            else "reconstructed_from_canonical_feature_artifact"
        )

        history = training.get("history", [])
        self._require(
            isinstance(history, list),
            "Training history is invalid.",
        )

        split_entries = [
            entry
            for entry in history
            if isinstance(entry, dict)
            and entry.get("stage") == "matrix_preparation"
        ]

        self._require(
            len(split_entries) == 1,
            "Training temporal split metadata is missing or ambiguous.",
        )

        split_details = split_entries[0].get("details", {})
        self._require(
            isinstance(split_details, dict),
            "Training split metadata is invalid.",
        )

        split_version = split_details.get("split_version")
        training_cutoff = split_details.get(
            "training_cutoff_transaction_dt"
        )
        validation_cutoff = split_details.get(
            "validation_cutoff_transaction_dt"
        )

        population = {
            "source_etl_execution_id": training.get(
                "source_etl_execution_id"
            ),
            "split_version": split_version,
            "training_cutoff_transaction_dt": training_cutoff,
            "validation_cutoff_transaction_dt": validation_cutoff,
            "training_rows": split_details.get("training_rows"),
            "validation_rows": split_details.get("validation_rows"),
            "feature_count": schema.get("total_feature_count"),
            "threshold": evaluation_configuration.get("threshold"),
            "evaluation_type": evaluation_configuration.get(
                "evaluation_type"
            ),
            "holdout_evaluated": evaluation_configuration.get(
                "holdout_evaluated"
            ),
            "validation_transaction_ids_sha256": actual_fingerprint,
            "validation_transaction_id_count": transaction_id_count,
        }

        self._require(
            population["split_version"]
            == evaluation_configuration.get("split_version"),
            "Training/evaluation split version mismatch.",
        )
        self._require(
            population["training_cutoff_transaction_dt"]
            == evaluation_configuration.get(
                "training_cutoff_transaction_dt"
            ),
            "Training cutoff mismatch.",
        )
        self._require(
            population["validation_cutoff_transaction_dt"]
            == evaluation_configuration.get(
                "validation_cutoff_transaction_dt"
            ),
            "Validation cutoff mismatch.",
        )
        self._require(
            population["training_rows"]
            == evaluation_configuration.get("training_rows"),
            "Training row count mismatch.",
        )
        self._require(
            population["validation_rows"]
            == evaluation_configuration.get("validation_rows"),
            "Validation row count mismatch.",
        )

        self._require(
            isinstance(schema.get("numeric_features"), list)
            and isinstance(schema.get("categorical_features"), list),
            "Feature schema is incomplete.",
        )
        self._require(
            len(schema["numeric_features"])
            + len(schema["categorical_features"])
            == schema.get("total_feature_count"),
            "Feature schema dimensions are inconsistent.",
        )

        for metric in self.METRICS:
            value = metrics.get(metric)

            self._require(
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                and math.isfinite(value)
                and 0.0 <= value <= 1.0,
                f"Invalid evaluation metric: {metric}",
            )

        for field in ("row_count", "fraud_count"):
            value = metrics.get(field)

            self._require(
                isinstance(value, int)
                and not isinstance(value, bool)
                and value > 0,
                f"Invalid evaluation population field: {field}",
            )

        self._require(
            metrics["row_count"] == population["validation_rows"],
            "Evaluation metric row count does not match validation population.",
        )
        self._require(
            transaction_id_count == population["validation_rows"],
            "Validation transaction-ID count does not match the declared population.",
        )
        self._require(
            metrics.get("threshold") == population["threshold"],
            "Evaluation metric threshold does not match its manifest.",
        )

        model_path_value = training.get("details", {}).get("model_path")

        self._require(
            isinstance(model_path_value, str) and bool(model_path_value),
            "Training model path is missing.",
        )

        model_path = Path(model_path_value)

        self._require(
            model_path.is_absolute() and model_path.is_file(),
            "Training model artifact is missing.",
        )

        return {
            "training_id": training_id,
            "evaluation_id": evaluation_id,
            "population": population,
            "schema": schema,
            "metrics": metrics,
            "model_path": model_path,
            "fingerprint_source": fingerprint_source,
            "fingerprints": {
                "model": self._sha256(model_path),
                "feature_schema": self._sha256(schema_path),
                "validation_metrics": self._sha256(metrics_path),
                "training_manifest": self._sha256(
                    training_manifest_path
                ),
                "evaluation_manifest": self._sha256(
                    evaluation_manifest_path
                ),
            },
        }

    def compare(
        self,
        *,
        champion_training_root: Path,
        champion_evaluation_root: Path,
        challenger_training_root: Path,
        challenger_evaluation_root: Path,
        validation_transaction_ids_path: Path,
        output_path: Path,
    ) -> PromotionDecision:
        if not isinstance(output_path, Path) or not output_path.is_absolute():
            raise ValueError("output_path must be an absolute Path.")

        champion = self._load_version(
            champion_training_root,
            champion_evaluation_root,
            validation_transaction_ids_path,
            require_recorded_fingerprint=False,
        )
        challenger = self._load_version(
            challenger_training_root,
            challenger_evaluation_root,
            validation_transaction_ids_path,
            require_recorded_fingerprint=True,
        )

        self._require(
            champion["training_id"] != challenger["training_id"],
            "Champion and challenger must be different model executions.",
        )

        self._require(
            champion["evaluation_id"] != challenger["evaluation_id"],
            "Champion and challenger must have separate evaluation executions.",
        )

        self._require(
            champion["population"] == challenger["population"],
            "Champion and challenger evaluation populations differ.",
        )

        self._require(
            champion["schema"] == challenger["schema"],
            "Champion and challenger feature schemas differ.",
        )

        self._require(
            champion["metrics"]["row_count"]
            == challenger["metrics"]["row_count"],
            "Evaluation row counts differ.",
        )
        self._require(
            champion["metrics"]["fraud_count"]
            == challenger["metrics"]["fraud_count"],
            "Evaluation fraud counts differ.",
        )
        self._require(
            champion["metrics"]["threshold"]
            == challenger["metrics"]["threshold"],
            "Evaluation thresholds differ.",
        )

        comparisons: dict[str, dict[str, Any]] = {}
        reasons: list[str] = []

        for metric in self.METRICS:
            baseline = float(champion["metrics"][metric])
            candidate = float(challenger["metrics"][metric])
            delta = candidate - baseline

            passed = delta >= -self.metric_tolerance

            comparisons[metric] = {
                "champion": baseline,
                "challenger": candidate,
                "delta": delta,
                "passed": passed,
            }

            if not passed:
                reasons.append(
                    f"{metric} regressed by {abs(delta):.8f}."
                )

        compatibility = {
            "execution_lineage_valid": True,
            "evaluation_completed": True,
            "same_source_dataset": True,
            "same_temporal_population": True,
            "validation_transaction_ids_verified": True,
            "champion_fingerprint_source": champion["fingerprint_source"],
            "challenger_fingerprint_source": challenger["fingerprint_source"],
            "same_feature_schema": True,
            "same_evaluation_threshold": True,
            "holdout_excluded": True,
        }

        decision_status = (
            "eligible_for_review"
            if not reasons
            else "rejected"
        )

        decision = PromotionDecision(
            decision=decision_status,
            champion_execution_id=champion["training_id"],
            challenger_execution_id=challenger["training_id"],
            champion_evaluation_id=champion["evaluation_id"],
            challenger_evaluation_id=challenger["evaluation_id"],
            comparison_timestamp=datetime.now(
                timezone.utc
            ).isoformat(),
            evaluation_population=champion["population"],
            metric_comparisons=comparisons,
            compatibility_checks=compatibility,
            artifact_sha256={
                **{
                    f"champion_{key}": value
                    for key, value in champion["fingerprints"].items()
                },
                **{
                    f"challenger_{key}": value
                    for key, value in challenger["fingerprints"].items()
                },
            },
            reasons=tuple(reasons),
            independent_evaluation=False,
            deployment_authorized=False,
        )

        if output_path.exists():
            raise ModelPromotionError(
                f"Promotion report already exists: {output_path}"
            )

        output_path.parent.mkdir(parents=True, exist_ok=True)

        temporary_path: Path | None = None

        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=output_path.parent,
                prefix=f".{output_path.name}.",
                suffix=".tmp",
                delete=False,
            ) as file:
                temporary_path = Path(file.name)

                json.dump(
                    asdict(decision),
                    file,
                    indent=2,
                    sort_keys=True,
                    allow_nan=False,
                )
                file.write("\n")
                file.flush()
                os.fsync(file.fileno())

            os.replace(temporary_path, output_path)

        except Exception as exc:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)

            raise ModelPromotionError(
                "Failed to persist promotion decision."
            ) from exc

        return decision
