
from __future__ import annotations

import uuid

from dataclasses import dataclass
from pathlib import Path
import math



@dataclass(frozen=True, slots=True)
class TemporalSplitConfig:
    """Immutable configuration for a three-way chronological split."""

    dataset_id: str
    source_etl_execution_id: str
    training_cutoff_transaction_dt: int
    validation_cutoff_transaction_dt: int

    memory_limit: str = "512MB"
    threads: int = 1

    def __post_init__(self) -> None:
        if not isinstance(self.dataset_id, str) or not self.dataset_id.strip():
            raise ValueError("dataset_id must be non-empty.")

        if not isinstance(self.source_etl_execution_id, str):
            raise TypeError("source_etl_execution_id must be a string.")

        try:
            parsed = uuid.UUID(self.source_etl_execution_id)
        except ValueError as exc:
            raise ValueError("Invalid source ETL UUID.") from exc

        if str(parsed) != self.source_etl_execution_id:
            raise ValueError("ETL UUID must use canonical format.")

        for name, value in (
            ("training_cutoff_transaction_dt", self.training_cutoff_transaction_dt),
            ("validation_cutoff_transaction_dt", self.validation_cutoff_transaction_dt),
        ):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer.")

        if self.training_cutoff_transaction_dt >= self.validation_cutoff_transaction_dt:
            raise ValueError("Training cutoff must precede validation cutoff.")

        if not isinstance(self.memory_limit, str) or not self.memory_limit.strip():
            raise ValueError("memory_limit must be non-empty.")

        if isinstance(self.threads, bool) or not isinstance(self.threads, int) or self.threads <= 0:
            raise ValueError("threads must be a positive integer.")


@dataclass(frozen=True, slots=True)
class TemporalPartitionMetrics:
    """Verified metrics for one chronological data partition."""

    partition_name: str
    row_count: int
    distinct_transaction_count: int
    fraud_count: int
    fraud_rate: float
    minimum_transaction_dt: int
    maximum_transaction_dt: int

    def __post_init__(self) -> None:
        if self.partition_name not in {"train", "validation", "holdout"}:
            raise ValueError("Unsupported partition name.")

        for name, value in (
            ("row_count", self.row_count),
            ("distinct_transaction_count", self.distinct_transaction_count),
            ("fraud_count", self.fraud_count),
            ("minimum_transaction_dt", self.minimum_transaction_dt),
            ("maximum_transaction_dt", self.maximum_transaction_dt),
        ):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer.")

        if self.row_count <= 0:
            raise ValueError("Partition cannot be empty.")

        if self.distinct_transaction_count != self.row_count:
            raise ValueError("Transaction IDs must be unique.")

        if not 0 <= self.fraud_count <= self.row_count:
            raise ValueError("Invalid fraud count.")

        if not math.isfinite(self.fraud_rate) or not 0 <= self.fraud_rate <= 1:
            raise ValueError("Invalid fraud rate.")

        if self.minimum_transaction_dt > self.maximum_transaction_dt:
            raise ValueError("Invalid timestamp range.")


@dataclass(frozen=True, slots=True)
class TemporalSplitReport:
    """Integrity report for a three-way chronological split."""

    dataset_id: str
    source_etl_execution_id: str

    training_cutoff_transaction_dt: int
    validation_cutoff_transaction_dt: int

    training: TemporalPartitionMetrics
    validation: TemporalPartitionMetrics
    holdout: TemporalPartitionMetrics

    total_row_count: int
    feature_count: int

    def __post_init__(self) -> None:
        if self.training.partition_name != "train":
            raise ValueError("Invalid training partition.")

        if self.validation.partition_name != "validation":
            raise ValueError("Invalid validation partition.")

        if self.holdout.partition_name != "holdout":
            raise ValueError("Invalid holdout partition.")

        if self.training_cutoff_transaction_dt >= self.validation_cutoff_transaction_dt:
            raise ValueError("Temporal cutoffs are not strictly ordered.")

        if self.training.maximum_transaction_dt > self.training_cutoff_transaction_dt:
            raise ValueError("Training exceeds its cutoff.")

        if not (
            self.training_cutoff_transaction_dt
            < self.validation.minimum_transaction_dt
            <= self.validation.maximum_transaction_dt
            <= self.validation_cutoff_transaction_dt
        ):
            raise ValueError("Validation violates its temporal boundaries.")

        if self.holdout.minimum_transaction_dt <= self.validation_cutoff_transaction_dt:
            raise ValueError("Holdout violates its temporal boundary.")

        if not (
            self.training.maximum_transaction_dt
            < self.validation.minimum_transaction_dt
            and self.validation.maximum_transaction_dt
            < self.holdout.minimum_transaction_dt
        ):
            raise ValueError("Partitions are not chronologically separated.")

        partition_rows = (
            self.training.row_count
            + self.validation.row_count
            + self.holdout.row_count
        )

        if self.total_row_count != partition_rows:
            raise ValueError("Partition row counts do not reconcile.")

        if isinstance(self.feature_count, bool) or not isinstance(self.feature_count, int) or self.feature_count <= 0:
            raise ValueError("feature_count must be positive.")


@dataclass(frozen=True, slots=True)
class FeatureExtractionConfig:
    """Configuration for bounded three-way feature extraction."""

    output_directory: Path

    batch_size: int = 2048
    memory_limit: str = "512MB"
    threads: int = 1
    overwrite: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.output_directory, Path):
            raise TypeError("output_directory must be pathlib.Path.")

        if not self.output_directory.is_absolute():
            raise ValueError("output_directory must be absolute.")

        if isinstance(self.batch_size, bool) or not isinstance(self.batch_size, int) or self.batch_size <= 0:
            raise ValueError("batch_size must be positive.")

        if not isinstance(self.memory_limit, str) or not self.memory_limit.strip():
            raise ValueError("memory_limit must be non-empty.")

        if isinstance(self.threads, bool) or not isinstance(self.threads, int) or self.threads <= 0:
            raise ValueError("threads must be positive.")

        if not isinstance(self.overwrite, bool):
            raise TypeError("overwrite must be boolean.")


@dataclass(frozen=True, slots=True)
class FeaturePartitionArtifacts:
    """Memory-mapped arrays for one model-data partition."""

    numeric_features_path: Path
    categorical_features_path: Path
    labels_path: Path
    transaction_ids_path: Path

    row_count: int
    numeric_feature_count: int
    categorical_feature_count: int

    def __post_init__(self) -> None:
        paths = (
            self.numeric_features_path,
            self.categorical_features_path,
            self.labels_path,
            self.transaction_ids_path,
        )

        for path in paths:
            if not isinstance(path, Path) or not path.is_absolute():
                raise ValueError("Artifact paths must be absolute Path objects.")

        if len(set(paths)) != len(paths):
            raise ValueError("Artifact paths must be distinct.")

        for name, value in (
            ("row_count", self.row_count),
            ("numeric_feature_count", self.numeric_feature_count),
            ("categorical_feature_count", self.categorical_feature_count),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer.")


@dataclass(frozen=True, slots=True)
class FeatureExtractionArtifacts:
    """Complete output manifest for three-way feature extraction."""

    training: FeaturePartitionArtifacts
    validation: FeaturePartitionArtifacts
    holdout: FeaturePartitionArtifacts

    category_vocabulary_path: Path

    numeric_feature_names: tuple[str, ...]
    categorical_feature_names: tuple[str, ...]

    source_etl_execution_id: str

    training_cutoff_transaction_dt: int
    validation_cutoff_transaction_dt: int

    split_version: str = "temporal_70_10_20"

    def __post_init__(self) -> None:
        partitions = (self.training, self.validation, self.holdout)

        if not all(isinstance(p, FeaturePartitionArtifacts) for p in partitions):
            raise TypeError("All partitions must be FeaturePartitionArtifacts.")

        if not isinstance(self.category_vocabulary_path, Path):
            raise TypeError("category_vocabulary_path must be a Path.")

        if not self.category_vocabulary_path.is_absolute():
            raise ValueError("Vocabulary path must be absolute.")

        if not self.numeric_feature_names or not self.categorical_feature_names:
            raise ValueError("Feature names cannot be empty.")

        if len(set(self.numeric_feature_names)) != len(self.numeric_feature_names):
            raise ValueError("Duplicate numeric feature names.")

        if len(set(self.categorical_feature_names)) != len(self.categorical_feature_names):
            raise ValueError("Duplicate categorical feature names.")

        if set(self.numeric_feature_names) & set(self.categorical_feature_names):
            raise ValueError("Numeric and categorical features overlap.")

        if self.training_cutoff_transaction_dt >= self.validation_cutoff_transaction_dt:
            raise ValueError("Invalid temporal cutoffs.")

        if not isinstance(self.split_version, str) or not self.split_version.strip():
            raise ValueError("split_version must be non-empty.")

        expected_numeric = len(self.numeric_feature_names)
        expected_categorical = len(self.categorical_feature_names)

        for partition in partitions:
            if partition.numeric_feature_count != expected_numeric:
                raise ValueError("Numeric feature dimension mismatch.")

            if partition.categorical_feature_count != expected_categorical:
                raise ValueError("Categorical feature dimension mismatch.")


@dataclass(frozen=True, slots=True)
class ModelTrainingConfig:
    """Reproducible configuration for the initial LightGBM baseline."""

    output_directory: Path

    num_boost_round: int = 1000
    early_stopping_rounds: int = 100
    log_period: int = 50

    num_threads: int = 1
    random_seed: int = 42

    num_leaves: int = 31
    learning_rate: float = 0.05
    max_bin: int = 127
    min_data_in_leaf: int = 100

    feature_fraction: float = 0.8
    bagging_fraction: float = 0.8
    bagging_freq: int = 1

    lambda_l1: float = 0.0
    lambda_l2: float = 5.0

    evaluation_threshold: float = 0.5
    overwrite: bool = False
    checkpoint_interval: int = 100

    def __post_init__(self) -> None:
        if not isinstance(self.output_directory, Path):
            raise TypeError("output_directory must be pathlib.Path.")

        if not self.output_directory.is_absolute():
            raise ValueError("output_directory must be absolute.")

        for name, value in (
            ("num_boost_round", self.num_boost_round),
            ("early_stopping_rounds", self.early_stopping_rounds),
            ("log_period", self.log_period),
            ("num_threads", self.num_threads),
            ("num_leaves", self.num_leaves),
            ("max_bin", self.max_bin),
            ("min_data_in_leaf", self.min_data_in_leaf),
            ("checkpoint_interval", self.checkpoint_interval),
        ):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer.")

            if value <= 0:
                raise ValueError(f"{name} must be positive.")

        if (
            isinstance(self.random_seed, bool)
            or not isinstance(self.random_seed, int)
            or self.random_seed < 0
        ):
            raise ValueError("random_seed must be a non-negative integer.")

        for name, value in (
            ("learning_rate", self.learning_rate),
            ("feature_fraction", self.feature_fraction),
            ("bagging_fraction", self.bagging_fraction),
            ("evaluation_threshold", self.evaluation_threshold),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                raise ValueError(f"{name} must be finite and numeric.")

        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive.")

        if not 0 < self.feature_fraction <= 1:
            raise ValueError("feature_fraction must be in (0, 1].")

        if not 0 < self.bagging_fraction <= 1:
            raise ValueError("bagging_fraction must be in (0, 1].")

        if not 0 <= self.evaluation_threshold <= 1:
            raise ValueError("evaluation_threshold must be in [0, 1].")

        for name, value in (
            ("lambda_l1", self.lambda_l1),
            ("lambda_l2", self.lambda_l2),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value < 0
            ):
                raise ValueError(f"{name} must be finite and non-negative.")

        if not isinstance(self.overwrite, bool):
            raise TypeError("overwrite must be a boolean.")



@dataclass(frozen=True, slots=True)
class ModelEvaluationMetrics:
    """Binary classification metrics for one evaluated partition."""

    row_count: int
    fraud_count: int

    roc_auc: float
    average_precision: float

    precision: float
    recall: float
    f1_score: float

    true_positives: int
    true_negatives: int
    false_positives: int
    false_negatives: int

    threshold: float

    def __post_init__(self) -> None:
        for name, value in (
            ("row_count", self.row_count),
            ("fraud_count", self.fraud_count),
            ("true_positives", self.true_positives),
            ("true_negatives", self.true_negatives),
            ("false_positives", self.false_positives),
            ("false_negatives", self.false_negatives),
        ):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer.")

            if value < 0:
                raise ValueError(f"{name} cannot be negative.")

        if self.row_count <= 0:
            raise ValueError("row_count must be positive.")

        if self.fraud_count > self.row_count:
            raise ValueError("fraud_count cannot exceed row_count.")

        if (
            self.true_positives
            + self.true_negatives
            + self.false_positives
            + self.false_negatives
            != self.row_count
        ):
            raise ValueError("Confusion matrix does not match row_count.")

        if (
            self.true_positives + self.false_negatives
            != self.fraud_count
        ):
            raise ValueError("Confusion matrix does not match fraud_count.")

        for name, value in (
            ("roc_auc", self.roc_auc),
            ("average_precision", self.average_precision),
            ("precision", self.precision),
            ("recall", self.recall),
            ("f1_score", self.f1_score),
            ("threshold", self.threshold),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                raise ValueError(f"{name} must be finite and numeric.")

            if not 0 <= value <= 1:
                raise ValueError(f"{name} must be in [0, 1].")

@dataclass(frozen=True, slots=True)
class ModelTrainingReport:
    """Immutable execution report for a trained classification model."""

    execution_id: str
    source_etl_execution_id: str

    training_row_count: int
    validation_row_count: int
    feature_count: int

    best_iteration: int
    training_duration_seconds: float

    validation_metrics: ModelEvaluationMetrics

    model_path: Path
    metrics_path: Path
    configuration_path: Path

    def __post_init__(self) -> None:
        for name, value in (
            ("execution_id", self.execution_id),
            ("source_etl_execution_id", self.source_etl_execution_id),
        ):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be non-empty.")

            try:
                parsed = uuid.UUID(value)
            except ValueError as exc:
                raise ValueError(f"{name} must be a UUID.") from exc

            if str(parsed) != value:
                raise ValueError(f"{name} must use canonical UUID format.")

        for name, value in (
            ("training_row_count", self.training_row_count),
            ("validation_row_count", self.validation_row_count),
            ("feature_count", self.feature_count),
            ("best_iteration", self.best_iteration),
        ):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer.")

            if value <= 0:
                raise ValueError(f"{name} must be positive.")

        if (
            isinstance(self.training_duration_seconds, bool)
            or not isinstance(self.training_duration_seconds, (int, float))
            or not math.isfinite(self.training_duration_seconds)
            or self.training_duration_seconds < 0
        ):
            raise ValueError("Invalid training duration.")

        for path in (
            self.model_path,
            self.metrics_path,
            self.configuration_path,
        ):
            if not isinstance(path, Path):
                raise TypeError("Training artifact paths must be Path objects.")

            if not path.is_absolute():
                raise ValueError("Training artifact paths must be absolute.")