
from __future__ import annotations

import gc
import os
import uuid

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from fraud_detection_ml_service.modeling.models import (
    FeaturePartitionArtifacts,
)


class MatrixBuildError(RuntimeError):
    """Raised when model matrix construction fails."""


@dataclass(frozen=True, slots=True)
class ModelMatrixArtifact:
    """Persisted combined feature matrix for one partition."""

    matrix_path: Path
    row_count: int
    feature_count: int
    categorical_feature_indices: tuple[int, ...]
    dtype: str = "float32"

    def __post_init__(self) -> None:
        if not isinstance(self.matrix_path, Path):
            raise TypeError("matrix_path must be pathlib.Path.")

        if not self.matrix_path.is_absolute():
            raise ValueError("matrix_path must be absolute.")

        if not self.matrix_path.is_file():
            raise ValueError("Matrix artifact does not exist.")

        if (
            isinstance(self.row_count, bool)
            or not isinstance(self.row_count, int)
            or self.row_count <= 0
        ):
            raise ValueError("row_count must be a positive integer.")

        if (
            isinstance(self.feature_count, bool)
            or not isinstance(self.feature_count, int)
            or self.feature_count <= 0
        ):
            raise ValueError("feature_count must be a positive integer.")

        if self.dtype != "float32":
            raise ValueError("Unsupported matrix dtype.")

        if not isinstance(self.categorical_feature_indices, tuple):
            raise TypeError(
                "categorical_feature_indices must be a tuple."
            )

        if any(
            isinstance(index, bool) or not isinstance(index, int)
            for index in self.categorical_feature_indices
        ):
            raise TypeError(
                "Categorical feature indices must be integers."
            )

        if len(set(self.categorical_feature_indices)) != len(
            self.categorical_feature_indices
        ):
            raise ValueError("Duplicate categorical feature indices.")

        if any(
            index < 0 or index >= self.feature_count
            for index in self.categorical_feature_indices
        ):
            raise ValueError("Categorical feature index out of range.")


class ModelMatrixBuilder:
    """Build bounded-memory LightGBM-compatible feature matrices."""

    def __init__(self, batch_size: int = 2048) -> None:
        if (
            isinstance(batch_size, bool)
            or not isinstance(batch_size, int)
            or batch_size <= 0
        ):
            raise ValueError("batch_size must be a positive integer.")

        self.batch_size = batch_size

    def build(
        self,
        partition: FeaturePartitionArtifacts,
        output_path: Path,
        excluded_categorical_indices: tuple[int, ...] = (),
    ) -> ModelMatrixArtifact:
        if not isinstance(partition, FeaturePartitionArtifacts):
            raise TypeError("Invalid feature partition.")

        if not isinstance(output_path, Path):
            raise TypeError("output_path must be pathlib.Path.")

        if not output_path.is_absolute():
            raise ValueError("output_path must be absolute.")

        if output_path.suffix != ".npy":
            raise ValueError("Matrix output must use .npy extension.")

        if output_path.exists():
            raise FileExistsError(output_path)

        if not isinstance(excluded_categorical_indices, tuple):
            raise TypeError(
                "excluded_categorical_indices must be a tuple."
            )

        if any(
            isinstance(index, bool) or not isinstance(index, int)
            for index in excluded_categorical_indices
        ):
            raise MatrixBuildError(
                "Excluded categorical indices must be integers."
            )

        if len(set(excluded_categorical_indices)) != len(
            excluded_categorical_indices
        ):
            raise MatrixBuildError(
                "Duplicate excluded categorical indices."
            )

        if any(
            index < 0
            or index >= partition.categorical_feature_count
            for index in excluded_categorical_indices
        ):
            raise MatrixBuildError(
                "Excluded categorical index is out of range."
            )

        excluded = set(excluded_categorical_indices)

        retained_categorical_indices = tuple(
            index
            for index in range(partition.categorical_feature_count)
            if index not in excluded
        )

        if not retained_categorical_indices:
            raise MatrixBuildError(
                "At least one categorical feature must remain."
            )

        retained_categorical_count = len(
            retained_categorical_indices
        )

        feature_count = (
            partition.numeric_feature_count
            + retained_categorical_count
        )

        categorical_feature_indices = tuple(
            range(
                partition.numeric_feature_count,
                feature_count,
            )
        )

        output_path.parent.mkdir(parents=True, exist_ok=True)

        numeric = np.load(
            partition.numeric_features_path,
            mmap_mode="r",
            allow_pickle=False,
        )

        categorical = np.load(
            partition.categorical_features_path,
            mmap_mode="r",
            allow_pickle=False,
        )

        matrix: np.memmap | None = None

        temporary_path = output_path.with_name(
            f".{output_path.stem}.{uuid.uuid4().hex}.tmp.npy"
        )

        try:
            if numeric.shape != (
                partition.row_count,
                partition.numeric_feature_count,
            ):
                raise MatrixBuildError(
                    "Numeric matrix shape mismatch."
                )

            if categorical.shape != (
                partition.row_count,
                partition.categorical_feature_count,
            ):
                raise MatrixBuildError(
                    "Categorical matrix shape mismatch."
                )

            if numeric.dtype != np.float32:
                raise MatrixBuildError(
                    "Numeric matrix must be float32."
                )

            if categorical.dtype != np.int32:
                raise MatrixBuildError(
                    "Categorical matrix must be int32."
                )

            matrix = np.lib.format.open_memmap(
                temporary_path,
                mode="w+",
                dtype=np.float32,
                shape=(partition.row_count, feature_count),
            )

            for start in range(
                0,
                partition.row_count,
                self.batch_size,
            ):
                end = min(
                    start + self.batch_size,
                    partition.row_count,
                )

                numeric_batch = numeric[start:end]
                categorical_batch = categorical[start:end]

                if np.isinf(numeric_batch).any():
                    raise MatrixBuildError(
                        f"Infinite numeric value in rows {start}:{end}."
                    )

                if (categorical_batch < -1).any():
                    raise MatrixBuildError(
                        f"Invalid categorical code in rows {start}:{end}."
                    )

                matrix[
                    start:end,
                    :partition.numeric_feature_count,
                ] = numeric_batch

                matrix[
                    start:end,
                    partition.numeric_feature_count:,
                ] = categorical_batch[
                    :,
                    retained_categorical_indices,
                ]

            matrix.flush()

            del matrix
            matrix = None
            gc.collect()

            os.replace(
                temporary_path,
                output_path,
            )

        except Exception as exc:
            if matrix is not None:
                del matrix
                matrix = None

            gc.collect()
            temporary_path.unlink(missing_ok=True)

            if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                raise

            raise MatrixBuildError(
                f"Matrix construction failed: {exc}"
            ) from exc

        finally:
            del numeric
            del categorical
            gc.collect()

        return ModelMatrixArtifact(
            matrix_path=output_path,
            row_count=partition.row_count,
            feature_count=feature_count,
            categorical_feature_indices=(
                categorical_feature_indices
            ),
        )
