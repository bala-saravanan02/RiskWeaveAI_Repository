
from __future__ import annotations

import math

from dataclasses import dataclass
from typing import Any, Final, Mapping, Sequence

import numpy as np
from scipy.stats import ks_2samp

from fraud_detection_ml_service.modeling.feature_contract import (
    IEEE_CIS_FEATURE_CONTRACT,
)


class FeatureDriftError(RuntimeError):
    """Raised when feature drift analysis cannot be completed safely."""


@dataclass(frozen=True, slots=True)
class FeatureDriftConfig:
    """Statistical and operational configuration for feature drift."""

    window_count: int = 4
    psi_bin_count: int = 10
    quantiles: tuple[float, ...] = (
        0.05,
        0.25,
        0.50,
        0.75,
        0.95,
    )
    smoothing: float = 1e-6
    fdr_alpha: float = 0.05
    minimum_population_rows: int = 2

    def __post_init__(self) -> None:
        integer_fields = {
            "window_count": self.window_count,
            "psi_bin_count": self.psi_bin_count,
            "minimum_population_rows": self.minimum_population_rows,
        }

        for name, value in integer_fields.items():
            if not isinstance(value, int) or isinstance(value, bool):
                raise ValueError(f"{name} must be an integer.")

        if self.window_count < 2:
            raise ValueError("window_count must be at least 2.")

        if self.psi_bin_count < 2:
            raise ValueError("psi_bin_count must be at least 2.")

        if self.minimum_population_rows < 2:
            raise ValueError(
                "minimum_population_rows must be at least 2."
            )

        if not isinstance(self.quantiles, tuple) or not self.quantiles:
            raise ValueError("quantiles must be a non-empty tuple.")

        for value in self.quantiles:
            if (
                not isinstance(value, (int, float))
                or isinstance(value, bool)
                or not math.isfinite(value)
                or not 0.0 < value < 1.0
            ):
                raise ValueError(
                    "Quantiles must be finite numeric values in (0, 1)."
                )

        if tuple(sorted(set(self.quantiles))) != self.quantiles:
            raise ValueError(
                "Quantiles must be unique and ascending."
            )

        if (
            not isinstance(self.smoothing, (int, float))
            or isinstance(self.smoothing, bool)
            or not math.isfinite(self.smoothing)
            or self.smoothing <= 0
        ):
            raise ValueError(
                "smoothing must be finite and positive."
            )

        if (
            not isinstance(self.fdr_alpha, (int, float))
            or isinstance(self.fdr_alpha, bool)
            or not math.isfinite(self.fdr_alpha)
            or not 0.0 < self.fdr_alpha < 1.0
        ):
            raise ValueError(
                "fdr_alpha must be finite and in (0, 1)."
            )


@dataclass(frozen=True, slots=True)
class FeatureDriftReport:
    """Immutable output of temporal feature drift analysis."""

    configuration: Mapping[str, Any]
    population_counts: Mapping[str, Any]
    numerical_results: tuple[Mapping[str, Any], ...]
    categorical_results: tuple[Mapping[str, Any], ...]
    statistical_test_count: int
    fdr_significant_test_count: int


class TemporalFeatureDriftAnalyzer:
    """
    Compare training-reference feature distributions against
    chronological validation windows.

    Numerical metrics:
      - Population Stability Index (PSI)
      - Two-sample Kolmogorov-Smirnov statistic and p-value
      - Benjamini-Hochberg adjusted q-value
      - Quantile movement
      - Missingness movement

    Categorical metrics:
      - Jensen-Shannon divergence
      - Maximum category-frequency movement
      - Missingness movement
      - Unseen-category movement

    Training is the fixed reference population.

    Validation is divided into chronological windows by the caller.

    The analyzer does not access holdout data, storage systems,
    model training, or artifact persistence.
    """

    POPULATIONS: Final[tuple[str, ...]] = (
        "unconditional",
        "fraud",
        "legitimate",
    )

    def __init__(
        self,
        config: FeatureDriftConfig | None = None,
    ) -> None:
        self.config = config or FeatureDriftConfig()

    def analyze(
        self,
        *,
        training_numeric: np.ndarray,
        training_categorical: np.ndarray,
        training_labels: np.ndarray,
        validation_numeric: np.ndarray,
        validation_categorical: np.ndarray,
        validation_labels: np.ndarray,
        validation_window_ids: np.ndarray,
        validation_categorical_missing: np.ndarray,
        validation_categorical_unseen: np.ndarray,
        numeric_feature_names: Sequence[str],
        categorical_feature_names: Sequence[str],
        category_vocabularies: Mapping[str, Mapping[str, int]],
    ) -> FeatureDriftReport:
        """Execute numerical and categorical distribution analysis."""

        arrays = self._validate_inputs(
            training_numeric=training_numeric,
            training_categorical=training_categorical,
            training_labels=training_labels,
            validation_numeric=validation_numeric,
            validation_categorical=validation_categorical,
            validation_labels=validation_labels,
            validation_window_ids=validation_window_ids,
            validation_categorical_missing=(
                validation_categorical_missing
            ),
            validation_categorical_unseen=(
                validation_categorical_unseen
            ),
            numeric_feature_names=numeric_feature_names,
            categorical_feature_names=categorical_feature_names,
            category_vocabularies=category_vocabularies,
        )

        training_numeric = arrays["training_numeric"]
        training_categorical = arrays["training_categorical"]
        training_labels = arrays["training_labels"]
        validation_numeric = arrays["validation_numeric"]
        validation_categorical = arrays["validation_categorical"]
        validation_labels = arrays["validation_labels"]
        window_ids = arrays["validation_window_ids"]
        categorical_missing = arrays["categorical_missing"]
        categorical_unseen = arrays["categorical_unseen"]

        numerical_results: list[dict[str, Any]] = []
        categorical_results: list[dict[str, Any]] = []
        population_counts: dict[str, Any] = {}

        training_population_masks = {
            "unconditional": np.ones(
                training_labels.shape,
                dtype=bool,
            ),
            "fraud": training_labels == 1,
            "legitimate": training_labels == 0,
        }

        validation_population_masks = {
            "unconditional": np.ones(
                validation_labels.shape,
                dtype=bool,
            ),
            "fraud": validation_labels == 1,
            "legitimate": validation_labels == 0,
        }

        for population in self.POPULATIONS:
            training_mask = training_population_masks[population]
            validation_mask = validation_population_masks[population]

            population_counts[population] = {
                "training_rows": int(training_mask.sum()),
                "validation_rows": int(validation_mask.sum()),
                "windows": {},
            }

            for window_id in range(self.config.window_count):
                target_mask = (
                    validation_mask & (window_ids == window_id)
                )

                population_counts[population]["windows"][
                    str(window_id)
                ] = {
                    "rows": int(target_mask.sum()),
                    "fraud_rows": int(
                        np.count_nonzero(
                            target_mask & (validation_labels == 1)
                        )
                    ),
                    "legitimate_rows": int(
                        np.count_nonzero(
                            target_mask & (validation_labels == 0)
                        )
                    ),
                }

        # Numerical analysis: process one feature at a time.
        for feature_index, feature_name in enumerate(
            numeric_feature_names
        ):
            reference_column = training_numeric[:, feature_index]
            target_column = validation_numeric[:, feature_index]

            reference_finite = np.isfinite(reference_column)
            target_finite = np.isfinite(target_column)

            reference_missing = ~reference_finite
            target_missing = ~target_finite

            # Fixed bins derived exclusively from the complete
            # training reference feature distribution.
            reference_values = reference_column[reference_finite]
            bin_edges = self._build_reference_bins(reference_values)

            for population in self.POPULATIONS:
                training_mask = training_population_masks[population]
                validation_population_mask = (
                    validation_population_masks[population]
                )

                reference_population = (
                    training_mask & reference_finite
                )
                reference_missing_population = (
                    training_mask & reference_missing
                )

                reference = reference_column[
                    reference_population
                ].astype(np.float64, copy=False)

                reference_total_rows = int(training_mask.sum())

                reference_missing_rate = (
                    float(reference_missing_population.sum())
                    / reference_total_rows
                )

                for window_id in range(self.config.window_count):
                    target_population = (
                        validation_population_mask
                        & (window_ids == window_id)
                    )

                    target_finite_population = (
                        target_population & target_finite
                    )

                    target_missing_population = (
                        target_population & target_missing
                    )

                    target = target_column[
                        target_finite_population
                    ].astype(np.float64, copy=False)

                    target_total_rows = int(target_population.sum())

                    target_missing_rate = (
                        float(target_missing_population.sum())
                        / target_total_rows
                    )

                    result = self._analyze_numeric_population(
                        feature_name=feature_name,
                        population=population,
                        window_id=window_id,
                        reference=reference,
                        target=target,
                        reference_total_rows=reference_total_rows,
                        target_total_rows=target_total_rows,
                        reference_missing_rate=reference_missing_rate,
                        target_missing_rate=target_missing_rate,
                        bin_edges=bin_edges,
                    )

                    numerical_results.append(result)

        # Categorical analysis: process one feature at a time.
        for feature_index, feature_name in enumerate(
            categorical_feature_names
        ):
            vocabulary = category_vocabularies[feature_name]
            vocabulary_size = len(vocabulary)

            reference_codes = training_categorical[:, feature_index]
            target_codes = validation_categorical[:, feature_index]

            reference_missing = reference_codes == -1
            target_missing = categorical_missing[:, feature_index]
            target_unseen = categorical_unseen[:, feature_index]

            for population in self.POPULATIONS:
                training_mask = training_population_masks[population]
                validation_population_mask = (
                    validation_population_masks[population]
                )

                reference_population_codes = reference_codes[
                    training_mask
                ]

                reference_population_missing = reference_missing[
                    training_mask
                ]

                for window_id in range(self.config.window_count):
                    target_population = (
                        validation_population_mask
                        & (window_ids == window_id)
                    )

                    result = self._analyze_categorical_population(
                        feature_name=feature_name,
                        population=population,
                        window_id=window_id,
                        reference_codes=reference_population_codes,
                        target_codes=target_codes[target_population],
                        reference_missing=reference_population_missing,
                        target_missing=target_missing[target_population],
                        target_unseen=target_unseen[target_population],
                        vocabulary_size=vocabulary_size,
                    )

                    categorical_results.append(result)

        statistical_test_count = (
            self._apply_benjamini_hochberg(
                numerical_results,
                alpha=self.config.fdr_alpha,
            )
        )

        significant_count = sum(
            1
            for result in numerical_results
            if result["ks_q_value"] is not None
            and result["ks_fdr_significant"]
        )

        return FeatureDriftReport(
            configuration={
                "window_count": self.config.window_count,
                "psi_bin_count": self.config.psi_bin_count,
                "quantiles": list(self.config.quantiles),
                "smoothing": self.config.smoothing,
                "fdr_alpha": self.config.fdr_alpha,
                "fdr_method": "Benjamini-Hochberg",
                "ks_method": "two-sided asymptotic",
                "reference_population": "training",
                "target_population": "chronological_validation_windows",
            },
            population_counts=population_counts,
            numerical_results=tuple(numerical_results),
            categorical_results=tuple(categorical_results),
            statistical_test_count=statistical_test_count,
            fdr_significant_test_count=significant_count,
        )


    def analyze_unlabeled(
        self,
        *,
        training_numeric: np.ndarray,
        training_categorical: np.ndarray,
        target_numeric: np.ndarray,
        target_categorical: np.ndarray,
        target_categorical_missing: np.ndarray,
        target_categorical_unseen: np.ndarray,
        numeric_feature_names: Sequence[str],
        categorical_feature_names: Sequence[str],
        category_vocabularies: Mapping[str, Mapping[str, int]],
    ) -> FeatureDriftReport:
        """Compare an unlabeled target population with training reference."""

        arrays = {
            "training_numeric": training_numeric,
            "training_categorical": training_categorical,
            "target_numeric": target_numeric,
            "target_categorical": target_categorical,
            "target_categorical_missing": target_categorical_missing,
            "target_categorical_unseen": target_categorical_unseen,
        }

        for name, value in arrays.items():
            if not isinstance(value, np.ndarray):
                raise FeatureDriftError(
                    f"{name} must be a NumPy array."
                )

        numeric_names = tuple(numeric_feature_names)
        categorical_names = tuple(categorical_feature_names)

        if numeric_names != IEEE_CIS_FEATURE_CONTRACT.numeric_features:
            raise FeatureDriftError(
                "Numeric feature names violate the canonical contract."
            )

        if (
            categorical_names
            != IEEE_CIS_FEATURE_CONTRACT.categorical_features
        ):
            raise FeatureDriftError(
                "Categorical feature names violate the canonical contract."
            )

        if set(category_vocabularies) != set(categorical_names):
            raise FeatureDriftError(
                "Category vocabulary names do not match the feature contract."
            )

        for name, matrix, columns in (
            ("training_numeric", training_numeric, len(numeric_names)),
            ("target_numeric", target_numeric, len(numeric_names)),
            (
                "training_categorical",
                training_categorical,
                len(categorical_names),
            ),
            (
                "target_categorical",
                target_categorical,
                len(categorical_names),
            ),
        ):
            if matrix.ndim != 2 or matrix.shape[1] != columns:
                raise FeatureDriftError(
                    f"{name} has an invalid matrix shape."
                )

        training_rows = training_numeric.shape[0]
        target_rows = target_numeric.shape[0]

        if training_rows < self.config.minimum_population_rows:
            raise FeatureDriftError(
                "Training reference population is too small."
            )

        if target_rows < self.config.minimum_population_rows:
            raise FeatureDriftError(
                "Unlabeled target population is too small."
            )

        if training_categorical.shape[0] != training_rows:
            raise FeatureDriftError(
                "Training numeric/categorical row counts differ."
            )

        if target_categorical.shape[0] != target_rows:
            raise FeatureDriftError(
                "Target numeric/categorical row counts differ."
            )

        expected_mask_shape = target_categorical.shape

        if (
            target_categorical_missing.shape != expected_mask_shape
            or target_categorical_unseen.shape != expected_mask_shape
        ):
            raise FeatureDriftError(
                "Target categorical status masks have invalid shapes."
            )

        if (
            target_categorical_missing.dtype != np.bool_
            or target_categorical_unseen.dtype != np.bool_
        ):
            raise FeatureDriftError(
                "Target categorical status masks must be boolean."
            )

        if (
            training_categorical.dtype != np.int32
            or target_categorical.dtype != np.int32
        ):
            raise FeatureDriftError(
                "Categorical matrices must contain int32 codes."
            )

        if (
            np.isinf(training_numeric).any()
            or np.isinf(target_numeric).any()
        ):
            raise FeatureDriftError(
                "Numerical matrices cannot contain infinite values."
            )

        if (
            np.any(training_categorical < -1)
            or np.any(target_categorical < -1)
        ):
            raise FeatureDriftError(
                "Categorical matrices contain invalid negative codes."
            )

        if np.any(
            target_categorical_missing & target_categorical_unseen
        ):
            raise FeatureDriftError(
                "A target category cannot be both missing and unseen."
            )

        if not np.array_equal(
            target_categorical_missing | target_categorical_unseen,
            target_categorical == -1,
        ):
            raise FeatureDriftError(
                "Target category status masks conflict with encoded codes."
            )

        numerical_results: list[dict[str, Any]] = []
        categorical_results: list[dict[str, Any]] = []

        # Numerical analysis: one feature at a time.
        for feature_index, feature_name in enumerate(numeric_names):
            reference_column = training_numeric[:, feature_index]
            target_column = target_numeric[:, feature_index]

            reference_finite = np.isfinite(reference_column)
            target_finite = np.isfinite(target_column)

            reference = reference_column[reference_finite].astype(
                np.float64,
                copy=False,
            )
            target = target_column[target_finite].astype(
                np.float64,
                copy=False,
            )

            reference_missing_rate = float(
                1.0 - reference_finite.mean()
            )
            target_missing_rate = float(
                1.0 - target_finite.mean()
            )

            bin_edges = self._build_reference_bins(reference)

            result = self._analyze_numeric_population(
                feature_name=feature_name,
                population="unlabeled",
                window_id=0,
                reference=reference,
                target=target,
                reference_total_rows=training_rows,
                target_total_rows=target_rows,
                reference_missing_rate=reference_missing_rate,
                target_missing_rate=target_missing_rate,
                bin_edges=bin_edges,
            )

            numerical_results.append(result)

        # Categorical analysis: one feature at a time.
        for feature_index, feature_name in enumerate(categorical_names):
            vocabulary_size = len(category_vocabularies[feature_name])

            reference_codes = training_categorical[:, feature_index]
            target_codes = target_categorical[:, feature_index]

            if (
                np.any(reference_codes >= vocabulary_size)
                or np.any(target_codes >= vocabulary_size)
            ):
                raise FeatureDriftError(
                    f"Invalid vocabulary code for {feature_name}."
                )

            reference_missing = reference_codes == -1

            result = self._analyze_categorical_population(
                feature_name=feature_name,
                population="unlabeled",
                window_id=0,
                reference_codes=reference_codes,
                target_codes=target_codes,
                reference_missing=reference_missing,
                target_missing=target_categorical_missing[:, feature_index],
                target_unseen=target_categorical_unseen[:, feature_index],
                vocabulary_size=vocabulary_size,
            )

            categorical_results.append(result)

        statistical_test_count = self._apply_benjamini_hochberg(
            numerical_results,
            alpha=self.config.fdr_alpha,
        )

        significant_count = sum(
            1
            for result in numerical_results
            if result["ks_q_value"] is not None
            and result["ks_fdr_significant"]
        )

        return FeatureDriftReport(
            configuration={
                "analysis_mode": "unlabeled_batch",
                "window_count": 1,
                "psi_bin_count": self.config.psi_bin_count,
                "quantiles": list(self.config.quantiles),
                "smoothing": self.config.smoothing,
                "fdr_alpha": self.config.fdr_alpha,
                "fdr_method": "Benjamini-Hochberg",
                "ks_method": "two-sided asymptotic",
                "reference_population": "training",
                "target_population": "unlabeled",
            },
            population_counts={
                "training": training_rows,
                "unlabeled": target_rows,
            },
            numerical_results=tuple(numerical_results),
            categorical_results=tuple(categorical_results),
            statistical_test_count=statistical_test_count,
            fdr_significant_test_count=significant_count,
        )

    def _validate_inputs(
        self,
        *,
        training_numeric: np.ndarray,
        training_categorical: np.ndarray,
        training_labels: np.ndarray,
        validation_numeric: np.ndarray,
        validation_categorical: np.ndarray,
        validation_labels: np.ndarray,
        validation_window_ids: np.ndarray,
        validation_categorical_missing: np.ndarray,
        validation_categorical_unseen: np.ndarray,
        numeric_feature_names: Sequence[str],
        categorical_feature_names: Sequence[str],
        category_vocabularies: Mapping[str, Mapping[str, int]],
    ) -> dict[str, np.ndarray]:

        arrays = {
            "training_numeric": training_numeric,
            "training_categorical": training_categorical,
            "training_labels": training_labels,
            "validation_numeric": validation_numeric,
            "validation_categorical": validation_categorical,
            "validation_labels": validation_labels,
            "validation_window_ids": validation_window_ids,
            "categorical_missing": validation_categorical_missing,
            "categorical_unseen": validation_categorical_unseen,
        }

        for name, value in arrays.items():
            if not isinstance(value, np.ndarray):
                raise FeatureDriftError(
                    f"{name} must be a NumPy array."
                )

        numeric_names = tuple(numeric_feature_names)
        categorical_names = tuple(categorical_feature_names)

        if numeric_names != IEEE_CIS_FEATURE_CONTRACT.numeric_features:
            raise FeatureDriftError(
                "Numeric feature names do not match the canonical "
                "feature contract and ordering."
            )

        if (
            categorical_names
            != IEEE_CIS_FEATURE_CONTRACT.categorical_features
        ):
            raise FeatureDriftError(
                "Categorical feature names do not match the canonical "
                "feature contract and ordering."
            )

        expected_numeric = len(numeric_names)
        expected_categorical = len(categorical_names)

        for name, matrix, expected_columns in (
            ("training_numeric", training_numeric, expected_numeric),
            ("validation_numeric", validation_numeric, expected_numeric),
            (
                "training_categorical",
                training_categorical,
                expected_categorical,
            ),
            (
                "validation_categorical",
                validation_categorical,
                expected_categorical,
            ),
        ):
            if matrix.ndim != 2:
                raise FeatureDriftError(
                    f"{name} must be two-dimensional."
                )

            if matrix.shape[1] != expected_columns:
                raise FeatureDriftError(
                    f"{name} feature dimension mismatch."
                )

        training_rows = training_numeric.shape[0]
        validation_rows = validation_numeric.shape[0]

        if training_rows == 0 or validation_rows == 0:
            raise FeatureDriftError(
                "Training and validation partitions must be non-empty."
            )

        if training_categorical.shape[0] != training_rows:
            raise FeatureDriftError(
                "Training numeric and categorical row counts differ."
            )

        if validation_categorical.shape[0] != validation_rows:
            raise FeatureDriftError(
                "Validation numeric and categorical row counts differ."
            )

        if training_labels.shape != (training_rows,):
            raise FeatureDriftError(
                "Training label shape does not match training rows."
            )

        if validation_labels.shape != (validation_rows,):
            raise FeatureDriftError(
                "Validation label shape does not match validation rows."
            )

        if validation_window_ids.shape != (validation_rows,):
            raise FeatureDriftError(
                "Window ID shape does not match validation rows."
            )

        expected_mask_shape = validation_categorical.shape

        if (
            validation_categorical_missing.shape != expected_mask_shape
            or validation_categorical_unseen.shape != expected_mask_shape
        ):
            raise FeatureDriftError(
                "Categorical status mask shape mismatch."
            )

        expected_dtypes = (
            (training_labels, np.uint8, "training labels"),
            (validation_labels, np.uint8, "validation labels"),
            (
                training_categorical,
                np.int32,
                "training categorical codes",
            ),
            (
                validation_categorical,
                np.int32,
                "validation categorical codes",
            ),
            (
                validation_categorical_missing,
                np.bool_,
                "categorical missing mask",
            ),
            (
                validation_categorical_unseen,
                np.bool_,
                "categorical unseen mask",
            ),
        )

        for array, expected_dtype, description in expected_dtypes:
            if array.dtype != expected_dtype:
                raise FeatureDriftError(
                    f"{description} must have dtype {expected_dtype}."
                )

        if not np.issubdtype(
            training_numeric.dtype,
            np.floating,
        ):
            raise FeatureDriftError(
                "Training numeric features must use a floating dtype."
            )

        if not np.issubdtype(
            validation_numeric.dtype,
            np.floating,
        ):
            raise FeatureDriftError(
                "Validation numeric features must use a floating dtype."
            )

        if not np.issubdtype(
            validation_window_ids.dtype,
            np.integer,
        ):
            raise FeatureDriftError(
                "Validation window IDs must have integer dtype."
            )

        if (
            np.any(training_labels > 1)
            or np.unique(training_labels).size != 2
        ):
            raise FeatureDriftError(
                "Training labels must contain both binary classes."
            )

        if (
            np.any(validation_labels > 1)
            or np.unique(validation_labels).size != 2
        ):
            raise FeatureDriftError(
                "Validation labels must contain both binary classes."
            )

        # Check infinities one column at a time.
        # NaN remains valid and represents numerical missingness.
        for feature_index, feature_name in enumerate(numeric_names):
            if np.isinf(
                training_numeric[:, feature_index]
            ).any():
                raise FeatureDriftError(
                    f"Training feature {feature_name} contains infinity."
                )

            if np.isinf(
                validation_numeric[:, feature_index]
            ).any():
                raise FeatureDriftError(
                    f"Validation feature {feature_name} contains infinity."
                )

        if not isinstance(category_vocabularies, Mapping):
            raise FeatureDriftError(
                "category_vocabularies must be a mapping."
            )

        if set(category_vocabularies) != set(categorical_names):
            raise FeatureDriftError(
                "Vocabulary feature keys do not match the categorical "
                "feature contract."
            )

        for feature_index, feature_name in enumerate(categorical_names):
            vocabulary = category_vocabularies[feature_name]

            if not isinstance(vocabulary, Mapping) or not vocabulary:
                raise FeatureDriftError(
                    f"Vocabulary for {feature_name} must be a "
                    "non-empty mapping."
                )

            if any(
                not isinstance(category, str)
                or not category
                or category != category.strip()
                for category in vocabulary
            ):
                raise FeatureDriftError(
                    f"Vocabulary for {feature_name} contains invalid "
                    "category keys."
                )

            codes = list(vocabulary.values())

            if any(
                not isinstance(code, int) or isinstance(code, bool)
                for code in codes
            ):
                raise FeatureDriftError(
                    f"Vocabulary codes for {feature_name} "
                    "must be integers."
                )

            if sorted(codes) != list(range(len(codes))):
                raise FeatureDriftError(
                    f"Vocabulary codes for {feature_name} "
                    "must be contiguous from zero."
                )

            reference_codes = training_categorical[:, feature_index]
            target_codes = validation_categorical[:, feature_index]

            vocabulary_size = len(vocabulary)

            if (
                np.any(reference_codes < -1)
                or np.any(reference_codes >= vocabulary_size)
            ):
                raise FeatureDriftError(
                    f"Training codes outside vocabulary range "
                    f"for {feature_name}."
                )

            if (
                np.any(target_codes < -1)
                or np.any(target_codes >= vocabulary_size)
            ):
                raise FeatureDriftError(
                    f"Validation codes outside vocabulary range "
                    f"for {feature_name}."
                )

            target_negative = target_codes == -1

            target_status_negative = (
                validation_categorical_missing[:, feature_index]
                | validation_categorical_unseen[:, feature_index]
            )

            if not np.array_equal(
                target_negative,
                target_status_negative,
            ):
                raise FeatureDriftError(
                    f"Missing/unseen masks do not match encoded "
                    f"-1 values for {feature_name}."
                )

            if np.any(
                validation_categorical_missing[:, feature_index]
                & validation_categorical_unseen[:, feature_index]
            ):
                raise FeatureDriftError(
                    f"Categorical values are simultaneously missing "
                    f"and unseen for {feature_name}."
                )

        if (
            validation_window_ids.min() < 0
            or validation_window_ids.max() >= self.config.window_count
        ):
            raise FeatureDriftError(
                "Validation window IDs are outside the configured range."
            )

        for window_id in range(self.config.window_count):
            if not np.any(validation_window_ids == window_id):
                raise FeatureDriftError(
                    f"Validation window {window_id} contains no rows."
                )

        return arrays

    def _build_reference_bins(
        self,
        reference: np.ndarray,
    ) -> np.ndarray:
        """Build fixed numerical PSI bins from training observations."""

        if reference.ndim != 1:
            raise FeatureDriftError(
                "Reference numerical observations must be one-dimensional."
            )

        if reference.size == 0:
            return np.array(
                [-np.inf, np.inf],
                dtype=np.float64,
            )

        quantile_edges = np.quantile(
            reference.astype(np.float64, copy=False),
            np.linspace(
                0.0,
                1.0,
                self.config.psi_bin_count + 1,
            ),
        )

        unique_edges = np.unique(quantile_edges)

        if unique_edges.size == 1:
            return np.array(
                [-np.inf, np.inf],
                dtype=np.float64,
            )

        unique_edges[0] = -np.inf
        unique_edges[-1] = np.inf

        return unique_edges

    def _analyze_numeric_population(
        self,
        *,
        feature_name: str,
        population: str,
        window_id: int,
        reference: np.ndarray,
        target: np.ndarray,
        reference_total_rows: int,
        target_total_rows: int,
        reference_missing_rate: float,
        target_missing_rate: float,
        bin_edges: np.ndarray,
    ) -> dict[str, Any]:

        minimum = self.config.minimum_population_rows

        if (
            reference_total_rows < minimum
            or target_total_rows < minimum
        ):
            raise FeatureDriftError(
                f"Insufficient population rows for "
                f"{feature_name}, {population}, window {window_id}: "
                f"reference={reference_total_rows}, "
                f"target={target_total_rows}."
            )

        if reference.ndim != 1 or target.ndim != 1:
            raise FeatureDriftError(
                "Numeric populations must be one-dimensional."
            )

        if not np.isfinite(reference).all():
            raise FeatureDriftError(
                f"Reference contains non-finite values: {feature_name}."
            )

        if not np.isfinite(target).all():
            raise FeatureDriftError(
                f"Target contains non-finite values: {feature_name}."
            )

        reference_missing_count = (
            reference_total_rows - reference.size
        )
        target_missing_count = target_total_rows - target.size

        if reference_missing_count < 0 or target_missing_count < 0:
            raise FeatureDriftError(
                f"Finite observations exceed population size: "
                f"{feature_name}, {population}, window {window_id}."
            )

        reference_histogram = np.histogram(
            reference,
            bins=bin_edges,
        )[0].astype(np.float64)

        target_histogram = np.histogram(
            target,
            bins=bin_edges,
        )[0].astype(np.float64)

        reference_counts = np.append(
            reference_histogram,
            float(reference_missing_count),
        )

        target_counts = np.append(
            target_histogram,
            float(target_missing_count),
        )

        reference_distribution = self._smoothed_distribution(
            reference_counts
        )
        target_distribution = self._smoothed_distribution(
            target_counts
        )

        psi = float(
            np.sum(
                (target_distribution - reference_distribution)
                * np.log(
                    target_distribution / reference_distribution
                )
            )
        )

        if reference.size and target.size:
            ks_result = ks_2samp(
                reference,
                target,
                alternative="two-sided",
                method="asymp",
            )

            ks_statistic: float | None = float(
                ks_result.statistic
            )
            ks_p_value: float | None = float(
                ks_result.pvalue
            )

            reference_quantiles = np.quantile(
                reference,
                self.config.quantiles,
            )

            target_quantiles = np.quantile(
                target,
                self.config.quantiles,
            )

            quantile_movement: dict[str, Any] | None = {}

            for quantile, reference_value, target_value in zip(
                self.config.quantiles,
                reference_quantiles,
                target_quantiles,
                strict=True,
            ):
                quantile_movement[str(quantile)] = {
                    "reference": float(reference_value),
                    "target": float(target_value),
                    "absolute_delta": float(
                        target_value - reference_value
                    ),
                }
        else:
            ks_statistic = None
            ks_p_value = None
            quantile_movement = None

        return {
            "feature": feature_name,
            "population": population,
            "window_id": window_id,
            "reference_total_rows": reference_total_rows,
            "target_total_rows": target_total_rows,
            "reference_finite_rows": int(reference.size),
            "target_finite_rows": int(target.size),
            "reference_missing_rows": reference_missing_count,
            "target_missing_rows": target_missing_count,
            "reference_missing_rate": reference_missing_rate,
            "target_missing_rate": target_missing_rate,
            "missing_rate_delta": (
                target_missing_rate - reference_missing_rate
            ),
            "psi": psi,
            "ks_statistic": ks_statistic,
            "ks_p_value": ks_p_value,
            "ks_q_value": None,
            "ks_fdr_significant": False,
            "quantile_movement": quantile_movement,
        }

    def _analyze_categorical_population(
        self,
        *,
        feature_name: str,
        population: str,
        window_id: int,
        reference_codes: np.ndarray,
        target_codes: np.ndarray,
        reference_missing: np.ndarray,
        target_missing: np.ndarray,
        target_unseen: np.ndarray,
        vocabulary_size: int,
    ) -> dict[str, Any]:

        minimum = self.config.minimum_population_rows

        if reference_codes.size < minimum:
            raise FeatureDriftError(
                f"Insufficient training rows for categorical feature "
                f"{feature_name}, population={population}."
            )

        if target_codes.size < minimum:
            raise FeatureDriftError(
                f"Insufficient validation rows for categorical feature "
                f"{feature_name}, population={population}, "
                f"window={window_id}."
            )

        if vocabulary_size < 1:
            raise FeatureDriftError(
                f"Invalid vocabulary size for {feature_name}."
            )

        if (
            np.any(reference_codes < -1)
            or np.any(target_codes < -1)
            or np.any(reference_codes >= vocabulary_size)
            or np.any(target_codes >= vocabulary_size)
        ):
            raise FeatureDriftError(
                f"Invalid category codes for {feature_name}."
            )

        if (
            reference_missing.dtype != np.bool_
            or target_missing.dtype != np.bool_
            or target_unseen.dtype != np.bool_
        ):
            raise FeatureDriftError(
                f"Categorical status masks must be boolean "
                f"for {feature_name}."
            )

        if (
            reference_missing.shape != reference_codes.shape
            or target_missing.shape != target_codes.shape
            or target_unseen.shape != target_codes.shape
        ):
            raise FeatureDriftError(
                f"Categorical status mask shape mismatch "
                f"for {feature_name}."
            )

        if np.any(reference_missing != (reference_codes == -1)):
            raise FeatureDriftError(
                f"Reference missing mask conflicts with codes "
                f"for {feature_name}."
            )

        if np.any(
            (target_missing | target_unseen)
            != (target_codes == -1)
        ):
            raise FeatureDriftError(
                f"Target missing/unseen masks conflict with codes "
                f"for {feature_name}."
            )

        if np.any(target_missing & target_unseen):
            raise FeatureDriftError(
                f"Target category cannot be both missing and unseen "
                f"for {feature_name}."
            )

        reference_known = reference_codes >= 0
        target_known = target_codes >= 0

        reference_counts = np.bincount(
            reference_codes[reference_known],
            minlength=vocabulary_size,
        ).astype(np.float64)

        target_counts = np.bincount(
            target_codes[target_known],
            minlength=vocabulary_size,
        ).astype(np.float64)

        # The final two buckets represent missing and unseen values.
        reference_counts = np.append(
            reference_counts,
            [
                float(reference_missing.sum()),
                0.0,
            ],
        )

        target_counts = np.append(
            target_counts,
            [
                float(target_missing.sum()),
                float(target_unseen.sum()),
            ],
        )

        reference_distribution = self._smoothed_distribution(
            reference_counts
        )

        target_distribution = self._smoothed_distribution(
            target_counts
        )

        midpoint = (
            reference_distribution + target_distribution
        ) / 2.0

        js_divergence = 0.5 * (
            np.sum(
                reference_distribution
                * np.log2(
                    reference_distribution / midpoint
                )
            )
            + np.sum(
                target_distribution
                * np.log2(
                    target_distribution / midpoint
                )
            )
        )

        frequency_deltas = (
            target_distribution - reference_distribution
        )

        maximum_absolute_frequency_delta = float(
            np.max(np.abs(frequency_deltas))
        )

        reference_missing_rate = float(
            reference_missing.sum() / reference_codes.size
        )

        target_missing_rate = float(
            target_missing.sum() / target_codes.size
        )

        target_unseen_rate = float(
            target_unseen.sum() / target_codes.size
        )

        return {
            "feature": feature_name,
            "population": population,
            "window_id": window_id,
            "reference_rows": int(reference_codes.size),
            "target_rows": int(target_codes.size),
            "vocabulary_size": int(vocabulary_size),
            "reference_missing_rate": reference_missing_rate,
            "target_missing_rate": target_missing_rate,
            "missing_rate_delta": (
                target_missing_rate - reference_missing_rate
            ),
            "target_unseen_rate": target_unseen_rate,
            "js_divergence_bits": float(js_divergence),
            "maximum_absolute_category_frequency_delta": (
                maximum_absolute_frequency_delta
            ),
        }

    def _smoothed_distribution(
        self,
        counts: np.ndarray,
    ) -> np.ndarray:

        values = np.asarray(
            counts,
            dtype=np.float64,
        )

        if values.ndim != 1 or values.size == 0:
            raise FeatureDriftError(
                "Distribution counts must be a non-empty vector."
            )

        if not np.isfinite(values).all() or np.any(values < 0):
            raise FeatureDriftError(
                "Distribution counts must be finite and non-negative."
            )

        smoothed = values + self.config.smoothing
        total = float(smoothed.sum())

        if not math.isfinite(total) or total <= 0:
            raise FeatureDriftError(
                "Cannot normalize an invalid distribution."
            )

        return smoothed / total

    @staticmethod
    def _apply_benjamini_hochberg(
        results: list[dict[str, Any]],
        *,
        alpha: float = 0.05,
    ) -> int:

        if not isinstance(results, list):
            raise FeatureDriftError(
                "Benjamini-Hochberg results must be a list."
            )

        if (
            not isinstance(alpha, (int, float))
            or isinstance(alpha, bool)
            or not math.isfinite(alpha)
            or not 0.0 < alpha < 1.0
        ):
            raise FeatureDriftError(
                f"Invalid FDR alpha: {alpha}."
            )

        valid_indices: list[int] = []
        p_values_list: list[float] = []

        for index, result in enumerate(results):
            if not isinstance(result, dict):
                raise FeatureDriftError(
                    f"Invalid statistical result at index {index}."
                )

            if "ks_p_value" not in result:
                raise FeatureDriftError(
                    f"Missing KS p-value at index {index}."
                )

            p_value = result["ks_p_value"]

            if p_value is None:
                result["ks_q_value"] = None
                result["ks_fdr_significant"] = False
                continue

            if (
                not isinstance(p_value, (int, float))
                or isinstance(p_value, bool)
            ):
                raise FeatureDriftError(
                    f"Non-numeric KS p-value at index {index}."
                )

            p_value = float(p_value)

            if (
                not math.isfinite(p_value)
                or not 0.0 <= p_value <= 1.0
            ):
                raise FeatureDriftError(
                    f"Invalid KS p-value at index {index}: {p_value}."
                )

            valid_indices.append(index)
            p_values_list.append(p_value)

        if not valid_indices:
            return 0

        p_values = np.asarray(
            p_values_list,
            dtype=np.float64,
        )

        order = np.argsort(
            p_values,
            kind="stable",
        )

        sorted_p_values = p_values[order]
        count = sorted_p_values.size

        adjusted = (
            sorted_p_values
            * count
            / np.arange(1, count + 1, dtype=np.float64)
        )

        adjusted = np.minimum.accumulate(
            adjusted[::-1]
        )[::-1]

        adjusted = np.clip(
            adjusted,
            0.0,
            1.0,
        )

        for sorted_position, original_position in enumerate(order):
            result_index = valid_indices[int(original_position)]
            q_value = float(adjusted[sorted_position])

            results[result_index]["ks_q_value"] = q_value
            results[result_index]["ks_fdr_significant"] = (
                q_value <= alpha
            )

        return int(count)



class StreamingFeatureDriftAccumulator:
    """
    Bounded-memory feature and score drift accumulator.

    Reference distributions are frozen at initialization.
    Target observations are consumed in batches.

    Numerical and score PSI use fixed reference-derived bins.
    Categorical JS uses the training vocabulary plus missing
    and unseen buckets.

    Feature observations and prediction scores can be accumulated
    independently because inference preprocessing completes before
    model prediction.

    KS and exact quantile movement are intentionally excluded.
    """

    def __init__(
        self,
        *,
        training_numeric: np.ndarray,
        training_categorical: np.ndarray,
        category_vocabularies: Mapping[str, Mapping[str, int]],
        analyzer: TemporalFeatureDriftAnalyzer | None = None,
        score_reference: np.ndarray | None = None,
        score_bin_count: int = 20,
    ) -> None:
        self._analyzer = analyzer or TemporalFeatureDriftAnalyzer()
        self._config = self._analyzer.config

        self._numeric_names = (
            IEEE_CIS_FEATURE_CONTRACT.numeric_features
        )
        self._categorical_names = (
            IEEE_CIS_FEATURE_CONTRACT.categorical_features
        )

        if (
            not isinstance(training_numeric, np.ndarray)
            or training_numeric.ndim != 2
            or training_numeric.shape[1] != len(self._numeric_names)
        ):
            raise FeatureDriftError(
                "Invalid training numerical reference matrix."
            )

        if (
            not isinstance(training_categorical, np.ndarray)
            or training_categorical.ndim != 2
            or training_categorical.shape[1]
            != len(self._categorical_names)
        ):
            raise FeatureDriftError(
                "Invalid training categorical reference matrix."
            )

        if training_numeric.shape[0] != training_categorical.shape[0]:
            raise FeatureDriftError(
                "Training numerical and categorical row counts differ."
            )

        if training_numeric.shape[0] < 2:
            raise FeatureDriftError(
                "Training reference population is too small."
            )

        if (
            np.isinf(training_numeric).any()
            or training_categorical.dtype != np.int32
        ):
            raise FeatureDriftError(
                "Invalid training reference values or dtypes."
            )

        if not isinstance(category_vocabularies, Mapping):
            raise FeatureDriftError(
                "Category vocabularies must be a mapping."
            )

        if set(category_vocabularies) != set(self._categorical_names):
            raise FeatureDriftError(
                "Category vocabularies violate the feature contract."
            )

        if (
            not isinstance(score_bin_count, int)
            or isinstance(score_bin_count, bool)
            or score_bin_count < 2
        ):
            raise FeatureDriftError(
                "score_bin_count must be an integer >= 2."
            )

        self._training_rows = int(training_numeric.shape[0])
        self._target_rows = 0
        self._score_target_rows = 0
        self._finalized = False

        self._numeric_reference_missing = np.zeros(
            len(self._numeric_names),
            dtype=np.int64,
        )
        self._numeric_target_missing = np.zeros(
            len(self._numeric_names),
            dtype=np.int64,
        )

        self._numeric_edges: list[np.ndarray] = []
        self._numeric_reference_counts: list[np.ndarray] = []
        self._numeric_target_counts: list[np.ndarray] = []

        # Freeze numerical reference histograms.
        for index, name in enumerate(self._numeric_names):
            column = np.asarray(
                training_numeric[:, index],
                dtype=np.float64,
            )

            finite = np.isfinite(column)
            reference = column[finite]

            edges = self._analyzer._build_reference_bins(reference)

            self._numeric_edges.append(edges)

            self._numeric_reference_counts.append(
                np.histogram(reference, bins=edges)[0].astype(
                    np.int64
                )
            )

            self._numeric_target_counts.append(
                np.zeros(edges.size - 1, dtype=np.int64)
            )

            self._numeric_reference_missing[index] = (
                self._training_rows - reference.size
            )

        self._vocabularies: dict[str, dict[str, int]] = {}
        self._categorical_reference_counts: list[np.ndarray] = []
        self._categorical_target_counts: list[np.ndarray] = []

        self._categorical_reference_missing = np.zeros(
            len(self._categorical_names),
            dtype=np.int64,
        )
        self._categorical_target_missing = np.zeros(
            len(self._categorical_names),
            dtype=np.int64,
        )
        self._categorical_target_unseen = np.zeros(
            len(self._categorical_names),
            dtype=np.int64,
        )

        # Freeze categorical reference histograms.
        for index, name in enumerate(self._categorical_names):
            vocabulary = dict(category_vocabularies[name])
            vocabulary_size = len(vocabulary)

            if (
                not vocabulary
                or any(
                    not isinstance(code, int)
                    or isinstance(code, bool)
                    for code in vocabulary.values()
                )
                or sorted(vocabulary.values())
                != list(range(vocabulary_size))
            ):
                raise FeatureDriftError(
                    f"Invalid vocabulary codes for {name}."
                )

            self._vocabularies[name] = vocabulary

            reference_codes = training_categorical[:, index]

            if (
                np.any(reference_codes < -1)
                or np.any(reference_codes >= vocabulary_size)
            ):
                raise FeatureDriftError(
                    f"Invalid reference category codes for {name}."
                )

            known = reference_codes >= 0

            counts = np.bincount(
                reference_codes[known],
                minlength=vocabulary_size,
            ).astype(np.int64)

            # Last two buckets: missing and unseen.
            counts = np.append(counts, [0, 0]).astype(np.int64)

            counts[-2] = np.count_nonzero(~known)

            self._categorical_reference_counts.append(counts)
            self._categorical_target_counts.append(
                np.zeros_like(counts)
            )

            self._categorical_reference_missing[index] = counts[-2]

        self._score_edges: np.ndarray | None = None
        self._score_reference_counts: np.ndarray | None = None
        self._score_target_counts: np.ndarray | None = None

        self._score_reference_rows = 0

        if score_reference is not None:
            reference_scores = np.asarray(
                score_reference,
                dtype=np.float64,
            )

            if (
                reference_scores.ndim != 1
                or reference_scores.size < 2
                or not np.isfinite(reference_scores).all()
                or np.any(reference_scores < 0)
                or np.any(reference_scores > 1)
            ):
                raise FeatureDriftError(
                    "Invalid reference score population."
                )

            self._score_edges = np.unique(
                np.quantile(
                    reference_scores,
                    np.linspace(
                        0.0,
                        1.0,
                        score_bin_count + 1,
                    ),
                )
            )

            if self._score_edges.size == 1:
                self._score_edges = np.array(
                    [0.0, 1.0],
                    dtype=np.float64,
                )
            else:
                self._score_edges[0] = 0.0
                self._score_edges[-1] = 1.0

            self._score_reference_counts = np.histogram(
                reference_scores,
                bins=self._score_edges,
            )[0].astype(np.int64)

            self._score_target_counts = np.zeros(
                self._score_reference_counts.shape,
                dtype=np.int64,
            )

            self._score_reference_rows = int(
                reference_scores.size
            )

    def update(
        self,
        *,
        numeric: np.ndarray,
        categorical: np.ndarray,
        categorical_missing: np.ndarray,
        categorical_unseen: np.ndarray,
        scores: np.ndarray | None = None,
    ) -> None:
        """Consume one encoded feature batch."""

        if self._finalized:
            raise FeatureDriftError(
                "Cannot update a finalized accumulator."
            )

        if (
            not isinstance(numeric, np.ndarray)
            or numeric.ndim != 2
            or numeric.shape[1] != len(self._numeric_names)
        ):
            raise FeatureDriftError(
                "Invalid target numerical batch."
            )

        if (
            not isinstance(categorical, np.ndarray)
            or categorical.dtype != np.int32
            or categorical.ndim != 2
            or categorical.shape[1] != len(self._categorical_names)
        ):
            raise FeatureDriftError(
                "Invalid target categorical batch."
            )

        if (
            not isinstance(categorical_missing, np.ndarray)
            or not isinstance(categorical_unseen, np.ndarray)
        ):
            raise FeatureDriftError(
                "Target categorical masks must be NumPy arrays."
            )

        rows = numeric.shape[0]

        if (
            rows < 1
            or categorical.shape[0] != rows
            or categorical_missing.shape != categorical.shape
            or categorical_unseen.shape != categorical.shape
        ):
            raise FeatureDriftError(
                "Target batch row counts or mask shapes differ."
            )

        if (
            categorical_missing.dtype != np.bool_
            or categorical_unseen.dtype != np.bool_
        ):
            raise FeatureDriftError(
                "Target categorical masks must be boolean."
            )

        if (
            np.any(categorical_missing & categorical_unseen)
            or not np.array_equal(
                categorical_missing | categorical_unseen,
                categorical == -1,
            )
        ):
            raise FeatureDriftError(
                "Target categorical masks conflict with encoded values."
            )

        if np.isinf(numeric).any():
            raise FeatureDriftError(
                "Target numerical values contain infinity."
            )

        if np.any(categorical < -1):
            raise FeatureDriftError(
                "Invalid negative target category code."
            )

        # Optional compatibility path: callers may still provide
        # scores alongside features in the same update.
        validated_scores: np.ndarray | None = None

        if scores is not None:
            if self._score_edges is None:
                raise FeatureDriftError(
                    "Score reference bins were not configured."
                )

            validated_scores = np.asarray(
                scores,
                dtype=np.float64,
            )

            if (
                validated_scores.shape != (rows,)
                or not np.isfinite(validated_scores).all()
                or np.any(validated_scores < 0)
                or np.any(validated_scores > 1)
            ):
                raise FeatureDriftError(
                    "Invalid target fraud scores."
                )

        # Validate every categorical feature before mutating
        # any accumulated histogram.
        for index, name in enumerate(self._categorical_names):
            vocabulary_size = len(self._vocabularies[name])

            if np.any(categorical[:, index] >= vocabulary_size):
                raise FeatureDriftError(
                    f"Invalid target category code for {name}."
                )

        # Numerical histogram accumulation.
        for index in range(len(self._numeric_names)):
            column = np.asarray(
                numeric[:, index],
                dtype=np.float64,
            )

            finite = np.isfinite(column)

            self._numeric_target_counts[index] += np.histogram(
                column[finite],
                bins=self._numeric_edges[index],
            )[0]

            self._numeric_target_missing[index] += (
                rows - np.count_nonzero(finite)
            )

        # Categorical histogram accumulation.
        for index, name in enumerate(self._categorical_names):
            vocabulary_size = len(self._vocabularies[name])
            codes = categorical[:, index]

            known = codes >= 0

            counts = np.bincount(
                codes[known],
                minlength=vocabulary_size,
            )

            target_counts = self._categorical_target_counts[index]

            target_counts[:vocabulary_size] += counts

            target_counts[-2] += np.count_nonzero(
                categorical_missing[:, index]
            )

            target_counts[-1] += np.count_nonzero(
                categorical_unseen[:, index]
            )

            self._categorical_target_missing[index] += (
                np.count_nonzero(categorical_missing[:, index])
            )

            self._categorical_target_unseen[index] += (
                np.count_nonzero(categorical_unseen[:, index])
            )

        self._target_rows += rows

        if validated_scores is not None:
            self._score_target_counts += np.histogram(
                validated_scores,
                bins=self._score_edges,
            )[0]

            self._score_target_rows += rows

    def update_scores(self, scores: np.ndarray) -> None:
        """
        Accumulate prediction scores independently of feature updates.

        This supports inference pipelines where preprocessing and
        feature observation happen before model prediction.
        """

        if self._finalized:
            raise FeatureDriftError(
                "Cannot update a finalized accumulator."
            )

        if self._score_edges is None:
            raise FeatureDriftError(
                "Score reference bins were not configured."
            )

        values = np.asarray(
            scores,
            dtype=np.float64,
        )

        if (
            values.ndim != 1
            or values.size < 1
            or not np.isfinite(values).all()
            or np.any(values < 0.0)
            or np.any(values > 1.0)
        ):
            raise FeatureDriftError(
                "Invalid target fraud scores."
            )

        if self._score_target_rows + values.size > self._target_rows:
            raise FeatureDriftError(
                "Prediction score count exceeds observed feature rows."
            )

        self._score_target_counts += np.histogram(
            values,
            bins=self._score_edges,
        )[0]

        self._score_target_rows += int(values.size)

    def finalize(self) -> dict[str, Any]:
        """Produce a monitoring report after validating all counts."""

        if self._finalized:
            raise FeatureDriftError(
                "Accumulator has already been finalized."
            )

        if self._target_rows < self._config.minimum_population_rows:
            raise FeatureDriftError(
                "Target population is too small."
            )

        if (
            self._score_edges is not None
            and self._score_target_rows != self._target_rows
        ):
            raise FeatureDriftError(
                "Feature and prediction score row counts differ: "
                f"features={self._target_rows}, "
                f"scores={self._score_target_rows}."
            )

        self._finalized = True

        numerical_results: list[dict[str, Any]] = []

        for index, name in enumerate(self._numeric_names):
            reference_counts = np.append(
                self._numeric_reference_counts[index],
                self._numeric_reference_missing[index],
            )

            target_counts = np.append(
                self._numeric_target_counts[index],
                self._numeric_target_missing[index],
            )

            reference_distribution = (
                self._analyzer._smoothed_distribution(reference_counts)
            )

            target_distribution = (
                self._analyzer._smoothed_distribution(target_counts)
            )

            psi = float(
                np.sum(
                    (target_distribution - reference_distribution)
                    * np.log(
                        target_distribution / reference_distribution
                    )
                )
            )

            reference_missing_rate = (
                self._numeric_reference_missing[index]
                / self._training_rows
            )

            target_missing_rate = (
                self._numeric_target_missing[index]
                / self._target_rows
            )

            numerical_results.append({
                "feature": name,
                "reference_total_rows": self._training_rows,
                "target_total_rows": self._target_rows,
                "reference_missing_rows": int(
                    self._numeric_reference_missing[index]
                ),
                "target_missing_rows": int(
                    self._numeric_target_missing[index]
                ),
                "reference_missing_rate": float(
                    reference_missing_rate
                ),
                "target_missing_rate": float(
                    target_missing_rate
                ),
                "missing_rate_delta": float(
                    target_missing_rate - reference_missing_rate
                ),
                "psi": psi,
                "ks_statistic": None,
                "ks_p_value": None,
                "ks_q_value": None,
                "ks_fdr_significant": False,
                "quantile_movement": None,
            })

        categorical_results: list[dict[str, Any]] = []

        for index, name in enumerate(self._categorical_names):
            reference_counts = self._categorical_reference_counts[index]
            target_counts = self._categorical_target_counts[index]

            reference_distribution = (
                self._analyzer._smoothed_distribution(reference_counts)
            )

            target_distribution = (
                self._analyzer._smoothed_distribution(target_counts)
            )

            midpoint = (
                reference_distribution + target_distribution
            ) / 2.0

            js_divergence = 0.5 * (
                np.sum(
                    reference_distribution
                    * np.log2(reference_distribution / midpoint)
                )
                + np.sum(
                    target_distribution
                    * np.log2(target_distribution / midpoint)
                )
            )

            categorical_results.append({
                "feature": name,
                "reference_rows": self._training_rows,
                "target_rows": self._target_rows,
                "vocabulary_size": len(self._vocabularies[name]),
                "reference_missing_rate": float(
                    self._categorical_reference_missing[index]
                    / self._training_rows
                ),
                "target_missing_rate": float(
                    self._categorical_target_missing[index]
                    / self._target_rows
                ),
                "missing_rate_delta": float(
                    (
                        self._categorical_target_missing[index]
                        / self._target_rows
                    )
                    - (
                        self._categorical_reference_missing[index]
                        / self._training_rows
                    )
                ),
                "target_unseen_rate": float(
                    self._categorical_target_unseen[index]
                    / self._target_rows
                ),
                "js_divergence_bits": float(js_divergence),
                "maximum_absolute_category_frequency_delta": float(
                    np.max(
                        np.abs(
                            target_distribution - reference_distribution
                        )
                    )
                ),
            })

        score_result = None

        if self._score_edges is not None:
            reference_distribution = (
                self._analyzer._smoothed_distribution(
                    self._score_reference_counts
                )
            )

            target_distribution = (
                self._analyzer._smoothed_distribution(
                    self._score_target_counts
                )
            )

            score_psi = float(
                np.sum(
                    (target_distribution - reference_distribution)
                    * np.log(
                        target_distribution / reference_distribution
                    )
                )
            )

            score_result = {
                "reference_population": "validation_reference",
                "reference_rows": int(self._score_reference_rows),
                "target_rows": self._score_target_rows,
                "psi": score_psi,
            }

        return {
            "analysis_mode": "streaming_unlabeled",
            "reference_population": "training",
            "target_population": "unlabeled",
            "training_rows": self._training_rows,
            "target_rows": self._target_rows,
            "score_target_rows": self._score_target_rows,
            "numerical_results": numerical_results,
            "categorical_results": categorical_results,
            "score_drift": score_result,
            "statistical_test_count": 0,
            "fdr_significant_test_count": 0,
            "limitations": [
                "KS tests are not computed by the streaming accumulator.",
                "Exact quantile movement is not computed.",
                "Unlabeled observations cannot establish concept drift.",
                "PSI and JS measure distribution differences, not model quality.",
            ],
        }
