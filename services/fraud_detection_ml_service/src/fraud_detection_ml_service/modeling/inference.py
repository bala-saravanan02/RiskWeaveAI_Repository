
from __future__ import annotations

import json

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import lightgbm as lgb
import numpy as np

from fraud_detection_ml_service.modeling.feature_contract import (
    FeatureContractError,
    IEEE_CIS_FEATURE_CONTRACT,
)
from fraud_detection_ml_service.modeling.feature_extractor import (
    FeatureExtractionError,
    TemporalFeatureExtractor,
)


class InferenceError(RuntimeError):
    """Raised when model inference or input validation fails."""


BatchObserver = Callable[
    [np.ndarray, np.ndarray, np.ndarray],
    None,
]


@dataclass(frozen=True, slots=True)
class InferenceDiagnostics:
    row_count: int
    numeric_missing_counts: Mapping[str, int]
    categorical_missing_counts: Mapping[str, int]
    categorical_unseen_counts: Mapping[str, int]


@dataclass(frozen=True, slots=True)
class InferenceResult:
    transaction_ids: np.ndarray
    fraud_scores: np.ndarray
    diagnostics: InferenceDiagnostics


class InferenceEngine:
    """Version-bound LightGBM inference using the training feature contract."""

    def __init__(
        self,
        booster: lgb.Booster,
        vocabularies: Mapping[str, Mapping[str, int]],
        model_directory: Path,
        batch_size: int = 2048,
    ) -> None:
        if not isinstance(batch_size, int) or isinstance(batch_size, bool):
            raise InferenceError("batch_size must be an integer.")

        if batch_size < 1:
            raise InferenceError("batch_size must be positive.")

        contract = IEEE_CIS_FEATURE_CONTRACT

        if booster.num_feature() != contract.feature_count:
            raise InferenceError(
                "Model feature count does not match the feature contract."
            )

        if set(vocabularies) != set(contract.categorical_features):
            raise InferenceError(
                "Vocabulary feature names do not match the feature contract."
            )

        validated_vocabularies: dict[str, dict[str, int]] = {}

        for feature in contract.categorical_features:
            vocabulary = vocabularies[feature]

            if not isinstance(vocabulary, Mapping) or not vocabulary:
                raise InferenceError(
                    f"Invalid or empty vocabulary for {feature!r}."
                )

            validated: dict[str, int] = {}

            for category, code in vocabulary.items():
                if (
                    not isinstance(category, str)
                    or not category
                    or category != category.strip()
                ):
                    raise InferenceError(
                        f"Invalid category key in vocabulary {feature!r}."
                    )

                if (
                    not isinstance(code, int)
                    or isinstance(code, bool)
                    or code < 0
                ):
                    raise InferenceError(
                        f"Invalid category code in vocabulary {feature!r}."
                    )

                validated[category] = code

            if sorted(validated.values()) != list(range(len(validated))):
                raise InferenceError(
                    f"Non-contiguous category codes for {feature!r}."
                )

            validated_vocabularies[feature] = validated

        self._booster = booster
        self._vocabularies = validated_vocabularies
        self._model_directory = model_directory.resolve()
        self._batch_size = batch_size
        self._contract = contract

        self._numeric_features = contract.numeric_features
        self._categorical_features = contract.categorical_features
        self._numeric_count = contract.numeric_feature_count
        self._feature_count = contract.feature_count

        self._extractor = TemporalFeatureExtractor()

    @classmethod
    def load(
        cls,
        model_directory: Path,
        batch_size: int = 2048,
        vocabulary_path: Path | None = None,
    ) -> InferenceEngine:
        """Load a versioned model and its colocated preprocessing artifacts."""

        model_directory = Path(model_directory).resolve()

        model_path = model_directory / "model" / "lightgbm_model.txt"
        schema_path = model_directory / "feature_schema.json"
        vocabulary_path = (
            Path(vocabulary_path)
            if vocabulary_path is not None
            else model_directory / "category_vocabularies.json"
        )

        for path in (model_path, schema_path, vocabulary_path):
            if not path.is_file():
                raise InferenceError(
                    f"Required inference artifact does not exist: {path}"
                )

        try:
            schema = json.loads(schema_path.read_text(encoding="utf-8"))
            vocabularies = json.loads(
                vocabulary_path.read_text(encoding="utf-8")
            )
        except (OSError, json.JSONDecodeError) as exc:
            raise InferenceError(
                "Could not load inference metadata."
            ) from exc

        contract = IEEE_CIS_FEATURE_CONTRACT

        if schema.get("numeric_features") != list(
            contract.numeric_features
        ):
            raise InferenceError("Numeric feature schema mismatch.")

        if schema.get("categorical_features") != list(
            contract.categorical_features
        ):
            raise InferenceError("Categorical feature schema mismatch.")

        expected_indices = list(
            range(
                contract.numeric_feature_count,
                contract.feature_count,
            )
        )

        if schema.get("categorical_feature_indices") != expected_indices:
            raise InferenceError("Categorical feature index mismatch.")

        if schema.get("total_feature_count") != contract.feature_count:
            raise InferenceError("Total feature count mismatch.")

        try:
            booster = lgb.Booster(model_file=str(model_path))
        except (OSError, lgb.basic.LightGBMError) as exc:
            raise InferenceError(
                "Could not load LightGBM model."
            ) from exc

        return cls(
            booster=booster,
            vocabularies=vocabularies,
            model_directory=model_directory,
            batch_size=batch_size,
        )

    def score_batch(
        self,
        records: Sequence[Mapping[str, Any]],
        batch_observer: BatchObserver | None = None,
    ) -> InferenceResult:
        """Transform and score transactions, optionally observing encoded batches."""

        if isinstance(records, (str, bytes)) or not isinstance(
            records, Sequence
        ):
            raise InferenceError(
                "records must be a sequence of transaction mappings."
            )

        if not records:
            raise InferenceError("Cannot score an empty batch.")

        if any(not isinstance(record, Mapping) for record in records):
            raise InferenceError(
                "Every transaction must be a mapping."
            )

        if batch_observer is not None and not callable(batch_observer):
            raise InferenceError("batch_observer must be callable.")

        try:
            source_columns = tuple(records[0].keys())
            self._contract.validate_source_columns(source_columns)
        except FeatureContractError as exc:
            raise InferenceError(
                "Input schema violates the canonical feature contract."
            ) from exc

        expected_columns = set(source_columns)

        for index, record in enumerate(records):
            if set(record.keys()) != expected_columns:
                raise InferenceError(
                    f"Input row {index} has a different source schema."
                )

        row_count = len(records)

        transaction_ids = np.empty(row_count, dtype=np.int64)
        fraud_scores = np.empty(row_count, dtype=np.float64)

        numeric_missing: Counter[str] = Counter()
        categorical_missing: Counter[str] = Counter()
        categorical_unseen: Counter[str] = Counter()

        for start in range(0, row_count, self._batch_size):
            end = min(start + self._batch_size, row_count)
            batch = records[start:end]

            batch_size = len(batch)

            matrix = np.empty(
                (batch_size, self._feature_count),
                dtype=np.float32,
            )

            batch_ids = np.empty(batch_size, dtype=np.int64)

            categorical_missing_mask = np.zeros(
                (batch_size, len(self._categorical_features)),
                dtype=np.bool_,
            )

            categorical_unseen_mask = np.zeros(
                (batch_size, len(self._categorical_features)),
                dtype=np.bool_,
            )

            for row_index, record in enumerate(batch):
                try:
                    transaction_id = self._parse_transaction_id(
                        record["TransactionID"]
                    )

                    batch_ids[row_index] = transaction_id

                    self._encode_record(
                        record=record,
                        transaction_id=transaction_id,
                        matrix_row=matrix[row_index],
                        numeric_missing=numeric_missing,
                        categorical_missing=categorical_missing,
                        categorical_unseen=categorical_unseen,
                        categorical_missing_mask=(
                            categorical_missing_mask[row_index]
                        ),
                        categorical_unseen_mask=(
                            categorical_unseen_mask[row_index]
                        ),
                    )

                except (
                    FeatureExtractionError,
                    ValueError,
                    TypeError,
                    KeyError,
                ) as exc:
                    raise InferenceError(
                        f"Preprocessing failed for batch row "
                        f"{start + row_index}."
                    ) from exc

            if np.isinf(matrix).any():
                raise InferenceError(
                    "Inference matrix contains infinite values."
                )

            if batch_observer is not None:
                try:
                    batch_observer(
                        matrix,
                        categorical_missing_mask,
                        categorical_unseen_mask,
                    )
                except Exception as exc:
                    raise InferenceError(
                        "Batch observer failed; inference was aborted."
                    ) from exc

            try:
                scores = self._booster.predict(
                    matrix,
                    num_threads=1,
                )
            except lgb.basic.LightGBMError as exc:
                raise InferenceError(
                    "LightGBM prediction failed."
                ) from exc

            scores = np.asarray(scores, dtype=np.float64)

            if (
                scores.shape != (batch_size,)
                or not np.isfinite(scores).all()
                or np.any(scores < 0.0)
                or np.any(scores > 1.0)
            ):
                raise InferenceError(
                    "Model returned invalid fraud scores."
                )

            transaction_ids[start:end] = batch_ids
            fraud_scores[start:end] = scores

        return InferenceResult(
            transaction_ids=transaction_ids,
            fraud_scores=fraud_scores,
            diagnostics=InferenceDiagnostics(
                row_count=row_count,
                numeric_missing_counts=dict(numeric_missing),
                categorical_missing_counts=dict(categorical_missing),
                categorical_unseen_counts=dict(categorical_unseen),
            ),
        )

    def _encode_record(
        self,
        record: Mapping[str, Any],
        transaction_id: int,
        matrix_row: np.ndarray,
        numeric_missing: Counter[str],
        categorical_missing: Counter[str],
        categorical_unseen: Counter[str],
        categorical_missing_mask: np.ndarray,
        categorical_unseen_mask: np.ndarray,
    ) -> None:
        for index, feature in enumerate(self._numeric_features):
            raw_value = record[feature]

            if raw_value is None or not str(raw_value).strip():
                numeric_missing[feature] += 1

            matrix_row[index] = self._extractor._parse_numeric(
                raw_value=raw_value,
                column=feature,
                transaction_id=transaction_id,
            )

        for offset, feature in enumerate(self._categorical_features):
            raw_value = record[feature]

            normalized = (
                "" if raw_value is None else str(raw_value).strip()
            )

            if not normalized:
                categorical_missing[feature] += 1
                categorical_missing_mask[offset] = True

            elif normalized not in self._vocabularies[feature]:
                categorical_unseen[feature] += 1
                categorical_unseen_mask[offset] = True

            matrix_row[self._numeric_count + offset] = (
                self._extractor._encode_category(
                    raw_value=raw_value,
                    vocabulary=self._vocabularies[feature],
                )
            )

    @staticmethod
    def _parse_transaction_id(value: Any) -> int:
        if isinstance(value, bool):
            raise ValueError("TransactionID cannot be boolean.")

        transaction_id = int(value)

        if isinstance(value, float) and value != transaction_id:
            raise ValueError("TransactionID must be integral.")

        if transaction_id < 0:
            raise ValueError("TransactionID cannot be negative.")

        return transaction_id
