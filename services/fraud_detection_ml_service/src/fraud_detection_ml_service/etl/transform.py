
from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping
import re

import duckdb

from fraud_detection_ml_service.etl.extract import (
    ExtractedDataset,
    ExtractionError,
)


class TransformationError(RuntimeError):
    """Raised when dataset transformation or integrity checks fail."""


@dataclass(frozen=True, slots=True)
class TransformedDataset:
    """DuckDB relations produced by the transformation stage."""

    connection: duckdb.DuckDBPyConnection
    relations: Mapping[str, duckdb.DuckDBPyRelation]
    row_counts: Mapping[str, int]
    identity_match_counts: Mapping[str, int]

    def get_relation(self, name: str) -> duckdb.DuckDBPyRelation:
        try:
            return self.relations[name]
        except KeyError as exc:
            raise TransformationError(
                f"Unknown transformed dataset: {name}"
            ) from exc


class DatasetTransformer:
    """Validate, join and separate IEEE-CIS model datasets."""

    _TRANSACTION_KEY = "TransactionID"
    _TARGET_COLUMN = "isFraud"

    def transform(
        self,
        extracted: ExtractedDataset,
    ) -> TransformedDataset:
        connection = extracted.connection

        try:
            self._register_source_views(extracted)

            self._validate_transaction_keys(connection)
            self._validate_identity_keys(connection)
            self._validate_target(connection)
            self._validate_submission_ids(connection)

            train_features = self._build_joined_features(
                connection=connection,
                transaction_view="train_transactions_source",
                identity_view="train_identities_source",
                output_view="train_features_view",
            )

            test_features = self._build_joined_features(
                connection=connection,
                transaction_view="test_transactions_source",
                identity_view="test_identities_source",
                output_view="test_features_view",
            )

            train_labels = connection.sql(
                """
                SELECT
                    CAST(TransactionID AS VARCHAR) AS TransactionID,
                    CAST(isFraud AS UTINYINT) AS isFraud
                FROM train_transactions_source
                """
            )

            sample_submission = connection.sql(
                """
                SELECT
                    CAST(TransactionID AS VARCHAR) AS TransactionID,
                    CAST(isFraud AS VARCHAR) AS isFraud
                FROM sample_submission_source
                """
            )

            relations = {
                "train_features": train_features,
                "train_labels": train_labels,
                "test_features": test_features,
                "sample_submission": sample_submission,
            }

            row_counts = {
                name: self._count_rows(relation)
                for name, relation in relations.items()
            }

            identity_match_counts = {
                "train": self._count_identity_matches(
                    connection,
                    "train_transactions_source",
                    "train_identities_source",
                ),
                "test": self._count_identity_matches(
                    connection,
                    "test_transactions_source",
                    "test_identities_source",
                ),
            }

            self._validate_output_invariants(
                extracted=extracted,
                row_counts=row_counts,
                train_features=train_features,
                train_labels=train_labels,
                test_features=test_features,
            )

            return TransformedDataset(
                connection=connection,
                relations=MappingProxyType(relations),
                row_counts=MappingProxyType(row_counts),
                identity_match_counts=MappingProxyType(
                    identity_match_counts
                ),
            )

        except (ExtractionError, TransformationError):
            raise

        except Exception as exc:
            raise TransformationError(
                f"Dataset transformation failed: {exc}"
            ) from exc

    @staticmethod
    def _register_source_views(
        extracted: ExtractedDataset,
    ) -> None:
        """Register stable names for the extracted DuckDB relations."""

        for name, relation in extracted.relations.items():
            relation.create_view(
                f"{name}_source",
                replace=True,
            )

    @classmethod
    def _validate_transaction_keys(
        cls,
        connection: duckdb.DuckDBPyConnection,
    ) -> None:
        """Require non-null, non-empty and unique transaction IDs."""

        for view_name in (
            "train_transactions_source",
            "test_transactions_source",
        ):
            invalid_count = connection.execute(
                f"""
                SELECT COUNT(*)
                FROM {view_name}
                WHERE TransactionID IS NULL
                   OR TRIM(CAST(TransactionID AS VARCHAR)) = ''
                """
            ).fetchall()[0][0]

            if invalid_count:
                raise TransformationError(
                    f"{view_name} contains {invalid_count} "
                    "null or empty transaction identifiers."
                )

            duplicate_count = connection.execute(
                f"""
                SELECT COUNT(*)
                FROM (
                    SELECT TransactionID
                    FROM {view_name}
                    GROUP BY TransactionID
                    HAVING COUNT(*) > 1
                ) duplicates
                """
            ).fetchall()[0][0]

            if duplicate_count:
                raise TransformationError(
                    f"{view_name} contains {duplicate_count} "
                    "duplicate transaction identifiers."
                )

    @classmethod
    def _validate_identity_keys(
        cls,
        connection: duckdb.DuckDBPyConnection,
    ) -> None:
        """Reject invalid or duplicate identity keys before joining."""

        for view_name in (
            "train_identities_source",
            "test_identities_source",
        ):
            invalid_count = connection.execute(
                f"""
                SELECT COUNT(*)
                FROM {view_name}
                WHERE TransactionID IS NULL
                   OR TRIM(CAST(TransactionID AS VARCHAR)) = ''
                """
            ).fetchall()[0][0]

            if invalid_count:
                raise TransformationError(
                    f"{view_name} contains invalid transaction keys."
                )

            duplicate_count = connection.execute(
                f"""
                SELECT COUNT(*)
                FROM (
                    SELECT TransactionID
                    FROM {view_name}
                    GROUP BY TransactionID
                    HAVING COUNT(*) > 1
                ) duplicates
                """
            ).fetchall()[0][0]

            if duplicate_count:
                raise TransformationError(
                    f"{view_name} contains {duplicate_count} "
                    "duplicate transaction identifiers. "
                    "The identity join would multiply transactions."
                )

    @classmethod
    def _validate_target(
        cls,
        connection: duckdb.DuckDBPyConnection,
    ) -> None:
        """Require a valid binary training target."""

        invalid_count = connection.execute(
            """
            SELECT COUNT(*)
            FROM train_transactions_source
            WHERE TRY_CAST(isFraud AS INTEGER) IS NULL
               OR TRY_CAST(isFraud AS INTEGER) NOT IN (0, 1)
            """
        ).fetchall()[0][0]

        if invalid_count:
            raise TransformationError(
                f"Training target contains {invalid_count} "
                "invalid or non-binary values."
            )

    @classmethod
    def _validate_submission_ids(
        cls,
        connection: duckdb.DuckDBPyConnection,
    ) -> None:
        """Ensure sample submission IDs match the test population."""

        invalid_count = connection.execute(
            """
            SELECT COUNT(*)
            FROM sample_submission_source
            WHERE TransactionID IS NULL
               OR TRIM(CAST(TransactionID AS VARCHAR)) = ''
            """
        ).fetchall()[0][0]

        if invalid_count:
            raise TransformationError(
                "Sample submission contains invalid transaction IDs."
            )

        duplicate_count = connection.execute(
            """
            SELECT COUNT(*)
            FROM (
                SELECT TransactionID
                FROM sample_submission_source
                GROUP BY TransactionID
                HAVING COUNT(*) > 1
            ) duplicates
            """
        ).fetchall()[0][0]

        if duplicate_count:
            raise TransformationError(
                "Sample submission contains duplicate transaction IDs."
            )

        mismatch = connection.execute(
            """
            SELECT
                (
                    SELECT COUNT(*)
                    FROM (
                        SELECT TransactionID
                        FROM test_transactions_source
                        EXCEPT
                        SELECT TransactionID
                        FROM sample_submission_source
                    ) missing
                )
                +
                (
                    SELECT COUNT(*)
                    FROM (
                        SELECT TransactionID
                        FROM sample_submission_source
                        EXCEPT
                        SELECT TransactionID
                        FROM test_transactions_source
                    ) unexpected
                )
            """
        ).fetchall()[0][0]

        if mismatch:
            raise TransformationError(
                "Sample submission transaction IDs do not match "
                "the test transaction population."
            )

    @staticmethod
    def _quote_identifier(identifier: str) -> str:
        """Escape a SQL identifier before interpolating it."""

        return '"' + identifier.replace('"', '""') + '"'

    @staticmethod
    def _canonicalize_identity_column(column: str) -> str:
        """
        Normalize IEEE-CIS identity feature names.

        Training uses id_XX; testing uses id-XX.
        Both are published using the canonical id_XX format.
        """

        if not column.startswith(("id_", "id-")):
            return column

        match = re.fullmatch(r"id[-_](\d{2})", column)
        if match is None:
            raise TransformationError(
                f"Invalid identity feature column name: {column}"
            )

        feature_number = int(match.group(1))

        if not 1 <= feature_number <= 38:
            raise TransformationError(
                f"Unsupported identity feature column: {column}"
            )

        return f"id_{feature_number:02d}"

    @classmethod
    def _build_joined_features(
        cls,
        connection: duckdb.DuckDBPyConnection,
        transaction_view: str,
        identity_view: str,
        output_view: str,
    ) -> duckdb.DuckDBPyRelation:
        """
        Build a validated left join without duplicating transaction keys.

        Identity feature names are canonicalized before publication.
        """

        transaction_columns = [
            column[0]
            for column in connection.execute(
                f"DESCRIBE SELECT * FROM {transaction_view}"
            ).fetchall()
        ]

        identity_columns = [
            column[0]
            for column in connection.execute(
                f"DESCRIBE SELECT * FROM {identity_view}"
            ).fetchall()
        ]

        selected_transaction_columns = [
            f"t.{cls._quote_identifier(column)}"
            for column in transaction_columns
            if column != cls._TARGET_COLUMN
        ]

        canonical_identity_columns: list[tuple[str, str]] = []

        for source_column in identity_columns:
            if source_column == cls._TRANSACTION_KEY:
                continue

            canonical_column = (
                cls._canonicalize_identity_column(source_column)
            )

            canonical_identity_columns.append(
                (source_column, canonical_column)
            )

        canonical_names = [
            canonical_column
            for _, canonical_column in canonical_identity_columns
        ]

        if len(canonical_names) != len(set(canonical_names)):
            raise TransformationError(
                "Identity column canonicalization produced "
                "duplicate feature names."
            )

        transaction_feature_names = [
            column
            for column in transaction_columns
            if column != cls._TARGET_COLUMN
        ]

        overlapping_columns = (
            set(transaction_feature_names)
            & set(canonical_names)
        )

        if overlapping_columns:
            raise TransformationError(
                "Unexpected overlapping transaction and canonical "
                f"identity columns: {sorted(overlapping_columns)}"
            )

        selected_identity_columns = []

        for source_column, canonical_column in canonical_identity_columns:
            source_identifier = cls._quote_identifier(source_column)
            canonical_identifier = cls._quote_identifier(canonical_column)

            if source_column == canonical_column:
                expression = f"i.{source_identifier}"
            else:
                expression = (
                    f"i.{source_identifier} AS {canonical_identifier}"
                )

            selected_identity_columns.append(expression)

        selected_columns = (
            selected_transaction_columns
            + selected_identity_columns
        )

        if not selected_columns:
            raise TransformationError(
                f"No feature columns found for {output_view}."
            )

        query = f"""
            SELECT
                {", ".join(selected_columns)}
            FROM {transaction_view} AS t
            LEFT JOIN {identity_view} AS i
                ON t.TransactionID = i.TransactionID
        """

        connection.execute(
            f"CREATE OR REPLACE TEMP VIEW {output_view} AS {query}"
        )

        relation = connection.table(output_view)

        expected_columns = (
            transaction_feature_names + canonical_names
        )

        if relation.columns != expected_columns:
            raise TransformationError(
                f"Published schema mismatch for {output_view}. "
                f"Expected {len(expected_columns)} columns, "
                f"received {len(relation.columns)}."
            )

        return relation
    @staticmethod
    def _count_rows(
        relation: duckdb.DuckDBPyRelation,
    ) -> int:
        result = relation.aggregate(
            "COUNT(*) AS row_count"
        ).fetchall()

        return int(result[0][0])

    @staticmethod
    def _count_identity_matches(
        connection: duckdb.DuckDBPyConnection,
        transaction_view: str,
        identity_view: str,
    ) -> int:
        result = connection.execute(
            f"""
            SELECT COUNT(*)
            FROM {transaction_view} AS t
            INNER JOIN {identity_view} AS i
                ON t.TransactionID = i.TransactionID
            """
        ).fetchall()[0][0]

        return int(result)

    @classmethod
    def _validate_output_invariants(
        cls,
        extracted: ExtractedDataset,
        row_counts: Mapping[str, int],
        train_features: duckdb.DuckDBPyRelation,
        train_labels: duckdb.DuckDBPyRelation,
        test_features: duckdb.DuckDBPyRelation,
    ) -> None:
        """Verify cardinality and target separation."""

        expected_train = extracted.row_counts["train_transactions"]
        expected_test = extracted.row_counts["test_transactions"]

        if row_counts["train_features"] != expected_train:
            raise TransformationError(
                "Training feature row count changed during transformation."
            )

        if row_counts["train_labels"] != expected_train:
            raise TransformationError(
                "Training label row count changed during transformation."
            )

        if row_counts["test_features"] != expected_test:
            raise TransformationError(
                "Test feature row count changed during transformation."
            )

        if row_counts["sample_submission"] != expected_test:
            raise TransformationError(
                "Sample submission row count does not match test data."
            )

        if cls._TARGET_COLUMN in train_features.columns:
            raise TransformationError(
                "Target leakage: isFraud exists in training features."
            )

        if cls._TARGET_COLUMN in test_features.columns:
            raise TransformationError(
                "Target leakage: isFraud exists in test features."
            )

        expected_label_columns = [
        cls._TRANSACTION_KEY,
        cls._TARGET_COLUMN,
        ]

        if train_labels.columns != expected_label_columns:
            raise TransformationError(
        "Training label schema mismatch. "
        f"Expected {expected_label_columns}, "
        f"received {train_labels.columns}."
        )

        if train_features.columns != test_features.columns:
            train_schema = tuple(train_features.columns)
            test_schema = tuple(test_features.columns)

            raise TransformationError(
                "Train/test feature schema mismatch after "
                "canonicalization. "
                f"Train-only columns: "
                f"{sorted(set(train_schema) - set(test_schema))}. "
                f"Test-only columns: "
                f"{sorted(set(test_schema) - set(train_schema))}. "
                f"Train column count: {len(train_schema)}. "
                f"Test column count: {len(test_schema)}."
            )
