
from __future__ import annotations

import csv
import stat
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

import duckdb

from fraud_detection_ml_service.etl.models import ETLConfig


class ExtractionError(RuntimeError):
    """Raised when source extraction or validation fails."""


@dataclass(frozen=True, slots=True)
class ExtractedDataset:
    """
    Holds DuckDB relations and their active connection.

    Relations are valid only while the connection remains open.
    """

    connection: duckdb.DuckDBPyConnection
    relations: Mapping[str, duckdb.DuckDBPyRelation]
    row_counts: Mapping[str, int]
    schemas: Mapping[str, tuple[str, ...]]

    def get_relation(self, name: str) -> duckdb.DuckDBPyRelation:
        try:
            return self.relations[name]
        except KeyError as exc:
            raise ExtractionError(
                f"Unknown extracted dataset: {name}"
            ) from exc

    def close(self) -> None:
        self.connection.close()

    def __enter__(self) -> ExtractedDataset:
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()


class CSVExtractor:
    """Extract and structurally validate IEEE-CIS CSV source files."""

    _REQUIRED_COLUMNS: Mapping[str, frozenset[str]] = MappingProxyType({
        "train_transactions": frozenset({
            "TransactionID",
            "isFraud",
        }),
        "train_identities": frozenset({
            "TransactionID",
        }),
        "test_transactions": frozenset({
            "TransactionID",
        }),
        "test_identities": frozenset({
            "TransactionID",
        }),
        "sample_submission": frozenset({
            "TransactionID",
            "isFraud",
        }),
    })

    def extract(self, config: ETLConfig) -> ExtractedDataset:
        """
        Extract all configured CSV sources into DuckDB relations.

        CSV columns initially remain VARCHAR to avoid unreliable
        automatic type inference across heterogeneous source values.
        """

        self._validate_source_files(config)

        connection = self._create_connection(config)

        try:
            source_paths = {
                "train_transactions": config.inputs.train_transactions,
                "train_identities": config.inputs.train_identities,
                "test_transactions": config.inputs.test_transactions,
                "test_identities": config.inputs.test_identities,
                "sample_submission": config.inputs.sample_submission,
            }

            relations: dict[str, duckdb.DuckDBPyRelation] = {}
            row_counts: dict[str, int] = {}
            schemas: dict[str, tuple[str, ...]] = {}

            for name, path in source_paths.items():
                self._validate_csv_header(name, path)

                relation = connection.read_csv(
                    str(path),
                    header=True,
                    all_varchar=True,
                    strict_mode=True,
                    ignore_errors=False,
                    null_padding=False,
                    parallel=True,
                )

                columns = tuple(relation.columns)

                self._validate_required_columns(name, columns)

                row_count_result = relation.aggregate(
                "count(*) AS row_count"
                ).fetchall()

                row_count = int(row_count_result[0][0])

                if row_count <= 0:
                    raise ExtractionError(
                        f"Source file contains no data records: {name}"
                    )

                relations[name] = relation
                row_counts[name] = int(row_count)
                schemas[name] = columns

            self._validate_train_test_schema(
                schemas["train_transactions"],
                schemas["test_transactions"],
            )

            return ExtractedDataset(
                connection=connection,
                relations=MappingProxyType(relations),
                row_counts=MappingProxyType(row_counts),
                schemas=MappingProxyType(schemas),
            )

        except Exception as exc:
            connection.close()

            if isinstance(exc, ExtractionError):
                raise

            raise ExtractionError(
                f"CSV extraction failed: {exc}"
            ) from exc

    @staticmethod
    def _validate_source_files(config: ETLConfig) -> None:
        """Validate source paths without following symbolic links."""

        paths = {
            "train_transactions": config.inputs.train_transactions,
            "train_identities": config.inputs.train_identities,
            "test_transactions": config.inputs.test_transactions,
            "test_identities": config.inputs.test_identities,
            "sample_submission": config.inputs.sample_submission,
        }

        for name, path in paths.items():
            try:
                file_stat = path.lstat()
            except OSError as exc:
                raise ExtractionError(
                    f"Cannot access source file {name}: {exc}"
                ) from exc

            if stat.S_ISLNK(file_stat.st_mode):
                raise ExtractionError(
                    f"Symbolic links are not permitted: {path}"
                )

            if not stat.S_ISREG(file_stat.st_mode):
                raise ExtractionError(
                    f"Source must be a regular file: {path}"
                )

            if file_stat.st_size <= 0:
                raise ExtractionError(
                    f"Source file is empty: {path}"
                )

    @staticmethod
    def _validate_csv_header(name: str, path: Path) -> None:
        """Reject duplicate or empty CSV header names."""

        try:
            with path.open(
                "r",
                encoding="utf-8-sig",
                newline="",
            ) as stream:
                reader = csv.reader(stream, strict=True)
                headers = next(reader, None)

        except (OSError, UnicodeError, csv.Error) as exc:
            raise ExtractionError(
                f"Unable to read CSV header for {name}: {exc}"
            ) from exc

        if not headers:
            raise ExtractionError(
                f"CSV header is missing: {name}"
            )

        seen: set[str] = set()
        duplicates: set[str] = set()

        for column in headers:
            if not column or not column.strip():
                raise ExtractionError(
                    f"Empty column name detected in {name}"
                )

            if column in seen:
                duplicates.add(column)

            seen.add(column)

        if duplicates:
            raise ExtractionError(
                f"Duplicate columns in {name}: "
                f"{sorted(duplicates)}"
            )

    @classmethod
    def _validate_required_columns(
        cls,
        name: str,
        columns: tuple[str, ...],
    ) -> None:
        required = cls._REQUIRED_COLUMNS[name]
        available = set(columns)

        missing = required - available

        if missing:
            raise ExtractionError(
                f"Missing required columns in {name}: "
                f"{sorted(missing)}"
            )

    @staticmethod
    def _validate_train_test_schema(
        train_columns: tuple[str, ...],
        test_columns: tuple[str, ...],
    ) -> None:
        """
        Ensure test predictors correspond to training predictors.

        The training target is the only expected column excluded
        from the test transaction schema.
        """

        train_predictors = set(train_columns) - {"isFraud"}
        test_predictors = set(test_columns)

        missing = train_predictors - test_predictors
        unexpected = test_predictors - train_predictors

        if missing or unexpected:
            raise ExtractionError(
                "Train/test transaction schema mismatch. "
                f"Missing from test: {sorted(missing)}. "
                f"Unexpected in test: {sorted(unexpected)}."
            )

    @staticmethod
    def _create_connection(
        config: ETLConfig,
    ) -> duckdb.DuckDBPyConnection:
        """Create an isolated DuckDB execution connection."""

        connection: duckdb.DuckDBPyConnection | None = None

        try:
            connection = duckdb.connect(database=":memory:")

            connection.execute(
                "SET temp_directory = '/tmp/riskweave_duckdb'"
            )

            connection.execute(
             "SET preserve_insertion_order = false"
            )

            escaped_memory_limit = config.memory_limit.replace(
                "'",
                "''",
            )

            connection.execute(
                f"SET memory_limit = '{escaped_memory_limit}'"
            )

            connection.execute(
                f"SET threads = {config.threads}"
            )

            return connection

        except duckdb.Error as exc:
            if connection is not None:
                connection.close()

            raise ExtractionError(
                f"Unable to initialize DuckDB: {exc}"
            ) from exc