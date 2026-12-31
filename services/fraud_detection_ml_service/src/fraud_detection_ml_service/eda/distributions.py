
from __future__ import annotations

import json
import math
import os
import re
import tempfile

from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any



import duckdb

from fraud_detection_ml_service.eda.models import (
    EDAConfig,
    EDAInputArtifacts,
)


class DistributionError(RuntimeError):
    """Raised when feature distribution analysis fails."""


class SemanticFeatureType(StrEnum):
    NUMERIC = "numeric"
    CATEGORICAL = "categorical"
    IDENTIFIER = "identifier"
    TEMPORAL = "temporal"
    UNRESOLVED = "unresolved"


@dataclass(frozen=True, slots=True)
class DistributionStatistics:
    row_count: int
    missing_count: int
    numeric_valid_count: int
    numeric_parse_failure_count: int
    approximate_distinct_count: int
    minimum: float | None
    maximum: float | None
    mean: float | None
    standard_deviation: float | None
    quantile_05: float | None
    quantile_25: float | None
    median: float | None
    quantile_75: float | None
    quantile_95: float | None


@dataclass(frozen=True, slots=True)
class FeatureDistribution:
    column_name: str
    semantic_type: SemanticFeatureType
    train: DistributionStatistics
    test: DistributionStatistics
    cardinality_ratio_train: float
    cardinality_ratio_test: float
    numeric_parse_rate_train: float
    numeric_parse_rate_test: float
    train_test_mean_difference: float | None


@dataclass(frozen=True, slots=True)
class DistributionReport:
    dataset_id: str
    source_etl_execution_id: str
    train_row_count: int
    test_row_count: int
    feature_count: int
    features: tuple[FeatureDistribution, ...]


class DistributionAnalyzer:
    """Analyze feature distributions without materializing datasets."""

    _BATCH_SIZE = 32
    _NUMERIC_PARSE_THRESHOLD = 0.98
    _QUANTILES = (0.05, 0.25, 0.50, 0.75, 0.95)

    _IDENTIFIER_PATTERN = re.compile(
    r"^(transactionid|deviceid|userid|customerid)$",
    re.IGNORECASE,
    )

    _CATEGORICAL_COLUMNS = {
    "productcd",
    "card1",
    "card2",
    "card3",
    "card4",
    "card5",
    "card6",
    "addr1",
    "addr2",
    "devicetype",
    "deviceinfo",
    "p_emaildomain",
    "r_emaildomain",
    }

    _TEMPORAL_COLUMNS = {
        "transactiondt",
    }

    def analyze(
        self,
        config: EDAConfig,
        artifacts: EDAInputArtifacts,
    ) -> DistributionReport:

        if not isinstance(config, EDAConfig):
            raise TypeError("config must be an EDAConfig instance.")

        if not isinstance(artifacts, EDAInputArtifacts):
            raise TypeError(
                "artifacts must be an EDAInputArtifacts instance."
            )

        try:
            with duckdb.connect(
                database=":memory:",
                config={
                    "memory_limit": config.memory_limit,
                    "threads": str(config.threads),
                    "temp_directory": "/tmp/riskweave_duckdb/eda",
                    "preserve_insertion_order": "false",
                },
            ) as connection:

                train_schema = self._discover_schema(
                    connection,
                    artifacts.train_features.path,
                )

                test_schema = self._discover_schema(
                    connection,
                    artifacts.test_features.path,
                )

                if train_schema != test_schema:
                    raise DistributionError(
                        "Training and test feature schemas differ."
                    )

                train_stats = self._analyze_artifact(
                    connection,
                    artifacts.train_features.path,
                    train_schema,
                    artifacts.train_features.row_count,
                )

                test_stats = self._analyze_artifact(
                    connection,
                    artifacts.test_features.path,
                    test_schema,
                    artifacts.test_features.row_count,
                )

                features = self._build_feature_reports(
                    train_schema,
                    train_stats,
                    test_stats,
                )

        except DistributionError:
            raise

        except Exception as exc:
            raise DistributionError(
                f"Distribution analysis failed: "
                f"{type(exc).__name__}: {exc}"
            ) from exc

        return DistributionReport(
            dataset_id=config.dataset_id,
            source_etl_execution_id=config.source_etl_execution_id,
            train_row_count=artifacts.train_features.row_count,
            test_row_count=artifacts.test_features.row_count,
            feature_count=len(features),
            features=features,
        )

    @staticmethod
    def _discover_schema(
        connection: duckdb.DuckDBPyConnection,
        path: Path,
    ) -> tuple[tuple[str, str], ...]:

        rows = connection.execute(
            """
            DESCRIBE
            SELECT *
            FROM read_parquet(?)
            """,
            [str(path)],
        ).fetchall()

        schema = tuple(
            (str(row[0]), str(row[1]))
            for row in rows
        )

        if not schema:
            raise DistributionError(
                f"No columns discovered in {path}."
            )

        names = [name for name, _ in schema]

        if len(names) != len(set(names)):
            raise DistributionError(
                f"Duplicate feature names found in {path}."
            )

        return schema

    def _analyze_artifact(
        self,
        connection: duckdb.DuckDBPyConnection,
        path: Path,
        schema: tuple[tuple[str, str], ...],
        expected_rows: int,
    ) -> tuple[DistributionStatistics, ...]:

        results: list[DistributionStatistics] = []

        for start in range(0, len(schema), self._BATCH_SIZE):
            batch = schema[start:start + self._BATCH_SIZE]

            expressions = ["COUNT(*) AS total_rows"]

            for index, (name, _) in enumerate(batch):
                identifier = self._quote_identifier(name)

                cleaned = (
                    f"NULLIF(TRIM(CAST({identifier} AS VARCHAR)), '')"
                )

                numeric = f"TRY_CAST({cleaned} AS DOUBLE)"

                expressions.extend(
                    (
                        f"COUNT(*) FILTER "
                        f"(WHERE {cleaned} IS NULL) AS c{index}_missing",

                        f"COUNT({numeric}) AS c{index}_numeric",

                        f"APPROX_COUNT_DISTINCT({cleaned}) "
                        f"AS c{index}_distinct",

                        f"MIN({numeric}) AS c{index}_min",
                        f"MAX({numeric}) AS c{index}_max",
                        f"AVG({numeric}) AS c{index}_mean",
                        f"STDDEV_SAMP({numeric}) AS c{index}_stddev",

                        f"APPROX_QUANTILE({numeric}, 0.05) "
                        f"AS c{index}_q05",

                        f"APPROX_QUANTILE({numeric}, 0.25) "
                        f"AS c{index}_q25",

                        f"APPROX_QUANTILE({numeric}, 0.50) "
                        f"AS c{index}_q50",

                        f"APPROX_QUANTILE({numeric}, 0.75) "
                        f"AS c{index}_q75",

                        f"APPROX_QUANTILE({numeric}, 0.95) "
                        f"AS c{index}_q95",
                    )
                )

            query = (
                "SELECT "
                + ", ".join(expressions)
                + " FROM read_parquet(?)"
            )

            try:
                row = connection.execute(
                    query,
                    [str(path)],
                ).fetchone()

            except duckdb.Error as exc:
                raise DistributionError(
                    f"Distribution aggregation failed for "
                    f"{path.name}, batch starting at {start}: {exc}"
                ) from exc

            if row is None or int(row[0]) != expected_rows:
                raise DistributionError(
                    f"Row-count validation failed for {path.name}."
                )

            offset = 1

            for _ in batch:
                missing = int(row[offset])
                numeric_count = int(row[offset + 1])
                distinct = int(row[offset + 2])

                numeric_values = row[offset + 3:offset + 12]
                offset += 12

                if not 0 <= missing <= expected_rows:
                    raise DistributionError(
                        "Invalid missing count in distribution result."
                    )

                if not 0 <= numeric_count <= expected_rows - missing:
                    raise DistributionError(
                        "Invalid numeric parse count in distribution result."
                    )

                if distinct < 0:
                    raise DistributionError(
                        "Invalid distinct count in distribution result."
                    )

                results.append(
                    DistributionStatistics(
                        row_count=expected_rows,
                        missing_count=missing,
                        numeric_valid_count=numeric_count,
                        numeric_parse_failure_count=(
                            expected_rows - missing - numeric_count
                        ),
                        approximate_distinct_count=distinct,
                        minimum=self._optional_float(numeric_values[0]),
                        maximum=self._optional_float(numeric_values[1]),
                        mean=self._optional_float(numeric_values[2]),
                        standard_deviation=self._optional_float(
                            numeric_values[3]
                        ),
                        quantile_05=self._optional_float(
                            numeric_values[4]
                        ),
                        quantile_25=self._optional_float(
                            numeric_values[5]
                        ),
                        median=self._optional_float(
                            numeric_values[6]
                        ),
                        quantile_75=self._optional_float(
                            numeric_values[7]
                        ),
                        quantile_95=self._optional_float(
                            numeric_values[8]
                        ),
                    )
                )

        if len(results) != len(schema):
            raise DistributionError(
                "Distribution result count does not match schema."
            )

        return tuple(results)

    def _build_feature_reports(
        self,
        schema: tuple[tuple[str, str], ...],
        train: tuple[DistributionStatistics, ...],
        test: tuple[DistributionStatistics, ...],
    ) -> tuple[FeatureDistribution, ...]:

        reports: list[FeatureDistribution] = []

        for index, (name, _) in enumerate(schema):
            train_stats = train[index]
            test_stats = test[index]

            semantic_type = self._infer_semantic_type(
                name,
                train_stats,
            )

            train_ratio = (
                train_stats.approximate_distinct_count
                / train_stats.row_count
                if train_stats.row_count else 0.0
            )

            test_ratio = (
                test_stats.approximate_distinct_count
                / test_stats.row_count
                if test_stats.row_count else 0.0
            )

            train_parse_rate = (
                train_stats.numeric_valid_count
                / (
                    train_stats.row_count
                    - train_stats.missing_count
                )
                if train_stats.row_count > train_stats.missing_count
                else 0.0
            )

            test_parse_rate = (
                test_stats.numeric_valid_count
                / (
                    test_stats.row_count
                    - test_stats.missing_count
                )
                if test_stats.row_count > test_stats.missing_count
                else 0.0
            )

            mean_difference = None

            if (
                semantic_type is SemanticFeatureType.NUMERIC
                and train_stats.mean is not None
                and test_stats.mean is not None
            ):
                mean_difference = (
                    test_stats.mean - train_stats.mean
                )

            reports.append(
                FeatureDistribution(
                    column_name=name,
                    semantic_type=semantic_type,
                    train=train_stats,
                    test=test_stats,
                    cardinality_ratio_train=train_ratio,
                    cardinality_ratio_test=test_ratio,
                    numeric_parse_rate_train=train_parse_rate,
                    numeric_parse_rate_test=test_parse_rate,
                    train_test_mean_difference=mean_difference,
                )
            )

        return tuple(reports)

    def _infer_semantic_type(
    self,
    column_name: str,
    stats: DistributionStatistics,
) -> SemanticFeatureType:

        normalized = column_name.lower()

        if normalized in self._TEMPORAL_COLUMNS:
            return SemanticFeatureType.TEMPORAL

        if self._IDENTIFIER_PATTERN.fullmatch(column_name):
            return SemanticFeatureType.IDENTIFIER

        if normalized in self._CATEGORICAL_COLUMNS:
            return SemanticFeatureType.CATEGORICAL

        match = re.fullmatch(r"id_(\d{2})", normalized)

        if match and int(match.group(1)) >= 12:
            return SemanticFeatureType.CATEGORICAL

        non_missing = stats.row_count - stats.missing_count

        if non_missing == 0:
            return SemanticFeatureType.UNRESOLVED

        parse_rate = stats.numeric_valid_count / non_missing

        if parse_rate >= self._NUMERIC_PARSE_THRESHOLD:
            return SemanticFeatureType.NUMERIC

        if stats.approximate_distinct_count <= 1000:
            return SemanticFeatureType.CATEGORICAL

        return SemanticFeatureType.UNRESOLVED

    @staticmethod
    def _quote_identifier(identifier: str) -> str:
        return '"' + identifier.replace('"', '""') + '"'

    @staticmethod
    def _optional_float(value: Any) -> float | None:
        if value is None:
            return None

        result = float(value)

        if not math.isfinite(result):
            return None

        return result


def write_distribution_report(
    report: DistributionReport,
    output_path: Path,
) -> None:

    if not isinstance(report, DistributionReport):
        raise TypeError(
            "report must be a DistributionReport instance."
        )

    if not isinstance(output_path, Path) or not output_path.is_absolute():
        raise ValueError("output_path must be an absolute pathlib.Path.")

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    payload = json.dumps(
        asdict(report),
        indent=2,
        ensure_ascii=False,
        allow_nan=False,
    )

    temporary_path: Path | None = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=output_path.parent,
            prefix=".distribution_report.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:

            temporary_path = Path(temporary_file.name)
            temporary_file.write(payload)
            temporary_file.write("\n")
            temporary_file.flush()
            os.fsync(temporary_file.fileno())

        os.replace(
            temporary_path,
            output_path,
        )

    except OSError as exc:
        raise DistributionError(
            f"Distribution report publication failed: {exc}"
        ) from exc

    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
