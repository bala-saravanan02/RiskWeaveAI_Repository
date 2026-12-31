
from __future__ import annotations

from dataclasses import dataclass
from typing import Final, Sequence


class FeatureContractError(ValueError):
    """Raised when source data violates the model feature contract."""


@dataclass(frozen=True, slots=True)
class FeatureContract:
    """Immutable definition of the model's expected input features."""

    numeric_features: tuple[str, ...]
    categorical_features: tuple[str, ...]
    excluded_features: tuple[str, ...]

    def __post_init__(self) -> None:
        groups = {
            "numeric_features": self.numeric_features,
            "categorical_features": self.categorical_features,
            "excluded_features": self.excluded_features,
        }

        for group_name, features in groups.items():
            if not features:
                raise FeatureContractError(
                    f"{group_name} must not be empty."
                )

            if any(
                not isinstance(feature, str) or not feature.strip()
                for feature in features
            ):
                raise FeatureContractError(
                    f"{group_name} contains an invalid feature name."
                )

            if len(features) != len(set(features)):
                raise FeatureContractError(
                    f"{group_name} contains duplicate feature names."
                )

        ownership: dict[str, str] = {}

        for group_name, features in groups.items():
            for feature in features:
                previous_group = ownership.get(feature)

                if previous_group is not None:
                    raise FeatureContractError(
                        f"Feature {feature!r} appears in both "
                        f"{previous_group} and {group_name}."
                    )

                ownership[feature] = group_name

    @property
    def feature_columns(self) -> tuple[str, ...]:
        """Return model features in deterministic extraction order."""
        return self.numeric_features + self.categorical_features

    @property
    def expected_source_columns(self) -> tuple[str, ...]:
        """Return all columns expected in the source feature artifact."""
        return self.excluded_features + self.feature_columns

    @property
    def feature_count(self) -> int:
        return len(self.feature_columns)

    @property
    def numeric_feature_count(self) -> int:
        return len(self.numeric_features)

    @property
    def categorical_feature_count(self) -> int:
        return len(self.categorical_features)

    def validate_source_columns(
        self,
        source_columns: Sequence[str],
    ) -> tuple[str, ...]:
        """
        Validate the source schema and return ordered model features.

        Source column order is deliberately ignored. Model feature order
        always follows this contract.
        """
        if isinstance(source_columns, (str, bytes)):
            raise FeatureContractError(
                "source_columns must be a sequence of column names, "
                "not a string."
            )

        actual_columns = tuple(source_columns)

        if any(
            not isinstance(column, str) or not column.strip()
            for column in actual_columns
        ):
            raise FeatureContractError(
                "Source schema contains an invalid column name."
            )

        if len(actual_columns) != len(set(actual_columns)):
            raise FeatureContractError(
                "Source schema contains duplicate column names."
            )

        expected = set(self.expected_source_columns)
        actual = set(actual_columns)

        missing = sorted(expected - actual)
        unexpected = sorted(actual - expected)

        if missing or unexpected:
            details: list[str] = []

            if missing:
                details.append(f"Missing columns: {missing}")

            if unexpected:
                details.append(f"Unexpected columns: {unexpected}")

            raise FeatureContractError(
                "Source schema violates the feature contract. "
                + " ".join(details)
            )

        return self.feature_columns


_NUMERIC_FEATURES: Final[tuple[str, ...]] = (
    "TransactionAmt",
    "dist1",
    "dist2",
    *(f"C{i}" for i in range(1, 15)),
    *(f"D{i}" for i in range(1, 16)),
    *(f"V{i}" for i in range(1, 340)),
    *(f"id_{i:02d}" for i in range(1, 12)),
)

_CATEGORICAL_FEATURES: Final[tuple[str, ...]] = (
    "ProductCD",
    *(f"card{i}" for i in range(1, 7)),
    "addr1",
    "addr2",
    "P_emaildomain",
    "R_emaildomain",
    *(f"M{i}" for i in range(1, 10)),
    *(f"id_{i}" for i in range(12, 39)),
    "DeviceType",
    "DeviceInfo",
)

_EXCLUDED_FEATURES: Final[tuple[str, ...]] = (
    "TransactionID",
    "TransactionDT",
)

IEEE_CIS_FEATURE_CONTRACT: Final[FeatureContract] = FeatureContract(
    numeric_features=_NUMERIC_FEATURES,
    categorical_features=_CATEGORICAL_FEATURES,
    excluded_features=_EXCLUDED_FEATURES,
)

_EXPECTED_NUMERIC_COUNT: Final[int] = 382
_EXPECTED_CATEGORICAL_COUNT: Final[int] = 49
_EXPECTED_FEATURE_COUNT: Final[int] = 431
_EXPECTED_SOURCE_COLUMN_COUNT: Final[int] = 433


def validate_ieee_cis_contract_definition() -> None:
    """Guard against accidental changes to the canonical feature inventory."""
    contract = IEEE_CIS_FEATURE_CONTRACT

    actual_counts = (
        contract.numeric_feature_count,
        contract.categorical_feature_count,
        contract.feature_count,
        len(contract.expected_source_columns),
    )

    expected_counts = (
        _EXPECTED_NUMERIC_COUNT,
        _EXPECTED_CATEGORICAL_COUNT,
        _EXPECTED_FEATURE_COUNT,
        _EXPECTED_SOURCE_COLUMN_COUNT,
    )

    if actual_counts != expected_counts:
        raise FeatureContractError(
            "IEEE-CIS feature contract definition is inconsistent. "
            f"Expected counts={expected_counts}; "
            f"actual counts={actual_counts}."
        )


validate_ieee_cis_contract_definition()
