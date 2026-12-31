
from __future__ import annotations

import math
import re

from dataclasses import asdict, dataclass
from typing import Final

import lightgbm as lgb
import numpy as np

from fraud_detection_ml_service.modeling.feature_contract import (
    IEEE_CIS_FEATURE_CONTRACT,
)


class FeatureDiagnosticsError(RuntimeError):
    """Raised when model feature diagnostics cannot be computed safely."""


_FAMILY_PATTERNS: Final[tuple[tuple[str, re.Pattern[str]], ...]] = (
    ("C", re.compile(r"^C\d+$")),
    ("D", re.compile(r"^D\d+$")),
    ("V", re.compile(r"^V\d+$")),
    ("card", re.compile(r"^card\d+$")),
    ("identity", re.compile(r"^id_\d+$")),
)


@dataclass(frozen=True, slots=True)
class FeatureImportanceRecord:
    feature_name: str
    feature_family: str
    gain: float
    split: int
    normalized_gain: float
    average_gain_per_split: float
    gain_rank: int
    split_rank: int
    consistency: str


@dataclass(frozen=True, slots=True)
class FeatureFamilyImportance:
    feature_family: str
    feature_count: int
    used_feature_count: int
    total_gain: float
    normalized_gain: float
    total_splits: int
    average_gain_per_split: float


@dataclass(frozen=True, slots=True)
class FeatureDiagnosticsReport:
    feature_count: int
    total_gain: float
    total_splits: int
    used_feature_count: int
    feature_records: tuple[FeatureImportanceRecord, ...]
    family_records: tuple[FeatureFamilyImportance, ...]


class FeatureDiagnosticsAnalyzer:
    """Computes deterministic LightGBM feature-importance diagnostics."""

    def analyze(
        self,
        booster: lgb.Booster,
    ) -> FeatureDiagnosticsReport:
        if not isinstance(booster, lgb.Booster):
            raise FeatureDiagnosticsError(
                "booster must be a LightGBM Booster."
            )

        expected_names = (
            list(IEEE_CIS_FEATURE_CONTRACT.numeric_features)
            + list(IEEE_CIS_FEATURE_CONTRACT.categorical_features)
        )
        actual_names = booster.feature_name()

        if actual_names != expected_names:
            raise FeatureDiagnosticsError(
                "Model feature names or ordering do not match "
                "the canonical feature contract."
            )

        gain = np.asarray(
            booster.feature_importance(importance_type="gain"),
            dtype=np.float64,
        )
        split = np.asarray(
            booster.feature_importance(importance_type="split"),
            dtype=np.int64,
        )

        feature_count = len(expected_names)

        if gain.shape != (feature_count,) or split.shape != (feature_count,):
            raise FeatureDiagnosticsError(
                "LightGBM importance arrays have unexpected dimensions."
            )

        if not np.all(np.isfinite(gain)) or np.any(gain < 0):
            raise FeatureDiagnosticsError(
                "Gain importance contains invalid values."
            )

        if np.any(split < 0):
            raise FeatureDiagnosticsError(
                "Split importance contains negative values."
            )

        total_gain = float(np.sum(gain, dtype=np.float64))
        total_splits = int(np.sum(split, dtype=np.int64))

        if total_gain <= 0 or total_splits <= 0:
            raise FeatureDiagnosticsError(
                "Model importance totals must be positive."
            )

        gain_order = sorted(
            range(feature_count),
            key=lambda index: (-float(gain[index]), expected_names[index]),
        )
        split_order = sorted(
            range(feature_count),
            key=lambda index: (-int(split[index]), expected_names[index]),
        )

        gain_ranks = [0] * feature_count
        split_ranks = [0] * feature_count

        for rank, index in enumerate(gain_order, start=1):
            gain_ranks[index] = rank

        for rank, index in enumerate(split_order, start=1):
            split_ranks[index] = rank

        positive_gain = gain[gain > 0]
        positive_split = split[split > 0]

        gain_high_cutoff = (
            float(np.quantile(positive_gain, 0.75))
            if positive_gain.size
            else math.inf
        )
        gain_low_cutoff = (
            float(np.quantile(positive_gain, 0.25))
            if positive_gain.size
            else 0.0
        )
        split_high_cutoff = (
            float(np.quantile(positive_split, 0.75))
            if positive_split.size
            else math.inf
        )
        split_low_cutoff = (
            float(np.quantile(positive_split, 0.25))
            if positive_split.size
            else 0.0
        )

        records: list[FeatureImportanceRecord] = []

        for index, name in enumerate(expected_names):
            family = self._feature_family(name)
            feature_gain = float(gain[index])
            feature_split = int(split[index])

            if feature_split == 0:
                consistency = "unused"
            elif (
                feature_gain >= gain_high_cutoff
                and feature_split <= split_low_cutoff
            ):
                consistency = "high_gain_low_split"
            elif (
                feature_gain <= gain_low_cutoff
                and feature_split >= split_high_cutoff
            ):
                consistency = "low_gain_high_split"
            else:
                consistency = "balanced"

            records.append(
                FeatureImportanceRecord(
                    feature_name=name,
                    feature_family=family,
                    gain=feature_gain,
                    split=feature_split,
                    normalized_gain=feature_gain / total_gain,
                    average_gain_per_split=(
                        feature_gain / feature_split
                        if feature_split
                        else 0.0
                    ),
                    gain_rank=gain_ranks[index],
                    split_rank=split_ranks[index],
                    consistency=consistency,
                )
            )

        records.sort(
            key=lambda item: (
                -item.gain,
                -item.split,
                item.feature_name,
            )
        )

        family_records = self._aggregate_families(
            records=records,
            total_gain=total_gain,
        )

        return FeatureDiagnosticsReport(
            feature_count=feature_count,
            total_gain=total_gain,
            total_splits=total_splits,
            used_feature_count=sum(record.split > 0 for record in records),
            feature_records=tuple(records),
            family_records=tuple(family_records),
        )

    @staticmethod
    def _feature_family(name: str) -> str:
        for family, pattern in _FAMILY_PATTERNS:
            if pattern.fullmatch(name):
                return family

        return "other"

    @staticmethod
    def _aggregate_families(
        records: list[FeatureImportanceRecord],
        total_gain: float,
    ) -> list[FeatureFamilyImportance]:
        grouped: dict[str, list[FeatureImportanceRecord]] = {}

        for record in records:
            grouped.setdefault(record.feature_family, []).append(record)

        result: list[FeatureFamilyImportance] = []

        for family, family_records in grouped.items():
            family_gain = sum(item.gain for item in family_records)
            family_splits = sum(item.split for item in family_records)

            result.append(
                FeatureFamilyImportance(
                    feature_family=family,
                    feature_count=len(family_records),
                    used_feature_count=sum(
                        item.split > 0 for item in family_records
                    ),
                    total_gain=family_gain,
                    normalized_gain=family_gain / total_gain,
                    total_splits=family_splits,
                    average_gain_per_split=(
                        family_gain / family_splits
                        if family_splits
                        else 0.0
                    ),
                )
            )

        result.sort(
            key=lambda item: (
                -item.normalized_gain,
                item.feature_family,
            )
        )

        return result
