from __future__ import annotations

import tempfile
import unittest
from contextlib import AbstractContextManager
from pathlib import Path
from types import SimpleNamespace

import duckdb
import numpy as np

from fraud_detection_ml_service.holdout import (
    claim_holdout_evaluation,
    holdout_metrics,
)
from fraud_detection_ml_service.modeling.feature_contract import (
    IEEE_CIS_FEATURE_CONTRACT,
)
from fraud_detection_ml_service.modeling.feature_extractor import (
    TemporalFeatureExtractor,
)
from fraud_detection_ml_service.modeling.inference import (
    InferenceEngine,
    InferenceError,
)


def temporary_directory() -> AbstractContextManager[str]:
    service_root = Path(__file__).resolve().parents[1]
    temporary_root = service_root / ".test-tmp"
    temporary_root.mkdir(parents=True, exist_ok=True)
    return tempfile.TemporaryDirectory(dir=temporary_root)


class VocabularyLeakageTest(unittest.TestCase):
    def test_vocabulary_ignores_rows_after_training_cutoff(self) -> None:
        columns = IEEE_CIS_FEATURE_CONTRACT.categorical_features
        with temporary_directory() as folder:
            path = Path(folder) / "train.parquet"
            select = ", ".join(f'v AS "{name}"' for name in columns)
            source_query = (
                "SELECT TransactionDT, "
                f"{select} FROM (VALUES "
                "(1, 'past'), (10, 'cutoff'), (11, 'future')"
                ") AS t(TransactionDT, v)"
            )
            escaped_path = path.as_posix().replace("'", "''")
            connection = duckdb.connect()
            try:
                connection.execute(
                    f"COPY ({source_query}) TO '{escaped_path}' "
                    "(FORMAT PARQUET)"
                )
            finally:
                connection.close()

            artifacts = SimpleNamespace(
                train_features=SimpleNamespace(path=path)
            )
            connection = duckdb.connect()
            try:
                vocabularies = TemporalFeatureExtractor()._build_training_vocabularies(
                    connection,
                    artifacts,
                    training_cutoff=10,
                )
            finally:
                connection.close()

        for feature in columns:
            with self.subTest(feature=feature):
                self.assertEqual(set(vocabularies[feature]), {"past", "cutoff"})


class HoldoutMetricsTest(unittest.TestCase):
    def test_confusion_counts_at_selected_threshold(self) -> None:
        report = holdout_metrics(
            np.array([0, 0, 1, 1]),
            np.array([0.1, 0.6, 0.4, 0.9]),
            0.5,
        )
        self.assertEqual(
            [
                report[key]
                for key in (
                    "true_positives",
                    "false_positives",
                    "false_negatives",
                    "true_negatives",
                )
            ],
            [1, 1, 1, 1],
        )

    def test_holdout_evaluation_can_only_be_claimed_once(self) -> None:
        with temporary_directory() as folder:
            report_path = Path(folder) / "metrics" / "holdout_metrics.json"
            marker_path = claim_holdout_evaluation(report_path, 0.5)
            self.assertTrue(marker_path.is_file())
            with self.assertRaises(FileExistsError):
                claim_holdout_evaluation(report_path, 0.5)


class TrainingInferenceContractTest(unittest.TestCase):
    class _StubBooster:
        def num_feature(self) -> int:
            return IEEE_CIS_FEATURE_CONTRACT.feature_count

        def predict(self, matrix: np.ndarray, *, num_threads: int) -> np.ndarray:
            del num_threads
            return np.full(matrix.shape[0], 0.25, dtype=np.float64)

    def test_inference_uses_training_feature_order_and_vocab_contract(self) -> None:
        contract = IEEE_CIS_FEATURE_CONTRACT
        vocabularies = {
            feature: {"known": 0}
            for feature in contract.categorical_features
        }
        record: dict[str, object] = {}
        for feature in contract.expected_source_columns:
            if feature == "TransactionID":
                record[feature] = 17
            elif feature == "TransactionDT":
                record[feature] = 1234
            elif feature in contract.categorical_features:
                record[feature] = "unseen" if feature == "ProductCD" else "known"
            else:
                record[feature] = 1.25

        with temporary_directory() as folder:
            engine = InferenceEngine(
                booster=self._StubBooster(),  # type: ignore[arg-type]
                vocabularies=vocabularies,
                model_directory=Path(folder),
                batch_size=1,
            )
            observed: list[np.ndarray] = []
            result = engine.score_batch(
                [record],
                batch_observer=lambda matrix, _missing, _unseen: observed.append(
                    matrix.copy()
                ),
            )

        self.assertEqual(result.transaction_ids.tolist(), [17])
        self.assertEqual(result.fraud_scores.tolist(), [0.25])
        self.assertEqual(result.diagnostics.categorical_unseen_counts["ProductCD"], 1)
        self.assertEqual(observed[0].shape, (1, contract.feature_count))
        self.assertEqual(observed[0][0, 0], 1.25)

    def test_inference_rejects_model_with_different_feature_count(self) -> None:
        class WrongFeatureBooster(self._StubBooster):
            def num_feature(self) -> int:
                return IEEE_CIS_FEATURE_CONTRACT.feature_count - 1

        vocabularies = {
            feature: {"known": 0}
            for feature in IEEE_CIS_FEATURE_CONTRACT.categorical_features
        }
        with temporary_directory() as folder:
            with self.assertRaises(InferenceError):
                InferenceEngine(
                    booster=WrongFeatureBooster(),  # type: ignore[arg-type]
                    vocabularies=vocabularies,
                    model_directory=Path(folder),
                )


if __name__ == "__main__":
    unittest.main()
