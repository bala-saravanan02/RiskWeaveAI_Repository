"""Compatibility entry point; use ``fraud-ml train`` for new workflows."""

from fraud_detection_ml_service.config import ServicePaths, default_service_root
from fraud_detection_ml_service.pipeline import run_train


def main() -> None:
    run_train(ServicePaths(default_service_root()))


if __name__ == "__main__":
    main()
