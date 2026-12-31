"""Compatibility entry point; use ``fraud-ml predict`` for new workflows."""

from fraud_detection_ml_service.config import ServicePaths, default_service_root
from fraud_detection_ml_service.pipeline import run_predict


def main() -> int:
    run_predict(ServicePaths(default_service_root()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
