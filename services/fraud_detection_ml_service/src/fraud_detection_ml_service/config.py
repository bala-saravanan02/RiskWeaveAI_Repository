from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class ServicePaths:
    """Filesystem layout for one local service checkout."""

    root: Path

    def __post_init__(self) -> None:
        if not isinstance(self.root, Path):
            raise TypeError("root must be pathlib.Path.")
        object.__setattr__(self, "root", self.root.expanduser().resolve())

    @property
    def data(self) -> Path:
        return self.root / "data"

    @property
    def raw(self) -> Path:
        return self.data / "raw" / "ieee_cis" / "original"

    @property
    def processed(self) -> Path:
        return self.data / "processed" / "ieee_cis"

    @property
    def features(self) -> Path:
        return self.processed / "model_features"

    @property
    def models(self) -> Path:
        return self.data / "models" / "ieee_cis"

    @property
    def predictions(self) -> Path:
        return self.data / "predictions" / "ieee_cis"

    @property
    def analysis(self) -> Path:
        return self.data / "analysis" / "ieee_cis"


def default_service_root() -> Path:
    """Find the installed service root without depending on cwd."""

    configured = os.environ.get("FRAUD_ML_HOME")
    if configured:
        return Path(configured).expanduser().resolve()

    source_root = Path(__file__).resolve().parents[2]
    if (source_root / "pyproject.toml").is_file():
        return source_root

    return Path.cwd().resolve()
