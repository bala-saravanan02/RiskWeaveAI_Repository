from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any


class RunDiscoveryError(RuntimeError):
    """Raised when a requested local execution cannot be resolved."""


def latest_manifest(directory: Path, *, successful: bool = True) -> Path:
    """Return the newest matching JSON manifest in a run directory."""

    if not directory.is_dir():
        raise RunDiscoveryError(f"Run directory does not exist: {directory}")

    candidates: list[tuple[float, Path]] = []
    for path in directory.glob("*.json"):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue

        execution = payload.get("execution", {})
        if successful and execution.get("status") != "success":
            continue
        candidates.append((path.stat().st_mtime, path))

    if not candidates:
        state = "successful " if successful else ""
        raise RunDiscoveryError(
            f"No {state}execution manifest found in {directory}."
        )

    return max(candidates, key=lambda item: item[0])[1]


def resolve_etl_execution_id(processed_root: Path, requested: str | None) -> str:
    """Resolve an explicit execution UUID or newest successful ETL run."""

    if requested:
        try:
            parsed = uuid.UUID(requested)
        except (ValueError, AttributeError) as exc:
            raise RunDiscoveryError("ETL execution ID must be a UUID.") from exc
        if str(parsed) != requested:
            raise RunDiscoveryError("ETL execution ID must use canonical UUID format.")
        return requested

    manifest = latest_manifest(processed_root / "_executions")
    return manifest.stem


def resolve_model_directory(model_root: Path, requested: str | None) -> Path:
    """Resolve a model execution by ID or select the newest completed run."""

    if requested:
        try:
            parsed = uuid.UUID(requested)
        except (ValueError, AttributeError) as exc:
            raise RunDiscoveryError("Model execution ID must be a UUID.") from exc
        if str(parsed) != requested:
            raise RunDiscoveryError("Model execution ID must use canonical UUID format.")
        result = model_root / requested
        if not (result / "model" / "lightgbm_model.txt").is_file():
            raise RunDiscoveryError(f"Model file is missing under {result}.")
        if not (result / "execution_manifest.json").is_file():
            raise RunDiscoveryError(f"Model manifest is missing under {result}.")
        return result

    candidates: list[tuple[float, Path]] = []
    for model_dir in model_root.iterdir() if model_root.is_dir() else ():
        manifest_path = model_dir / "execution_manifest.json"
        model_path = model_dir / "model" / "lightgbm_model.txt"
        if not manifest_path.is_file() or not model_path.is_file():
            continue
        try:
            manifest: dict[str, Any] = json.loads(
                manifest_path.read_text(encoding="utf-8")
            )
        except (OSError, json.JSONDecodeError):
            continue
        if manifest.get("status") == "completed":
            candidates.append((manifest_path.stat().st_mtime, model_dir))

    if not candidates:
        raise RunDiscoveryError(
            f"No completed model execution found under {model_root}."
        )
    return max(candidates, key=lambda item: item[0])[1]


def required_execution_id(environment_name: str) -> str:
    """Read an explicit run ID for optional analysis scripts."""

    import os

    value = os.environ.get(environment_name)
    if not value:
        raise RunDiscoveryError(
            f"Set {environment_name} to the execution UUID before running this analysis."
        )
    try:
        parsed = uuid.UUID(value)
    except ValueError as exc:
        raise RunDiscoveryError(
            f"{environment_name} must contain a UUID."
        ) from exc
    if str(parsed) != value:
        raise RunDiscoveryError(
            f"{environment_name} must use canonical UUID format."
        )
    return value
