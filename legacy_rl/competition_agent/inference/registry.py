"""Resolves configs/final_models.json to real, existence-checked paths.

This is the single place that knows where the final SA/MA policies live.
Nothing else should hardcode a checkpoint path.
"""

from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
REGISTRY_PATH = REPO_ROOT / "configs" / "final_models.json"

_KIND_ALIASES = {
    "sa": "single_agent",
    "single_agent": "single_agent",
    "ma": "multi_agent",
    "multi_agent": "multi_agent",
}


class ModelNotFoundError(FileNotFoundError):
    """Raised when the registry or a file it points at is missing.

    Deliberately loud and specific -- callers must not catch this and fall
    back to a neutral/zero-action policy silently.
    """


def load_registry(path: str | Path = REGISTRY_PATH) -> dict:
    path = Path(path)
    if not path.exists():
        raise ModelNotFoundError(
            f"Model registry not found.\nExpected: {path}"
        )
    return json.loads(path.read_text(encoding="utf-8"))


def resolve_entry(kind: str, path: str | Path = REGISTRY_PATH) -> dict:
    """Return the registry entry for 'sa'/'single_agent' or 'ma'/'multi_agent',
    after verifying the checkpoint and (if declared) normalization file exist
    on disk. Raises ModelNotFoundError with an explicit expected path instead
    of returning something a caller might silently misuse.
    """
    if kind not in _KIND_ALIASES:
        raise ValueError(f"unknown model kind {kind!r}, expected one of {sorted(_KIND_ALIASES)}")
    key = _KIND_ALIASES[kind]
    registry = load_registry(path)
    if key not in registry:
        raise ModelNotFoundError(f"{path} has no {key!r} entry.")
    entry = registry[key]

    checkpoint = REPO_ROOT / entry["checkpoint"]
    if not checkpoint.is_file():
        raise ModelNotFoundError(
            f"Final {key} policy checkpoint not found.\n"
            f"Expected: {checkpoint}\n"
            f"(declared in {path} as \"{key}.checkpoint\")"
        )

    normalization = entry.get("normalization")
    if normalization:
        norm_path = REPO_ROOT / normalization
        if not norm_path.is_file():
            raise ModelNotFoundError(
                f"Final {key} policy normalization file not found.\n"
                f"Expected: {norm_path}\n"
                f"(declared in {path} as \"{key}.normalization\")"
            )

    return entry
