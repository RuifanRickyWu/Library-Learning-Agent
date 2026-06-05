"""
Utilities for loading and querying YAML configuration files for the agents.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, Tuple

try:  # pragma: no cover - optional dependency
    import yaml
except ImportError as exc:  # pragma: no cover
    raise RuntimeError("PyYAML is required for config loading. Install it via 'pip install pyyaml'.") from exc


Config = Dict[str, Any]


def load_config(path: str | None) -> Config:
    """
    Load the YAML configuration from ``path`` if provided.
    """

    if not path:
        return {}
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file '{config_path}' does not exist.")
    with config_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError("Configuration root must be a mapping/dictionary.")
    return data


def get_config_value(config: Config, keys: Iterable[str], default: Any = None) -> Any:
    """
    Traverse ``config`` following ``keys`` and return the value if present, else ``default``.
    """

    cursor: Any = config
    for key in keys:
        if not isinstance(cursor, dict) or key not in cursor:
            return default
        cursor = cursor[key]
    return cursor


def default_output_root(config: Config, fallback: str = "results") -> str:
    """
    Return the configured output root directory or ``fallback`` if missing.
    """

    return str(get_config_value(config, ("paths", "output_root"), fallback))
