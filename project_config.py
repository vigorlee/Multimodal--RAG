"""Project configuration helpers.

The configuration file defaults to ``config/config.json`` relative to this
repository. Set ``EMKG_CONFIG`` to use a different file without changing
tracked source files.
"""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "config.json"
REQUIRED_KEYS = {
    "vis_model_path",
    "embedding_model_path",
    "model_LLM_path",
}


@lru_cache(maxsize=1)
def load_project_config() -> dict[str, Any]:
    """Load and validate the model configuration."""

    config_path = Path(os.environ.get("EMKG_CONFIG", DEFAULT_CONFIG_PATH)).expanduser()
    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path

    with config_path.open(encoding="utf-8") as config_file:
        config = json.load(config_file)

    missing = sorted(REQUIRED_KEYS.difference(config))
    if missing:
        raise KeyError(
            f"Missing required keys in {config_path}: {', '.join(missing)}"
        )
    return config

