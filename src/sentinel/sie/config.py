"""Central model configuration loader for SENTINEL (reads ``config/models.yaml``)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

DEFAULT_MODELS_PATH = Path("config/models.yaml")


@dataclass(frozen=True)
class ModelsConfig:
    """Swappable SIE model identifiers loaded from ``config/models.yaml``."""

    quickstart: dict[str, str]
    models: dict[str, str]

    def get_model(self, role: str) -> str:
        """Return the configured model ID for a pipeline role or raise KeyError loudly."""
        if role not in self.models:
            raise KeyError(f"Model role {role!r} not configured in config/models.yaml")
        return self.models[role]

    def get_quickstart_model(self, capability: str) -> str:
        """Return the configured Quickstart parity model ID for a capability."""
        if capability not in self.quickstart:
            raise KeyError(f"Quickstart capability {capability!r} not configured in models.yaml")
        return self.quickstart[capability]


def load_models_config(path: Path = DEFAULT_MODELS_PATH) -> ModelsConfig:
    """Load model IDs from YAML using ``yaml.safe_load`` only."""
    if not path.exists():
        raise FileNotFoundError(f"Missing models config file: {path}")
    raw: Any = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Invalid models config structure in {path}")

    quickstart_raw = raw.get("quickstart") or {}
    models_raw = raw.get("models") or {}
    if not isinstance(quickstart_raw, dict) or not isinstance(models_raw, dict):
        raise ValueError(f"'quickstart' and 'models' must be mappings in {path}")

    quickstart = {str(k): str(v).strip() for k, v in quickstart_raw.items() if str(v).strip()}
    models = {str(k): str(v).strip() for k, v in models_raw.items() if str(v).strip()}
    return ModelsConfig(quickstart=quickstart, models=models)
