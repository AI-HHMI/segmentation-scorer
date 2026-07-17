"""Minimal YAML config loading (mirrors mia-muvit's ``yaml.safe_load`` approach)."""

from pathlib import Path

import yaml


def load_config(path: str | Path) -> dict:
    """Load a YAML config file into a plain nested dict."""
    with open(path, "r") as f:
        return yaml.safe_load(f)
