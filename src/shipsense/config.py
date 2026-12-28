"""Configuration loading and path resolution."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "config" / "config.yaml"


class Config(dict):
    """Dict with helpers for resolving project paths."""

    root: Path

    def path(self, key: str, *parts: str, mkdir: bool = False) -> Path:
        p = Path(self["paths"][key])
        if not p.is_absolute():
            p = self.root / p
        p = p.joinpath(*parts)
        if mkdir:
            (p if not p.suffix else p.parent).mkdir(parents=True, exist_ok=True)
        return p

    @property
    def period(self) -> tuple[pd.Timestamp, pd.Timestamp]:
        return (pd.Timestamp(self["period"]["start"], tz="UTC"),
                pd.Timestamp(self["period"]["end"], tz="UTC"))

    def keywords(self) -> dict[str, Any]:
        return load_yaml(self.path("keywords"))

    def actor_rules(self) -> dict[str, Any]:
        return load_yaml(self.path("actor_rules"))

    def fingerprint(self) -> str:
        """Hash of the config + keyword files, stored with every output for provenance."""
        h = hashlib.sha256(json.dumps(self, sort_keys=True, default=str).encode())
        for key in ("keywords", "actor_rules", "url_domains", "events"):
            p = self.path(key)
            if p.exists():
                h.update(p.read_bytes())
        return h.hexdigest()[:12]


def load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_config(path: str | Path | None = None, root: str | Path | None = None) -> Config:
    path = Path(path) if path else DEFAULT_CONFIG
    cfg = Config(load_yaml(path))
    cfg.root = Path(root).resolve() if root else (
        path.resolve().parent.parent if path.resolve().parent.name == "config" else PROJECT_ROOT)
    return cfg
