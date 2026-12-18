"""Runtime config; JSON file with the same keys overrides defaults, missing file is fine."""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field

logger = logging.getLogger("omni_bizy.config")


@dataclass
class Config:
    api_base: str = "https://api.bizyair.ai"
    meta_base: str = "https://meta.bizyair.ai"
    host: str = "127.0.0.1"
    port: int = 18443
    catalog_ttl: float = 600
    catalog_cache_path: str = "~/.bizyair_schemas.json"
    upload_cache_path: str = "~/.bizyair_cache.json"
    max_body_bytes: int = 64 * 1024 * 1024
    global_slots: int = 8
    per_key_slots: int = 4
    poll_intervals: dict = field(default_factory=lambda: {
        "Queuing": 3, "Preparing": 3, "Running": 2, "Pending": 1, "Saving": 1, "default": 3})
    poll_deadlines: dict = field(default_factory=lambda: {
        "image": 540, "video": 1200, "chat": 300, "audio": 900, "default": 540})
    expose_categories: dict = field(default_factory=lambda: {
        "image": ["Text to Image", "Image to Image"],
        "video": ["Text to Video", "Image to Video", "Reference to Video", "FLF to Video"],
        "chat": ["Large Language Models", "Vision"],
        "audio": ["Text to Speech", "Audio to Text"]})
    aliases: dict = field(default_factory=dict)
    log_level: str = "INFO"

    def category_to_modality(self, category: str) -> str | None:
        return next((m for m, cats in self.expose_categories.items() if category in cats), None)

    @classmethod
    def load(cls, path: str | None = None) -> "Config":
        cfg = cls()
        for candidate in (path, os.environ.get("OMNI_BIZY_CONFIG"), "config.json"):
            if candidate and os.path.isfile(candidate):
                cfg._apply(json.load(open(candidate, encoding="utf-8")))
                break
        return cfg

    def _apply(self, raw: dict) -> None:
        for key, value in raw.items():
            current = getattr(self, key, None)
            if isinstance(current, dict) and isinstance(value, dict):
                current.update(value)
            elif current is not None and not isinstance(value, dict):
                setattr(self, key, value)
