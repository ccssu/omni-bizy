"""Config loading + validation (DESIGN.md §7 defaults live here as code fallbacks).

Precedence: constructor argument > config.json next to the working directory
(or --config path) > built-in defaults. Unknown keys are warned and dropped so
fat-fingered edits never poison the process.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger("omni_bizy.config")

_MB = 1024 * 1024


@dataclass
class PollConfig:
    intervals: dict[str, float] = field(default_factory=lambda: {
        "Queuing": 3.0, "Preparing": 3.0, "Running": 2.0, "Pending": 1.0, "Saving": 1.0,
        "default": 3.0,
    })
    # terminal wait budget per modality, seconds
    deadlines: dict[str, float] = field(default_factory=lambda: {
        "image": 540.0, "video": 1200.0, "chat": 300.0, "audio": 900.0, "default": 540.0,
    })


@dataclass
class ConcurrencyConfig:
    global_slots: int = 8
    per_key_slots: int = 4


@dataclass
class Config:
    api_base: str = "https://api.bizyair.ai"
    meta_base: str = "https://meta.bizyair.ai"
    host: str = "127.0.0.1"
    port: int = 18443
    catalog_ttl: float = 600.0
    catalog_disk_cache: bool = True
    catalog_cache_path: str = "~/.bizyair_schemas.json"
    upload_cache_path: str = "~/.bizyair_cache.json"
    concurrency: ConcurrencyConfig = field(default_factory=ConcurrencyConfig)
    poll: PollConfig = field(default_factory=PollConfig)
    max_body_bytes: int = 64 * _MB
    expose_categories: dict[str, list[str]] = field(default_factory=lambda: {
        "image": ["Text to Image", "Image to Image"],
        "video": ["Text to Video", "Image to Video", "Reference to Video", "FLF to Video"],
        "chat": ["Large Language Models", "Vision"],
        "audio": ["Text to Speech", "Audio to Text"],
    })
    aliases: dict[str, str] = field(default_factory=dict)
    fallback_models: list[str] = field(default_factory=lambda: [
        "bizyair/ideogram-4/text-to-image",
        "bizyair/krea-2/text-to-image",
        "bizyair/qwen-image/text-to-image",
        "bizyair/z-image-turbo/text-to-image",
        "bizyair/z-image/text-to-image",
        "bizyair/birefnet/image-to-image",
    ])
    log_level: str = "INFO"

    # -- loading ------------------------------------------------------------
    @classmethod
    def load(cls, path: str | None = None) -> "Config":
        cfg = cls()
        candidates = [path] if path else [
            os.environ.get("BIZYAIR_GATEWAY_CONFIG"),
            "config.json",
        ]
        for candidate in candidates:
            if not candidate or not os.path.isfile(candidate):
                continue
            try:
                with open(candidate, encoding="utf-8") as fp:
                    raw = json.load(fp)
            except (OSError, ValueError) as exc:
                logger.warning("config %s unreadable (%s); using defaults", candidate, exc)
                continue
            cfg._merge(raw, source=candidate)
            break
        return cfg

    def _merge(self, raw: dict[str, Any], *, source: str) -> None:
        known_scalars = {
            "api_base", "meta_base", "host", "catalog_cache_path", "upload_cache_path",
            "log_level",
        }
        for key, value in raw.items():
            if key.startswith("_"):
                continue  # "_doc" and friends: documentation, not config
            if key in known_scalars and isinstance(value, str):
                setattr(self, key, value)
            elif key == "port" and isinstance(value, int):
                self.port = value
            elif key == "catalog_ttl" and isinstance(value, (int, float)):
                self.catalog_ttl = float(value)
            elif key == "catalog_disk_cache" and isinstance(value, bool):
                self.catalog_disk_cache = value
            elif key == "catalog_cache_path" and isinstance(value, str):
                self.catalog_cache_path = value
            elif key == "max_body_bytes" and isinstance(value, int):
                self.max_body_bytes = value
            elif key == "concurrency" and isinstance(value, dict):
                self.concurrency.global_slots = int(value.get("global", self.concurrency.global_slots))
                self.concurrency.per_key_slots = int(value.get("per_key", self.concurrency.per_key_slots))
            elif key == "poll" and isinstance(value, dict):
                if isinstance(value.get("intervals"), dict):
                    self.poll.intervals.update({k: float(v) for k, v in value["intervals"].items()})
                if isinstance(value.get("deadlines"), dict):
                    self.poll.deadlines.update({k: float(v) for k, v in value["deadlines"].items()})
            elif key == "expose_categories" and isinstance(value, dict):
                merged = {k: list(v) for k, v in value.items() if isinstance(k, str) and isinstance(v, list)}
                if merged:
                    self.expose_categories.update(merged)
            elif key == "aliases" and isinstance(value, dict):
                self.aliases.update({str(k): str(v) for k, v in value.items()})
            elif key == "fallback_models" and isinstance(value, list):
                if value:
                    self.fallback_models = [str(v) for v in value]
            else:
                logger.warning("config %s: unknown key %r ignored", source, key)

    def category_to_modality(self, category: str) -> str | None:
        for modality, cats in self.expose_categories.items():
            if category in cats:
                return modality
        return None
