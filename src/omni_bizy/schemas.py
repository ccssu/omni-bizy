"""ModelZoo schema registry: fetch, expose-filter, cache (DESIGN.md §7).

The ~1.6 MB YAML parses in a worker thread. Only endpoints whose category is
exposed by config survive into the catalog — that catalog is what /v1/models
advertises. On upstream failure the last good catalog is served; on cold start
the disk cache (~/.bizyair_schemas.json) fills in.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any

import aiohttp
import yaml

from .config import Config
from .errors import GatewayError

logger = logging.getLogger("omni_bizy.schemas")

_FETCH_TIMEOUT = aiohttp.ClientTimeout(total=60)


@dataclass
class EndpointSpec:
    endpoint: str
    category: str
    modality: str
    properties: dict[str, Any] = field(default_factory=dict)
    required: set[str] = field(default_factory=set)
    model_name: str = ""
    display_name: str = ""

    def llms_url(self) -> str:
        return f"https://www.bizyair.ai/modelzoo/{self.endpoint}/llms.txt"


def parse_catalog(text: str, config: Config) -> dict[str, EndpointSpec]:
    doc = yaml.safe_load(text)
    if not isinstance(doc, dict):
        raise GatewayError("schemas document is not a mapping", 502)
    schemas = (doc.get("components") or {}).get("schemas") or {}
    catalog: dict[str, EndpointSpec] = {}
    for entry in doc.get("x-endpoints") or []:
        if not isinstance(entry, dict):
            continue
        endpoint = str(entry.get("endpoint") or "")
        modality = config.category_to_modality(str(entry.get("category") or ""))
        if not endpoint or not modality:
            continue
        schema = schemas.get(endpoint.replace("/", "__"))
        spec = EndpointSpec(
            endpoint=endpoint, category=str(entry.get("category")), modality=modality,
            properties=dict((schema or {}).get("properties") or {}),
            required=set((schema or {}).get("required") or []),
            model_name=str(entry.get("model_name") or ""),
            display_name=str(entry.get("display_name") or ""),
        )
        catalog[endpoint] = spec
    return catalog


class Registry:
    """TTL + serve-stale front end over GET /v1/modelzoo/schemas."""

    def __init__(self, session: aiohttp.ClientSession, config: Config):
        self._session = session
        self._config = config
        self._catalog: dict[str, EndpointSpec] | None = None
        self._fetched_at = 0.0
        self._lock = asyncio.Lock()
        self._disk_path = os.path.expanduser(config.catalog_cache_path)

    @property
    def count(self) -> int:
        return len(self._catalog or {})

    async def get_catalog(self, key: str) -> dict[str, EndpointSpec]:
        if self._catalog is not None and time.monotonic() - self._fetched_at < self._config.catalog_ttl:
            return self._catalog
        async with self._lock:
            if self._catalog is not None and time.monotonic() - self._fetched_at < self._config.catalog_ttl:
                return self._catalog
            try:
                raw = await self._fetch(key)
                catalog = await asyncio.to_thread(parse_catalog, raw, self._config)
                if not catalog:
                    raise GatewayError("modelzoo registry returned no usable endpoints", 502)
            except GatewayError:
                stale = self._catalog or self._read_disk()
                if stale is None:
                    raise
                logger.warning("schemas fetch failed; serving stale catalog")
                return stale
            self._catalog, self._fetched_at = catalog, time.monotonic()
            self._write_disk(catalog)
            logger.info("catalog updated: %d exposed endpoints", len(catalog))
            return catalog

    async def _fetch(self, key: str) -> str:
        url = f"{self._config.api_base.rstrip('/')}/v1/modelzoo/schemas"
        try:
            async with self._session.get(url, headers={"Authorization": f"Bearer {key}"},
                                         timeout=_FETCH_TIMEOUT) as resp:
                if resp.status != 200:
                    raise GatewayError(f"schemas http {resp.status}", 502, retryable=True)
                return await resp.text()
        except aiohttp.ClientError as exc:
            raise GatewayError(f"schemas unreachable: {exc}", 502, retryable=True) from exc

    def _read_disk(self) -> dict[str, EndpointSpec] | None:
        try:
            payload = json.load(open(self._disk_path, encoding="utf-8"))
            entries = payload.get("endpoints") if isinstance(payload, dict) else None
        except (OSError, ValueError, AttributeError):
            return None
        if not isinstance(entries, list):
            return None
        catalog = {}
        for item in entries:
            if isinstance(item, dict) and item.get("endpoint"):
                spec = EndpointSpec(str(item["endpoint"]), str(item.get("category") or ""),
                                    str(item.get("modality") or ""),
                                    dict(item.get("properties") or {}),
                                    set(item.get("required") or []),
                                    str(item.get("model_name") or ""),
                                    str(item.get("display_name") or ""))
                catalog[spec.endpoint] = spec
        return catalog or None

    def _write_disk(self, catalog: dict[str, EndpointSpec]) -> None:
        payload = {"fetched_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                   "endpoints": [
                       {"endpoint": s.endpoint, "category": s.category, "modality": s.modality,
                        "model_name": s.model_name, "display_name": s.display_name,
                        "properties": s.properties, "required": sorted(s.required)}
                       for s in catalog.values()]}
        try:
            os.makedirs(os.path.dirname(self._disk_path) or ".", exist_ok=True)
            with open(self._disk_path + ".tmp", "w", encoding="utf-8") as fp:
                json.dump(payload, fp)
            os.replace(self._disk_path + ".tmp", self._disk_path)
        except OSError:
            logger.warning("catalog disk cache write failed", exc_info=True)
