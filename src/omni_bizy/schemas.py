"""ModelZoo schema registry: fetch, filter, cache (DESIGN.md §7).

The registry YAML is ~1.6 MB; parsing runs in a worker thread. Only endpoints
whose category is exposed by config survive into the catalog, which is what
/v1/models advertises. Disk cache keeps /v1/models alive across restarts and
upstream outages (serve-stale).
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
    endpoint: str          # e.g. "bizyair/qwen-image/text-to-image"
    category: str          # e.g. "Text to Image"
    modality: str          # image | video | chat | audio (expose bucket)
    properties: dict[str, Any] = field(default_factory=dict)
    required: set[str] = field(default_factory=set)
    model_name: str = ""
    display_name: str = ""

    def llms_url(self) -> str:
        return f"https://www.bizyair.ai/modelzoo/{self.endpoint}/llms.txt"


def _spec_from_raw(endpoint: str, category: str, modality: str, schema: dict[str, Any],
                   model_name: str, display_name: str) -> EndpointSpec:
    return EndpointSpec(
        endpoint=endpoint, category=category, modality=modality,
        properties=dict(schema.get("properties") or {}),
        required=set(schema.get("required") or []),
        model_name=model_name, display_name=display_name,
    )


def parse_catalog(text: str, config: Config) -> dict[str, EndpointSpec]:
    """One YAML document -> exposed catalog. Raises GatewayError on junk input."""
    doc = yaml.safe_load(text)
    if not isinstance(doc, dict):
        raise GatewayError("schemas document is not a mapping", 502)
    endpoints = doc.get("x-endpoints") or []
    components = (doc.get("components") or {}).get("schemas") or {}
    catalog: dict[str, EndpointSpec] = {}
    for entry in endpoints if isinstance(endpoints, list) else []:
        if not isinstance(entry, dict):
            continue
        endpoint = str(entry.get("endpoint") or "")
        category = str(entry.get("category") or "")
        modality = config.category_to_modality(category)
        if not endpoint or not modality:
            continue
        schema = components.get(endpoint.replace("/", "__"))
        catalog[endpoint] = _spec_from_raw(
            endpoint, category, modality, schema if isinstance(schema, dict) else {},
            str(entry.get("model_name") or ""), str(entry.get("display_name") or ""),
        )
    return catalog


class Registry:
    """TTL + disk-cache front end over GET /v1/modelzoo/schemas."""

    def __init__(self, session: aiohttp.ClientSession, config: Config):
        self._session = session
        self._config = config
        self._catalog: dict[str, EndpointSpec] | None = None
        self._fetched_at = 0.0
        self._lock = asyncio.Lock()
        self._disk_path = os.path.expanduser(config.catalog_cache_path)

    # -- public -------------------------------------------------------------
    @property
    def count(self) -> int:
        return len(self._catalog or {})

    async def get_catalog(self, key: str) -> dict[str, EndpointSpec]:
        if self._catalog is not None and (time.monotonic() - self._fetched_at) < self._config.catalog_ttl:
            return self._catalog
        async with self._lock:
            if self._catalog is not None and (time.monotonic() - self._fetched_at) < self._config.catalog_ttl:
                return self._catalog
            try:
                raw = await self._fetch_yaml(key)
                catalog = await asyncio.to_thread(parse_catalog, raw, self._config)
            except GatewayError:
                if self._catalog is not None:
                    logger.warning("schemas fetch failed; serving stale catalog (age %.0fs)",
                                   time.monotonic() - self._fetched_at)
                    return self._catalog
                stale = self._read_disk_cache()
                if stale:
                    logger.warning("schemas fetch failed; serving disk cache")
                    self._catalog, self._fetched_at = stale, time.monotonic()
                    return stale
                raise
            if not catalog:
                raise GatewayError("modelzoo registry returned no usable endpoints", 502)
            self._catalog, self._fetched_at = catalog, time.monotonic()
            if self._config.catalog_disk_cache:
                self._write_disk_cache(catalog)
            logger.info("catalog updated: %d exposed endpoints", len(catalog))
            return catalog

    async def _fetch_yaml(self, key: str) -> str:
        url = f"{self._config.api_base.rstrip('/')}/v1/modelzoo/schemas"
        try:
            async with self._session.get(
                url, headers={"Authorization": f"Bearer {key}"}, timeout=_FETCH_TIMEOUT,
            ) as resp:
                if resp.status != 200:
                    raise GatewayError(f"schemas http {resp.status}", 502, retryable=True)
                return await resp.text()
        except aiohttp.ClientError as exc:
            raise GatewayError(f"schemas unreachable: {exc}", 502, retryable=True) from exc

    # -- disk cache ---------------------------------------------------------
    def _read_disk_cache(self) -> dict[str, EndpointSpec] | None:
        try:
            with open(self._disk_path, encoding="utf-8") as fp:
                payload = json.load(fp)
        except (OSError, ValueError):
            return None
        if not isinstance(payload, dict) or not isinstance(payload.get("endpoints"), list):
            return None
        catalog: dict[str, EndpointSpec] = {}
        for item in payload["endpoints"]:
            if not isinstance(item, dict):
                continue
            endpoint = str(item.get("endpoint") or "")
            if not endpoint:
                continue
            catalog[endpoint] = EndpointSpec(
                endpoint=endpoint,
                category=str(item.get("category") or ""),
                modality=str(item.get("modality") or ""),
                properties=dict(item.get("properties") or {}),
                required=set(item.get("required") or []),
                model_name=str(item.get("model_name") or ""),
                display_name=str(item.get("display_name") or ""),
            )
        return catalog or None

    def _write_disk_cache(self, catalog: dict[str, EndpointSpec]) -> None:
        payload = {
            "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "endpoints": [
                {
                    "endpoint": s.endpoint, "category": s.category, "modality": s.modality,
                    "model_name": s.model_name, "display_name": s.display_name,
                    "properties": s.properties, "required": sorted(s.required),
                }
                for s in catalog.values()
            ],
        }
        try:
            os.makedirs(os.path.dirname(self._disk_path) or ".", exist_ok=True)
            tmp = self._disk_path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as fp:
                json.dump(payload, fp)
            os.replace(tmp, self._disk_path)
        except OSError:
            logger.warning("disk cache write failed", exc_info=True)

