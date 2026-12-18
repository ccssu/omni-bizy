"""Shared request pipeline used by both protocol families.

resolve → build → create → wait → outputs, with monitor bookkeeping. Zero
knowledge of OpenAI/Google wire shapes — handlers stay pure translation.
"""

from __future__ import annotations

import time
from typing import Any

import aiohttp

from ..auth import bearer_key
from ..errors import GatewayError
from ..modelzoo import ModelZooClient, extract_media
from ..router import build_params, resolve_model
from ..schemas import EndpointSpec


class Pipeline:
    """Bundles everything a handler needs off an incoming request."""

    def __init__(self, request):
        app = request.app
        self.request = request
        self.app = app
        self.key = bearer_key(request)
        self.session: aiohttp.ClientSession = app["session"]
        self.client: ModelZooClient = app["modelzoo"]
        self.monitor = app["monitor"]
        self.registry = app["registry"]
        self.config = app["config"]

    async def catalog(self) -> dict[str, EndpointSpec]:
        return await self.registry.get_catalog(self.key)

    async def resolve(self, model_id: str) -> EndpointSpec:
        return resolve_model(await self.catalog(), model_id, self.config)

    def deadline(self, spec: EndpointSpec) -> float:
        return self.config.poll.deadlines.get(spec.modality) or self.config.poll.deadlines["default"]

    async def run_task(self, spec: EndpointSpec, fields: dict[str, Any],
                       media: dict[str, list[str]] | None = None) -> dict[str, Any]:
        params = build_params(spec, fields, media)
        started = time.monotonic()
        async with self.monitor.slot(self.key):
            rid = await self.client.create_task(self.key, spec.endpoint, params)
        self.monitor.begin(rid, self.key, spec.endpoint, spec.modality)
        try:
            data = await self.client.wait_task(self.key, rid, self.deadline(spec), spec.modality)
        except GatewayError:
            self.monitor.end(rid, "failed")
            raise
        self.monitor.end(rid, "done")
        self.request["upstream_rid"] = rid
        self.request["upstream_took_ms"] = int((time.monotonic() - started) * 1000)
        return data

    async def images(self, data: dict[str, Any]) -> list[str]:
        urls = [u for u in extract_media(data, "images") if isinstance(u, str) and u]
        if urls or not data.get("request_id"):
            return urls
        return await self.client.fetch_outputs(self.key, str(data["request_id"]))

    async def download(self, url: str, *, timeout: float = 180.0) -> bytes:
        limit = aiohttp.ClientTimeout(total=timeout)
        async with self.session.get(url, timeout=limit) as resp:
            if resp.status != 200:
                raise GatewayError(f"download {url} -> http {resp.status}", 502)
            return await resp.read()


__all__ = ["Pipeline"]
