"""Async ModelZoo client (DESIGN.md §5).

All upstream traffic goes through exactly ONE function: remote_json().
It is the only place in the gateway that catches network/JSON errors;
everything above it deals in GatewayError only.
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any

import aiohttp

from .errors import GatewayError, from_upstream

logger = logging.getLogger("omni_bizy.modelzoo")

_OK_CODES = (20000, 20002)
_TIMEOUT = aiohttp.ClientTimeout(total=120)


async def remote_json(session: aiohttp.ClientSession, method: str, url: str, key: str,
                      *, params: dict[str, str] | None = None,
                      json_body: Any | None = None,
                      timeout: aiohttp.ClientTimeout = _TIMEOUT) -> dict[str, Any]:
    """One authorized JSON exchange. Raises GatewayError on any failure."""
    try:
        async with session.request(method, url, headers={"Authorization": f"Bearer {key}"},
                                   params=params, json=json_body, timeout=timeout) as resp:
            raw = await resp.read()
        payload = json.loads(raw)
    except (aiohttp.ClientError, TimeoutError, ValueError) as exc:
        raise GatewayError(f"{method} {url} failed: {exc}", 502, retryable=True) from exc
    if not isinstance(payload, dict):
        raise GatewayError(f"{method} {url}: unexpected payload {str(payload)[:120]!r}", 502)
    if "data" not in payload and payload.get("status") is not True and payload.get("code") not in _OK_CODES:
        raise from_upstream(payload)
    return payload


class ModelZooClient:
    """create / get / outputs / wait — the four task verbs."""

    def __init__(self, session: aiohttp.ClientSession, api_base: str,
                 poll_intervals: dict[str, float] | None = None):
        self._session = session
        self._api = api_base.rstrip("/")
        self._intervals = poll_intervals or {}

    async def create_task(self, key: str, endpoint: str, params: dict[str, Any]) -> str:
        payload = await remote_json(self._session, "POST",
                                    f"{self._api}/v1/modelzoo/tasks/openapi/{endpoint}",
                                    key, json_body=params)
        rid = (payload.get("data") or {}).get("request_id") or payload.get("request_id")
        if not rid:
            raise GatewayError(f"create {endpoint}: no request_id in {json.dumps(payload)[:160]}", 502)
        return str(rid)

    async def get_task(self, key: str, rid: str) -> dict[str, Any]:
        payload = await remote_json(self._session, "GET",
                                    f"{self._api}/v1/modelzoo/tasks/openapi/{rid}", key)
        data = payload.get("data")
        if not isinstance(data, dict):
            raise GatewayError(f"task {rid}: malformed data block", 502)
        return data

    async def fetch_outputs(self, key: str, rid: str) -> list[str]:
        """/outputs fallback when the final receipt carries no usable output."""
        payload = await remote_json(self._session, "GET",
                                    f"{self._api}/v1/modelzoo/tasks/openapi/{rid}/outputs", key)
        items = (payload.get("data") or {}).get("outputs") or []
        urls = []
        for item in items if isinstance(items, list) else []:
            url = item if isinstance(item, str) else (item or {}).get("object_url")
            if url:
                urls.append(str(url))
        return urls

    def interval_for(self, status: str) -> float:
        return float(self._intervals.get(status) or self._intervals.get("default") or 3.0)

    async def wait_task(self, key: str, rid: str, deadline: float, kind: str = "default") -> dict[str, Any]:
        """Poll until terminal; returns the terminal data block."""
        loop = asyncio.get_running_loop()
        stop = loop.time() + deadline
        last = None
        while loop.time() < stop:
            data = await self.get_task(key, rid)
            status = str(data.get("status") or "")
            if status != last:
                logger.info("task %s (%s) -> %s", rid, kind, status)
                last = status
            if status == "Success":
                return data
            if status in ("Failed", "Canceled"):
                texts = extract_media(data, "texts")
                detail = data.get("message") or (texts[0][:200] if texts else "")
                raise GatewayError(f"bizyair task {status}: {detail or 'no upstream message'}", 502)
            await asyncio.sleep(self.interval_for(status))
        raise GatewayError(f"bizyair task {rid} timed out after {deadline:.0f}s ({kind})",
                           504, retryable=True)


def extract_media(task_data: dict[str, Any], media_key: str) -> list[Any]:
    """Flatten data.outputs.{images|videos|texts|audios}; dicts yield object_url."""
    outputs = task_data.get("outputs")
    values = outputs.get(media_key) if isinstance(outputs, dict) else None
    if values is None:
        return []
    if not isinstance(values, list):
        values = [values]
    out = []
    for item in values:
        if isinstance(item, str):
            out.append(item)
        elif isinstance(item, dict) and (item.get("object_url") or item.get("url")):
            out.append(item.get("object_url") or item.get("url"))
    return out


def first_output_url(data: dict[str, Any], *media_keys: str) -> str | None:
    """First URL-ish value across several output keys, e.g. ('videos', 'images')."""
    for media_key in media_keys:
        for value in extract_media(data, media_key):
            if isinstance(value, str) and value.startswith(("http://", "https://", "data:")):
                return value
    return None
