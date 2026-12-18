"""Local → OSS upload, pure aiohttp (DESIGN.md §6).

Three steps, then a sha256-addressed cache so the same file is uploaded once
and reused everywhere (DESIGN.md §12). The signing bytes are byte-identical to
the proven curl-era implementation in bizyair2openai.py upload_reference.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
import tempfile
import time
from typing import Any

import aiohttp

from .errors import GatewayError, from_upstream
from .modelzoo import remote_json

logger = logging.getLogger("omni_bizy.upload")

_TIMEOUT = aiohttp.ClientTimeout(total=180)


def _amz_now() -> str:
    return time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())


async def get_upload_token(session: aiohttp.ClientSession, api_base: str, key: str,
                           filename: str) -> dict[str, Any]:
    """Step 1: STS credentials + OSS address for this file."""
    payload = await remote_json(session, "GET", f"{api_base.rstrip('/')}/v1/upload/token", key,
                                params={"file_name": filename, "file_type": "inputs_temp"},
                                timeout=_TIMEOUT)
    data = payload.get("data")
    if isinstance(data, dict) and data.get("file") and data.get("storage"):
        return data
    raise from_upstream(payload)


async def oss_put(session: aiohttp.ClientSession, token: dict[str, Any], blob: bytes) -> None:
    """Step 2: SigV4 PUT. Raises GatewayError on non-200; network errors bubble."""
    file_info, store = token["file"], token["storage"]
    payload_sha = hashlib.sha256(blob).hexdigest()
    amz_date = _amz_now()
    region = (store.get("region") or "oss-us-east-1").removeprefix("oss-")

    headers = {
        "x-amz-content-sha256": payload_sha,
        "x-amz-date": amz_date,
        "x-amz-security-token": file_info["security_token"],
    }
    signed = ";".join(sorted(headers))
    canonical_headers = "".join(f"{name}:{headers[name]}\n" for name in sorted(headers))
    canonical = f"PUT\n/{file_info['object_key']}\n\n{canonical_headers}\n{signed}\n{payload_sha}"
    scope = f"{amz_date[:8]}/{region}/s3/aws4_request"
    string_to_sign = ("AWS4-HMAC-SHA256\n" + amz_date + "\n" + scope + "\n"
                      + hashlib.sha256(canonical.encode()).hexdigest())

    key = hmac.new(("AWS4" + file_info["access_key_secret"]).encode(), amz_date[:8].encode(), hashlib.sha256).digest()
    for step in (region, "s3", "aws4_request"):
        key = hmac.new(key, step.encode(), hashlib.sha256).digest()
    signature = hmac.new(key, string_to_sign.encode(), hashlib.sha256).hexdigest()
    headers["Authorization"] = (
        f"AWS4-HMAC-SHA256 Credential={file_info['access_key_id']}/{scope}, "
        f"SignedHeaders={signed}, Signature={signature}"
    )

    oss_url = f"https://{store['bucket']}.{store['endpoint']}/{file_info['object_key']}"
    async with session.put(oss_url, headers=headers, data=blob, timeout=_TIMEOUT) as resp:
        if resp.status != 200:
            body = (await resp.read())[:200]
            raise GatewayError(f"oss put http {resp.status}: {body!r}", 502)


async def meta_commit(session: aiohttp.ClientSession, meta_base: str, key: str,
                      filename: str, token: dict[str, Any]) -> str:
    """Step 3: commit; returns the URL usable in task media params."""
    payload = await remote_json(session, "POST", f"{meta_base.rstrip('/')}/v1/input_resource/commit",
                                key, json_body={"name": filename, "object_key": token["file"]["object_key"]},
                                timeout=_TIMEOUT)
    data = payload.get("data")
    url = data.get("url") if isinstance(data, dict) else None
    if url:
        return str(url)
    if token.get("access_url"):
        return str(token["access_url"])  # weaker fallback, object exists either way
    raise from_upstream(payload)


async def upload_bytes(session: aiohttp.ClientSession, api_base: str, meta_base: str,
                       key: str, blob: bytes, filename: str) -> str:
    """Full three-step upload; returns the publicly referenceable URL."""
    token = await get_upload_token(session, api_base, key, filename)
    await oss_put(session, token, blob)
    logger.info("uploaded %s (%d bytes) -> %s", filename, len(blob), token["file"]["object_key"])
    return await meta_commit(session, meta_base, key, filename, token)


def _read_json(path: str) -> dict[str, dict[str, Any]]:
    try:
        with open(path, encoding="utf-8") as fp:
            raw = json.load(fp)
    except (OSError, ValueError):
        return {}
    ok = isinstance(raw, dict) and all(isinstance(v, dict) for v in raw.values())
    return raw if ok else {}


class UploadCache:
    """sha256 -> {url, name, ts} in one JSON file; atomic writes."""

    def __init__(self, path: str = "~/.bizyair_cache.json"):
        self.path = os.path.expanduser(path)
        self._entries = _read_json(self.path)

    def lookup(self, sha256: str) -> str | None:
        hit = self._entries.get(sha256)
        return str(hit["url"]) if hit and hit.get("url") else None

    def remember(self, sha256: str, url: str, name: str) -> None:
        self._entries[sha256] = {"url": url, "name": name, "ts": time.time()}
        if len(self._entries) > 512:
            newest = sorted(self._entries.items(), key=lambda kv: -float(kv[1].get("ts") or 0))
            self._entries = dict(newest[:512])
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=os.path.dirname(self.path) or ".", prefix=".bizyair_cache_")
        with os.fdopen(fd, "w", encoding="utf-8") as fp:
            json.dump(self._entries, fp)
        os.replace(tmp, self.path)


async def upload_file(session: aiohttp.ClientSession, api_base: str, meta_base: str,
                      key: str, path: str, use_cache: bool = True) -> str:
    """Upload a local file once; content-addressed via the cache."""
    with open(path, "rb") as fp:
        blob = fp.read()
    name = os.path.basename(path)
    sha = hashlib.sha256(blob).hexdigest()
    if use_cache:
        hit = UploadCache().lookup(sha)
        if hit:
            logger.info("cache hit %s -> %s", name, hit)
            return hit
    url = await upload_bytes(session, api_base, meta_base, key, blob, name)
    if use_cache:
        UploadCache().remember(sha, url, name)
    return url
