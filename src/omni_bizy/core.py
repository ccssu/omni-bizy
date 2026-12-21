from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import json
import os
import re
import tempfile
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any, AsyncIterator

import aiohttp
import yaml
from loguru import logger

_OK_CODES = (20000, 20002)
_TIMEOUT = aiohttp.ClientTimeout(total=120)
_FETCH_TIMEOUT = aiohttp.ClientTimeout(total=60)
_UPLOAD_TIMEOUT = aiohttp.ClientTimeout(total=180)

_UPSTREAM_CODE_MAP: dict[int, tuple[int, str, bool]] = {
    30008: (401, "invalid_request_error", False),
    20052: (401, "invalid_request_error", False),
    20049: (402, "insufficient_quota", False),
    30039: (429, "rate_limit_error", True),
    30040: (429, "rate_limit_error", True),
    59006: (429, "rate_limit_error", True),
    50600: (429, "rate_limit_error", True),
    50601: (429, "rate_limit_error", True),
    50503: (502, "api_error", True),
    50517: (503, "service_unavailable", True),
    20021: (403, "content_policy_violation", False),
    30094: (403, "content_policy_violation", False),
    30009: (404, "not_found_error", False),
}
_GOOGLE_STATUS = {400: "INVALID_ARGUMENT", 401: "UNAUTHENTICATED", 402: "FAILED_PRECONDITION",
                  403: "PERMISSION_DENIED", 404: "NOT_FOUND", 429: "RESOURCE_EXHAUSTED",
                  500: "INTERNAL", 502: "BAD_GATEWAY", 503: "UNAVAILABLE",
                  504: "DEADLINE_EXCEEDED"}


class GatewayError(Exception):
    def __init__(self, message: str, status: int = 502, *,
                 err_type: str = "api_error", code: str | None = None, retryable: bool = False):
        super().__init__(message)
        self.message, self.status, self.err_type = message, int(status), err_type
        self.code, self.retryable = code, retryable

    def to_openai(self) -> dict:
        body = {"message": self.message, "type": self.err_type}
        if self.code is not None:
            body["code"] = self.code
        return {"error": body}

    def to_google(self) -> dict:
        return {"error": {"code": self.status, "message": self.message,
                          "status": _GOOGLE_STATUS.get(self.status, "INTERNAL")}}


def from_upstream(payload: Any, default_status: int = 502) -> GatewayError:
    code, message = None, "upstream error"
    if isinstance(payload, dict):
        code = payload.get("code")
        message = str(payload.get("message") or message)
        if not code and payload.get("error"):
            message = str(payload["error"])[:500]
    status, err_type, retryable = _UPSTREAM_CODE_MAP.get(
        code if isinstance(code, int) else -1, (default_status, "api_error", False))
    return GatewayError(f"bizyair: {message}", status, err_type=err_type,
                        code=str(code) if code is not None else None, retryable=retryable)


def bearer_key(request) -> str:
    auth = request.headers.get("authorization") or ""
    if auth.startswith("Bearer ") and len(auth) > 16:
        return auth[7:].strip()
    for header in ("x-api-key", "x-goog-api-key"):
        value = request.headers.get(header) or ""
        if len(value) > 8:
            return value.strip()
    raise GatewayError(
        "Missing API key: send 'Authorization: Bearer <BizyAir key>' "
        "(or x-api-key / x-goog-api-key).", 401, err_type="invalid_request_error")


async def remote_json(session: aiohttp.ClientSession, method: str, url: str, key: str, *,
                       params: dict | None = None, json_body: Any | None = None,
                       timeout: aiohttp.ClientTimeout = _TIMEOUT,
                       headers: dict | None = None) -> dict:
    try:
        async with session.request(method, url, headers={"Authorization": f"Bearer {key}",
                                                         **(headers or {})},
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


def extract_media(task_data: dict, media_key: str) -> list[Any]:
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


def first_output_url(data: dict, *media_keys: str) -> str | None:
    for media_key in media_keys:
        for value in extract_media(data, media_key):
            if isinstance(value, str) and value.startswith(("http://", "https://", "data:")):
                return value
    return None


class ModelZooClient:
    def __init__(self, session: aiohttp.ClientSession, api_base: str,
                 poll_intervals: dict | None = None):
        self._session, self._api = session, api_base.rstrip("/")
        self._intervals = poll_intervals or {}

    async def create_task(self, key: str, endpoint: str, params: dict) -> str:
        payload = await remote_json(self._session, "POST",
                                    f"{self._api}/v1/modelzoo/tasks/openapi/{endpoint}",
                                    key, json_body=params)
        rid = (payload.get("data") or {}).get("request_id") or payload.get("request_id")
        if not rid:
            raise GatewayError(f"create {endpoint}: no request_id in {json.dumps(payload)[:160]}", 502)
        return str(rid)

    async def get_task(self, key: str, rid: str) -> dict:
        payload = await remote_json(self._session, "GET",
                                    f"{self._api}/v1/modelzoo/tasks/openapi/{rid}", key)
        data = payload.get("data")
        if not isinstance(data, dict):
            raise GatewayError(f"task {rid}: malformed data block", 502)
        return data

    async def fetch_outputs(self, key: str, rid: str) -> list[str]:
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

    async def wait_task(self, key: str, rid: str, deadline: float, kind: str = "default") -> dict:
        loop = asyncio.get_running_loop()
        stop, last = loop.time() + deadline, None
        while loop.time() < stop:
            data = await self.get_task(key, rid)
            status = str(data.get("status") or "")
            if status != last:
                logger.info("task {} ({}) -> {}", rid, kind, status)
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


def _amz_now() -> str:
    return time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())


async def get_upload_token(session: aiohttp.ClientSession, api_base: str, key: str,
                           filename: str) -> dict:
    payload = await remote_json(session, "GET", f"{api_base.rstrip('/')}/v1/upload/token", key,
                                params={"file_name": filename, "file_type": "inputs_temp"},
                                timeout=_UPLOAD_TIMEOUT)
    data = payload.get("data")
    if isinstance(data, dict) and data.get("file") and data.get("storage"):
        return data
    raise from_upstream(payload)


async def oss_put(session: aiohttp.ClientSession, token: dict, blob: bytes) -> None:
    file_info, store = token["file"], token["storage"]
    payload_sha = hashlib.sha256(blob).hexdigest()
    amz_date = _amz_now()
    region = (store.get("region") or "oss-us-east-1").removeprefix("oss-")
    headers = {"x-amz-content-sha256": payload_sha, "x-amz-date": amz_date,
               "x-amz-security-token": file_info["security_token"]}
    signed = ";".join(sorted(headers))
    canonical_headers = "".join(f"{k}:{headers[k]}\n" for k in sorted(headers))
    canonical = f"PUT\n/{file_info['object_key']}\n\n{canonical_headers}\n{signed}\n{payload_sha}"
    scope = f"{amz_date[:8]}/{region}/s3/aws4_request"
    sts = ("AWS4-HMAC-SHA256\n" + amz_date + "\n" + scope + "\n"
           + hashlib.sha256(canonical.encode()).hexdigest())
    key = hmac.new(("AWS4" + file_info["access_key_secret"]).encode(),
                   amz_date[:8].encode(), hashlib.sha256).digest()
    for step in (region, "s3", "aws4_request"):
        key = hmac.new(key, step.encode(), hashlib.sha256).digest()
    signature = hmac.new(key, sts.encode(), hashlib.sha256).hexdigest()
    headers["Authorization"] = (f"AWS4-HMAC-SHA256 Credential={file_info['access_key_id']}/{scope}, "
                                f"SignedHeaders={signed}, Signature={signature}")
    oss_url = f"https://{store['bucket']}.{store['endpoint']}/{file_info['object_key']}"
    async with session.put(oss_url, headers=headers, data=blob, timeout=_UPLOAD_TIMEOUT) as resp:
        if resp.status != 200:
            raise GatewayError(f"oss put http {resp.status}: {(await resp.read())[:200]!r}", 502)


async def meta_commit(session: aiohttp.ClientSession, meta_base: str, key: str,
                      filename: str, token: dict) -> str:
    payload = await remote_json(session, "POST", f"{meta_base.rstrip('/')}/v1/input_resource/commit",
                                key, json_body={"name": filename, "object_key": token["file"]["object_key"]},
                                timeout=_UPLOAD_TIMEOUT)
    data = payload.get("data")
    url = data.get("url") if isinstance(data, dict) else None
    if url:
        return str(url)
    if token.get("access_url"):
        return str(token["access_url"])
    raise from_upstream(payload)


async def upload_bytes(session: aiohttp.ClientSession, api_base: str, meta_base: str,
                       key: str, blob: bytes, filename: str) -> str:
    token = await get_upload_token(session, api_base, key, filename)
    await oss_put(session, token, blob)
    logger.info("uploaded {} ({} bytes) -> {}", filename, len(blob), token["file"]["object_key"])
    return await meta_commit(session, meta_base, key, filename, token)


def _read_json(path: str) -> dict:
    try:
        raw = json.load(open(path, encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    ok = isinstance(raw, dict) and all(isinstance(v, dict) for v in raw.values())
    return raw if ok else {}


class UploadCache:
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
    with open(path, "rb") as fp:
        blob = fp.read()
    name = os.path.basename(path)
    sha = hashlib.sha256(blob).hexdigest()
    cache = UploadCache()
    if use_cache:
        hit = cache.lookup(sha)
        if hit:
            logger.info("cache hit {} -> {}", name, hit)
            return hit
    url = await upload_bytes(session, api_base, meta_base, key, blob, name)
    if use_cache:
        cache.remember(sha, url, name)
    return url


def guess_mime(filename: str) -> str:
    sniffed = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
               ".webp": "image/webp", ".gif": "image/gif", ".mp4": "video/mp4",
               ".webm": "video/webm", ".mov": "video/quicktime", ".mp3": "audio/mpeg",
               ".wav": "audio/wav", ".flac": "audio/flac", ".m4a": "audio/mp4",
               ".aac": "audio/aac", ".ogg": "audio/ogg", ".opus": "audio/ogg", ".pcm": "audio/L16"}
    dot = filename.rfind(".")
    return sniffed.get(filename[dot:].lower(), "application/octet-stream") if dot >= 0 \
        else "application/octet-stream"


@dataclass
class EndpointSpec:
    endpoint: str
    category: str
    modality: str
    properties: dict[str, Any] = field(default_factory=dict)
    required: set[str] = field(default_factory=set)
    model_name: str = ""
    display_name: str = ""
    protocols: tuple[str, ...] = ()

    def llms_url(self) -> str:
        return f"https://www.bizyair.ai/modelzoo/{self.endpoint}/llms.txt"



_PROBE_IMAGE = "https://probe.invalid/1.png"
_PROBE_MEDIA_IMAGES = {"images": [_PROBE_IMAGE]}
_PROBE_MEDIA_ALL = {"images": [_PROBE_IMAGE], "first_frame": [_PROBE_IMAGE],
                    "last_frame": [_PROBE_IMAGE], "videos": ["https://probe.invalid/v.mp4"],
                    "audios": ["https://probe.invalid/a.wav"]}


def _probe(protocol: str, spec: EndpointSpec) -> tuple[dict, dict | None]:
    if spec.modality == "image":
        if protocol == "openai":
            return {"prompt": "x", "size": "1024x1024"}, _PROBE_MEDIA_IMAGES
        return {"prompt": "x", "aspect_ratio": "1:1", "resolution": "1k"}, _PROBE_MEDIA_IMAGES
    if spec.modality == "chat":
        return {"prompt": "x"}, _PROBE_MEDIA_IMAGES
    if spec.modality == "video":
        fields = {"prompt": "x", "seconds": 5, "ratio": "16:9"}
        fields["resolution_name" if protocol == "openai" else "resolution"] = "720p"
        return fields, _PROBE_MEDIA_ALL
    if spec.category == "Text to Speech":
        return {"input": "x", "voice": "alloy" if protocol == "openai" else "x",
                "speed": 1, "response_format": "mp3", "instructions": "x"}, \
            {"audios": ["https://probe.invalid/a.wav"]}
    return {"language": "EN"}, {"audios": ["https://probe.invalid/a.wav"]}


def protocols_for(spec: EndpointSpec) -> tuple[str, ...]:
    supported = []
    for protocol in ("openai", "google"):
        fields, media = _probe(protocol, spec)
        try:
            build_params(spec, fields, media)
            supported.append(protocol)
        except GatewayError:
            pass
    return tuple(supported)


def parse_catalog(text: str, config) -> dict[str, EndpointSpec]:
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
            display_name=str(entry.get("display_name") or ""))
        spec.protocols = protocols_for(spec)
        catalog[endpoint] = spec
    return catalog


class Registry:
    def __init__(self, session: aiohttp.ClientSession, config):
        self._session, self._config = session, config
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
            logger.info("catalog updated: {} exposed endpoints", len(catalog))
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
                spec.protocols = (tuple(item["protocols"]) if isinstance(item.get("protocols"), list)
                                  else protocols_for(spec))
                catalog[spec.endpoint] = spec
        return catalog or None

    def _write_disk(self, catalog: dict[str, EndpointSpec]) -> None:
        payload = {"fetched_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                   "endpoints": [
                       {"endpoint": s.endpoint, "category": s.category, "modality": s.modality,
                        "model_name": s.model_name, "display_name": s.display_name,
                        "properties": s.properties, "required": sorted(s.required),
                        "protocols": list(s.protocols)}
                       for s in catalog.values()]}
        try:
            os.makedirs(os.path.dirname(self._disk_path) or ".", exist_ok=True)
            with open(self._disk_path + ".tmp", "w", encoding="utf-8") as fp:
                json.dump(payload, fp)
            os.replace(self._disk_path + ".tmp", self._disk_path)
        except OSError:
            logger.opt(exception=True).warning("catalog disk cache write failed")


def resolve_model(catalog: dict[str, EndpointSpec], model_id: str,
                  config: Config | None = None) -> EndpointSpec:
    target = (model_id or "").strip()
    if config:
        target = config.aliases.get(target, target)
    spec = catalog.get(target)
    if spec is None:
        spec = next((s for s in catalog.values() if s.endpoint.lower() == target.lower()
                     or s.endpoint.endswith("/" + target)), None)
    if spec is None:
        raise GatewayError(f"model {model_id!r} not found or not exposed; see GET /v1/models",
                           404, err_type="not_found_error")
    return spec


def build_params(spec: EndpointSpec, fields: dict[str, Any],
                 media: dict[str, list[str]] | None = None) -> dict[str, Any]:
    params: dict[str, Any] = {}
    for bucket, urls in (media or {}).items():
        urls = [u for u in urls if u]
        if urls:
            _map_field(spec, bucket, urls, params)
    for key, value in (fields or {}).items():
        if value is not None:
            _map_field(spec, key, value, params)
    for name in sorted(spec.required):
        if params.get(name) in (None, "", []):
            params[name] = _default(spec, name)
        if params[name] in (None, "", []):
            hint = ""
            if name == "ref_audios":
                hint = (" — voice-clone TTS: send 'ref_audios' (list, 1 audio URL) and 'ref_text' "
                        "(its transcript) in the request body, or pick a built-in-voice model "
                        "(e.g. gepard-1-0 / ming-flash-omni / qwen3tts-custom-voice)")
            elif name == "image_urls":
                hint = " — vision model: attach at least one image to the request"
            raise GatewayError(f"model {spec.endpoint} requires {name!r} and no default exists;"
                               f" supply it in the request{hint} (doc: {spec.llms_url()})",
                               400, err_type="invalid_request_error")
    return params


@dataclass
class Pattern:
    op: str
    targets: tuple[str, ...] = ()


def _pats(op, *targets) -> Pattern:
    return Pattern(op, tuple(targets) if targets else (op,))


# 每个模型自己的 pattern 集合(客户端 IR op -> 本模型 schema 字段候选)
# 各模型规则不同,逐一声明;共享字段用 _pats 减少重复,顺序即优先级。
PATTERNS: dict[str, tuple[Pattern, ...]] = {
    "bizyair/glm-tts/text-to-speech": (
        _pats("input", "input", "prompt", "text"),
        _pats("prompt", "input", "prompt", "text"),
        _pats("instructions", "ref_text"), _pats("system", "system_prompt", "system"),
        _pats("ref_text", "ref_text"), _pats("audios", "ref_audios"),
        _pats("seconds", "duration", "seconds"), _pats("ratio", "aspect_ratio"),
        _pats("resolution_name", "resolution"), _pats("voice", "voice", "voice_name"),
        _pats("speed", "speed"), _pats("response_format", "output_format", "response_format"),
        _pats("language", "language"), _pats("temperature", "temperature")),
    "bizyair/moss-tts-1-5/text-to-speech": (
        _pats("input", "input", "prompt", "text"),
        _pats("prompt", "input", "prompt", "text"),
        _pats("instructions", "ref_text"), _pats("system", "system_prompt", "system"),
        _pats("ref_text", "ref_text"), _pats("audios", "ref_audios"),
        _pats("seconds", "duration", "seconds"), _pats("ratio", "aspect_ratio"),
        _pats("resolution_name", "resolution"), _pats("voice", "voice", "voice_name"),
        _pats("speed", "speed"), _pats("response_format", "output_format", "response_format"),
        _pats("language", "language"), _pats("temperature", "temperature")),
    "bizyair/kontext-dev-lora/image-to-image": (
        _pats("prompt", "prompt", "input", "text"),
        _pats("input", "prompt", "input", "text"),
        _pats("negative_prompt", "negative_prompt"), _pats("seed", "seed"),
        _pats("steps", "steps"), _pats("guidance_scale", "guidance_scale", "cfg"),
        _pats("n", "batch_size", "num_images", "n"), _pats("count", "batch_size", "n"),
        _pats("images", "image_urls", "ref_images", "images"),
        _pats("reference_images", "image_urls", "ref_images"),
        _pats("ratio", "aspect_ratio"), _pats("resolution_name", "resolution"),
        _pats("size", "image_size", "image_sizes"),
        _pats("first_frame", "first_frame_url", "first_frame_urls"),
        _pats("last_frame", "last_frame_url", "last_frame_urls")),
    "bizyair/moss-image-quality-with-lora/text-to-image": (
        _pats("prompt", "prompt", "input", "text"),
        _pats("input", "prompt", "input", "text"),
        _pats("negative_prompt", "negative_prompt"), _pats("seed", "seed"),
        _pats("steps", "steps"), _pats("guidance_scale", "guidance_scale", "cfg"),
        _pats("n", "batch_size", "num_images", "n"), _pats("count", "batch_size", "n"),
        _pats("images", "image_urls", "ref_images", "images"),
        _pats("reference_images", "image_urls", "ref_images"),
        _pats("ratio", "aspect_ratio"), _pats("resolution_name", "resolution"),
        _pats("size", "image_size", "image_sizes")),
    "gemini-3-7-flash-official/vision": (
        _pats("prompt", "prompt", "input", "text"),
        _pats("input", "prompt", "input", "text"),
        _pats("negative_prompt", "negative_prompt"), _pats("seed", "seed"),
        _pats("steps", "steps"), _pats("max_tokens", "max_tokens"),
        _pats("temperature", "temperature"), _pats("system", "system_prompt", "system"),
        _pats("images", "image_urls", "ref_images", "images"),
        _pats("first_frame", "first_frame_url", "first_frame_urls"),
        _pats("last_frame", "last_frame_url", "last_frame_urls")),
    "minimax-h3-lora-channel/flf-to-video": (
        _pats("prompt", "prompt", "input", "text"),
        _pats("input", "prompt", "input", "text"),
        _pats("negative_prompt", "negative_prompt"), _pats("seed", "seed"),
        _pats("seconds", "duration"), _pats("duration", "duration"),
        _pats("ratio", "aspect_ratio"), _pats("resolution_name", "resolution"),
        _pats("videos", "ref_videos", "videos"),
        _pats("first_frame", "first_frame_url", "first_frame_urls"),
        _pats("last_frame", "last_frame_url", "last_frame_urls")),
    "minimax-h3-lora-channel/reference-to-video": (
        _pats("prompt", "prompt", "input", "text"),
        _pats("input", "prompt", "input", "text"),
        _pats("negative_prompt", "negative_prompt"), _pats("seed", "seed"),
        _pats("seconds", "duration"), _pats("ratio", "aspect_ratio"),
        _pats("resolution_name", "resolution"), _pats("generate_audio", "generate_audio"),
        _pats("videos", "ref_videos", "videos"),
        _pats("audios", "ref_audios", "ref_video_audios", "audio_urls"),
        _pats("images", "image_urls", "ref_images", "images"),
        _pats("first_frame", "first_frame_url", "first_frame_urls"),
        _pats("last_frame", "last_frame_url", "last_frame_urls")),
    "minimax-h3-lora-channel/text-to-video": (
        _pats("prompt", "prompt", "input", "text"),
        _pats("input", "prompt", "input", "text"),
        _pats("negative_prompt", "negative_prompt"), _pats("seed", "seed"),
        _pats("seconds", "duration"), _pats("ratio", "aspect_ratio"),
        _pats("resolution_name", "resolution"), _pats("generate_audio", "generate_audio"),
        _pats("videos", "ref_videos", "videos")),
}


def _map_field(spec: EndpointSpec, key: str, value: Any, params: dict[str, Any]) -> None:
    patterns = PATTERNS.get(spec.endpoint, ())
    pattern = next((p for p in patterns if p.op == key), None)
    target = next((t for t in (pattern.targets if pattern else ())
                   if t in spec.properties), key if key in spec.properties else None)
    if target is None:
        logger.debug("{}: field {!r} not in schema; dropped", spec.endpoint, key)
        return
    _rewrite(spec, target, value, params)


def _collect_media_ref(item: Any, out: list[str]) -> None:
    url = item.get("url") if isinstance(item, dict) else item
    if isinstance(item, dict) and not url:
        nested = item.get("image_url") or item.get("video_url") or item.get("audio_url") or {}
        url = nested.get("url") if isinstance(nested, dict) else None
    if isinstance(url, str) and url:
        out.append(url)


async def media_url(session: aiohttp.ClientSession, api_base: str, meta_base: str,
                    key: str, url: str) -> str:
    """Pass through remote URLs; upload data: URLs to the OSS input store."""
    url = str(url)
    if not url.startswith("data:"):
        return url
    header, _, data = url.partition(",")
    blob = base64.b64decode(data)
    mime = header[5:].split(";")[0] or "application/octet-stream"
    ext = {"image/png": ".png", "image/jpeg": ".jpg",
           "image/webp": ".webp", "image/gif": ".gif",
           "video/mp4": ".mp4", "video/webm": ".webm",
           "video/quicktime": ".mov", "audio/mpeg": ".mp3",
           "audio/wav": ".wav", "audio/flac": ".flac",
           "audio/mp4": ".m4a", "audio/aac": ".aac",
           "audio/ogg": ".ogg"}.get(mime, ".bin")
    return await upload_bytes(session, api_base, meta_base, key, blob, f"ref{ext}")


async def media_refs(session: aiohttp.ClientSession, api_base: str, meta_base: str,
                     key: str, values: Any) -> list[str]:
    """Normalize str / {url} / nested {image_url:{url}} references (incl. data: URLs)."""
    raw: list[str] = []
    for item in values if isinstance(values, list) else ([] if values is None else [values]):
        _collect_media_ref(item, raw)
    return [await media_url(session, api_base, meta_base, key, u) for u in raw]


_SIZE_RE = re.compile(r"^\s*(\d+)\s*[x×*]\s*(\d+)\s*$", re.IGNORECASE)
_COMMON_RATIOS = ("1:1", "16:9", "9:16", "4:3", "3:4", "2:3", "3:2", "1:2", "2:1",
                  "21:9", "9:21", "1:4", "4:1", "4:5", "5:4", "1:8", "8:1")


def size_fields(size: Any) -> dict[str, str]:
    """Derive aspect_ratio/resolution tokens from a pixel size ("1280x720")
    or pass through resolution tokens ("1K", "1080p")."""
    text = str(size or "").strip()
    if not text:
        return {}
    match = _SIZE_RE.match(text)
    if not match:
        return {"resolution": text}
    width, height = int(match.group(1)), int(match.group(2))
    if width <= 0 or height <= 0:
        return {}
    target = width / height
    aspect_ratio = min(
        _COMMON_RATIOS,
        key=lambda r: abs(int(r.split(":")[0]) / int(r.split(":")[1]) - target))
    edge = max(width, height)
    resolution = "512" if edge <= 768 else "1K" if edge <= 1536 else \
        "2K" if edge <= 3072 else "4K"
    return {"aspect_ratio": aspect_ratio, "resolution": resolution}


def _rewrite(spec: EndpointSpec, key: str, value: Any, params: dict[str, Any]) -> None:
    prop = spec.properties.get(key) or {}
    enum = {v for v in (prop.get("enum") or ((prop.get("x-field-options") or {}).get("values") or [])) if v != ""}
    if enum and value not in enum:
        if isinstance(value, str):
            hit = next((v for v in enum if isinstance(v, str) and v.lower() == value.lower()), None)
            if hit is not None:
                value = hit
        if value not in enum:
            fallback = _default(spec, key)
            logger.info("{}: {}={!r} not allowed (allowed: {}); using {!r}",
                        spec.endpoint, key, value, sorted(enum, key=str)[:8], fallback)
            value = fallback
    if prop.get("type") == "array" and isinstance(value, str):
        value = [value]
    if prop.get("type") == "boolean" and isinstance(value, str):
        value = value.strip().lower() in ("true", "1", "yes", "on")
    if prop.get("type") in ("integer", "number") and isinstance(value, str):
        number = _to_number(value)
        if number is not None:
            value = number
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        options = prop.get("x-field-options") or {}
        lo, hi = options.get("min", prop.get("minimum")), options.get("max", prop.get("maximum"))
        if isinstance(lo, (int, float)) and value < lo:
            value = lo
        if isinstance(hi, (int, float)) and value > hi:
            value = hi
        if prop.get("type") == "integer" and isinstance(value, float) and value.is_integer():
            value = int(value)
    params[key] = value


def _to_number(value: str) -> int | float | None:
    try:
        number = float(value)
    except ValueError:
        return None
    return int(number) if number.is_integer() and "." not in value else number


def _default(spec: EndpointSpec, key: str) -> Any:
    prop = spec.properties.get(key) or {}
    if "default" in prop:
        return prop["default"]
    options = prop.get("x-field-options") or {}
    lo, hi = options.get("min"), options.get("max")
    if isinstance(lo, (int, float)) and isinstance(hi, (int, float)):
        return round((lo + hi) / 2, 2)
    if lo is not None:
        return lo
    enum = [v for v in (prop.get("enum") or ((prop.get("x-field-options") or {}).get("values") or []))
            if v != ""]
    if enum:
        return enum[0]
    return {"integer": 1, "number": 1.0, "boolean": False}.get(prop.get("type"))


@dataclass
class TaskRecord:
    key_tail: str
    endpoint: str
    kind: str
    started: float = field(default_factory=time.time)
    status: str = "running"
    ended: float | None = None


class TaskMonitor:
    def __init__(self, global_slots: int = 8, per_key_slots: int = 4):
        self._global = asyncio.Semaphore(global_slots)
        self._per_key_limit = per_key_slots
        self._per_key: dict[str, asyncio.Semaphore] = {}
        self._table: dict[str, TaskRecord] = {}

    @asynccontextmanager
    async def slot(self, key: str) -> AsyncIterator[None]:
        per_key = self._per_key.setdefault(key, asyncio.Semaphore(self._per_key_limit))
        if self._global.locked() or per_key.locked():
            raise GatewayError(
                "gateway concurrency limit reached (per-key or global); retry shortly",
                429, err_type="rate_limit_error", retryable=True)
        async with self._global:
            async with per_key:
                yield

    def begin(self, rid: str, key: str, endpoint: str, kind: str) -> None:
        self._table[rid] = TaskRecord(key_tail=key[-6:], endpoint=endpoint, kind=kind)

    def end(self, rid: str, status: str) -> None:
        record = self._table.get(rid)
        if record:
            record.status, record.ended = status, time.time()

    @property
    def active(self) -> int:
        return sum(1 for r in self._table.values() if r.status == "running")

    async def gc_loop(self, interval: float = 60.0, keep_seconds: float = 900.0) -> None:
        while True:
            await asyncio.sleep(interval)
            cutoff = time.time() - keep_seconds
            stale = [rid for rid, r in self._table.items()
                     if r.status != "running" and (r.ended or 0) < cutoff]
            for rid in stale:
                self._table.pop(rid, None)


class Pipeline:
    def __init__(self, request):
        self.request = request
        self.state = request.app.state
        self.key = bearer_key(request)
        self.session: aiohttp.ClientSession = self.state.session
        self.client: ModelZooClient = self.state.modelzoo
        self.monitor: TaskMonitor = self.state.monitor
        self.registry: Registry = self.state.registry
        self.config: Config = self.state.config

    async def catalog(self) -> dict[str, EndpointSpec]:
        return await self.registry.get_catalog(self.key)

    async def resolve(self, model_id: str) -> EndpointSpec:
        return resolve_model(await self.catalog(), model_id, self.config)

    def deadline(self, kind: str) -> float:
        return self.config.poll_deadlines.get(kind) or self.config.poll_deadlines["default"]

    async def run_task(self, spec: EndpointSpec, fields: dict[str, Any],
                       media: dict[str, list[str]] | None = None) -> dict[str, Any]:
        params = build_params(spec, fields, media)
        async with self.monitor.slot(self.key):
            rid = await self.client.create_task(self.key, spec.endpoint, params)
        self.monitor.begin(rid, self.key, spec.endpoint, spec.modality)
        try:
            data = await self.client.wait_task(self.key, rid, self.deadline(spec.modality),
                                               spec.modality)
        except GatewayError:
            self.monitor.end(rid, "failed")
            raise
        self.monitor.end(rid, "done")
        return data

    async def images(self, data: dict[str, Any]) -> list[str]:
        urls = [u for u in extract_media(data, "images") if isinstance(u, str) and u]
        if urls or not data.get("request_id"):
            return urls
        return await self.client.fetch_outputs(self.key, str(data["request_id"]))

    async def download(self, url: str, timeout: float = 180.0) -> bytes:
        async with self.session.get(url, timeout=aiohttp.ClientTimeout(total=timeout)) as resp:
            if resp.status != 200:
                raise GatewayError(f"download {url} -> http {resp.status}", 502)
            return await resp.read()


def key_from_env() -> str:
    for name in ("BIZYAIR_API_KEY", "BIZYAIR_KEY"):
        value = os.environ.get(name, "")
        if value:
            return value
    raise GatewayError("set BIZYAIR_API_KEY=<your bizyair key> first",
                       401, err_type="invalid_request_error")


@asynccontextmanager
async def one_session():
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=4)) as session:
        yield session


_GOOGLE_PATH_PREFIXES = ("/v1beta", "/upload/v1beta")
_GOOGLE_ACTIONS = (":generateContent", ":streamGenerateContent", ":synthesize",
                   ":recognize", ":predictLongRunning")


def is_google_path(path: str) -> bool:
    return path.startswith(_GOOGLE_PATH_PREFIXES) or any(a in path for a in _GOOGLE_ACTIONS)
