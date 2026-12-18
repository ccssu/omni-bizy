#!/usr/bin/env python3
"""BizyAir → OpenAI 兼容网关（aiohttp 版，无 curl）

对标 bizyair2openai.py（http.server+curl 子进程）的异步重写：
- 服务端 / 客户端全部 aiohttp，单一 ClientSession 复用连接，无 curl 子进程。
- 覆盖: GET /v1/models, POST /v1/images/generations, POST /v1/images/edits。
- 视频/文本/音频/Google 协议见 DESIGN.md，路由层在此按同一 ModelZoo 客户端扩展。

用法: python bizyair2openai_aiohttp.py [port]
上游契约: POST /v1/modelzoo/tasks/openapi/{slug}(扁平参数) -> request_id
          GET  /v1/modelzoo/tasks/openapi/{rid}            -> status
          GET  /v1/modelzoo/tasks/openapi/{rid}/outputs     -> 兜底产出
          上传: /v1/upload/token -> SigV4 PUT OSS -> meta commit
"""
import asyncio
import base64
import hashlib
import hmac
import json
import re
import sys
import time
import logging
import os

import aiohttp
from aiohttp import web

log = logging.getLogger("bizyair2openai")

API = os.environ.get("BIZYAIR_API", "https://api.bizyair.ai")
META = os.environ.get("BIZYAIR_META", "https://meta.bizyair.ai")
POLL_INTERVAL = 3
POLL_DEADLINE = 540
MAX_BODY = 64 * 1024 * 1024

FALLBACK_MODELS = [
    "bizyair/birefnet/image-to-image",
    "bizyair/ideogram-4/text-to-image",
    "bizyair/krea-2/text-to-image",
    "bizyair/moss-image-quality-with-lora/text-to-image",
    "bizyair/qwen-image/image-to-image/layer-decomposition",
    "bizyair/qwen-image/text-to-image",
    "bizyair/z-image-turbo/text-to-image",
    "bizyair/z-image/text-to-image",
]

_models_cache = {"ts": 0.0, "ids": []}


# ---------------------------------------------------------------------------
# 纯 aiohttp 出站
# ---------------------------------------------------------------------------

class UpstreamError(Exception):
    def __init__(self, message, status=502):
        super().__init__(message)
        self.status = status


async def _request(session, method, url, key=None, json_body=None, headers=None, data=None):
    """统一出站：Bearer + JSON, 返回 (status, parsed_json_or_bytes)。"""
    hdr = headers or {}
    if key:
        hdr["Authorization"] = "Bearer " + key
    if json_body is not None:
        hdr["Content-Type"] = "application/json"
    async with session.request(
        method, url, headers=hdr, json=json_body, data=data, timeout=aiohttp.ClientTimeout(total=120)
    ) as resp:
        body = await resp.read()
        return resp.status, body


async def _json(status, body):
    if status != 200:
        raise UpstreamError(f"bizyair http {status}: {body[:200].decode(errors='replace')}")
    try:
        return json.loads(body)
    except Exception as e:
        raise UpstreamError(f"bad json: {e}: {body[:200]!r}")


# ---------------------------------------------------------------------------
# BizyAir Model-API 异步客户端
# ---------------------------------------------------------------------------

async def bz_create_task(session, key, slug, task_body):
    status, body = await _request(session, "POST", f"{API}/v1/modelzoo/tasks/openapi/{slug}",
                                  key=key, json_body=task_body)
    parsed = await _json(status, body)
    data = parsed.get("data") or {}
    rid = data.get("request_id") or parsed.get("request_id")
    if not rid:
        raise UpstreamError("bizyair create failed: " + body.decode(errors="replace")[:200])
    return rid


def _output_urls(task_payload):
    outs = task_payload.get("outputs") or {}
    if isinstance(outs, list):
        return [x if isinstance(x, str) else x.get("object_url") for x in outs if isinstance(x, (str, dict))]
    return [u for u in (outs.get("images") or []) if u]


async def bz_poll_task(session, key, rid):
    """异步轮询到终态，返回图片 URL 列表。"""
    deadline = time.monotonic() + POLL_DEADLINE
    last = None
    while time.monotonic() < deadline:
        status, body = await _request(session, "GET", f"{API}/v1/modelzoo/tasks/openapi/{rid}", key=key)
        task = (await _json(status, body))["data"]
        state = task.get("status")
        if state != last:
            log.info("task %s => %s", rid, state)
            last = state
        if state == "Success":
            urls = [u for u in _output_urls(task) if u]
            if not urls:
                status, body = await _request(session, "GET", f"{API}/v1/modelzoo/tasks/openapi/{rid}/outputs", key=key)
                if status == 200:
                    items = (json.loads(body).get("data") or {}).get("outputs") or []
                    urls = [x.get("object_url") for x in items if isinstance(x, dict) and x.get("object_url")]
            if not urls:
                raise UpstreamError("bizyair task has no outputs")
            return urls
        if state in ("Failed", "Canceled"):
            raise UpstreamError(f"bizyair task {state}: " + json.dumps(task)[:300])
        await asyncio.sleep(POLL_INTERVAL)
    raise UpstreamError("bizyair poll timeout", status=504)


# ---------------------------------------------------------------------------
# 纯 aiohttp SigV4 OSS 上传（替代 curl）
# ---------------------------------------------------------------------------


def _hmac(key, msg):
    return hmac.new(key, msg.encode(), hashlib.sha256).digest()


def sign_aws4(access_id, secret, region, service, amz_date, canonical_uri, payload_sha, signed_headers, canonical_headers):
    """AWS SigV4 纯函数签名，返回完整的 Authorization 头值。"""
    datestamp = amz_date[:8]
    scope = f"{datestamp}/{region}/{service}/aws4_request"
    canonical = f"PUT\n{canonical_uri}\n\n{canonical_headers}\n{signed_headers}\n{payload_sha}"
    sts = f"AWS4-HMAC-SHA256\n{amz_date}\n{scope}\n{hashlib.sha256(canonical.encode()).hexdigest()}"
    k = _hmac(("AWS4" + secret).encode(), datestamp)
    k = _hmac(k, region)
    k = _hmac(k, service)
    k = _hmac(k, "aws4_request")
    sig = _hmac(k, sts).hexdigest()
    return (f"AWS4-HMAC-SHA256 Credential={access_id}/{scope}, "
            f"SignedHeaders={signed_headers}, Signature={sig}")


async def upload_reference(session, key, blob, filename):
    """三步：token -> SigV4 PUT OSS -> meta commit，返回公共 URL。"""
    token_url = f"{API}/v1/upload/token?" + aiohttp.helpers.quote(f"file_name={filename}&file_type=inputs_temp")
    status, body = await _request(session, "GET", token_url, key=key)
    data = (await _json(status, body)).get("data") or {}
    file_, store = data.get("file") or {}, data.get("storage") or {}
    if not file_ or not store:
        raise UpstreamError("upload token failed")

    payload_sha = hashlib.sha256(blob).hexdigest()
    amz_date = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    region = re.sub(r"^oss-", "", store.get("region") or "oss-us-east-1")
    headers = {
        "x-amz-content-sha256": payload_sha,
        "x-amz-date": amz_date,
        "x-amz-security-token": file_["security_token"],
    }
    signed_headers = ";".join(sorted(headers))
    canonical_headers = "".join(f"{k}:{headers[k]}\n" for k in sorted(headers))
    uri = "/" + file_["object_key"]
    auth, _scope = sign_aws4(
        file_["access_key_secret"], region, "s3", amz_date, uri, payload_sha,
        signed_headers, canonical_headers,
    )
    cred = (
        f"AWS4-HMAC-SHA256 Credential={file_['access_key_id']}/"
        + _scope.split("/", 1)[1] + ", "
    )
    headers["Authorization"] = cred + auth.split(", ", 1)[1]

    oss_url = f"https://{store['bucket']}.{store['endpoint']}/{file_['object_key']}"
    async with session.put(oss_url, headers=headers, data=blob, timeout=aiohttp.ClientTimeout(total=180)) as resp:
        if resp.status != 200:
            raise UpstreamError(f"oss put http {resp.status}: {await resp.text()}")

    status, body = await _request(session, "POST", f"{META}/v1/input_resource/commit", key=key,
                                  json_body={"name": filename, "object_key": file_["object_key"]})
    committed = await _json(status, body)
    url = (committed.get("data") or {}).get("url") or data.get("access_url")
    if not url:
        raise UpstreamError("commit failed")
    return url


# ---------------------------------------------------------------------------
# 目录
# ---------------------------------------------------------------------------

async def selfhosted_image_models(session, key):
    now = time.monotonic()
    if _models_cache["ids"] and now - _models_cache["ts"] < 600:
        return _models_cache["ids"]
    ids = []
    try:
        status, body = await _request(session, "GET", f"{API}/v1/modelzoo/schemas", key=key,
                                      timeout_short=True)
        if status == 200:
            found = set()
            for line in body.decode().splitlines():
                m = re.match(r"^\s{0,8}([A-Za-z0-9_.\-/]+(?:__[A-Za-z0-9_.\-/]+)+):\s*$", line)
                if m:
                    found.add(m.group(1).replace("__", "/"))
            ids = sorted(
                s for s in found
                if s.startswith("bizyair/")
                and (s.endswith("/text-to-image") or s.endswith("/image-to-image")
                     or s.endswith("image-to-image/layer-decomposition")))
    except Exception as e:
        log.info("models fetch failed, fallback: %s", e)
    if not ids:
        ids = sorted(FALLBACK_MODELS)
    _models_cache.update(ts=now, ids=ids)
    return ids


# ---------------------------------------------------------------------------
# OpenAI 响应组装 + 下载 base64（aiohttp 下载，无 curl）
# ---------------------------------------------------------------------------

async def openai_images(session, payload_urls, response_format):
    created = int(time.time())
    if response_format == "b64_json":
        items = []
        for url in payload_urls:
            async with session.get(url, timeout=aiohttp.ClientTimeout(total=120)) as resp:
                if resp.status != 200:
                    raise UpstreamError(f"download output http {resp.status}")
                blob = await resp.read()
            items.append({"b64_json": base64.b64encode(blob).decode()})
        return {"created": created, "data": items}
    return {"created": created, "data": [{"url": u} for u in payload_urls]}


# ---------------------------------------------------------------------------
# HTTP 服务（aiohttp.web）
# ---------------------------------------------------------------------------

@web.middleware
async def cors(request, handler):
    resp = await handler(request)
    resp.headers["Access-Control-Allow-Origin"] = "*"
    resp.headers["Access-Control-Allow-Headers"] = "Authorization, Content-Type"
    resp.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    return resp


async def _key(request):
    auth = request.headers.get("Authorization") or ""
    if not auth.startswith("Bearer ") or len(auth) < 10:
        raise UpstreamError("Missing API key (fill the BizyAir key in the channel)", 401)
    return auth[7:]


async def index(request):
    session = request.app["session"]
    key = await _key(request)
    ids = await selfhosted_image_models(session, key)
    return web.json_response({"object": "list", "data": [{"id": i, "object": "model", "owned_by": "bizyair"} for i in ids]})


async def generations(request):
    session = request.app["session"]
    key = await _key(request)
    body = await request.json()
    model = body.get("model") or ""
    prompt = body.get("prompt") or ""
    n = max(1, min(4, int(body.get("n") or 1)))
    size = body.get("size") or "1024x1024"
    if not model.startswith("bizyair/"):
        raise UpstreamError(f"model {model} is not a self-hosted bizyair model", 400)
    task = {"prompt": prompt, "image_size": size, "batch_size": n}
    if body.get("seed") is not None:
        task["seed"] = int(body["seed"])
    log.info("generations model=%s size=%s n=%d", model, size, n)
    rid = await bz_create_task(session, key, model, task)
    urls = await bz_poll_task(session, key, rid)
    fmt = body.get("response_format") or "url"
    return web.json_response(await openai_images(session, urls, fmt))


async def edits(request):
    session = request.app["session"]
    key = await _key(request)
    post = await request.post()
    model = (post.get("model") or "").strip()
    prompt = post.get("prompt") or ""
    size = post.get("size")
    if not model.startswith("bizyair/"):
        raise UpstreamError(f"model {model} is not a self-hosted bizyair model", 400)
    images = [v for k, v in post.items() if k == "image" and hasattr(v, "file")]
    if not images:
        raise UpstreamError("edits requires at least one reference image", 400)
    f = images[0]
    blob = await f.file.read()
    head = blob[:8]
    ext = "png" if head == b"\x89PNG\r\n\x1a\n" else "jpg"
    name = f.filename if getattr(f, "filename", None) else f"ref-{int(time.time() * 1000)}.{ext}"
    log.info("edits model=%s refs=%d bytes=%d", model, len(images), len(blob))
    url = await upload_reference(session, key, blob, name)
    task = {"prompt": prompt, "image_urls": [url]}
    if size:
        task["image_size"] = size
    rid = await bz_create_task(session, key, model, task)
    urls = await bz_poll_task(session, key, rid)
    return web.json_response(await openai_images(session, urls, "b64_json"))


async def error_middleware(request, handler):
    try:
        return await handler(request)
    except UpstreamError as e:
        return web.json_response({"error": {"message": str(e), "type": "gateway_error"}}, status=e.status)
    except Exception as e:
        log.exception("internal error")
        return web.json_response({"error": {"message": str(e), "type": "internal_error"}}, status=500)


def make_app():
    app = web.Application(middlewares=[error_middleware, cors])
    app["session"] = None
    app.router.add_get("/v1/models", index)
    app.router.add_post("/v1/images/generations", generations)
    app.router.add_post("/v1/images/edits", edits)
#    app.router.add_post("/v1/chat/completions", chat)          # DESIGN: LLM
#    app.router.add_post("/v1/videos/generations", videos)      # DESIGN: t2v/i2v/ref2v
#    app.router.add_post("/v1/audio/speech", speech)            # DESIGN: TTS
#    app.router.add_post("/v1/audio/transcriptions", transcribe)# DESIGN: ASR
    async def on_start(app):
        app["session"] = aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=16, ttl_dns_cache=300))
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    async def on_cleanup(app):
        await app["session"].close()
    app.on_startup.append(on_start)
    app.on_cleanup.append(on_cleanup)
    return app


def main():
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 18443
    print(f"bizyair2openai (aiohttp, no curl) on http://127.0.0.1:{port}", flush=True)
    web.run_app(make_app(), host="127.0.0.1", port=port, print=print)


if __name__ == "__main__":
    main()
