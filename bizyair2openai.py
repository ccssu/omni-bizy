#!/usr/bin/env python3
"""BizyAir → OpenAI 兼容网关（转换 provider）

- GET  /v1/models             → BizyAir 自部署目录（/v1/modelzoo/schemas），仅暴露网关支持的
                                text-to-image / image-to-image 尾段
- POST /v1/images/generations → BizyAir Model-API t2i：create task → 同步轮询 → OpenAI 格式
- POST /v1/images/edits       → 参考图官方三步上传（token → OSS AWS4 → meta commit）→ i2i → 同步轮询

鉴权：透传请求方的 Authorization: Bearer <key> 作为 BizyAir API Key（画布渠道里填 BizyAir key）。

上游出站经 curl 子进程：本机网络环境（TUN 分流）会劫持「带入站 payload 的监听进程」的
同进程出站（假 404 Not Found），子进程出站不受影响，详见 issue 记录。

零第三方依赖，Python 3.10+ 标准库。用法：python3 bizyair2openai.py [port]（默认 18443）
"""
import base64
import hashlib
import hmac
import json
import re
import subprocess
import sys
import time
import email.parser
import email.policy
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

API = "https://api.bizyair.ai"
META = "https://meta.bizyair.ai"
POLL_INTERVAL = 3
POLL_DEADLINE = 540  # 画布侧脚本超时 600s，留余量

FALLBACK_MODELS = [
    "bizyair/birefnet/image-to-image",
    "bizyair/contour-editor/image-to-image",
    "bizyair/ideogram-4/text-to-image",
    "bizyair/kontext-dev-lora/image-to-image",
    "bizyair/krea-2/text-to-image",
    "bizyair/ming-image-0-1/image-to-image/layer-decomposition",
    "bizyair/moss-image-quality-with-lora/text-to-image",
    "bizyair/moss-image-turbo-with-lora/text-to-image",
    "bizyair/qwen-image/image-to-image/layer-decomposition",
    "bizyair/qwen-image/text-to-image",
    "bizyair/z-image-turbo/text-to-image",
    "bizyair/z-image/text-to-image",
]

_models_cache = {"ts": 0.0, "ids": []}


def log(*args):
    print(time.strftime("[%H:%M:%S]"), *args, flush=True)


def curl(method, url, key=None, json_body=None, raw_headers=None, raw_data=None, timeout=60):
    """curl 子进程出站：返回 (status, stdout_bytes)。"""
    cmd = ["curl", "-sS", "-m", str(timeout), "-X", method, url,
           "-o", "-", "-w", "\n%{http_code}"]
    if key:
        cmd += ["-H", "Authorization: Bearer " + key]
    if json_body is not None:
        cmd += ["-H", "Content-Type: application/json", "-d", json.dumps(json_body)]
    for name, value in (raw_headers or {}).items():
        cmd += ["-H", f"{name}: {value}"]
    if raw_data is not None:
        cmd += ["--data-binary", "@-"]
    result = subprocess.run(cmd, input=raw_data, capture_output=True)
    if result.returncode != 0:
        raise RuntimeError(f"curl failed rc={result.returncode}: {result.stderr.decode()[:200]}")
    out, _, status = result.stdout.rpartition(b"\n")
    return int(status), out


class UpstreamError(Exception):
    def __init__(self, message, status=502):
        super().__init__(message)
        self.status = status


# ── BizyAir Model-API ────────────────────────────────────────────────────────

def bz_create_task(key, slug, task_body):
    status, out = curl("POST", f"{API}/v1/modelzoo/tasks/openapi/{slug}", key, json_body=task_body, timeout=90)
    if status not in (200, 202):
        raise UpstreamError(f"bizyair create http {status}: {out.decode(errors='replace')[:200]}")
    parsed = json.loads(out)
    rid = (parsed.get("data") or {}).get("request_id") or parsed.get("request_id")
    if not rid:
        raise UpstreamError("bizyair create failed: " + out.decode(errors="replace")[:200])
    return rid


def _output_urls(task_payload):
    outs = task_payload.get("outputs") or {}
    if isinstance(outs, list):
        return [x if isinstance(x, str) else x.get("object_url") for x in outs if isinstance(x, (str, dict))]
    return [u for u in (outs.get("images") or []) if u]


def bz_poll_task(key, rid):
    deadline = time.monotonic() + POLL_DEADLINE
    while time.monotonic() < deadline:
        status, out = curl("GET", f"{API}/v1/modelzoo/tasks/openapi/{rid}", key)
        if status != 200:
            raise UpstreamError(f"bizyair poll http {status}: {out.decode(errors='replace')[:150]}")
        task = (json.loads(out).get("data") or {})
        state = task.get("status")
        if state == "Success":
            urls = [u for u in _output_urls(task) if u]
            if not urls:
                status, out = curl("GET", f"{API}/v1/modelzoo/tasks/openapi/{rid}/outputs", key)
                if status == 200:
                    items = (json.loads(out).get("data") or {}).get("outputs") or []
                    urls = [x.get("object_url") for x in items if isinstance(x, dict) and x.get("object_url")]
            if not urls:
                raise UpstreamError("bizyair task has no outputs: " + out.decode(errors="replace")[:200])
            return urls
        if state in ("Failed", "Canceled"):
            raise UpstreamError(f"bizyair task {state}: " + json.dumps(task)[:300])
        time.sleep(POLL_INTERVAL)
    raise UpstreamError("bizyair poll timeout", status=504)


# ── 官方三步上传（token → OSS AWS4 PUT → meta commit）────────────────────────

def upload_reference(key, blob, filename):
    token_url = f"{API}/v1/upload/token?" + urllib.parse.urlencode(
        {"file_name": filename, "file_type": "inputs_temp"})
    status, out = curl("GET", token_url, key)
    if status != 200:
        raise UpstreamError(f"upload token http {status}: {out[:150]!r}")
    data = json.loads(out).get("data") or {}
    file, store = data.get("file") or {}, data.get("storage") or {}
    if not file or not store:
        raise UpstreamError("upload token failed: " + out.decode(errors="replace")[:200])

    payload = hashlib.sha256(blob).hexdigest()
    amz_date = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    datestamp = amz_date[:8]
    region = re.sub(r"^oss-", "", store.get("region") or "oss-us-east-1")
    headers = {
        "x-amz-content-sha256": payload,
        "x-amz-date": amz_date,
        "x-amz-security-token": file["security_token"],
    }
    signed = ";".join(sorted(headers))
    canonical_headers = "".join(f"{k}:{headers[k]}\n" for k in sorted(headers))
    canonical = f"PUT\n/{file['object_key']}\n\n{canonical_headers}\n{signed}\n{payload}"
    scope = f"{datestamp}/{region}/s3/aws4_request"
    string_to_sign = (
        f"AWS4-HMAC-SHA256\n{amz_date}\n{scope}\n"
        f"{hashlib.sha256(canonical.encode()).hexdigest()}"
    )

    def sign(key_bytes, msg):
        return hmac.new(key_bytes, msg.encode(), hashlib.sha256).digest()

    k = sign(("AWS4" + file["access_key_secret"]).encode(), datestamp)
    k = sign(k, region)
    k = sign(k, "s3")
    k = sign(k, "aws4_request")
    headers["Authorization"] = (
        f"AWS4-HMAC-SHA256 Credential={file['access_key_id']}/{scope}, "
        f"SignedHeaders={signed}, Signature={hmac.new(k, string_to_sign.encode(), hashlib.sha256).hexdigest()}"
    )
    status, out = curl("PUT", f"https://{store['bucket']}.{store['endpoint']}/{file['object_key']}",
                       raw_headers=headers, raw_data=blob, timeout=120)
    if status != 200:
        raise UpstreamError(f"oss put http {status}: {out[:150]!r}")

    status, out = curl("POST", f"{META}/v1/input_resource/commit", key,
                       json_body={"name": filename, "object_key": file["object_key"]})
    if status != 200:
        raise UpstreamError(f"commit http {status}: {out[:150]!r}")
    url = (json.loads(out).get("data") or {}).get("url") or data.get("access_url")
    if not url:
        raise UpstreamError("commit failed: " + out.decode(errors="replace")[:200])
    return url


# ── 目录（仅自部署 image 类）─────────────────────────────────────────────────

def selfhosted_image_models(key):
    now = time.monotonic()
    if _models_cache["ids"] and now - _models_cache["ts"] < 600:
        return _models_cache["ids"]
    ids = []
    try:
        status, out = curl("GET", f"{API}/v1/modelzoo/schemas", key, timeout=30)
        if status == 200:
            found = set()
            for line in out.decode().splitlines():
                m = re.match(r"^\s{0,8}([A-Za-z0-9_.\-/]+(?:__[A-Za-z0-9_.\-/]+)+):\s*$", line)
                if m:
                    found.add(m.group(1).replace("__", "/"))
            ids = sorted(s for s in found
                         if s.startswith("bizyair/")
                         and (s.endswith("/text-to-image") or s.endswith("/image-to-image")
                              or s.endswith("image-to-image/layer-decomposition")))
    except Exception as error:
        log("models fetch failed, fallback:", error)
    if not ids:
        ids = sorted(FALLBACK_MODELS)
    _models_cache.update(ts=now, ids=ids)
    return ids


# ── OpenAI 响应组装 ─────────────────────────────────────────────────────────

def openai_images(payload_urls, response_format):
    created = int(time.time())
    if response_format == "b64_json":
        items = []
        for url in payload_urls:
            status, blob = curl("GET", url, timeout=120)
            if status != 200:
                raise UpstreamError(f"download output http {status}")
            items.append({"b64_json": base64.b64encode(blob).decode()})
        return {"created": created, "data": items}
    return {"created": created, "data": [{"url": u} for u in payload_urls]}


# ── HTTP 服务 ────────────────────────────────────────────────────────────────

class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        log(self.address_string(), fmt % args)

    def _send(self, status, obj):
        body = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _error(self, status, message, err_type="gateway_error"):
        self._send(status, {"error": {"message": message, "type": err_type}})

    def _key(self):
        auth = self.headers.get("Authorization") or ""
        if not auth.startswith("Bearer ") or len(auth) < 10:
            self._error(401, "Missing API key (fill the BizyAir key in the channel)", "invalid_request_error")
            return None
        return auth[7:]

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self):
        key = self._key()
        if key is None:
            return
        if self.path.split("?")[0] == "/v1/models":
            try:
                ids = selfhosted_image_models(key)
                self._send(200, {"object": "list", "data": [{"id": i, "object": "model", "owned_by": "bizyair"} for i in ids]})
            except Exception as error:
                self._error(502, f"models failed: {error}")
            return
        self._error(404, f"unknown path {self.path}", "invalid_request_error")

    def _read_body(self):
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0:
            raise UpstreamError("empty request body", 400)
        if length > 64 * 1024 * 1024:
            raise UpstreamError("request too large", 413)
        return self.rfile.read(length)

    def do_POST(self):
        key = self._key()
        if key is None:
            return
        path = self.path.split("?")[0]
        try:
            if path == "/v1/images/generations":
                self._generations(key)
            elif path == "/v1/images/edits":
                self._edits(key)
            else:
                self._error(404, f"unknown path {path}", "invalid_request_error")
        except UpstreamError as error:
            self._error(error.status, str(error))
        except Exception as error:
            log("internal error:", repr(error))
            self._error(500, f"gateway internal error: {error}", "internal_error")

    def _generations(self, key):
        body = json.loads(self._read_body())
        model = body.get("model") or ""
        prompt = body.get("prompt") or ""
        n = max(1, min(4, int(body.get("n") or 1)))
        size = body.get("size") or "1024x1024"
        if not model.startswith("bizyair/"):
            raise UpstreamError(f"model {model} is not a self-hosted bizyair model", 400)
        task = {"prompt": prompt, "image_size": size, "batch_size": n}
        if body.get("seed") is not None:
            task["seed"] = int(body["seed"])
        log(f"generations model={model} size={size} n={n}")
        rid = bz_create_task(key, model, task)
        urls = bz_poll_task(key, rid)
        self._send(200, openai_images(urls, body.get("response_format") or "url"))

    def _edits(self, key):
        raw = self._read_body()
        content_type = self.headers.get("Content-Type") or ""
        if "multipart/form-data" not in content_type:
            raise UpstreamError("edits expects multipart/form-data", 400)
        parser = email.parser.BytesParser(policy=email.policy.HTTP)
        message = parser.parsebytes(b"Content-Type: " + content_type.encode() + b"\r\n\r\n" + raw)
        fields, images = {}, []
        for part in message.iter_parts():
            name = part.get_param("name", header="content-disposition")
            if name is None:
                continue
            filename = part.get_filename()
            payload = part.get_payload(decode=True)
            if filename and payload:
                images.append((filename, payload))
            elif name and payload is not None:
                fields[name] = payload.decode(errors="replace")
        model = fields.get("model") or ""
        prompt = fields.get("prompt") or ""
        size = fields.get("size")
        if not model.startswith("bizyair/"):
            raise UpstreamError(f"model {model} is not a self-hosted bizyair model", 400)
        if not images:
            raise UpstreamError("edits requires at least one reference image", 400)
        blob = images[0][1]
        ext = "png" if blob[:8] == b"\x89PNG\r\n\x1a\n" else "jpg"
        log(f"edits model={model} refs={len(images)} size={size or 'auto'} bytes={len(blob)}")
        url = upload_reference(key, blob, f"ref-{int(time.time() * 1000)}.{ext}")
        task = {"prompt": prompt, "image_urls": [url]}
        if size:
            task["image_size"] = size
        rid = bz_create_task(key, model, task)
        urls = bz_poll_task(key, rid)
        self._send(200, openai_images(urls, "b64_json"))


def main():
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 18443
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    log(f"bizyair2openai gateway (curl-subprocess upstream) on http://127.0.0.1:{port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
