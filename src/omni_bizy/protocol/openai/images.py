"""POST /v1/images/generations (json) and /v1/images/edits (multipart).

The infinite-canvas image script sends: prompt (string), n=count, size WxH,
output_format, quality, background; reference images as `image`/`image[]`
multipart parts; response_format=b64_json for non-gpt-image models. It reads
`data.data`, each item either {url} or {b64_json} (base64 → data URL).
"""

from __future__ import annotations

import base64
import time
from typing import Any

from aiohttp import web

from ...errors import GatewayError
from ..pipeline import Pipeline
from ...upload import upload_bytes


def register(app: web.Application) -> None:
    app.router.add_post("/v1/images/generations", generations)
    app.router.add_post("/v1/images/edits", edits)


async def generations(request: web.Request) -> web.Response:
    pipe = Pipeline(request)
    body = await request.json()
    spec = await pipe.resolve(str(body.get("model") or ""))
    data = await pipe.run_task(spec, body, {})
    urls = await pipe.images(data)
    want_b64 = body.get("response_format") == "b64_json"
    return web.json_response(await payload(pipe, urls, want_b64))


async def edits(request: web.Request) -> web.Response:
    pipe = Pipeline(request)
    post = await request.post()
    blob, filename = pick_file(post)
    if blob is None:
        raise GatewayError("edits requires an image part ('image' / 'image[]' / 'input_reference')",
                            400, err_type="invalid_request_error")
    spec = await pipe.resolve(str(post.get("model") or ""))
    fields = {name: str(post[name]) for name in
              ("prompt", "n", "size", "seed", "steps", "negative_prompt", "response_format",
               "quality", "output_format", "aspect_ratio") if post.get(name) is not None}
    media = await _reference_media(pipe, spec, blob, filename)
    data = await pipe.run_task(spec, fields, media)
    urls = await pipe.images(data)
    want_b64 = fields.get("response_format") == "b64_json"
    return web.json_response(await payload(pipe, urls, want_b64))


async def _reference_media(pipe: Pipeline, spec, blob: bytes, filename: str) -> dict[str, list[str]]:
    url = await upload_bytes(pipe.session, pipe.config.api_base, pipe.config.meta_base,
                             pipe.key, blob, filename or "reference.png")
    return {"images": [url]}


async def payload(pipe: Pipeline, urls: list[str], want_b64: bool) -> dict[str, Any]:
    created = int(time.time())
    if want_b64:
        blobs = [await b64_of(pipe, u) for u in urls]
        return {"created": created, "data": [{"b64_json": b64} for b64 in blobs]}
    return {"created": created, "data": [{"url": u} for u in urls]}


async def b64_of(pipe: Pipeline, url: str) -> str:
    blob = await pipe.download(url)
    return base64.b64encode(blob).decode()


def pick_file(post: Any) -> tuple[bytes | None, str]:
    """First usable file part across community field spellings."""
    for field in ("image", "input_reference", "file", "audio"):
        for value in post.getall(field, []):
            blob = getattr(value, "file", None)
            if blob is not None:
                return blob.read(), getattr(value, "filename", "") or f"{field}.bin"
    return None, ""




def bad_request(message: str) -> web.Response:
    err = GatewayError(message, 400, err_type="invalid_request_error")
    return web.json_response(err.to_openai(), status=400)
