"""POST /v1/videos + GET /v1/videos/{rid}(/content) — Sora-style lifecycle.

infinite-canvas video scripts create with multipart fields (model, prompt,
seconds, size, resolution_name, ratio, generate_audio, watermark, mode) plus
file parts (input_reference / image[] / first_frame / last_frame / video[] /
audio[]); the created response must carry {id}; polling reads {status,
video_url|url|result_url}; content fetch returns binary.
The BizyAir request_id doubles as the Sora task id — no extra state needed.
"""

from __future__ import annotations

import time
from typing import Any

from aiohttp import web

from ...errors import GatewayError
from ...modelzoo import first_output_url
from ...router import build_params
from ...upload import upload_bytes
from ..pipeline import Pipeline

FORM_FIELDS = ("prompt", "seconds", "duration", "size", "resolution_name", "resolution",
               "ratio", "aspect_ratio", "generate_audio", "watermark", "mode",
               "negative_prompt", "seed", "steps")
FILE_FIELDS = ("input_reference", "image", "image[]", "images", "first_frame",
               "last_frame", "video", "video[]", "audio", "audio[]", "file")


def register(app: web.Application) -> None:
    app.router.add_post("/v1/videos", videos_create)
    app.router.add_get("/v1/videos/{rid}", videos_get)
    app.router.add_get("/v1/videos/{rid}/content", videos_content)


async def videos_create(request: web.Request) -> web.Response:
    pipe = Pipeline(request)
    post = await request.post()
    spec = await pipe.resolve(str(post.get("model") or ""))
    fields = {name: str(post[name]) for name in FORM_FIELDS if post.get(name) is not None}
    media = await collect_media(pipe, spec, post)
    params = build_params(spec, fields, media)
    async with pipe.monitor.slot(pipe.key):
        rid = await pipe.client.create_task(pipe.key, spec.endpoint, params)
    pipe.monitor.begin(rid, pipe.key, spec.endpoint, "video")
    return web.json_response({"id": rid, "status": "pending", "created_at": now_iso()})


async def collect_media(pipe: Pipeline, spec, post: Any) -> dict[str, list[str]]:
    """Upload every file part once; response uses bucket keys (images/...)."""
    media: dict[str, list[str]] = {}
    for field in FILE_FIELDS:
        bucket = _bucket(field)
        if bucket in media:
            continue
        for value in post.getall(field, []):
            handle = getattr(value, "file", None)
            if handle is None:
                continue
            filename = (getattr(value, "filename", "") or "").split("?")[0] or "reference.bin"
            url = await upload_bytes(pipe.session, pipe.config.api_base, pipe.config.meta_base,
                                     pipe.key, handle.read(), filename)
            media.setdefault(bucket, []).append(url)
    return media


def _bucket(field: str) -> str:
    if field in ("input_reference", "image", "image[]", "images"):
        return "images"
    if field == "first_frame":
        return "first_frame"
    if field == "last_frame":
        return "last_frame"
    if field in ("video", "video[]"):
        return "videos"
    if field in ("audio", "audio[]"):
        return "audios"
    return "images"


async def videos_get(request: web.Request) -> web.Response:
    pipe = Pipeline(request)
    rid = request.match_info["rid"]
    data = await pipe.client.get_task(pipe.key, rid)
    status = str(data.get("status") or "")
    state = {"Success": "completed", "Failed": "failed", "Canceled": "failed"}.get(status, "pending")
    payload: dict[str, Any] = {"id": rid, "status": state}
    if state == "completed":
        url = first_output_url(data, "videos", "audios", "images") or ""
        payload.update(video_url=url, url=url, result_url=url)
    if state == "failed":
        payload["error"] = {"message": str(data.get("message") or "video task failed")}
    return web.json_response(payload)


async def videos_content(request: web.Request) -> web.Response:
    pipe = Pipeline(request)
    rid = request.match_info["rid"]
    data = await pipe.client.get_task(pipe.key, rid)
    url = first_output_url(data, "videos", "audios", "images")
    if not url:
        raise GatewayError(f"video {rid}: no downloadable output", 404,
                           err_type="not_found_error")
    return web.Response(body=await pipe.download(url), content_type="video/mp4")


def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
