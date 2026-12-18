"""Gemini wire surface (DESIGN.md §11) — as consumed by community clients:

GET  /v1beta/models
POST /v1beta/models/{model}:generateContent      image modality incl. inlineData
POST /v1beta/models/{model}:streamGenerateContent alt=sse text
POST /v1beta/models/{model}:predictLongRunning    video: instances + parameters
GET  /v1beta/{rid}                                {done, response...uri}
"""

from __future__ import annotations

import base64
import json
from typing import Any

from aiohttp import web

from ...modelzoo import extract_media, first_output_url
from ...router import build_params, resolve_model
from ...upload import upload_bytes
from ..pipeline import Pipeline

SSE_HEADERS = {"Content-Type": "text/event-stream", "Cache-Control": "no-cache"}
_MIME_EXT = {"image/png": ".png", "image/jpeg": ".jpg", "image/webp": ".webp",
             "video/mp4": ".mp4", "audio/wav": ".wav", "audio/mpeg": ".mp3"}


def register(app: web.Application) -> None:
    app.router.add_get("/v1beta/models", models)
    app.router.add_post("/v1beta/models/{model:.+}:generateContent", generate_content)
    app.router.add_post("/v1beta/models/{model:.+}:streamGenerateContent", stream_content)
    app.router.add_post("/v1beta/models/{model:.+}:predictLongRunning", predict_video)
    app.router.add_get("/v1beta/{rid}", longrunning_get)


async def _enter(request: web.Request, body_key: str) -> tuple[Pipeline, Any, dict]:
    pipe = Pipeline(request)
    body = await request.json()
    catalog = await pipe.catalog()
    model = request.match_info["model"].removeprefix("models/")
    return pipe, resolve_model(catalog, model, pipe.config), body


async def models(request: web.Request) -> web.Response:
    pipe = Pipeline(request)
    catalog = await pipe.catalog()
    return web.json_response({"models": [
        {"name": f"models/{ep}", "modality": spec.modality}
        for ep, spec in sorted(catalog.items())]})


async def generate_content(request: web.Request) -> web.Response:
    pipe, spec, body = await _enter(request, "contents")
    text, urls, inline = decode(body.get("contents") or [])
    for part in inline:
        urls.append(await b64_to_oss(pipe, part))
    config = body.get("generationConfig") or {}
    fields = {"prompt": _preface(body, text)} | image_fields(config)
    data = await pipe.run_task(spec, fields, {"images": urls} if urls else None)
    wants_image = "IMAGE" in (config.get("responseModalities") or []) or spec.modality == "image"
    if wants_image:
        parts = [{"inlineData": {"mimeType": "image/png",
                                 "data": base64.b64encode(await pipe.download(u)).decode()}}
                 for u in await pipe.images(data)] or [{"text": answer_text(data)}]
    else:
        parts = [{"text": answer_text(data)}]
    return web.json_response(candidate(parts))


async def stream_content(request: web.Request) -> web.Response:
    pipe, spec, body = await _enter(request, "contents")
    text, urls, inline = decode(body.get("contents") or [])
    for part in inline:
        urls.append(await b64_to_oss(pipe, part))
    fields = {"prompt": _preface(body, text)}
    data = await pipe.run_task(spec, fields, {"images": urls} if urls else None)
    response = web.StreamResponse(headers=SSE_HEADERS)
    await response.prepare(request)
    await response.write(f"data: {json.dumps(candidate([{'text': answer_text(data)}]))}\n\n".encode())
    await response.write_eof()
    return response


async def predict_video(request: web.Request) -> web.Response:
    pipe, spec, body = await _enter(request, "instances")
    instance = (body.get("instances") or [{}])[0] or {}
    parameters = body.get("parameters") or {}
    fields: dict[str, Any] = {"prompt": str(instance.get("prompt") or "")}
    if parameters.get("durationSeconds") is not None:
        fields["seconds"] = parameters["durationSeconds"]
    if parameters.get("aspectRatio"):
        fields["ratio"] = parameters["aspectRatio"]
    if parameters.get("resolution"):
        fields["resolution"] = parameters["resolution"]
    media = {}
    if isinstance(instance.get("image"), dict) and instance["image"].get("data"):
        media["first_frame"] = [await b64_to_oss(pipe, instance["image"])]
    for reference in instance.get("referenceImages") or []:
        image = (reference or {}).get("image") or {}
        if image.get("data"):
            media.setdefault("images", []).append(await b64_to_oss(pipe, image))
    if isinstance(instance.get("lastFrame"), dict) and instance["lastFrame"].get("data"):
        media["last_frame"] = [await b64_to_oss(pipe, instance["lastFrame"])]
    for key, prop in (("video", "videos"), ("audio", "audios")):
        entry = instance.get(key) or {}
        if isinstance(entry, dict) and entry.get("data"):
            media[prop] = [await b64_to_oss(pipe, entry)]
    params = build_params(spec, fields, media)
    async with pipe.monitor.slot(pipe.key):
        rid = await pipe.client.create_task(pipe.key, spec.endpoint, params)
    pipe.monitor.begin(rid, pipe.key, spec.endpoint, "video")
    return web.json_response({"name": rid})


async def longrunning_get(request: web.Request) -> web.Response:
    pipe = Pipeline(request)
    data = await pipe.client.get_task(pipe.key, request.match_info["rid"])
    status = str(data.get("status") or "")
    if status in ("Failed", "Canceled"):
        return web.json_response({"done": True, "error": {"message": data.get("message") or ""}})
    if status != "Success":
        return web.json_response({"done": False})
    return web.json_response({"done": True, "response": {"generateVideoResponse": {
        "generatedSamples": [{"video": {"uri": first_output_url(data, "videos", "audios", "images") or ""}}]}}})


def decode(contents: list) -> tuple[str, list[str], list[dict]]:
    texts, urls, inline_parts = [], [], []
    for message in contents if isinstance(contents, list) else []:
        for part in message.get("parts") or []:
            if part.get("text"):
                texts.append(str(part["text"]))
            inline = part.get("inlineData") or part.get("inline_data")
            if isinstance(inline, dict) and inline.get("data"):
                inline_parts.append(inline)
            file_data = part.get("fileData") or part.get("file_data")
            uri = ((file_data or {}).get("fileUri") or (file_data or {}).get("file_uri") or "")
            if str(uri).startswith(("http://", "https://")):
                urls.append(str(uri))
    return "\n".join(texts), urls, inline_parts


async def b64_to_oss(pipe: Pipeline, inline: dict) -> str:
    mime = str(inline.get("mimeType") or inline.get("mime_type") or "image/png")
    blob = base64.b64decode(inline["data"])
    return await upload_bytes(pipe.session, pipe.config.api_base, pipe.config.meta_base,
                              pipe.key, blob, f"ginput{_MIME_EXT.get(mime, '.bin')}")


def image_fields(config: dict) -> dict[str, Any]:
    cfg = config.get("imageConfig") or {}
    out = {}
    if isinstance(cfg.get("aspectRatio"), str):
        out["aspect_ratio"] = cfg["aspectRatio"]
    if isinstance(cfg.get("imageSize"), str):
        out["resolution"] = cfg["imageSize"].lower()
    return out


def _preface(body: dict, text: str) -> str:
    parts = (body.get("systemInstruction") or {}).get("parts") or []
    system = "\n".join(str(p.get("text") or "") for p in parts if isinstance(p, dict))
    return system + "\n" + text if system else text


def answer_text(data: dict) -> str:
    texts = extract_media(data, "texts")
    return texts[0] if texts else ""


def candidate(parts: list[dict]) -> dict:
    return {"candidates": [{"content": {"parts": parts}, "finishReason": "STOP"}], "promptFeedback": {}}
