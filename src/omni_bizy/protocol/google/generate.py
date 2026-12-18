"""Gemini wire surface as consumed by community clients (infinite-canvas gemini.ts):

GET  /v1beta/models
POST /v1beta/models/{model}:generateContent         (image modality incl. inlineData)
POST /v1beta/models/{model}:streamGenerateContent    (alt=sse; LLM/vision text)
POST /v1beta/models/{model}:predictLongRunning       (video: instances + parameters)
GET  /v1beta/{rid}                                  (long-running: {done, response....uri})

Google-side errors come back google-shaped via app.py (_is_google_path).
"""

from __future__ import annotations

import base64
from typing import Any

from aiohttp import web

from ...modelzoo import extract_media, first_output_url
from ...router import build_params, resolve_model
from ...upload import upload_bytes
from ..pipeline import Pipeline

SSE_HEADERS = {"Content-Type": "text/event-stream", "Cache-Control": "no-cache"}


def register(app: web.Application) -> None:
    app.router.add_get("/v1beta/models", models)
    app.router.add_post("/v1beta/models/{model}:generateContent", generate_content)
    app.router.add_post("/v1beta/models/{model}:streamGenerateContent", stream_content)
    app.router.add_post("/v1beta/models/{model}:predictLongRunning", predict_video)
    app.router.add_get("/v1beta/{rid}", longrunning_get)


async def models(request: web.Request) -> web.Response:
    pipe = Pipeline(request)
    catalog = await pipe.catalog()
    return web.json_response({"models": [
        {"name": f"models/{ep}", "supportedGenerationMethods": [], "modality": spec.modality}
        for ep, spec in sorted(catalog.items())]})


async def generate_content(request: web.Request) -> web.Response:
    pipe = Pipeline(request)
    spec, body = await _resolve_body(pipe, request)
    text, urls, inline_parts = decode_contents(body.get("contents") or [])
    config = body.get("generationConfig") or {}
    system = _system_text(body.get("systemInstruction"))
    for part in inline_parts:
        urls.append(await _b64_to_oss(pipe, part))
    fields = {"prompt": "\n".join(filter(None, [system, text]))}
    fields.update(_image_config(config))
    media = {"images": urls} if urls else None
    data = await pipe.run_task(spec, fields, media)
    if "IMAGE" in (config.get("responseModalities") or []) or spec.modality == "image":
        parts = []
        for url in await pipe.images(data):
            blob = await pipe.download(url)
            parts.append({"inlineData": {"mimeType": "image/png",
                                         "data": base64.b64encode(blob).decode()}})
        if not parts:
            parts = [{"text": (extract_media(data, "texts") or [""])[0]}]
        return web.json_response(candidate(parts))
    answer = (extract_media(data, "texts") or [""])[0]
    return web.json_response(candidate([{"text": answer}]))


async def stream_content(request: web.Request) -> web.Response:
    pipe = Pipeline(request)
    spec, body = await _resolve_body(pipe, request)
    text, urls, inline_parts = decode_contents(body.get("contents") or [])
    for part in inline_parts:
        urls.append(await _b64_to_oss(pipe, part))
    system = _system_text(body.get("systemInstruction"))
    fields = {"prompt": "\n".join(filter(None, [system, text]))}
    data = await pipe.run_task(spec, fields, {"images": urls} if urls else None)
    answer = (extract_media(data, "texts") or [""])[0]
    response = web.StreamResponse(headers=SSE_HEADERS)
    await response.prepare(request)
    await response.write(_sse(candidate([{"text": answer}])))
    await response.write_eof()
    return response


async def predict_video(request: web.Request) -> web.Response:
    pipe = Pipeline(request)
    spec, body = await _resolve_body(pipe, request)
    instance = ((body.get("instances") or [{}])[0] or {})
    parameters = body.get("parameters") or {}
    fields: dict[str, Any] = {"prompt": str(instance.get("prompt") or "")}
    if parameters.get("durationSeconds") is not None:
        fields["seconds"] = parameters["durationSeconds"]
    if parameters.get("aspectRatio"):
        fields["ratio"] = parameters["aspectRatio"]
    if parameters.get("resolution"):
        fields["resolution"] = parameters["resolution"]
    media = await _inline_media(pipe, spec, instance)
    params = build_params(spec, fields, media)
    async with pipe.monitor.slot(pipe.key):
        rid = await pipe.client.create_task(pipe.key, spec.endpoint, params)
    pipe.monitor.begin(rid, pipe.key, spec.endpoint, "video")
    return web.json_response({"name": rid})


async def longrunning_get(request: web.Request) -> web.Response:
    pipe = Pipeline(request)
    rid = request.match_info["rid"]
    data = await pipe.client.get_task(pipe.key, rid)
    status = str(data.get("status") or "")
    if status in ("Failed", "Canceled"):
        return web.json_response({"done": True, "error": {"message": str(data.get("message") or "")}})
    if status != "Success":
        return web.json_response({"done": False})
    uri = first_output_url(data, "videos", "images", "audios") or ""
    return web.json_response({"done": True, "response": {
        "generateVideoResponse": {"generatedSamples": [{"video": {"uri": uri}}]}}})


# ---------------------------------------------------------------------------
# decoding helpers
# ---------------------------------------------------------------------------

async def _resolve_body(pipe: Pipeline, request: web.Request) -> tuple[Any, dict[str, Any]]:
    model = request.match_info["model"].removeprefix("models/")
    body = await request.json()
    catalog = await pipe.catalog()
    spec = resolve_model(catalog, model, pipe.config)
    return spec, body


def decode_contents(contents: list[dict[str, Any]]
                    ) -> tuple[str, list[str], list[dict[str, Any]]]:
    """contents -> (joined text, http image urls, inlineData parts)."""
    texts: list[str] = []
    urls: list[str] = []
    inline_parts: list[dict[str, Any]] = []
    for message in contents if isinstance(contents, list) else []:
        for part in message.get("parts") or []:
            if not isinstance(part, dict):
                continue
            if part.get("text"):
                texts.append(str(part["text"]))
            inline = part.get("inlineData") or part.get("inline_data")
            if isinstance(inline, dict) and inline.get("data"):
                inline_parts.append(inline)
            file_data = part.get("fileData") or part.get("file_data")
            uri = ((file_data or {}).get("fileUri") or (file_data or {}).get("file_uri") or "")
            if isinstance(uri, str) and uri.startswith(("http://", "https://")):
                urls.append(uri)
    return "\n".join(texts), urls, inline_parts


def _system_text(instruction: Any) -> str:
    if not isinstance(instruction, dict):
        return ""
    parts = instruction.get("parts") or []
    return "\n".join(str(p.get("text") or "") for p in parts if isinstance(p, dict))


def _image_config(config: dict[str, Any]) -> dict[str, Any]:
    image_config = config.get("imageConfig") or {}
    out: dict[str, Any] = {}
    if isinstance(image_config.get("aspectRatio"), str):
        out["aspect_ratio"] = image_config["aspectRatio"]
    if isinstance(image_config.get("imageSize"), str):
        out["resolution"] = image_config["imageSize"].lower()
    return out


async def _inline_media(pipe: Pipeline, spec, instance: dict[str, Any]) -> dict[str, list[str]]:
    """Gemini video instance: image / referenceImages / video / audio — all base64."""
    media: dict[str, list[str]] = {}
    image = instance.get("image") or {}
    if isinstance(image, dict) and image.get("data"):
        media["first_frame"] = [await _b64_to_oss(pipe, image)]
    for reference in instance.get("referenceImages") or []:
        blob = reference.get("image") or {}
        if isinstance(blob, dict) and blob.get("data"):
            media.setdefault("images", []).append(await _b64_to_oss(pipe, blob))
    last = instance.get("lastFrame") or {}
    if isinstance(last, dict) and last.get("data"):
        media["last_frame"] = [await _b64_to_oss(pipe, last)]
    for field, bucket in (("video", "videos"), ("audio", "audios")):
        entry = instance.get(field) or {}
        if isinstance(entry, dict) and entry.get("data"):
            media[bucket] = [await _b64_to_oss(pipe, entry)]
    return media


async def _b64_to_oss(pipe: Pipeline, inline: dict[str, Any]) -> str:
    blob = base64.b64decode(inline["data"])
    mime = str(inline.get("mimeType") or inline.get("mime_type") or "image/png")
    ext = {"image/png": ".png", "image/jpeg": ".jpg", "video/mp4": ".mp4",
           "audio/wav": ".wav", "audio/mpeg": ".mp3"}.get(mime, ".bin")
    return await upload_bytes(pipe.session, pipe.config.api_base, pipe.config.meta_base,
                              pipe.key, blob, f"ginput{ext}")


def _sse(payload: dict[str, Any]) -> bytes:
    import json
    return f"data: {json.dumps(payload)}\n\n".encode()


def candidate(parts: list[dict[str, Any]]) -> dict[str, Any]:
    return {"candidates": [{"content": {"parts": parts}, "finishReason": "STOP"}],
            "promptFeedback": {}}

