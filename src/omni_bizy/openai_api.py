from __future__ import annotations

import base64
import json
import time
from typing import Any

from aiohttp import ClientTimeout
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from .core import (GatewayError, Pipeline, extract_media, first_output_url, guess_mime,
                   upload_bytes)

router = APIRouter()


def _err(err: GatewayError) -> JSONResponse:
    return JSONResponse(err.to_openai(), status_code=err.status)


async def _speech_bytes(pipe: Pipeline, url: str, fmt: str) -> Response:
    blob = await pipe.download(url)
    mime = {"mp3": "audio/mpeg", "wav": "audio/wav", "flac": "audio/flac",
            "aac": "audio/aac", "opus": "audio/ogg", "pcm": "audio/L16"}.get(fmt, "audio/mpeg")
    return Response(content=blob, media_type=mime)


def _sse(events: list[dict]) -> StreamingResponse:
    async def gen():
        for event in events:
            yield f"data: {json.dumps(event)}\n\n".encode()
        yield b"data: [DONE]\n\n"
    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache"})


def _now() -> int:
    return int(time.time())


def _cid(prefix: str, data: dict) -> str:
    return f"{prefix}-{data.get('request_id') or time.time_ns()}"


def _answer(data: dict) -> str:
    texts = extract_media(data, "texts")
    return texts[0] if texts else ""


def _flatten(items: list, image_part: str) -> tuple[str, list[str]]:
    texts, urls = [], []
    for message in items if isinstance(items, list) else []:
        role, content = message.get("role", "user"), message.get("content", "")
        parts = [{"type": "text", "text": content}] if isinstance(content, str) else content
        for part in parts or []:
            if part.get("type") == image_part:
                url = (part.get("image_url") or {}).get("url", "")
                if str(url).startswith(("http://", "https://")):
                    urls.append(url)
            if part.get("text"):
                texts.append(f"{role}: {part['text']}")
    return "\n".join(texts), urls


def _image_config(config: Any) -> dict[str, Any]:
    cfg = config if isinstance(config, dict) else {}
    out = {}
    if isinstance(cfg.get("aspect_ratio"), str):
        out["aspect_ratio"] = cfg["aspect_ratio"]
    size = cfg.get("image_size") if cfg.get("image_size") is not None else cfg.get("imageSize")
    if isinstance(size, str):
        out["resolution"] = size.lower()
    return out


def _pick_file(files: dict, blob_fields: tuple[str, ...] = ("image", "input_reference", "file", "audio")
               ) -> tuple[bytes | None, str]:
    for field in blob_fields:
        upload = files.get(field)
        if upload is not None:
            return upload
    return None, ""


async def _read_multipart_files(request: Request, fields: tuple[str, ...]) -> dict[str, tuple[bytes, str]]:
    files: dict[str, tuple[bytes, str]] = {}
    if request.headers.get("content-type", "").startswith("multipart/form-data"):
        reader = await request.form()
        for field in fields:
            for value in reader.getlist(field):
                if hasattr(value, "read"):
                    blob = await value.read()
                    files.setdefault(field, (blob, value.filename or f"{field}.bin"))
    return files


@router.get("/v1/models")
async def models(request: Request):
    pipe = Pipeline(request)
    catalog = await pipe.catalog()
    return {"object": "list", "data": [{"id": ep, "object": "model", "owned_by": "bizyair",
                                       "category": spec.category, "modality": spec.modality}
                                       for ep, spec in sorted(catalog.items())]}


@router.post("/v1/images/generations")
async def generations(request: Request):
    pipe, body = Pipeline(request), await request.json()
    spec = await pipe.resolve(str(body.get("model") or ""))
    data = await pipe.run_task(spec, body, {})
    urls = await pipe.images(data)
    if not urls:
        raise GatewayError("task finished without image outputs", 502)
    if body.get("response_format") == "b64_json":
        blobs = [base64.b64encode(await pipe.download(u)).decode() for u in urls]
        items = [{"b64_json": b} for b in blobs]
    else:
        items = [{"url": u} for u in urls]
    return {"created": _now(), "data": items}


@router.post("/v1/images/edits")
async def edits(request: Request):
    pipe = Pipeline(request)
    form = await request.form()
    files = {k: (await v.read(), v.filename or "reference.png")
             for k, v in form.multi_items() if hasattr(v, "read")}
    blob, filename = None, ""
    for field in ("image", "input_reference", "file"):
        if field in files:
            blob, filename = files[field]
            break
    if blob is None:
        raise GatewayError("edits requires an image part ('image' / 'image[]' / 'input_reference')",
                           400, err_type="invalid_request_error")
    spec = await pipe.resolve(str(form.get("model") or ""))
    fields = {name: str(form[name]) for name in
              ("prompt", "n", "size", "seed", "steps", "negative_prompt", "response_format",
               "quality", "output_format", "aspect_ratio") if form.get(name) is not None}
    url = await upload_bytes(pipe.session, pipe.config.api_base, pipe.config.meta_base,
                             pipe.key, blob, filename or "reference.png")
    media = {"images": [url]}
    data = await pipe.run_task(spec, fields, media)
    urls = await pipe.images(data)
    if not urls:
        raise GatewayError("task finished without image outputs", 502)
    if fields.get("response_format") == "b64_json":
        items = [{"b64_json": base64.b64encode(await pipe.download(u)).decode()} for u in urls]
    else:
        items = [{"url": u} for u in urls]
    return {"created": _now(), "data": items}


@router.post("/v1/chat/completions")
async def chat_completions(request: Request):
    pipe, body = Pipeline(request), await request.json()
    spec = await pipe.resolve(str(body.get("model") or ""))
    text, urls = _flatten(body.get("messages") or [], "image_url")
    fields = _image_config(body.get("image_config")) | {"prompt": text}
    data = await pipe.run_task(spec, fields, {"images": urls} if urls else None)
    image_mode = spec.modality == "image" and "image" in (body.get("modalities") or [])
    if image_mode:
        content = [{"type": "image_url", "image_url": {"url": u}} for u in await pipe.images(data)]
        message = {"role": "assistant", "content": content or _answer(data)}
    else:
        message = {"role": "assistant", "content": _answer(data)}
    rid = _cid("chatcmpl", data)
    if body.get("stream"):
        chunks = [{"id": rid, "object": "chat.completion.chunk", "created": _now(),
                   "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}]}]
        if message.get("content"):
            chunks.append({"id": rid, "object": "chat.completion.chunk", "created": _now(),
                           "choices": [{"index": 0, "delta": {"content": message["content"]},
                                        "finish_reason": None}]})
        chunks.append({"id": rid, "object": "chat.completion.chunk", "created": _now(),
                       "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
        return _sse(chunks)
    return {"id": rid, "object": "chat.completion", "created": _now(), "model": body.get("model"),
            "choices": [{"index": 0, "finish_reason": "stop", "message": message}]}


@router.post("/v1/responses")
async def responses(request: Request):
    pipe, body = Pipeline(request), await request.json()
    spec = await pipe.resolve(str(body.get("model") or ""))
    _text, urls = _flatten(body.get("input") or [], "input_image")
    tools = [t.get("type") for t in (body.get("tools") or []) if isinstance(t, dict)]
    wants_image = "image_generation" in tools or spec.modality == "image"
    prompt_parts = [str(p.get("text")) for m in (body.get("input") or []) if isinstance(m, dict)
                    for p in (m.get("content") or [])
                    if isinstance(p, dict) and p.get("type") in ("input_text", "text")]
    fields = {"prompt": "\n".join(prompt_parts)}
    data = await pipe.run_task(spec, fields, {"images": urls} if urls else None)
    if wants_image:
        answer = " ".join(f"![image]({u})" for u in await pipe.images(data))
    else:
        answer = _answer(data)
    if body.get("stream"):
        events = [{"type": "response.output_text.delta", "delta": answer}] if answer else []
        events.append({"type": "response.output_text.done", "text": answer})
        return _sse(events)
    return {"id": _cid("resp", data), "object": "response", "status": "completed",
            "output": [{"type": "message", "content": [{"type": "output_text", "text": answer}]}]}


@router.post("/v1/videos")
async def videos_create(request: Request):
    pipe = Pipeline(request)
    form = await request.form()
    spec = await pipe.resolve(str(form.get("model") or ""))
    fields = {name: str(form[name]) for name in
              ("prompt", "seconds", "duration", "size", "resolution_name", "resolution",
               "ratio", "aspect_ratio", "generate_audio", "watermark", "mode",
               "negative_prompt", "seed", "steps") if form.get(name) is not None}
    media: dict[str, list[str]] = {}
    blob_fields = {"input_reference": "images", "image": "images", "image[]": "images",
                   "images": "images", "first_frame": "first_frame", "last_frame": "last_frame",
                   "video": "videos", "video[]": "videos", "audio": "audios", "audio[]": "audios"}
    for name, bucket in blob_fields.items():
        for value in form.getlist(name):
            if hasattr(value, "read"):
                blob = await value.read()
                filename = value.filename or "reference.bin"
                url = await upload_bytes(pipe.session, pipe.config.api_base,
                                         pipe.config.meta_base, pipe.key, blob, filename)
                media.setdefault(bucket, []).append(url)
    rid = await _create_video(pipe, spec, fields, media)
    return {"id": rid, "status": "pending",
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


async def _create_video(pipe: Pipeline, spec, fields: dict, media: dict) -> str:
    from .core import build_params
    params = build_params(spec, fields, media)
    async with pipe.monitor.slot(pipe.key):
        rid = await pipe.client.create_task(pipe.key, spec.endpoint, params)
    pipe.monitor.begin(rid, pipe.key, spec.endpoint, "video")
    return rid


@router.get("/v1/videos/{rid}")
async def videos_get(request: Request, rid: str):
    pipe = Pipeline(request)
    data = await pipe.client.get_task(pipe.key, rid)
    status = str(data.get("status") or "")
    state = {"Success": "completed", "Failed": "failed", "Canceled": "failed"}.get(status, "pending")
    payload: dict[str, Any] = {"id": rid, "status": state}
    if state == "completed":
        url = first_output_url(data, "videos", "audios", "images") or ""
        payload.update(video_url=url, url=url, result_url=url)
    if state == "failed":
        payload["error"] = {"message": str(data.get("message") or "video task failed")}
    return payload


@router.get("/v1/videos/{rid}/content")
async def videos_content(request: Request, rid: str):
    pipe = Pipeline(request)
    data = await pipe.client.get_task(pipe.key, rid)
    url = first_output_url(data, "videos", "audios", "images")
    if not url:
        raise GatewayError(f"video {rid}: no downloadable output", 404, err_type="not_found_error")
    return Response(content=await pipe.download(url), media_type="video/mp4")


@router.post("/v1/audio/speech")
async def audio_speech(request: Request):
    pipe, body = Pipeline(request), await request.json()
    spec = await pipe.resolve(str(body.get("model") or ""))
    fields = {name: body[name] for name in
              ("input", "prompt", "voice", "speed", "response_format", "language",
               "instructions", "negative_prompt", "seed", "max_tokens")
              if body.get(name) is not None}
    fmt = str(body.get("response_format") or "mp3").lower()
    data = await pipe.run_task(spec, fields, {})
    url = first_output_url(data, "audios", "images")
    if not url:
        texts = extract_media(data, "texts")
        raise GatewayError(texts[0] or "tts produced no audio output", 502, err_type="api_error")
    return await _speech_bytes(pipe, url, fmt)


@router.post("/v1/audio/transcriptions")
async def transcriptions(request: Request):
    pipe = Pipeline(request)
    form = await request.form()
    spec = await pipe.resolve(str(form.get("model") or ""))
    blob, filename = None, ""
    for field in ("file", "audio"):
        value = form.get(field)
        if hasattr(value, "read"):
            blob, filename = await value.read(), (value.filename or "audio.wav")
            break
    if blob is None:
        raise GatewayError("transcriptions requires a 'file' part", 400,
                           err_type="invalid_request_error")
    url = await upload_bytes(pipe.session, pipe.config.api_base, pipe.config.meta_base,
                             pipe.key, blob, filename)
    fields = {name: str(form[name]) for name in ("language", "prompt", "response_format")
              if form.get(name) is not None}
    data = await pipe.run_task(spec, fields, {"audios": [url]})
    texts = extract_media(data, "texts")
    return {"text": texts[0] if texts else ""}
