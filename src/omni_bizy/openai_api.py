from __future__ import annotations

import base64
import hashlib
import json
import re
import time
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from .core import GatewayError, Pipeline, extract_media, first_output_url, upload_bytes

router = APIRouter()


def _err(err: GatewayError) -> JSONResponse:
    return JSONResponse(err.to_openai(), status_code=err.status)


_VIDEO_EDIT_RETRY_PREFIX = "参考视频中的运镜与光影氛围，创作一段新的视频："


def _video_jobs(state) -> dict:
    jobs = getattr(state, "video_jobs", None)
    if jobs is None:
        jobs = {}
        state.video_jobs = jobs
    return jobs


def _video_redirects(state) -> dict:
    redirects = getattr(state, "video_redirects", None)
    if redirects is None:
        redirects = {}
        state.video_redirects = redirects
    return redirects


def _is_seedance_edit_failure(message: str) -> bool:
    return "identified your task as video editing" in message and "must be -1" in message


async def _media_url(pipe: Pipeline, url: str) -> str:
    if url.startswith(("http://", "https://")):
        return url
    if url.startswith("data:"):
        header, _, data = url.partition(",")
        blob = base64.b64decode(data)
        mime = header[5:].split(";")[0] or "image/png"
        ext = {"image/png": ".png", "image/jpeg": ".jpg", "image/webp": ".webp",
               "video/mp4": ".mp4", "audio/wav": ".wav", "audio/mpeg": ".mp3"}.get(mime, ".bin")
        return await upload_bytes(pipe.session, pipe.config.api_base, pipe.config.meta_base,
                                  pipe.key, blob, f"ref{ext}")
    return url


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


@router.get("/v1/models")
async def models(request: Request):
    pipe = Pipeline(request)
    catalog = await pipe.catalog()
    return {"object": "list", "data": [
        {"id": ep, "object": "model", "owned_by": "bizyair",
         "category": spec.category, "modality": spec.modality,
         "protocols": list(spec.protocols)}
        for ep, spec in sorted(catalog.items()) if "openai" in spec.protocols]}


@router.post("/v1/images/generations")
async def generations(request: Request):
    pipe, body = Pipeline(request), await request.json()
    spec = await pipe.resolve(str(body.get("model") or ""))
    data = await pipe.run_task(spec, body, {})
    urls = await pipe.images(data)
    if not urls:
        raise GatewayError("task finished without image outputs", 502)
    return {"created": _now(), "data": [{"url": u} for u in urls]}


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
    return {"created": _now(), "data": [{"url": u} for u in urls]}


@router.post("/v1/chat/completions")
async def chat_completions(request: Request):
    pipe, body = Pipeline(request), await request.json()
    spec = await pipe.resolve(str(body.get("model") or ""))
    audio_cfg = body.get("audio") if isinstance(body.get("audio"), dict) else None
    if spec.modality == "audio" and ("audio" in (body.get("modalities") or []) or audio_cfg):
        return await _chat_audio(pipe, body, spec)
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


_SPEED_RE = re.compile(r"Speak at\s+([\d.]+)\s+times")


def _user_text(messages) -> str:
    for message in reversed(messages or []):
        if message.get("role") == "user":
            content = message.get("content")
            if isinstance(content, str):
                return content
            return "".join(str(p.get("text") or "") for p in content or [] if isinstance(p, dict))
    return ""


def _chat_speed(messages) -> float | None:
    for message in messages or []:
        if message.get("role") == "system":
            hit = _SPEED_RE.search(str(message.get("content") or ""))
            if hit:
                try:
                    return float(hit.group(1))
                except ValueError:
                    return None
    return None


async def _chat_audio(pipe: Pipeline, body: dict, spec) -> dict | Response:
    messages = body.get("messages") or []
    audio = body.get("audio") or {}
    fields = {"input": _user_text(messages)}
    if audio.get("voice"):
        fields["voice"] = audio["voice"]
    if audio.get("format"):
        fields["response_format"] = audio["format"]
    speed = _chat_speed(messages)
    if speed is not None:
        fields["speed"] = speed
    data = await pipe.run_task(spec, fields, {})
    url = first_output_url(data, "audios", "images")
    if not url:
        texts = extract_media(data, "texts")
        raise GatewayError(texts[0] or "tts produced no audio output", 502, err_type="api_error")
    rid, message = _cid("chatcmpl", data), {"role": "assistant", "content": f"[audio]({url})"}
    if body.get("stream"):
        chunks = [{"id": rid, "object": "chat.completion.chunk", "created": _now(),
                   "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}]},
                  {"id": rid, "object": "chat.completion.chunk", "created": _now(),
                   "choices": [{"index": 0, "delta": {"content": message["content"]}, "finish_reason": None}]},
                  {"id": rid, "object": "chat.completion.chunk", "created": _now(),
                   "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}]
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


@router.post("/v1/videos/generations")
async def videos_generations(request: Request):
    pipe, body = Pipeline(request), await request.json()
    spec = await pipe.resolve(str(body.get("model") or ""))
    fields = {name: body[name] for name in
              ("prompt", "duration", "seconds", "aspect_ratio", "resolution", "ratio",
               "resolution_name", "generate_audio", "seed", "negative_prompt")
              if body.get(name) is not None}
    media: dict[str, list[str]] = {}
    single = (("image", "images"), ("first_frame", "first_frame"), ("last_frame", "last_frame"))
    lists = (("images", "images"), ("reference_images", "images"), ("audios", "audios"),
             ("reference_audios", "audios"), ("videos", "videos"), ("reference_videos", "videos"))
    for key, bucket in single:
        item = body.get(key)
        url = item.get("url") if isinstance(item, dict) else item
        if isinstance(url, str) and url:
            url = await _media_url(pipe, url)
            media.setdefault(bucket, [])
            if url not in media[bucket]:
                media[bucket].append(url)
    for key, bucket in lists:
        items = body.get(key) or []
        for item in items if isinstance(items, list) else []:
            url = item.get("url") if isinstance(item, dict) else item
            if isinstance(url, str) and url:
                url = await _media_url(pipe, url)
                media.setdefault(bucket, [])
                if url not in media[bucket]:
                    media[bucket].append(url)
    rid = await _create_video(pipe, spec, fields, media)
    return {"request_id": rid, "id": rid, "status": "pending"}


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
    uploaded: dict[str, str] = {}
    blob_fields = {"input_reference": "images", "image": "images", "image[]": "images",
                   "images": "images", "first_frame": "first_frame", "last_frame": "last_frame",
                   "video": "videos", "video[]": "videos", "audio": "audios", "audio[]": "audios"}
    for name, bucket in blob_fields.items():
        for value in form.getlist(name):
            if hasattr(value, "read"):
                blob = await value.read()
                sha = hashlib.sha256(blob).hexdigest()
                url = uploaded.get(sha)
                if url is None:
                    url = await upload_bytes(pipe.session, pipe.config.api_base,
                                             pipe.config.meta_base, pipe.key, blob,
                                             value.filename or "reference.bin")
                    uploaded[sha] = url
                bucket_urls = media.setdefault(bucket, [])
                if url not in bucket_urls:
                    bucket_urls.append(url)
    rid = await _create_video(pipe, spec, fields, media)
    return {"id": rid, "status": "pending",
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


async def _create_video(pipe: Pipeline, spec, fields: dict, media: dict) -> str:
    from .core import build_params
    params = build_params(spec, fields, media)
    async with pipe.monitor.slot(pipe.key):
        rid = await pipe.client.create_task(pipe.key, spec.endpoint, params)
    pipe.monitor.begin(rid, pipe.key, spec.endpoint, "video")
    _video_jobs(pipe.state)[rid] = {"endpoint": spec.endpoint, "params": params}
    return rid


async def _retry_video_edit(pipe: Pipeline, job: dict) -> str | None:
    params = dict(job["params"])
    prompt = str(params.get("prompt") or "")
    if not prompt:
        return None
    params["prompt"] = _VIDEO_EDIT_RETRY_PREFIX + prompt
    async with pipe.monitor.slot(pipe.key):
        rid = await pipe.client.create_task(pipe.key, job["endpoint"], params)
    pipe.monitor.begin(rid, pipe.key, job["endpoint"], "video")
    _video_jobs(pipe.state)[rid] = {"endpoint": job["endpoint"], "params": params}
    return rid


@router.get("/v1/videos/{rid}")
async def videos_get(request: Request, rid: str):
    pipe = Pipeline(request)
    redirects = _video_redirects(pipe.state)
    target = redirects.get(rid, rid)
    data = await pipe.client.get_task(pipe.key, target)
    status = str(data.get("status") or "")
    message = str(data.get("message") or "")
    if status in ("Failed", "Canceled") and rid not in redirects and _is_seedance_edit_failure(message):
        job = _video_jobs(pipe.state).get(target)
        retry_rid = await _retry_video_edit(pipe, job) if job else None
        if retry_rid:
            redirects[rid] = retry_rid
            return {"id": rid, "status": "pending"}
    state = {"Success": "done", "Failed": "failed", "Canceled": "failed"}.get(status, "pending")
    payload: dict[str, Any] = {"id": rid, "status": state}
    if state == "done":
        url = first_output_url(data, "videos", "audios", "images") or ""
        payload.update(video_url=url, url=url, result_url=url,
                       video={"url": url, "respect_moderation": True})
    if state == "failed":
        payload["error"] = {"message": message or "video task failed"}
    return payload


@router.get("/v1/videos/{rid}/content")
async def videos_content(request: Request, rid: str):
    pipe = Pipeline(request)
    rid = _video_redirects(pipe.state).get(rid, rid)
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
