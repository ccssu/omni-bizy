from __future__ import annotations

import base64
import json
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import Response, StreamingResponse

from .core import (GatewayError, Pipeline, extract_media, first_output_url, guess_mime, resolve_model,
                   upload_bytes)

router = APIRouter()

_MIME_EXT = {"image/png": ".png", "image/jpeg": ".jpg", "image/webp": ".webp",
             "video/mp4": ".mp4", "video/quicktime": ".mov", "video/webm": ".webm",
             "audio/mpeg": ".mp3", "audio/wav": ".wav", "audio/flac": ".flac",
             "audio/mp4": ".m4a", "audio/aac": ".aac", "audio/ogg": ".ogg"}


def _answer(data: dict) -> str:
    texts = extract_media(data, "texts")
    return texts[0] if texts else ""


def _candidate(parts: list[dict]) -> dict:
    return {"candidates": [{"content": {"parts": parts}, "finishReason": "STOP"}],
            "promptFeedback": {}}


def _decode(contents: list) -> tuple[str, list[str], list[dict]]:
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


async def _b64_to_oss(pipe: Pipeline, inline: dict) -> str:
    mime = str(inline.get("mimeType") or inline.get("mime_type") or "image/png")
    blob = base64.b64decode(inline["data"])
    return await upload_bytes(pipe.session, pipe.config.api_base, pipe.config.meta_base,
                              pipe.key, blob, f"ginput{_MIME_EXT.get(mime, '.bin')}")


def _image_config(config: dict) -> dict[str, Any]:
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


async def _enter(request: Request, model_path: str) -> tuple[Pipeline, Any, dict]:
    pipe = Pipeline(request)
    body = await request.json()
    catalog = await pipe.catalog()
    spec = resolve_model(catalog, model_path, pipe.config)
    return pipe, spec, body


@router.get("/v1beta/models")
async def models(request: Request):
    pipe = Pipeline(request)
    catalog = await pipe.catalog()
    return {"models": [{"name": f"models/{ep}", "modality": spec.modality,
                        "protocols": list(spec.protocols)}
                       for ep, spec in sorted(catalog.items()) if "google" in spec.protocols]}


@router.post("/v1beta/models/{model_path:path}:generateContent")
async def generate_content(request: Request, model_path: str):
    pipe, spec, body = await _enter(request, model_path)
    text, urls, inline = _decode(body.get("contents") or [])
    for part in inline:
        urls.append(await _b64_to_oss(pipe, part))
    config = body.get("generationConfig") or {}
    fields = {"prompt": _preface(body, text)} | _image_config(config)
    data = await pipe.run_task(spec, fields, {"images": urls} if urls else None)
    wants_image = "IMAGE" in (config.get("responseModalities") or []) or spec.modality == "image"
    if wants_image:
        parts = [{"inlineData": {"mimeType": "image/png",
                                 "data": base64.b64encode(await pipe.download(u)).decode()}}
                 for u in await pipe.images(data)] or [{"text": _answer(data)}]
    else:
        parts = [{"text": _answer(data)}]
    return _candidate(parts)


@router.post("/v1beta/models/{model_path:path}:streamGenerateContent")
async def stream_content(request: Request, model_path: str):
    pipe, spec, body = await _enter(request, model_path)
    text, urls, inline = _decode(body.get("contents") or [])
    for part in inline:
        urls.append(await _b64_to_oss(pipe, part))
    fields = {"prompt": _preface(body, text)}
    data = await pipe.run_task(spec, fields, {"images": urls} if urls else None)

    async def gen():
        yield f"data: {json.dumps(_candidate([{'text': _answer(data)}]))}\n\n".encode()
    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache"})


@router.post("/v1beta/models/{model_path:path}:predictLongRunning")
async def predict_video(request: Request, model_path: str):
    pipe, spec, body = await _enter(request, model_path)
    instance = (body.get("instances") or [{}])[0] or {}
    parameters = body.get("parameters") or {}
    fields: dict[str, Any] = {"prompt": str(instance.get("prompt") or "")}
    if parameters.get("durationSeconds") is not None:
        fields["seconds"] = parameters["durationSeconds"]
    if parameters.get("aspectRatio"):
        fields["ratio"] = parameters["aspectRatio"]
    if parameters.get("resolution"):
        fields["resolution"] = parameters["resolution"]
    media: dict[str, list[str]] = {}
    if isinstance(instance.get("image"), dict) and instance["image"].get("data"):
        media["first_frame"] = [await _b64_to_oss(pipe, instance["image"])]
    for reference in instance.get("referenceImages") or []:
        image = (reference or {}).get("image") or {}
        if image.get("data"):
            media.setdefault("images", []).append(await _b64_to_oss(pipe, image))
    if isinstance(instance.get("lastFrame"), dict) and instance["lastFrame"].get("data"):
        media["last_frame"] = [await _b64_to_oss(pipe, instance["lastFrame"])]
    for key, bucket in (("video", "videos"), ("audio", "audios")):
        entry = instance.get(key) or {}
        if isinstance(entry, dict) and entry.get("data"):
            media[bucket] = [await _b64_to_oss(pipe, entry)]
    from .core import build_params
    params = build_params(spec, fields, media)
    async with pipe.monitor.slot(pipe.key):
        rid = await pipe.client.create_task(pipe.key, spec.endpoint, params)
    pipe.monitor.begin(rid, pipe.key, spec.endpoint, "video")
    return {"name": rid}


@router.get("/v1beta/{rid}")
async def longrunning_get(request: Request, rid: str):
    pipe = Pipeline(request)
    data = await pipe.client.get_task(pipe.key, rid)
    status = str(data.get("status") or "")
    if status in ("Failed", "Canceled"):
        return {"done": True, "error": {"message": data.get("message") or ""}}
    if status != "Success":
        return {"done": False}
    return {"done": True, "response": {"generateVideoResponse": {"generatedSamples": [
        {"video": {"uri": first_output_url(data, "videos", "audios", "images") or ""}}]}}}


@router.post("/v1beta/text:synthesize")
async def synthesize(request: Request):
    pipe, body = Pipeline(request), await request.json()
    spec = await pipe.resolve(str(body.get("model") or request.query.get("model") or ""))
    fields: dict[str, Any] = {}
    text = body.get("input")
    if isinstance(text, dict) and text.get("text"):
        fields["input"] = text["text"]
    voice = body.get("voice") or {}
    audio_config = body.get("audioConfig") or {}
    if isinstance(voice, dict) and voice.get("name"):
        fields["voice"] = voice["name"]
    if isinstance(audio_config, dict):
        if audio_config.get("speakingRate") is not None:
            fields["speed"] = float(audio_config["speakingRate"])
        if isinstance(audio_config.get("audioEncoding"), str):
            fields["response_format"] = str(audio_config["audioEncoding"]).lower()
    for name in ("ref_audios", "ref_text"):
        if body.get(name) is not None:
            fields[name] = body[name]
    data = await pipe.run_task(spec, fields, {})
    url = first_output_url(data, "audios", "images")
    if not url:
        texts = extract_media(data, "texts")
        raise GatewayError(texts[0] or "tts produced no audio output", 502, err_type="api_error")
    blob = await pipe.download(url)
    return {"audioContent": base64.b64encode(blob).decode()}


@router.post("/v1beta/speech:recognize")
async def recognize(request: Request):
    pipe, body = Pipeline(request), await request.json()
    spec = await pipe.resolve(str(body.get("model") or request.query.get("model") or ""))
    audio = body.get("audio") or {}
    content = audio.get("content") if isinstance(audio, dict) else None
    uri = audio.get("uri") if isinstance(audio, dict) else None
    config = body.get("config") or {}
    if content:
        blob = base64.b64decode(content)
        url = await upload_bytes(pipe.session, pipe.config.api_base, pipe.config.meta_base,
                                 pipe.key, blob, "speech.wav")
    elif uri and str(uri).startswith(("http://", "https://")):
        url = str(uri)
    else:
        raise GatewayError("speech:recognize needs audio.content (base64) or audio.uri",
                           400, err_type="invalid_request_error")
    fields: dict[str, Any] = {}
    if isinstance(config.get("languageCode"), str):
        fields["language"] = config["languageCode"][:2].upper()
    data = await pipe.run_task(spec, fields, {"audios": [url]})
    texts = extract_media(data, "texts")
    if not texts:
        raise GatewayError("asr task produced no transcript", 502, err_type="api_error")
    return {"results": [{"alternatives": [{"transcript": texts[0]}]}]}


@router.post("/upload/v1beta/files")
async def files_upload(request: Request):
    pipe = Pipeline(request)
    blob = await request.body()
    if not blob:
        raise GatewayError("files upload requires a non-empty request body",
                           400, err_type="invalid_request_error")
    name = request.query.get("name") or "upload.bin"
    mime = request.headers.get("Content-Type") or guess_mime(name)
    dot = name.rfind(".")
    ext = name[dot:].lower() if dot >= 0 and name[dot:].lower() in _MIME_EXT.values() else ""
    if not ext:
        root = {"image/": ".png", "video/": ".mp4", "audio/": ".wav"}.get(
            mime.split(";")[0].split("/")[0] + "/", ".bin")
        filename = f"upload{root}"
    else:
        filename = name
    url = await upload_bytes(pipe.session, pipe.config.api_base, pipe.config.meta_base,
                             pipe.key, blob, filename)
    return {"file": {"name": f"files/{hashlib_sha8(blob)}", "uri": url,
                     "mimeType": mime.split(";")[0], "displayName": name, "state": "ACTIVE"}}


def hashlib_sha8(blob: bytes) -> str:
    import hashlib
    return hashlib.sha256(blob).hexdigest()[:8]
