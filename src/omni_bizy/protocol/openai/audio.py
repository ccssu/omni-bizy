"""POST /v1/audio/speech (json -> raw audio) and /v1/audio/transcriptions.

infinite-canvas speech script posts {model, input, voice, response_format,
speed, instructions} and reads the response as a Blob; standard OpenAI clients
send multipart to /v1/audio/transcriptions and read {text}.
"""

from __future__ import annotations

from typing import Any

from aiohttp import web

from ...errors import GatewayError
from ...modelzoo import extract_media, first_output_url
from ...upload import upload_bytes
from ..pipeline import Pipeline

SPEECH_FIELDS = ("input", "prompt", "voice", "speed", "response_format", "language",
                 "instructions", "negative_prompt", "seed", "max_tokens")
MIME = {"mp3": "audio/mpeg", "wav": "audio/wav", "flac": "audio/flac",
        "aac": "audio/aac", "opus": "audio/ogg", "pcm": "audio/L16", "m4a": "audio/mp4"}


def register(app: web.Application) -> None:
    app.router.add_post("/v1/audio/speech", speech)
    app.router.add_post("/v1/audio/transcriptions", transcriptions)


async def speech(request: web.Request) -> web.Response:
    pipe = Pipeline(request)
    body = await request.json()
    spec = await pipe.resolve(str(body.get("model") or ""))
    fields = {name: body[name] for name in SPEECH_FIELDS if body.get(name) is not None}
    fmt = str(body.get("response_format") or "mp3").lower()
    data = await pipe.run_task(spec, fields, {})
    url = first_output_url(data, "audios", "images")
    if not url:
        texts = extract_media(data, "texts")
        raise GatewayError(texts[0] or "tts produced no audio output", 502, err_type="api_error")
    blob = await pipe.download(url)
    return web.Response(body=blob, content_type=MIME.get(fmt, "audio/mpeg"))


async def transcriptions(request: web.Request) -> web.Response:
    pipe = Pipeline(request)
    post = await request.post()
    spec = await pipe.resolve(str(post.get("model") or ""))
    blob = None
    filename = ""
    for field in ("file", "audio"):
        for value in post.getall(field, []):
            handle = getattr(value, "file", None)
            if handle is not None:
                blob, filename = handle.read(), (getattr(value, "filename", "") or "audio.wav")
                break
        if blob is not None:
            break
    if blob is None:
        raise GatewayError("transcriptions requires a 'file' part", 400,
                            err_type="invalid_request_error")
    url = await upload_bytes(pipe.session, pipe.config.api_base, pipe.config.meta_base,
                             pipe.key, blob, filename)
    fields = {name: str(post[name]) for name in ("language", "prompt", "response_format")
              if post.get(name) is not None}
    data = await pipe.run_task(spec, fields, {"audios": [url]})
    texts = extract_media(data, "texts")
    return web.json_response({"text": texts[0] if texts else ""})

