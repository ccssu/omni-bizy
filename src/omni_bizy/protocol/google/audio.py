"""Google audio surface (DESIGN.md §11):

POST /v1beta/text:synthesize    TTS  {"input":{"text"},"voice":{},"audioConfig":{}}
                                -> {"audioContent": "<base64>"}
POST /v1beta/speech:recognize   ASR  {"config":{"languageCode"},"audio":{"content":base64}}
                                -> {"results":[{"alternatives":[{"transcript"}]}]}
"""

from __future__ import annotations

import base64
from typing import Any

from aiohttp import web

from ...errors import GatewayError
from ...modelzoo import extract_media, first_output_url
from ...upload import upload_bytes
from ..pipeline import Pipeline


def register(app: web.Application) -> None:
    app.router.add_post("/v1beta/text:synthesize", synthesize)
    app.router.add_post("/v1beta/speech:recognize", recognize)


async def synthesize(request: web.Request) -> web.Response:
    pipe = Pipeline(request)
    body = await request.json()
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
    data = await pipe.run_task(spec, fields, {})
    url = first_output_url(data, "audios", "images")
    if not url:
        texts = extract_media(data, "texts")
        raise GatewayError(texts[0] or "tts produced no audio output", 502, err_type="api_error")
    blob = await pipe.download(url)
    return web.json_response({"audioContent": base64.b64encode(blob).decode()})


async def recognize(request: web.Request) -> web.Response:
    pipe = Pipeline(request)
    body = await request.json()
    spec = await pipe.resolve(str(body.get("model") or request.query.get("model") or ""))
    content = ((body.get("audio") or {}).get("content")) if isinstance(body.get("audio"), dict) else None
    uri = ((body.get("audio") or {}).get("uri")) if isinstance(body.get("audio"), dict) else None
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
    return web.json_response({"results": [{"alternatives": [{"transcript": texts[0]}]}]})
