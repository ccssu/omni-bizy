"""POST /upload/v1beta/files?name=<filename> (raw body) — Files API, minimal.

Answers in the google-genai Files shape:

    {"file": {"name": "files/<sha8>", "uri": "<oss access url>", "mimeType": ...,
              "state": "ACTIVE"}}

Clients pass fileData.fileUri into generateContent; decode_contents forwards
http(s) URLs into task media, so no extra state is needed.
"""

from __future__ import annotations

import hashlib

from aiohttp import web

from ...errors import GatewayError
from ...upload import upload_bytes
from ..pipeline import Pipeline


def register(app: web.Application) -> None:
    app.router.add_post("/upload/v1beta/files", upload_file)


async def upload_file(request: web.Request) -> web.Response:
    pipe = Pipeline(request)
    blob = await request.read()
    if not blob:
        raise GatewayError("files upload requires a non-empty request body",
                           400, err_type="invalid_request_error")
    name = request.query.get("name") or "upload.bin"
    mime = request.headers.get("Content-Type") or mime_of(name)
    filename = with_extension(name, mime)
    url = await upload_bytes(pipe.session, pipe.config.api_base, pipe.config.meta_base,
                             pipe.key, blob, filename)
    state = {"file": {"name": f"files/{hashlib.sha256(blob).hexdigest()[:8]}",
                      "uri": url, "mimeType": mime.split(";")[0],
                      "displayName": name, "state": "ACTIVE"}}
    return web.json_response(state)


MIME_BY_EXT = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
               ".webp": "image/webp", ".gif": "image/gif", ".mp4": "video/mp4",
               ".mov": "video/quicktime", ".webm": "video/webm", ".mp3": "audio/mpeg",
               ".wav": "audio/wav", ".flac": "audio/flac", ".m4a": "audio/mp4"}


def mime_of(name: str) -> str:
    dot = name.rfind(".")
    if dot < 0:
        return "application/octet-stream"
    return MIME_BY_EXT.get(name[dot:].lower(), "application/octet-stream")


def with_extension(name: str, mime: str) -> str:
    dot = name.rfind(".")
    if dot >= 0 and name[dot:].lower() in MIME_BY_EXT:
        return name
    root = {"image/": ".png", "video/": ".mp4", "audio/": ".wav"}.get(
        mime.split(";")[0].split("/")[0] + "/", ".bin")
    return f"upload{root}"
