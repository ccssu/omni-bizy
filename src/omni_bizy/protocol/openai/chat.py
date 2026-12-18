"""POST /v1/chat/completions and /v1/responses (DESIGN.md §10).

Streaming is emulation: upstream has no incremental API, so one SSE chunk
carries the full answer, then the stream closes with standard framing.
"""

from __future__ import annotations

import json
import time
from typing import Any

from aiohttp import web

from ...modelzoo import extract_media
from ..pipeline import Pipeline

SSE_HEADERS = {"Content-Type": "text/event-stream", "Cache-Control": "no-cache"}


def register(app: web.Application) -> None:
    app.router.add_post("/v1/chat/completions", chat_completions)
    app.router.add_post("/v1/responses", responses)


async def chat_completions(request: web.Request) -> web.Response:
    pipe, body = Pipeline(request), await request.json()
    spec = await pipe.resolve(str(body.get("model") or ""))
    text, urls = flatten(body.get("messages") or [], "image_url", "content")
    fields = image_fields(body.get("image_config")) | {"prompt": text}
    data = await pipe.run_task(spec, fields, {"images": urls} if urls else None)
    image_mode = spec.modality == "image" and "image" in (body.get("modalities") or [])
    if image_mode:
        content = [{"type": "image_url", "image_url": {"url": u}} for u in await pipe.images(data)]
        message = {"role": "assistant", "content": content or answer_text(data)}
    else:
        message = {"role": "assistant", "content": answer_text(data)}
    if body.get("stream"):
        return await _chat_sse(pipe.request, message, data)
    return web.json_response(_chat_body(body, data, message))


async def responses(request: web.Request) -> web.Response:
    pipe, body = Pipeline(request), await request.json()
    spec = await pipe.resolve(str(body.get("model") or ""))
    _text, urls = flatten(body.get("input") or [], "input_image", "content")
    tools = [t.get("type") for t in (body.get("tools") or []) if isinstance(t, dict)]
    wants_image = "image_generation" in tools or spec.modality == "image"
    fields = image_fields(None) | {"prompt": responses_prompt(body)}
    data = await pipe.run_task(spec, fields, {"images": urls} if urls else None)
    answer = (" ".join(f"![image]({u})" for u in await pipe.images(data)) if wants_image
              else answer_text(data))
    if body.get("stream"):
        return await _responses_sse(pipe.request, answer)
    return web.json_response({
        "id": _cid("resp", data), "object": "response", "status": "completed",
        "output": [{"type": "message", "content": [{"type": "output_text", "text": answer}]}]})


def flatten(items: list, image_part: str, content_key: str) -> tuple[str, list[str]]:
    texts, urls = [], []
    for message in items if isinstance(items, list) else []:
        role, content = message.get("role", "user"), message.get(content_key, "")
        parts = [{"type": "text", "text": content}] if isinstance(content, str) else content
        for part in parts or []:
            if part.get("type") == image_part:
                url = (part.get("image_url") or {}).get("url", "")
                if str(url).startswith(("http://", "https://")):
                    urls.append(url)
            if part.get("text"):
                texts.append(f"{role}: {part['text']}")
    return "\n".join(texts), urls


def image_fields(config: Any) -> dict[str, Any]:
    cfg = config if isinstance(config, dict) else {}
    out = {}
    if isinstance(cfg.get("aspect_ratio"), str):
        out["aspect_ratio"] = cfg["aspect_ratio"]
    size = cfg.get("image_size") if cfg.get("image_size") is not None else cfg.get("imageSize")
    if isinstance(size, str):
        out["resolution"] = size.lower()
    return out


def responses_prompt(body: dict) -> str:
    inputs = body.get("input") or []
    texts = [str(p.get("text") or "") for m in inputs if isinstance(m, dict)
             for p in (m.get("content") or [])
             if isinstance(p, dict) and p.get("type") in ("input_text", "text") and p.get("text")]
    return "\n".join(texts)


def answer_text(data: dict) -> str:
    texts = extract_media(data, "texts")
    return texts[0] if texts else ""


def _now() -> int:
    return int(time.time())


def _cid(prefix: str, data: dict) -> str:
    return f"{prefix}-{data.get('request_id') or time.time_ns()}"


def _chat_body(body: dict, data: dict, message: dict) -> dict:
    return {"id": _cid("chatcmpl", data), "object": "chat.completion", "created": _now(),
            "model": body.get("model"),
            "choices": [{"index": 0, "finish_reason": "stop", "message": message}]}


async def _chat_sse(request: web.Request, message: dict, data: dict) -> web.Response:
    rid = _cid("chatcmpl", data)
    content = message.get("content")
    chunks = [{"choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}]}]
    if content:
        chunks.append({"choices": [{"index": 0, "delta": {"content": content}, "finish_reason": None}]})
    chunks.append({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
    return _sse(request, [{"id": rid, "object": "chat.completion.chunk", "created": _now(), **c} for c in chunks])


async def _responses_sse(request: web.Request, answer: str) -> web.Response:
    events = [{"type": "response.output_text.delta", "delta": answer}] if answer else []
    events.append({"type": "response.output_text.done", "text": answer})
    return _sse(request, events)


async def _sse(request: web.Request, events: list[dict]) -> web.Response:
    response = web.StreamResponse(headers=SSE_HEADERS)
    await response.prepare(request)
    for event in events:
        await response.write(f"data: {json.dumps(event)}\n\n".encode())
    await response.write(b"data: [DONE]\n\n")
    return await response.write_eof()
