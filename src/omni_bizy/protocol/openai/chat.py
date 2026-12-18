"""POST /v1/chat/completions and /v1/responses.

consumers:
- chat-text script   : stream:true, reads choices[0].delta.content / message.content
- chat-image script   : modalities:["text","image"], image_config{aspect_ratio,image_size},
                        reads choices[].message.content parts / message.images (image_url)
- responses-text      : stream:true, events response.output_text.delta / .done, response.output
- responses-image     : tools:[{type:"image_generation"}], reads output[].image_generation_call

Upstream has no streaming — the gateway returns text in one chunk and closes
the stream properly (SSE framing stays standard).
"""

from __future__ import annotations

import json
import time
from typing import Any

from aiohttp import web

from ...modelzoo import extract_media
from ..pipeline import Pipeline

STREAM_HEADERS = {"Content-Type": "text/event-stream", "Cache-Control": "no-cache"}


def register(app: web.Application) -> None:
    app.router.add_post("/v1/chat/completions", chat_completions)
    app.router.add_post("/v1/responses", responses)


async def chat_completions(request: web.Request) -> web.Response:
    pipe = Pipeline(request)
    body = await request.json()
    spec = await pipe.resolve(str(body.get("model") or ""))
    text, image_urls = flatten(body.get("messages") or [], "text", "image_url", "content")
    wants_image = "image" in (body.get("modalities") or []) or bool(image_urls)
    media = {"images": image_urls} if image_urls else None
    config = body.get("image_config") or {}
    fields = {**({"prompt": text} if text else {}),
              **({k: v for k, v in config.items() if v} if isinstance(config, dict) else {})}
    if body.get("max_tokens") is not None:
        fields["max_tokens"] = body["max_tokens"]
    if body.get("temperature") is not None:
        fields["temperature"] = body["temperature"]
    data = await pipe.run_task(spec, fields, media)
    answer = answer_for(spec, pipe, data)
    if wants_image and spec.modality == "image":
        urls = await pipe.images(data)
        message: dict[str, Any] = {"role": "assistant", "content":
                                   [{"type": "image_url", "image_url": {"url": u}} for u in urls]}
        if body.get("stream") is True:
            return await sse_chat(pipe, message)
        return web.json_response({
            "id": cid("chatcmpl", data), "object": "chat.completion", "created": now(),
            "model": body.get("model"), "choices": [{"index": 0, "finish_reason": "stop",
                                                     "message": message}]})
    if body.get("stream") is True:
        return await sse_chat(pipe, {"role": "assistant", "content": answer})
    return web.json_response({
        "id": cid("chatcmpl", data), "object": "chat.completion", "created": now(),
        "model": body.get("model"),
        "choices": [{"index": 0, "finish_reason": "stop",
                     "message": {"role": "assistant", "content": answer}}]})


async def responses(request: web.Request) -> web.Response:
    pipe = Pipeline(request)
    body = await request.json()
    spec = await pipe.resolve(str(body.get("model") or ""))
    text, image_urls = flatten(body.get("input") or [], "input_text", "input_image", "content")
    tools = [t.get("type") for t in (body.get("tools") or []) if isinstance(t, dict)]
    wants_image = "image_generation" in tools or spec.modality == "image"
    media = {"images": image_urls} if image_urls else None
    fields = {**({"prompt": text} if text else {})}
    if body.get("max_tokens") is not None:
        fields["max_tokens"] = body["max_tokens"]
    reasoning = body.get("reasoning") or {}
    if reasoning.get("effort"):
        fields["thinking_level"] = str(reasoning["effort"]).upper()
    data = await pipe.run_task(spec, fields, media)
    if wants_image or spec.modality == "image":
        answer = " ".join(f"![image]({u})" for u in await pipe.images(data))
    else:
        answer = answer_for(spec, pipe, data)
    if body.get("stream") is True:
        return await sse_response(pipe, answer)
    return web.json_response({
        "id": cid("resp", data), "object": "response", "status": "completed",
        "output": [{"type": "message", "content": [{"type": "output_text", "text": answer}]}],
    })


def answer_for(spec, pipe: Pipeline, data: dict[str, Any]) -> str:
    texts = extract_media(data, "texts")
    return texts[0] if texts else ""


def flatten(items: list[dict[str, Any]], text_type: str, image_type: str, content_key: str
            ) -> tuple[str, list[str]]:
    """Both protocols flatten to (joined text, http image urls)."""
    lines: list[str] = []
    urls: list[str] = []
    for message in items if isinstance(items, list) else []:
        role = message.get("role", "user")
        content = message.get(content_key, "")
        if isinstance(content, str):
            lines.append(f"{role}: {content}")
            continue
        for part in content if isinstance(content, list) else []:
            if not isinstance(part, dict):
                continue
            if part.get("type") == text_type or part.get("type") == "text":
                lines.append(f"{role}: {part.get('text', '')}")
            elif part.get("type") in (image_type, "image_url", "input_image"):
                url = ((part.get("image_url") or {}).get("url")
                       or part.get("url") or "")
                if isinstance(url, str) and url.startswith(("http://", "https://")):
                    urls.append(url)
    return "\n".join(lines), urls


def now() -> int:
    return int(time.time())


def cid(prefix: str, data: dict[str, Any]) -> str:
    return f"{prefix}-{data.get('request_id') or time.time_ns()}"


def sse_bytes(payload: dict[str, Any]) -> bytes:
    return f"data: {json.dumps(payload)}\n\n".encode()


async def sse_chat(pipe: Pipeline, message: dict[str, Any]) -> web.Response:
    response = web.StreamResponse(headers=STREAM_HEADERS)
    await response.prepare(pipe.request)
    rid = f"chatcmpl-{time.time_ns()}"
    content = message.get("content")
    text = content if isinstance(content, str) else ""
    await response.write(sse_bytes({"id": rid, "object": "chat.completion.chunk", "created": now(),
                                    "choices": [{"index": 0, "delta": {"role": "assistant"},
                                                 "finish_reason": None}]}))
    if isinstance(content, list):
        for part in content:
            await response.write(sse_bytes({
                "id": rid, "object": "chat.completion.chunk", "created": now(),
                "choices": [{"index": 0, "delta": {"content": [part]}, "finish_reason": None}]}))
    elif text:
        await response.write(sse_bytes({"id": rid, "object": "chat.completion.chunk", "created": now(),
                                        "choices": [{"index": 0, "delta": {"content": text},
                                                     "finish_reason": None}]}))
    await response.write(sse_bytes({"id": rid, "object": "chat.completion.chunk", "created": now(),
                                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}))
    await response.write(b"data: [DONE]\n\n")
    return await response.write_eof()


async def sse_response(pipe: Pipeline, answer: str) -> web.Response:
    response = web.StreamResponse(headers=STREAM_HEADERS)
    await response.prepare(pipe.request)
    rid = f"resp-{time.time_ns()}"
    await response.write(sse_bytes({"type": "response.created", "response": {"id": rid}}))
    if answer:
        await response.write(sse_bytes({"type": "response.output_text.delta", "delta": answer}))
    await response.write(sse_bytes({"type": "response.output_text.done", "text": answer}))
    await response.write(sse_bytes({
        "type": "response.completed",
        "response": {"id": rid, "status": "completed",
                     "output": [{"type": "message",
                                 "content": [{"type": "output_text", "text": answer}]}]}}))
    await response.write(b"data: [DONE]\n\n")
    return await response.write_eof()
