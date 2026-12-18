"""aiohttp application factory (DESIGN.md §3 app.py).

One ClientSession, one Registry, one TaskMonitor. Protocol modules
(protocol/openai.py, protocol/google.py registering under
omni_bizy/protocol/) expose `register(app)` and are mounted if present.
The error middleware is the single place where exceptions become responses.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

import aiohttp
from aiohttp import web

from . import __version__
from .config import Config
from .errors import GatewayError
from .modelzoo import ModelZooClient
from .schemas import Registry
from .tasks import TaskMonitor

logger = logging.getLogger("omni_bizy.app")

GOOGLE_PATHS = ("/v1beta", "/upload/v1beta")  # Google-shaped error rendering
CORS_HEADERS = {
    "Access-Control-Allow-Origin": "*",
    "Access-Control-Allow-Headers": "Authorization, Content-Type, x-api-key, x-goog-api-key",
    "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
    "Access-Control-Max-Age": "86400",
}


def _is_google_path(path: str) -> bool:
    return path.startswith(GOOGLE_PATHS) or any(action in path for action in
                                                 (":generateContent", ":streamGenerateContent",
                                                  ":synthesize", ":recognize", ":predictLongRunning"))


def _render_error(err: GatewayError, google_style: bool) -> web.Response:
    body, status = (err.to_google(), err.status) if google_style else (err.to_openai(), err.status)
    return web.json_response(body, status=status)


@web.middleware
async def error_middleware(request: web.Request, handler: Any) -> web.StreamResponse:
    if request.method == "OPTIONS":  # CORS preflight from community web frontends
        return web.Response(status=204, headers=CORS_HEADERS)
    started = time.monotonic()
    try:
        response = await handler(request)
    except GatewayError as err:
        response = _render_error(err, _is_google_path(request.path))
    except (aiohttp.ClientError, asyncio.TimeoutError) as err:
        logger.warning("upstream network failure on %s: %s", request.path, err)
        response = _render_error(GatewayError(f"gateway cannot reach bizyair: {err}", 502, retryable=True),
                                 _is_google_path(request.path))
    except web.HTTPException as err:  # 404/405 etc. from the router
        response = err
    except Exception as err:
        logger.exception("unhandled error on %s", request.path)
        response = _render_error(GatewayError(f"internal gateway error: {err}", 500),
                                 _is_google_path(request.path))
    response.headers.update(CORS_HEADERS)
    if request.path != "/healthz":
        logger.info("%s %s -> %s (%.0fms)", request.method, request.path,
                    response.status, (time.monotonic() - started) * 1000)
    return response


async def healthz(request: web.Request) -> web.Response:
    app = request.app
    monitor: TaskMonitor = app["monitor"]
    registry: Registry = app["registry"]
    return web.json_response({
        "ok": True,
        "version": __version__,
        "uptime_s": round(time.monotonic() - app["born_at"], 1),
        "catalog_count": registry.count,
        "in_flight": monitor.active,
    })


async def _lifecycle(app: web.Application) -> None:
    """cleanup_ctx: owns the session, registry gc, monitor gc."""
    config: Config = app["config"]
    app["session"] = aiohttp.ClientSession(
        connector=aiohttp.TCPConnector(limit=32, limit_per_host=16, ttl_dns_cache=300))
    app["registry"] = Registry(app["session"], config)
    app["modelzoo"] = ModelZooClient(app["session"], config.api_base, config.poll_intervals)
    app["monitor"] = TaskMonitor(config.global_slots, config.per_key_slots)
    app["born_at"] = time.monotonic()
    gc_task = asyncio.create_task(app["monitor"].gc_loop())
    logger.info("omni-bizy %s ready on %s:%d", __version__, config.host, config.port)
    yield
    gc_task.cancel()
    await app["session"].close()


def create_app(config: Config | None = None) -> web.Application:
    config = config or Config.load()
    app = web.Application(middlewares=[error_middleware], client_max_size=config.max_body_bytes)
    app["config"] = config

    app.router.add_get("/healthz", healthz)
    from .protocol import google as google_protocol
    from .protocol import openai as openai_protocol
    for module in (openai_protocol, google_protocol):
        register = getattr(module, "register", None)
        if register is not None:
            register(app)

    app.cleanup_ctx.append(_lifecycle)
    return app
