from __future__ import annotations

import asyncio
import contextlib
import logging
import time

import aiohttp
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from . import __version__
from .case import CaseRuntime
from .config import Config
from .core import GatewayError, ModelZooClient, Registry, TaskMonitor, is_google_path
from . import google_api, openai_api

logger = logging.getLogger("omni_bizy.app")

CORS_HEADERS = {
    "Access-Control-Allow-Origin": "*",
    "Access-Control-Allow-Headers": "Authorization, Content-Type, x-api-key, x-goog-api-key",
    "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
    "Access-Control-Max-Age": "86400",
}


def create_app(config: Config | None = None) -> FastAPI:
    config = config or Config.load()
    app = FastAPI(openapi_url=None, docs_url=None, redoc_url=None)
    app.state.config = config
    app.state.born_at = time.monotonic()

    @app.on_event("startup")
    async def _startup():
        app.state.session = aiohttp.ClientSession(
            connector=aiohttp.TCPConnector(limit=32, limit_per_host=16, ttl_dns_cache=300))
        app.state.registry = Registry(app.state.session, config)
        app.state.modelzoo = ModelZooClient(app.state.session, config.api_base,
                                            config.poll_intervals)
        app.state.monitor = TaskMonitor(config.global_slots, config.per_key_slots)
        app.state.cases = CaseRuntime(config.case_cache_path)
        app.state.gc_task = asyncio.create_task(app.state.monitor.gc_loop())
        logger.info("omni-bizy %s ready on %s:%d", __version__, config.host, config.port)

    @app.on_event("shutdown")
    async def _shutdown():
        app.state.gc_task.cancel()
        await app.state.session.close()

    @app.middleware("http")
    async def _middleware(request: Request, call_next):
        if request.method == "OPTIONS":
            return _resp(None, 204)
        started = time.monotonic()
        try:
            response = await call_next(request)
        except GatewayError as err:
            response = _render(err, request.url.path)
        except (aiohttp.ClientError, asyncio.TimeoutError, OSError) as err:
            logger.warning("upstream network failure on %s: %s", request.url.path, err)
            response = _render(GatewayError(f"gateway cannot reach bizyair: {err}", 502,
                                            retryable=True), request.url.path)
        except Exception as err:
            logger.exception("unhandled error on %s", request.url.path)
            response = _render(GatewayError(f"internal gateway error: {err}", 500),
                               request.url.path)
        for k, v in CORS_HEADERS.items():
            response.headers[k] = v
        if request.url.path != "/healthz":
            logger.info("%s %s -> %s (%.0fms)", request.method, request.url.path,
                        response.status_code, (time.monotonic() - started) * 1000)
        return response

    @app.get("/healthz")
    async def healthz():
        return {"ok": True, "version": __version__,
                "uptime_s": round(time.monotonic() - app.state.born_at, 1),
                "catalog_count": app.state.registry.count,
                "in_flight": app.state.monitor.active}

    app.include_router(openai_api.router)
    app.include_router(google_api.router)
    return app


def _render(err: GatewayError, path: str) -> JSONResponse:
    
    if is_google_path(path):
        return JSONResponse(err.to_google(), status_code=err.status)
    return JSONResponse(err.to_openai(), status_code=err.status)


def _resp(body, status: int) -> JSONResponse:
    return JSONResponse(body, status_code=status, headers=CORS_HEADERS)
