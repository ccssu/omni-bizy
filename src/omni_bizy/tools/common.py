"""Shared helpers for the tools CLIs."""

from __future__ import annotations

import contextlib
import os

import aiohttp

from ..errors import GatewayError


def key_from_env() -> str:
    for name in ("BIZYAIR_API_KEY", "BIZYAIR_KEY"):
        value = os.environ.get(name, "")
        if value:
            return value
    raise GatewayError("set BIZYAIR_API_KEY=<your bizyair key> first",
                       401, err_type="invalid_request_error")


@contextlib.asynccontextmanager
async def one_session():
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=4)) as session:
        yield session
