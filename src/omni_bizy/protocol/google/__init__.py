"""Google/Gemini protocol aggregator (DESIGN.md §3/§11)."""

from __future__ import annotations

from aiohttp import web

from . import audio, files, generate


def register(app: web.Application) -> None:
    generate.register(app)
    audio.register(app)
    files.register(app)
