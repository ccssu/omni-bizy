"""OpenAI protocol aggregator (DESIGN.md §3/§10)."""

from __future__ import annotations

from aiohttp import web

from . import audio, chat, images, models, videos


def register(app: web.Application) -> None:
    models.register(app)
    images.register(app)
    chat.register(app)
    videos.register(app)
    audio.register(app)
